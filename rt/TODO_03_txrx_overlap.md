# TODO ③：TX/RX 重叠（优先级第 1 项）—— **否决：硬件没有重叠，A2A 已在 4 ms 内触底**

> 2026-12-08。问题（原 TODO 第 1 项）：d2h 29 ms 与 h2d 34 ms 现在串行；PCIe 理论
> 全双工，能不能用 copy-only 队列（queue group 1）发 h2d、主队列发 d2h、按 head
> 流水，把两段叠成 `max(d2h, h2d)`，省 10–25 ms？
>
> **结论：不能，而且这项实验顺带否掉了整个拷贝侧。** 这台机器上每张卡的 host 通路是
> **一条 ~10.5 GB/s 的双向共享预算**（读写合计），换队列、换引擎（blitter / shader）、
> 换 chunk（2–152 MiB）、单卡 / 三卡并发，全部是加法。A2A 拷贝 85.4 ms 距硬件下限
> 81.7 ms 只剩 **3.7 ms**，第 1 项最好情况也只有 ~4 ms，不是 10–25。
>
> **顺带量到的真钱在第 4 项**：同一个 workload 只把权重源从 `pageable+THP` 换成
> pinned（`RT_PIN_GIB`），fetch 86.3 → 53.3 ms、层 500.0 → 465.3 ms（**−33 ms，−6.9 %**，
> 三卡一致）。这是目前验证过的最大单项，见 §4。

---

## 0. 一页结论

探针 `test/txrx_test.cpp`，单卡，每方向 152 MiB（= 真实 A2A 一个 destination 的量），
8 MiB 一片（= 一个 head-slice），5 次中位数：

| 模式 | ms | GB/s | 说明 |
|---|---:|---:|---|
| d2h blitter / 主队列 | 14.78 | 10.79 | 单向基准 |
| h2d blitter / 主队列 | 16.26 | 9.80 | 单向基准 |
| **serial，单 list**（= 现在的 runtime） | **30.29** | 10.53 | d2h 后再 h2d |
| **par：d2h@主队列 + h2d@copy 队列**（= 第 1 项的做法） | **30.59** | 10.42 | **+1.0 %，零收益** |
| par：d2h@copy + h2d@主队列 | 30.46 | 10.46 | 换一下也一样 |
| par：d2h + d2h（两个队列，同方向） | 29.76 | 10.71 | 同向也不重叠 |
| par：h2d + h2d | 32.80 | 9.72 | 同上 |
| d2d（卡内） | 0.77 | **207** | 卡内带宽不是瓶颈 |
| par：d2d + h2d | 16.57 | 19.2 | d2d 完全被吸收（+0.3 ms） |
| shader d2h（compute engine） | 16.00 | 9.96 | 用 EU 搬也能跑满 |
| shader h2d | 17.49 | 9.11 | |
| **par：shader d2h + blitter h2d** | **30.60** | 10.42 | **换引擎也没有重叠** |

五条硬结论：

1. **没有重叠**：所有双向组合 = 单向之和对（±1 %）。第 1 项的核心假设（PCIe 全双工）
   在这台机器上不成立。
2. **不是 blitter 的锅**：shader 拷贝同样能到 ~10 GB/s，shader + blitter 两个引擎合起来
   仍然是加法 → 瓶颈不在 copy engine。
3. **不是链路宽度**：`d2d` 207 GB/s 说明卡内通路充足；同方向两条 d2h 也是加法
   （10.7 GB/s 合计）→ 是**每卡 host 通路沿读写共享的一条 ~10.5 GB/s 预算**。
4. **不是 chunk 大小**：2 / 8 / 32 / 152 MiB 四档，`par` 与 `serial` 差 0.1–0.3 ms。
5. **是每卡独立、不是平台共享**：三张卡同时跑探针，每张仍 10.70–10.72 GB/s（d2h）、
   9.45–9.72（h2d），和单卡一致。

> 读不出链路配置：sysfs 报 `current_link_speed = 2.5 GT/s x1`，和实测 10.5 GB/s
> 自相矛盾，只能当黑盒用实测值。

---

## 1. 方法

`rt/test/txrx_test.cpp`（新增，`make build/txrx_test`）：

* 分配 152 MiB device + 3 个 pinned host buffer（`zeMemAllocHost`），按 `--chunk-mb` 切片；
* 队列：主队列（group 0，compute+copy）、copy-only 队列（group 1），外加 group 0 的
  第二条队列（这台机器 group 0 只有 1 条，创建失败，`par_main_main2` 未测）；
* 每种模式跑 `--iters` 次，报 best / median / GB/s；跑完校验每个字节回读正确
  （`data check: 0/159383552 wrong`）；
* `usm_copy` kernel 加在 `kernels/pack.cl` 末尾（`__global uint4` 网格跨步拷贝），
  用来把 d2h/h2d 搬到 compute engine 上跑，验证「换引擎」这条假设。

```bash
make build/txrx_test
./build/txrx_test --card 0 --mb 152 --chunk-mb 8 --iters 5
```

---

## 2. 探针：分档与三卡

chunk 扫描（`serial_1list` vs `par_main_copy`，单卡 152 MiB/方向）：

| chunk | serial ms | par ms | 差 |
|---:|---:|---:|---:|
| 2 MiB | 30.49 | 30.65 | +0.16 |
| 32 MiB | 30.31 | 30.44 | +0.13 |
| 152 MiB | 30.24 | 30.37 | +0.13 |

三卡同时（各进程 `--card i`，8 MiB 片）：

| card | d2h GB/s | h2d GB/s | serial ms | par ms |
|---:|---:|---:|---:|---:|
| 0 | 10.50 | 9.70 | 30.46 | 30.83 |
| 1 | 10.70 | 9.72 | 30.46 | 30.81 |
| 2 | 10.72 | 9.45 | 30.74 | 31.09 |

→ 每卡独立预算，三卡并发不互相拖；结论对真实的 P=3 跑法成立。

---

## 3. 对当前 runtime 的含义：A2A 已经触底

P=3 / S=32768 / 50 resident 的实测（`--layers 3` 的稳态，card 0；字节数按
`peers × heads × tpc × 768` 逐项核对过，与日志里的 `A2A tx 417.1 MB rx 422.1 MB` 一致）：

| op | 字节 MB | 实测 ms | 速率 GB/s | 下限 ms（按探针上限） | 余量 ms |
|---|---:|---:|---:|---:|---:|
| fetch（pageable+THP，3 层均值） | 494.1 | 80.1 | 6.2 | 51.0 (pinned 9.7) | **29** |
| QKV d2h | 311.0 | 29.1 | 10.69 | 28.8 (10.79) | 0.3 |
| QKV h2d | 318.5 | 34.0 | 9.37 | 32.5 (9.80) | 1.5 |
| O d2h | 106.2 | 10.4 | 10.21 | 9.8 (10.79) | 0.6 |
| O h2d | 103.7 | 11.9 | 8.71 | 10.6 (9.80) | 1.3 |
| **A2A 合计** | 839.4 | **85.4** | 9.8 | **81.7** | **3.7** |
| 拷贝合计（含 fetch） | 1333.5 | 165.5 | 8.1 | 132.6 | 32.9 |

* **第 1 项的真实上限是 3.7 ms，不是 10–25 ms**：d2h 方向已经跑到 10.69 GB/s
  （ceiling 10.79），h2d 方向 9.34 vs 9.80。head 流水的"重叠"在这台机器上等于 0。
* **fetch 是唯一离 ceiling 很远的拷贝**（6.2 vs 9.7），也是整个拷贝预算里唯一
  还有 >3 ms 余量的一项。上表的 80.1 是 3 层均值，其中第 0 层在 warmup 里刚取过；
  真正没取过的层是 86–92 ms，余量 **35–41 ms**（§4 的 A/B 用的是后者）。
* `rt/README.md` 里 fetch = 73.4 ms 是早期读数，**fetch 对「取的是不是刚取过的
  那一段」极其敏感**：同一个 1 层配置今天量到 54.9 ms（测量层重复了 warmup 刚取的
  同一段），而 `--warmup 0` + 每层都不同的配置是 **86–92 ms（5.5–5.9 GB/s）**；
  `--layers 3` 的均值 80.1 介于两者之间。做 A/B 必须 `--warmup 0` 且层不重复。
* v4 设计 §7 风险 5「TX/RX 是否全双工」**按悲观分支结案**：单 copy 引擎、双向共享，
  R 应该按 `(W + TX + RX) / 10.5` 算，而不是两个方向各自有 10.5。

---

## 4. 顺带量到的真钱：pinned fetch（原第 4 项）

同一个 workload（P=3, S=32768, 4 resident layers, cache 0.3 GiB, 每层取 510.9 MB,
`--warmup 0` 保证 4 层都是没取过的段），只改权重源的分配方式：

| 权重源 | fetch ms | fetch GB/s | layer ms（3 卡） |
|---|---:|---:|---:|
| pageable + `MADV_HUGEPAGE` | 86.3 / 86.2 / 89.8 | 5.9 | 499.9 / 499.9 / 500.0 |
| pinned（`RT_PIN_GIB=3` → `zeMemAllocHost`） | 53.3 / 53.3 / 54.6 | **9.6** | 465.3 / 465.3 / 465.4 |

**−33 ms/层，−6.9 %**，三卡一致，其它 op 不变（card 0，pageable → pinned：qkv
55.4→55.3、d2h 29.0→29.3、h2d 34.3→34.1、attn 150.2→149.9、ffn 82.1→80.9；
差都在 ±1.2 ms 的 run 间噪声内，而 fetch 差 33 ms）。
这比第 1 项的整个估计（10–25 ms）还大，而且是 A/B 直接量到的。

**已实现（2026-12-08，`src/weights.{h,cpp}` `PinnedStage` + `src/card.cpp`）。**
每卡 2 × miss-window（设计点 494.1 MB）的 pinned 环形缓冲，主机线程在 **attention**
相里填下一层（那是全层唯一没有 host 流量的长相位）；`fetch_weights` 从环里 DMA。
设计点 50 个互不相同的层（`--layers 50 --resident 50 --warmup 0`）实测：

| 每卡 ms/层 | pageable+THP | pinned ring |
|---|---:|---:|
| fetch | 93.2 | **52.6** |
| stage-wait | — | 1.2（50 层均值，只有第一次 fill 露出） |
| qkv / d2h / h2d / attn / out / ffn | 40.0 / 29.3 / 34.0 / 150.0 / 14.4 / 75.6 | 40.1 / 29.3 / 34.1 / 150.0 / 14.6 / 75.5 |
| **层（三卡 max）** | **463.4** | **424.4** |
| **30 步** | **11.58 min** | **10.61 min** |

**−38.9 ms/层（−8.4 %）**；生产者 72–86 ms/层（一个核），DMA 落在 pinned 的
9.6 GB/s ceiling 上。50 层输出与 pageable 路径**逐位相同**（352 MB），P=1 vs P=3
的 A2A 平面也逐位相同（`test/compare_planes.py`）。

两个实现上的坑（都是实测踩出来的）：

* **拷在哪个相**：如果在 fetch 之后立刻开始拷（最自然的写法），CPU 拷贝会和
  qkv GEMM / A2A 的 DMA 抢 DRAM，8 层配置从 476 ms 掉到 501 ms（qkv +10 ms、
  h2d +8 ms）。挪到 attention 里就完全消失（attention 150 ms，拷贝 72 ms 装得下）。
* **冷启动 page fault**：全新映射的 1 GB pinned 区域第一次写要 ~170 ms（稳态
  50–70 ms），所以生产者线程在进入循环前先把两个 buffer 全部踩一遍（和其它卡的
  warm_cache 并发跑，不进关键路径）。

约束（已实测）：

* `RLIMIT_MEMLOCK` 8 GiB，且**单次 `zeMemAllocHost` 超过 ~3 GiB 直接失败**
  （`RT_PIN_GIB=5` + 4.3 GiB reservoir → `zeMemAllocHost -> 0x78000009`）；
* 所以 26.92 GiB 的 reservoir 不能整体 pin，第 4 项文档里的「pinned 环 + 双缓冲
  （~1 GB）」是对的，而且**必须拆成 <3 GiB 的多段**分配；
* 环里只需要 ≥ 2 个在途 chunk：主机线程把 pageable 的下一段 memcpy 进 pinned 环，
  DMA 同时从环里读上一段。CPU 侧 494 MB/层 ≈ 60–80 ms 一个核，三卡并行可接受
  （层 465 ms，且可以和计算重叠）。

> 注意：这一项**不需要** compute/copy 重叠，也不需要 P2P；它是纯「把源内存换成
> 驱动不用每次 GUP 的 pinned」，和 §0 的结论（方向重叠无用）不冲突。

---

## 5. 排名的修订

| 原 # | 项 | 修订 |
|---:|---|---|
| 1 | TX/RX 重叠 | **关闭（负面结果）**，最好情况 3.7 ms |
| 4 | fetch 提速 | **已完成**：pinned 环，实测 −38.5 ms/层（−8.3 %），逐位一致 |
| 2 | FFN 去同步 | 不变，4–6 ms |
| 3 | QKV 去同步 | 不变，3–5 ms |
| 5 | attention barrier / reduce | 不变，1–4 ms |
| 6 | VRAM 分块 | 不变，1–3 ms；顺带把 fetch 再减 16 MB |
| 7 | P2P 替代 host staging | 仍是唯一能把 85 ms A2A 整段拿掉的路径，但 3–5 天 + 高风险，排在 2/3/4 之后 |
| 8 | norms / adaLN / RoPE | 不变，成本项 |

---

## 6. 复现

```bash
cd rt
make build/txrx_test                       # 探针（只依赖 l0.cpp/rt.cpp，无 oneDNN）
./build/txrx_test --mb 152 --chunk-mb 8 --iters 5          # §0 全表
for ch in 2 32 152; do ./build/txrx_test --chunk-mb $ch; done   # §2 chunk 扫描
for i in 0 1 2; do ./build/txrx_test --card $i & done; wait     # §2 三卡

# §3：稳态 fetch（注意 --warmup 0，否则第一层会取同一段）
./build/rt --cards 3 --seq 32768 --layers 8 --resident 8 --cache-gib 0.6 --warmup 0 --out /tmp/a
# §4：同一个 workload，pinned 对照
RT_PIN_GIB=3 ./build/rt --cards 3 --seq 32768 --layers 4 --resident 4 --cache-gib 0.3 \
    --warmup 0 --out /tmp/b

# 环形缓冲（默认开）在设计点的 A/B：50 个互不相同的层
./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/r
RT_NO_PIN_RING=1 ./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 \
    --warmup 0 --out /tmp/n
cmp /tmp/r/y_p3.bin /tmp/n/y_p3.bin && echo identical
```
