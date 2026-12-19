# TODO ⑤：attention 归约 / barrier 调优（优先级第 5 项）—— **DONE：barrier 不贵，贵的是没人重叠的 O d2h**

> 2026-12-08。问题（原 TODO 第 5 项）：19 条 per-head barrier 据称 ~6 ms，加 4-head
> slot ring 能省一半；reduce kernel 加大 in-flight 再省几 ms。
>
> **结论：两个猜测都不成立，但顺着量下去找到 10.8 ms。**
>
> 1. **19 条 barrier 只值 0.4 ms**（`RT_ATTN_BARRIER=0` 实测 150.1 → 149.7）。
>    之前文档里的 "~6 ms" 是 chain 方案（段间有真依赖）的数字，split 方案里
>    barrier 只是排空流水，而且下一 head 的 partials 已经和它并发。
> 2. **combine 确实值 6.4 ms**（跳过 combine 实测 150.1 → 143.7），而且**并没有**
>    像设计意图那样和下一个 head 的 partials 重叠 —— 两者都在同一批 workgroup 里
>    排队，`ping-pong` 只省了槽位、没省时间。
> 3. **真正的杠杆**：O 方向的 A2A d2h（10.4 ms、112 MB、纯 host-bound）和 attention
>    的 partials（XMX-bound）几乎不抢资源。把 d2h 挪进 attention 循环、和下一对
>    head 的 partials 并发 → **o-d2h 10.4 → 0.4 ms，attn 只涨 0.1 ms**。
>
> 设计点：层 **410.2 → 398.5 ms（−11.7 ms，−2.9 %）**，30 步 **10.25 → 9.96 min**。
> 其中 O d2h 重叠 −10.8、cache 取整改细 −0.9。

---

## 0. 一页结论

设计点（P=3, S=32768, `--layers 50 --resident 50 --warmup 0`，每卡 ms/层）：

| op | 改之前 | 之后 |
|---|---:|---:|
| attention（partials + combine + 被藏进来的 O d2h） | 150.1 | **149.5** |
| O A2A d2h（`o(d2h …)`） | 10.4 | **0.4** |
| O A2A h2d | 11.8 | 11.9 |
| fetch（cache 取整改细） | 52.6 | **51.7** |
| **层（三卡 max）** | **410.2** | **398.5** |
| **30 步** | **10.25 min** | **9.96 min** |

验证：overlap 开/关 **逐位相同**（S=8192 四层）、P=1 vs P=3 端到端逐位相同、
`planes_recv` / `o` 56 头 0 differ、`pack_test` PASS、两次运行逐字节相同。

---

## 1. 先证伪：barrier 和 combine 各值多少

| 开关 | attention ms | 结论 |
|---|---:|---|
| 正常 | 150.1 | — |
| `RT_ATTN_BARRIER=0`（去掉 19 条 per-head barrier） | 149.7 | barrier = **0.4 ms** |
| `RT_ATTN_NOCOMBINE=1`（去掉 reduce） | 143.7 | combine = **6.4 ms** |

* barrier 便宜的原因：split 方案的段之间没有数据依赖，barrier 只是把上一轮
  dispatch 排空；而 `partials(hl+1)` 和 `combine(hl)` 本来就被放在 barrier 的同侧。
* combine 不能省，但它和 partials **没有重叠**：一次 combine 是 512 个 workgroup、
  读 4 个 slot × 16.8 MB = 67 MB，跑 0.34 ms（≈190 GB/s），排在 partials 后面执行。
  19 个头 × 0.34 = 6.4 ms，几乎全在关键路径上。

> 所以「4-head slot ring」这个方案方向错了：槽位多少不改变 combine 的字节数和
> 它和 partials 的竞争关系。要做的是**给这 6.4 ms 找点别的事干**。

---

## 2. 做法：把 O 方向的 A2A d2h 塞进 attention

原来 O 方向是「全部 head combine 完 → 一次 sync → 再逐 head d2h 到 host」：

```
attention: partials(0..18) + combine(0..18)   # 150 ms
a2a_o:     d2h 112 MB                          # 10.4 ms
```

d2h 是 **host-bound**（10 GB/s 的 PCIe 通路），partials 是 **XMX-bound**，
两者几乎不共享资源。`RT_NO_O_OVERLAP=1` 保留了旧的串行顺序，默认走新路径：

```
partials(0); partials(1); barrier;
for hl in 0,2,4,…,18:
    combine(hl); combine(hl+1);      # 读两套 slot
    barrier;                          # o_planes 就绪、slot 可复用
    d2h(hl); d2h(hl+1);               # 复制引擎，host-bound
    partials(hl+2); partials(hl+3);   # XMX，和上面两行并发
    barrier;                          # 排空
```

* d2h 用的是新加的 `copy_d2h_nb`（不带 engine barrier）——前后各有一条显式
  `dev_barrier` 保证「combine 写完 → 复制读」和「复制读完 → 下一轮」的顺序；
  如果照旧用 `copy_d2h`，它自带的 barrier 会把 partials 一起排空，重叠就没了。
* 实测 attn 150.1 → 149.5（+0，因为 d2h 藏进了原本就在跑的 partials），
  o-d2h 10.4 → 0.4。**净 −10.8 ms**。

> **为什么这次重叠成立，而 `--overlap-fetch` 那次不成立？** 那次是把 494 MB
> 权重 **写进 VRAM**，和 GEMM 读权重抢 VRAM/L3；这次 d2h 只从 VRAM 读 112 MB
> （≈11 GB/s，VRAM 带宽的 2 %）、写 host，和 XMX 计算不抢。重叠成不成立取决于
> **拷贝占的是哪条通路**，不是「compute 和 copy 天生加法」。

---

## 3. 顺带：cache 取整改细（第 6 项的尾巴）

bf16 的 GEMM 输出让固定 buffer 少了 0.33 GiB，但 `make_wlayout` 把每个 tensor 的
缓存前缀按 **4 MiB** 向下取整，4 个 tensor × 50 层 × 最多 4 MiB 的损失把预算吃掉了：
预算 4.32 GiB 只装进 3.91 GiB。改成 **64 KiB** 粒度后：

| | 4 MiB 粒度 | 64 KiB 粒度 |
|---|---:|---:|
| cache 命中 | 14.5 %（3.91 GiB） | **16.0 %（4.32 GiB）** |
| 每层 fetch | 52.6 ms（494 MB） | **51.7 ms（485 MB）** |

−0.9 ms，纯收益。

---

## 4. 剩下的拷贝还有没有可藏的

改完后每卡每层：fetch 51.7 + qkv-d2h 29.3 + qkv-h2d 34.0 + o-d2h 0.4 + o-h2d 11.9
= 127.3 ms 拷贝，268 ms 计算。

* **qkv-d2h**（29.3）依赖 pack_a2a，pack 又依赖 QKV GEMM；能藏的只有 pack 自己
  （3.5 ms）。
* **qkv-h2d**（34.0）依赖对端 d2h 的 rendezvous，attention 依赖它 —— 这条链是
  Ulysses 的固有同步点，除非改成 P2P（第 7 项）。
* **fetch**（51.7）已经用 pinned 环 + 主机线程藏了 CPU 那段，DMA 本身仍在关键路径；
  要和 attention 重叠就得把下一层的权重 DMA 和本层计算并发 —— 这正是
  `--overlap-fetch` 量过「加法」的场景（494 MB 写 VRAM），预期不划算。

---

## 4b. 追加实测（2026-12-09）：QKV 的 d2h 藏不进去

既然 O 的 d2h 能藏，最自然的下一步是问：QKV 的 d2h（311 MB / 29.3 ms，比 O 的
106 MB 大 3 倍）能不能用同样的办法藏掉？**三种做法都实测了，都不能。**

| 尝试 | 结果 | 结论 |
|---|---|---|
| 与 QKV GEMM 并发（copy 队列，311 MB） | `qkv` 41 → 62（+21，拷贝本身 29） | 约 70 % 的拷贝时间是暴露的 |
| 与 attention 并发，一次性 burst（copy 队列） | 0/106/200/311 MB → attn 149.3 / 160.1 / 171.1 / 179.0 | **严格线性 +10.4 GB/s**，正好是整条管子的速率 |
| 与 attention 并发，像 O 那样在主 list 上按 head 对插（同样 311 MB） | attn 149.3 → 197–200（**+48**） | 比 burst 还差 |

**为什么 O 的 d2h 免费、QKV 的不行？不是大小，是 cache：**

* O 的源是 `o_planes`，每个 head 只有 8.4 MB，是紧接着的 `combine` 刚写出来的 ——
  8.4 MB 整个在 L3 里（这颗 GPU 的 L3 是 16 MB 量级），DMA 读的是 **cache-hot** 数据，
  几乎不产生 DRAM 流量。
* QKV 的源是 `send_dev_`（470 MB），`pack` 写完就基本被挤出 L3 了，d2h 是**冷 DRAM 读**。
  第三种做法最差，正因为它是在 `combine`（本身就是带宽密集型：1.4 GB @ 223 GB/s）
  旁边再加 311 MB 的 DRAM 读。

**规则（可以推广）**：host 拷贝只有在**源是 cache-hot** 时才能藏进计算；冷 DRAM 的拷贝
无论旁边跑的是 GEMM 还是 attention，都要付它整条管子的时间。所以
「把 A2A 按 head/chunk 切开、让拷贝和计算重叠」这类改法对 QKV 这一对方向是**无效**的，
不必再试。

**剩下的硬底**：QKV 的 d2h + h2d 共 629 MB，按 10.5 GB/s 是 **60 ms**，只能靠减少字节
（P2P，本机硬件不支持）或换链路。这一项的结论也解释了为什么 `--overlap-fetch`
（494 MB 写 VRAM）当年是加法。

## 5. 排名修订

| 原 # | 项 | 状态 |
|---:|---|---|
| 5 | attention barrier / reduce | **完成**：barrier 本来 0.4 ms；把 O d2h 藏进 combine/partials，−10.8 ms |
| 6 | VRAM 分块 | **部分完成**：取整改细 +0.9 ms；进一步的 QKV/out 激活分块仍未做（收益 ~1 ms 级） |
| 7 | P2P | 唯一还能整段拿掉拷贝的路径（qkv h2d 34 + d2h 29 + o-h2d 12 ≈ 75 ms），3–5 天 |
| 8 | norms / adaLN / RoPE | 成本项，未开始 |

---

## 6. 复现

```bash
cd rt && source /opt/intel/oneapi/setvars.sh

# 新路径（默认）vs 旧的串行 O d2h
./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/a
RT_NO_O_OVERLAP=1 ./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/b
cmp /tmp/a/y_p3.bin /tmp/b/y_p3.bin && echo identical     # 逐位相同

# 单项计量（8 层即可）
RT_ATTN_BARRIER=0 ./build/rt --cards 3 --seq 32768 --layers 8 --resident 50 --warmup 0 --out /tmp/c
```
