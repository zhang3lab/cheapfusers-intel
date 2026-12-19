# TODO ④：QKV / FFN 去同步（优先级第 2、3 项）—— **DONE：真正的开销不是同步，是 cast**

> 2026-12-08。问题（原 TODO 第 2、3 项）：QKV 38.8 vs 模型 29.6、FFN 74.9 vs 模型 66.1，
> 猜是「6 个 chunk × (GEMM + silu + GEMM + cast) 的 submit/wait」。
>
> **结论：chunk 和 submit/wait 都不是主因。** 逐个 chunk 拆开看，纯 GEMM 已经跑到
> 72–76 TF/s（就是模型的数字），多出来的 ~9 ms 是 **f32 中间结果 + 转换内核**：
> 每个 chunk 一次 `f32→bf16` cast（QKV 0.94 ms/chunk），FFN 每 chunk 一次 silu
> （读 235 MB f32）。做法：
>
> 1. **让 GEMM 直接写 bf16**（kernel 在 store 时把 f32 累加器舍入到 bf16），
>    cast 内核整个消失，中间结果流量减半；
> 2. **向量化 cast / silu 内核**（8 元素/work-item，原来是标量 4 B/item）。
>
> 设计点实测：层 **424.4 → 409.2 ms（−15.2 ms，−3.6 %）**，其中 bf16 dst −12.2、
> 向量化 −2.2（后者逐位不变）。QKV 40.0 → 33.8，FFN 75.5 → 68.2（模型 66.1），
> out 14.8 → 13.0。

---

## 0. 一页结论

设计点（P=3, S=32768, `--layers 50 --resident 50 --warmup 0`，每卡 ms/层）：

| op | 改之前 | 只向量化 | 向量化 + bf16 dst | 模型 |
|---|---:|---:|---:|---:|
| QKV GEMM (+cast) | 40.0 | 38.7 | **33.8** | 29.6 |
| out GEMM (+cast) | 14.8 | 14.1 | **13.0** | — |
| FFN (gate/up+silu+down+cast) | 75.5 | 74.4 | **68.2** | 66.1 |
| **层（三卡 max）** | **424.4** | **422.2** | **409.2** | — |
| **30 步** | 10.61 min | 10.56 min | **10.23 min** | — |

* **chunk 大小不是杠杆**：把 chunk 从 1024 扫到 8192（8 层配置），FFN 78.2 → 75.2、
  QKV 46.4 → 47.4，而 cache 命中从 14.5 % 掉到 8.0 %，层净时间 455.2 → 455.6 ——
  基本不动。加大 chunk 的 VRAM 代价（qkv_c/ff_c 是 f32）反而吃掉收益。
* **submit/wait 不是杠杆**：一个 chunk 的 `submit+wait` 里，cast 内核本身占 ~0.9 ms，
  host 往返只有 ~0.05–0.1 ms。把 cast 的 wait 合并到循环末尾（本来数学上合法，
  见 §3 的坑）实测也只省 ~0.1 ms/chunk。
* **真正的杠杆是把 f32 中间结果去掉**：QKV 每 chunk 的 cast 要搬 176 MB 读 +
  88 MB 写（= 264 MB，0.94 ms → 280 GB/s，因为内核是标量的）；FFN 的 silu 每 chunk
  读 235 MB f32。让 GEMM 直接写 bf16 后，这些流量全部减半并且少一个内核。

---

## 1. 测量：逐 chunk 拆开

`RT_DEBUG_GEMM=1`，P=1、chunk=2048：

```
[c0] qkv row=2048: gemm 6.33 cast-app 0.01 submit+wait 0.93
[c0] qkv row=4096: gemm 6.28 cast-app 0.01 submit+wait 0.94
...
[c0] ff gate/up M=2048: 8.34 ms      (M=2048,K=5376,N=28672 → 75.7 TF/s)
[c0] ff down    M=2048: 4.35 ms      (M=2048,K=14336,N=5376 → 72.6 TF/s)
```

* 纯 GEMM 的 TF/s 和模型假设（76.5）一致 → **GEMM 没有变慢**。
* QKV 每 chunk 多出 0.94 ms；FFN 每 chunk 多出约 (75.5 − 67.9)/6 ≈ 1.3 ms
  （silu + down 的 cast + 两个 wait）。
* 17 个 chunk（P=1，32768 token）时 QKV 的 cast 总开销 ≈ 16 × 0.94 = 15 ms，
  和模型差的 9 ms 加上 P=1 的额外 chunk 完全对得上。

---

## 2. 改法一：向量化 cast / silu（逐位不变）

`f32_to_bf16` 原来是 `i = get_global_id(0); dst[i] = as_uint(src[i])>>16` ——
每个 work-item 搬 4 B 读 + 2 B 写，实测 280 GB/s。改成 8 元素/work-item
（`float8` 读 32 B、`ushort8` 写 16 B），数学完全一样（还是 `>>16` 截断）。

`silu_mul` 同样改成 8 元素/work-item（`up` 和 `gate` 各读一个 `float8`）。

**验证：逐位不变**。同一份模型（`--cards 3 --seq 8192 --layers 4 --resident 4
--cache-gib 0.3 --warmup 0`）的 `y_p3.bin` 与改前 `cmp` 相同；`pack_test` 三平面 PASS。

代价：层 424.4 → 422.2 ms（−2.2 ms：QKV −1.3、FFN −1.1、out −0.7）。

---

## 3. 改法二：GEMM 直接写 bf16（默认开，`RT_GEMM_DST=f32` 可退回）

`Gemm::run` 的 dst 描述从 f32 改成 bf16，配合 `RT_GEMM_DST`（默认 bf16）。
四个 cast 内核全部不再需要：

| 位置 | 之前 | 现在 |
|---|---|---|
| QKV | GEMM→`qkv_c` f32→cast→`qkv_` | GEMM 直接写 `qkv_`（bf16） |
| out | GEMM→`out_c` f32→cast→`y_` | GEMM 直接写 `y_` |
| FFN gate/up | GEMM→`ff_c` f32 | GEMM 写 `ff_c` bf16，silu 读 bf16 |
| FFN down | GEMM→`down_c` f32→cast→`y_` | GEMM 直接写 `y_` |

**数值**：在 Q 平面上逐元素比较（同一个模型、同一份权重，`--dump-planes`）：

| 指标 | 值 |
|---|---|
| 与 f32+cast 路径的差异 | **max 1 ULP，mean 0.50 ULP，>1 ULP 的元素 0 个** |
| max\|diff\| | 3.1e-2（在 \|x\|≈4 处，即 2^-8 相对，bf16 一个 ULP） |

原因：f32 累加 → 硬件 bf16 转换是**就近舍入**，而 cast 内核是 `>>16` **截断**；
两者最多差 1 ULP，就近舍入实际上更准。

**验证**（全部通过）：

* `pack_test`：三平面 PASS（与 `packer.py` 逐位）；
* P=1 vs P=3 端到端 **逐位相同**（S=4096，22,020,096 值）；
* `--dump-planes` 的 `planes_recv` / `o` 56 头 **0 differ**；
* 同一配置跑两遍 `y_p3.bin` **逐字节相同**（确定性不变）。

> **一个必须说明的坑**：`--seq 32768` 的合成权重在这个测试台上会让数值发散
> （`--layers 8` 以上 y 全是 NaN），所以**端到端逐位比较在 S=32768 上不是精度测试**，
> 只能查布局/调度。要验精度必须用 S=4096/8192 + 少层（y 有限），或者像上表那样
> 直接比 GEMM 的输出平面。1 ULP 的差异在整条流水线上会被这个病态合成网放大
> （4 层后 max rel 3e3），这是测试台的性质，不是 kernel 的问题。

---

## 4. 试过但否掉的两条

1. **加大 chunk**（第 2、3 项原方案）：见 §0 的扫描，净收益 ~0，且挤占 cache。
2. **把 cast 的 wait 合并到循环末尾**：语法上很自然（cast 只写自己那段 `qkv_`，
   下一 chunk 的 GEMM 读 `x_`，看似无关），实测也"快"了 ~0.1 ms/chunk —— 但
   `qkv_c_` / `down_c_` 只有**一个 chunk 深**，下一 chunk 的 GEMM 会覆盖它，
   延迟执行的 cast 读到的是最后一个 chunk 的 f32。第一次跑就发现输出从 byte 1
   开始不同。**已回退**，代码里留了注释说明为什么不能这样省。

---

## 5. 排名修订

| 原 # | 项 | 状态 |
|---:|---|---|
| 2 | FFN 去同步 | **完成**：75.5 → 68.2（模型 66.1），−7.3 ms |
| 3 | QKV 去同步 | **完成**：40.0 → 33.8（模型 29.6），−6.2 ms；out 14.8 → 13.0 |
| 5 | attention barrier / reduce | 下一个，1–4 ms |
| 6 | VRAM 分块 | 仍值得做：bf16 中间结果让固定 buffer 少 0.33 GiB，但 `make_wlayout`
    的 4 MiB 块取整把预算吃掉了（4.32 GiB 预算只装下 3.91 GiB），把取整改细就能拿到 |
| 7 | P2P | 仍是最大的单项，但 3–5 天 |

---

## 6. 复现

```bash
cd rt && source /opt/intel/oneapi/setvars.sh

# 设计点（默认 bf16 dst + 向量化 cast）
./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/a

# 退回 f32+cast 的旧路径做 A/B
RT_GEMM_DST=f32 ./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/b

# 逐 chunk 拆解
RT_DEBUG_GEMM=1 ./build/rt --cards 1 --seq 32768 --layers 2 --resident 2 --cache-gib 0.3 \
    --warmup 0 --out /tmp/c 2>&1 | grep -E "^\[c0\] (ff|qkv)"
```
