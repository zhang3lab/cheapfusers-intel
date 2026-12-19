# TODO 09 — attention kernel 的 D64 模式（VAE 原生 head）

**一句话**：给去噪侧的 `prod_*` attention kernel 加一个 **head_dim = 64** 的生成模式，让 VAE 用它原生的
32 heads × 64 dim，而不是现在这样把每个 head 补零到 128 去蹭 D128 kernel。省一半 attention FLOPs、
一半 K/V 平面和一半打包流量。

前置：`RESEARCH_vae_decode.md` §13 已经把"补零到 D128 复用去噪 kernel"实测了一遍（0.87 ms/block、
3.4 s/card），M3/M4 先用那条路；本 TODO 是在它之上的优化。

> **2026-12-20 复测**：当前默认 D64 与 D128 的 VAE A/B 见
> [`PERF_vae_d64_vs_d128.md`](PERF_vae_d64_vs_d128.md)。结论：输出逐位相同；完整 attention 段
> **1.72 → 1.57 ms/clip-block**，整个 VAE decode 约 **-2 %**。stage B 仍按本文结论不做。

---

## 0. 为什么值得做 / 不值得做

| 方案 | ms/block（32 heads, rows≈1800） | 整片（36 block × 110 clip） | attention 的 FLOPs |
|---|---:|---:|---:|
| 现在的朴素 f16 kernel（`vae_attn`） | 358.9 | 1420 s | 1.0× |
| 去噪 D128 kernel + 补零（§13） | 0.87 | 3.4 s | **2.0×**（补零的一半全是 0） |
| **本 TODO：D64 模式** | 目标 **≤0.50** | 目标 **≤2.0 s** | 1.0× |

收益约 **1.4 s/card**（按 M4 的 ~19.5 s 预算算，约 7%），外加：K/V 平面从 512 MB 降到 256 MB、
每 block 的打包字节数减半、qkv 缓冲从 `[rows][3·4096]` 降到 `[rows][3·2048]`。

**不值的情况**：如果 M4 的墙钟最终落在 15 s 以内、或者 attention 被别的部分掩盖了，那 1.4 s 不值得动
手写 nGEN kernel（风险见 §6）。所以本 TODO 的**前置条件是 M3/M4 的实测墙钟**——先把补零方案跑出整片数字，
再看这 1.4 s 要不要拿。

---

## 1. 现在 D128 到底硬编码在哪（审计清单）

`prod_*` 是 `gen_prod.cpp` 用 nGEN 手写 ISA 生成的（`/mnt/dache/cheapattention-intel-xe_hpg/prod`），
文件第一行就写着 "64 queries x 32 keys, **D128**；register numbers are part of the microbenchmark"。
D64 模式要碰的地方：

| 位置 | D128 现状 | D64 需要 |
|---|---|---|
| `gen_prod.cpp` 的 workgroup | `requireWorkgroup(128,1,1)`（16 SGs）、`requireSLM(28672)`、`requireGRF(256)` | 线程数可留 128；**SLM 预算重算**（Q 8 KB + K/V 各 4 KB + score staging） |
| token 映射 | `token = wg*64 + (sg%4)*16 + e*8 + lane`（每 SG 16 个 token，`e` = 2 个 8-token 块） | 每 SG 8 个 token：`token = wg*64 + (sg/2)*8 + lane` |
| d 映射 | `d = (sg/4)*32 + b*8 + g`（4 个 d-chunk × 32 维） | 2 个 d-chunk：`d = (sg%2)*32 + b*8 + g` |
| Q 块 | 每 WG 64 q × 128 d bf16 = **16 KiB** | 8 KiB |
| K/V tile | 32 keys × 128 d = **8 KiB**，`pack(K,2)` / `pack(V,4)` 的 swizzle | 4 KiB，swizzle 要重算 |
| O 写回 | 64 q × 128 d = 16 KiB | 8 KiB |
| `state`（O checkpoint） | 32 KiB/WG | 16 KiB/WG |
| `ml` | 64 B/SG × 16 SGs = 1 KiB/panel | 映射随 token/SG 变，要重算 |
| `den` | 每 token 一个 f32（`den[wg*64 + (sg%4)*16 + e*8 + lane]`） | 同上 |
| `rt/src/rt.cpp` | `q_plane=(S/64)*16384`、`kv_plane=(S/32)*8192`、`o_plane=q_plane`、`attn_state=(S/64)*32768`、`attn_ml=(S/64)*1024` | 各自减半（state 的 32K→16K） |
| `rt/kernels/pack.cl` | `pack_q` 4096 dwords/panel、`pack_k`/`pack_v` 2048 dwords/tile | 2048 / 1024 |
| `rt/src/real_card.cpp` | `q_words=(tpc/64)*4096`、`k_words=(tpc/32)*2048` | 减半 |
| `rt/src/attn.cpp` | `launch_seg` 的 `group_size(128)`；`whole(blocks, tiles)` | 不变（ABI 9 参数不变） |

运行时的文件名写死：`Attn::load` 读 `prod_whole_def.bin` 等 7 个；D64 版建议命名
`prod_{whole,first,middle,last}_d64_{def,uc}.bin`，`load` 加一个 `dh` 参数（或一个 `_d64` 子目录）。

---

## 2. 尾部（1800 不是 32 的倍数）必须处理

VAE 一次 1797 行 → q 面板 29（1856 行）、key tile 57（1824 个 key，**尾部 27 个是 padding**）。
D128 的 `whole` 变体**没有 pad 钩子**，多出来的 27 个 key 每个都会给 softmax 贡献 `exp(0-m)`，
结果整体偏小约 `1 - 1797/1824 ≈ 1.5%`——不可接受。

现有机制里已经有解：生产路径用的是 **split（1 段）+ `attn_combine(pad_keys=27)`**，
`pack.cl` 的 `attn_combine` 会从分母里减掉 `pad_keys * exp2(-m)`：

```c
if (pad_keys) { l0 -= (float)pad_keys * exp2(-M0); l1 -= (float)pad_keys * exp2(-M1); }
```

所以 VAE 的调用应该是 `split_partial(blocks, tiles, first_tile=0, slot=0)` + `split_combine(blocks, nseg=1, pad_keys=27)`，
需要分配 `state` / `ml` / `den` 三个平面（`whole` 不需要）。这一条**与 D64 无关**，补零方案也要照做
（§13 的计时用的是 `whole`，没算 pad 的代价——M3 里要改用 split+combine）。

---

## 3. D64 的映射设计（选一个）

16 个 SG、每个 SG 吃 32 个 d（4×8 bank）、DPAS 的 M 是 8 个 token。D64 下 64 个 token × 64 维 =
16 SG，每个 SG 8 token × 32 维。几种切法：

* **A（推荐）：16 SG = 2 个 d-chunk × 8 个 token-group（每组 8 token）**
  `sg%2` 选 d-chunk、`sg/2` 选 token-group。每个 SG 正好 8 个 token = DPAS M 维的一整块，
  比现在的 16 token/SG（两个 M 块）更简单；寄存器压力下降。代价：`ml`/`den` 的映射重算。
* **B：8 SG（64 线程）= 2 d-chunk × 4 token-group（每组 16 token）**
  改动最小（只是 `sg%4`/`sg/4` 的算术变化 + 一半线程），但每组线程的寄存器翻倍，GRF 256 可能不够。
* **C：保留 16 SG，但把 64 query 拆成两个 32-query 子块**
  会改 workgroup 的语义（一个 WG 不再等于一个 64-query panel），`blocks` 和 pack 都要跟着变。
* **D：不用 nGEN，另写一个 OpenCL + DPAS 的 D64 kernel**
  需要先确认 ocloc/dg2 是否暴露 `intel_sub_group_*_matrix_mad`（一次 spike 就能验）；如果通，
  这条路可读性好、可移植，但要重新做性能调优（现有 kernel 是手工寄存器计划的产物）。

推荐 **A**：DPAS 形状不换、线程数不换、只改两个索引的算术和随之而来的平面/映射，改动面最小。

---

## 4. 分阶段

| 阶段 | 内容 | 验收 |
|---|---|---|
| M0 | 审计 + spike：把 §1 的常量逐条标出来；用 `gen_prod.cpp` 现有的 `--kaddr/--vaddr/--ck` 开关确认能生成第二个变体而不动 D128 | D128 二进制与现在**逐字节相同**（`cmp` 通过） |
| M1 | 加 `--dh 64`：token/d 映射（选项 A）、Q/K/V/O 的字节数、SLM 预算、`ml`/`den` 映射 | 生成出 `prod_*_d64_*.bin`；用 §5 的 host 参考对拍（可以先只跑 `whole`，尾部用"整 32 倍"的输入避开 pad） |
| M2 | packer 的 D64 版（`pack_q/k/v` 加 `dh` 参数或新增 kernel） | 与 host 的参考打包逐字节相同 |
| M3 | 运行时：`Attn::load(dh)`、平面尺寸（rt.cpp）、`real_pack_heads` 的字数、VAE 路径切到 D64 + split/combine | VAE 的 block 阶段对拍通过（M2 的容差） |
| M4 | 性能 | ≤ 0.50 ms/block（32 head，rows=1824）；整片 ≤ 2.0 s/card |
| M5 | 回归 | 去噪 49 步梯子 `v`/`a_v`/`x_out` **逐位不变**（`ladder_table.py` + `real_compare.py` 的 PASS 表不变） |

---

## 5. 验收

1. **数值**：D64 kernel 的 O 平面 vs torch 参考（M2 的 `vae_ref_block.py` 的 `attn_out`）：
   bf16 输出 rel ≤ 5e-3（bf16 舍入量级）；VAE block 的 `attn`/`h1`/`h_out` 与 M2 的容差一致
   （2.6e-4 / 7.6e-5 / 7.6e-5）。
2. **尾部**：`pad_keys=27` 时，1797 行的输出与"把行补齐到 1824 再跑、再裁回"的结果一致（rel ≤ 1e-6）；
   不做 pad 校正时应该看到 ~1.5% 的系统偏差（用来证明这条不是摆设）。
3. **性能**：32 heads × rows=1824，32 个 head 连续下发、一次 wait：**≤0.50 ms/block**。
4. **D128 不回归**：`build/den` 的 7 个 bin 与改动前逐字节相同；去噪梯子 49/49 PASS。
5. **确定性**：同一输入两次跑逐位相同（split 方案下 segment 之间没有依赖，combine 是确定的）。

---

## 6. 风险

1. **寄存器/SLM 计划是手工的**：`requireGRF(256)`、`requireSLM(28672)`、寄存器号写在注释里；
   D64 下 Q/K/V 的 tile 变小、SLM 需求减半，但 DPAS 的调度和流水可能需要重新平衡——这是 M1 的主要工作量。
2. **`ml`/`den` 的映射和 combine 是耦合的**：`attn_combine` 里写死了 `token = wg*64 + (c&3)*16 + lane`、
   `r0 = (2*(c&3))*8 + lane` 这类偏移，D64 下要同步改（而且 combine 是共享的 runtime kernel，
   要保证 D128 路径不变）。
3. **pack 的 swizzle**：`pack(K,2)` / `pack(V,4)` 的轴交换是按 D128 的字节布局写的，D64 要重推一遍。
4. **"frozen shape" 心态**：现有 kernel 的性能数字是在 D128 + 1900 tiles 下调出来的；D64 + 57 tiles 的
   工作点完全不同（29 个 WG/dispatch），**不能假设 68 TF/s 会线性缩到 34**——§13 的实测就是例子
   （串行下发 5.9 TF/s、并行 30.5）。
5. 如果 M4 的墙钟已经很紧，D64 的 1.4 s 可能不如"把 GEMM 的 2-clip 融合再放大到 4-clip"来得划算——
   先量再决定。

---

## 7. 工作量

| 阶段 | 估时 |
|---|---|
| M0 审计 + D128 不回归的基线 | 0.3 天 |
| M1 `--dh 64` 生成器 + 单元对拍 | 1.0 天 |
| M2 packer | 0.2 天 |
| M3 运行时/平面/VAE 接入 | 0.3 天 |
| M4/M5 性能 + 回归 | 0.3 天 |
| **合计** | **~2 天**（不含 M0 里如果发现 Spike 不成的回退） |

---

## 8. 与其它文档的关系

* `RESEARCH_vae_decode.md` §13 — 补零方案（现在 M3/M4 用的），本 TODO 是它的优化版；
  §13.3 的 pack/unpack 流程在 D64 下要改（`[rows][3·2048]`、每 tile 4 KiB）。
* `TODO_07_attn_tile_dispatch.md` — `phasecode` 退休、`iters` 的 n/first 语义、`attn_combine` 的
  `pad_keys`；D64 模式沿用同一套 ABI（9 参数不变）。
* `REAL_INPUT.md` / `PERF_adaln_and_fetch.md` — D128 的 68 TF/s、1900 tiles 工作点；D64 的起点是
  §13 的 0.87 ms/block（30.5 TF/s useful）。
* `rt/build/den` — 现在的 D128 bins；D64 bins 建议放 `rt/build/den64`，`Attn::load` 按 `dh` 选目录。

---

## 9. 阶段 A 已落地（2026-12-12；2026-12-14 设为默认）——结论：0.50 ms 的目标达不到，收益只有 −11%

**实现**：`prod/gen_prod.cpp --d64`（产物 `prod/out_den64/*.bin` → `rt/build/den64/`），
`VAE_ATTN=d64` 选中（`vae_run.cpp`；**12-14 起 D64 是默认，`VAE_ATTN=d128`/`pad` 回退 padded 路径**）。
改动只有四处，**tile/panel 格式、role 映射、寄存器计划、
SLM 映射、ABI、ml/den/state 步长全部不变**（这正是 §3 选项 A 的"改动面最小"之处）：

1. QK 8 个 k-step → 4 个（k16 块 = 16 d，前 4 块 = d 0..63），K 只读每 part 的低 2 KiB；
2. Q 拷贝 16 KiB → 8 KiB；
3. `sg>=8`（O 的 d-chunk 2/3）整段跳过 `pvBlock` 和 V 加载；
4. D128 的 7 个 bin 逐字节不变（`cmp` 通过）。

**12-14 整片验收**：D64 默认路径的 `pixels_rt.npy` / `pixels_rt_fp32.npy` sha256 与 D128 完全相同
（`0af72de3…` / `af76139d…`），因此可以安全地设为默认。

**验收**：

* `test/vae_attn_prod_test`（真实 pack+combine+unpack，随机 q/k/v）：D64 与 D128 的 O 平面
  **3,680,256 个值逐位相同**（0 处不同）；两边**各自跑两次也逐位相同**（harness 本身确定性），
  对 fp64 参考同为 4.37e-3。→ 这是"kernel 改动数值精确"的硬证据。
* 整链（36 block）**拿不到 bit 级证明**：`vae_m3_test` 只有开 `M3_DUMP`/`M3_HASH` 才会落盘/读回 `h`，
  而一旦插桩，**同一配置的两次跑**就差 max 8.3e-3 / rms 1.4e-4（D64 自己两次 5.6e-3 / 8.4e-5，
  D128 vs D64 7.6e-3 / 1.3e-4）——D64 的差完全落在噪声底里。
  即：**没有 D64 引入差异的证据，但也没有整链的逐位证明**（上一版这里写的"逐位相同"是误用了
  stale 的 `proj.npy`，已撤回）。
* 插桩为什么会改结果（已排除的假设）：`[GEMM-BO-HOST]` 走序参数两次跑逐字节相同；
  4 个 VAE GEMM 形状用 `build/gemm_det_test` 单测，同进程内/跨进程都逐位相同
  （`run_plain` 带 `set_deterministic(true)`）；换朴素 attention、`VAE_SYNC=1` 强行加同步都不能消除。
  → 是一个对"周边工作序列"敏感的 1-ULP 效应（逐块 FNV 在第 3/5/7 块先分叉，位置不固定），
  **不是**冷启动、也不是 primitive/走序选择；尚未定位到具体 kernel。
* 由此:**`M3_HASH`/`M3_DUMP` 不能当确定性门**（它们改变被测对象）。TODO_08 §5 的"两次 decode
  逐位相同"必须在**无插桩**下比最终像素（`vae_m4_test` 的 `pixels_rt.npy`）。
  若要把整链也变成可对拍：把逐块 hash 放到 GPU 上算（写 device 缓冲、末尾一次回读），
  让插桩对所有跑的扰动成为常量。

**实测**：

| 指标 | D128 | D64 | 差 |
|---|---:|---:|---:|
| partials（32 head × 29 panel × 57 tile） | 0.78 ms | **0.66 ms** | −15% |
| M3 attention 段 | 1.75 ms/block | **1.56 ms/block** | −11% |
| M3 整 block | 7.8 ms | **7.5 ms** | −3.8% |
| decode（§17.9 的 6.18 ms/clip-block 推算） | 24.1 s | **~23.4 s** | −3% |

**为什么不是 0.50**：三个对照实验——把 PV 的 DPASW 全删只省 0.04 ms（−6%）；把 `sg>=8` 的 V
加载也删完全不变；而 K 加载减半省 0.12 ms。**这个 kernel 在 29 WG × 57 tile 上不是 DPAS 受限，
是 K 加载 / 每 tile 同步 / L2 延迟受限**（D64 实际算力 40 TF/s = 峰值 59%）。所以：

* **§3 选项 A 的 PV 重排（阶段 A.2）不要做**，预期只再省 2–3%；
* **阶段 B（原生 D64 布局）不要做**，它只省显存（256 MB）和 pack 流量，而 pack 已经只有 0.30 ms/block；
* 下一个真杠杆是 **occupancy**：`requireGRF(256)` → 1 WG/subslice，而 D64 的 O 只占 32 个 reg，
  把寄存器计划压到 128 GRF 就能 2 WG/subslice（延迟藏一倍）。这是"手工寄存器计划"的活，风险自负；
  或者接受 attention 的 1.56 ms，把力气花在 GEMM（3.52 ms/clip-block，57%）。
