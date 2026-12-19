# TODO 12 — AdaLN cache 存 bf16，以及 cinfba 编码可行性（2026-12-17）

**一句话**：先把 `RealAdaLN` 的 host 表从 f32 降到 bf16（T2VA 49 步 97 slots：**1.75 GiB → 0.87 GiB**），
再评估这份 bf16 表能否用 cinfba-12 + linear record 再压到 **~0.66 GiB**。两个必须先说清的点：
(1) `real_adaln_fold` 的 p=1/4（a_msa/a_mlp）带 norm-fold，当前是 f32，naive 全表 bf16 会多一次舍入；
(2) cinfba 对 cache 只能用 A2A 的 **linear 8-value record**，不能套 weight 路径的 **16×16 tile/96B SoA**。

**状态**：Item 1 完成（bf16 cache，49 步输出逐位）；Item 2 离线 probe 完成，runtime 可选原型
`RT_ADALN_CINFBA=1` 已接入（默认关闭），49 步 A/B 与结果见 §5。

**前置阅读**：
- [PERF_adaln_and_fetch.md](PERF_adaln_and_fetch.md) §1/§1b（预计算现状、24.6 s/41 s、21/290,304 个 layer-0 值）
- [RESEARCH_a2a_cinfba.md](RESEARCH_a2a_cinfba.md) §2（cinfba-12 元素语义、linear record、escape）、§5（A2A 码流实测）
- [real.h](src/real.h) `RealAdaLN`；[real.cpp](src/real.cpp) `real_adaln_timesteps/_fold/_assemble`；
  [real_card.cpp](src/real_card.cpp) `real_precompute_adaln`/`real_adaln`；[real_main.cpp](src/real_main.cpp) AdaLN 段
- [REAL_INPUT.md](REAL_INPUT.md) AdaLN 段；[test/adaln_gemm.cpp](test/adaln_gemm.cpp)

---

## 0. 现状（2026-12-17）

- T2VA 49 步实测（`out/t2va_rt_sglang_cuda_embed_s49/run.log`）：
  `50 layers × 97 timesteps × 18 × 5376` f32 = **1.75 GiB**（`pre.bytes()` 用 `2^30` 口径），
  precompute **38.5 s**；每步 assemble/upload **0.1–0.4 s/step**。
- I2VA/FL2VA（带 `t_cond`）是 **98 timesteps**，PERF 文里的 **1.90 GB** 是这一档；
  T2VA 的 `n_cond=0`，少一个 `t_cond`。后面按 97/98 两档分别报数。
- 表布局：`RealAdaLN::tab` = `[layers][slots][18][d]` f32；`18 = 6 params × 3 modalities`，
  `d=5376`，`18*d=96,768`；50 layers。
- 预计算：每层一个 GEMM `C[96,768][slots] = W[96,768][2,688] · silu(temb)[slots][2,688]^T`；
  50 层；权重读 26 GB；`real_adaln_fold` 做 `+bias → 一次 bf16 RNE → norm weight fold`。
- **关键精度事实**：`real_adaln_fold` 的 p=0,2,3,5 存的是 bf16-rounded 值（放进 f32 容器）；
  **p=1（a_msa）和 p=4（a_mlp）会乘 `norm1w`/`norm2w`，结果保留 f32**。所以现状表里 1/3 的分量不是
  bf16 可精确表示的；naive 把整个表存 bf16 会在这些分量上多一次舍入。
- 每步消费：`real_adaln_assemble` 把当前 2–3 个 timestep 拷成 `[layers][6][9][d]`（9 行固定；
  T2VA 只填 6 行），f32 表 **58 MB memcpy**；`CardRun::real_adaln` 每层上传 **1.16 MB f32**
  到 `ada_tab`。`real_ntab_tables` 的 norm_out 半边仍每步计算，不在本 cache 里。
- 现有 A/B 参考：`RT_ADALN_PRECOMP=0`（CPU 每步）和 GPU precompute；`RT_DUMP_REAL` 会 dump
  layer-0 `ada_l0_c0.bin`。
- SGLang H3 的 AdaLN plan cache 虽然也是 bf16，但它 per-request、每页 9.25 MiB、T2VA 98 页
  ≈0.885 GiB，和 rt 这份 97/98-slot 全表不是同一套东西，不要直接拿它当验收基准。

目标尺寸：

| 存储 | T2VA 97 slots | I2VA 98 slots | 备注 |
|---|---:|---:|---|
| f32（现状） | 1.75 GiB | 1.77 GiB | 469,324,800 / 474,163,200 个 float |
| bf16（TODO 1） | 0.87 GiB | 0.88 GiB | 469,324,800 / 474,163,200 个 bf16 |
| cinfba-12 无 escape（TODO 2） | ~0.66 GiB | ~0.66 GiB | 1.5 B/value |
| cinfba-12 带 escape | base + sidecar | base + sidecar | 每个 escape record 16 B；break-even r < 25% |

---

## 1. Item 1 — 把 AdaLN cache 存成 bf16

### 任务

1. **精度/舍入审计**：确认 `real_adaln_fold` 的 p=1/4 norm-fold 路径，二选一：
   - **A（推荐，逐位）**：cache 存 **pre-fold bf16**（18 个分量都存
     `bf16_to_f32_word(f32_to_bf16_rn(src+bias))` 的 bf16），把 p=1/4 的
     `norm*w` fold 移到每步 `real_adaln_assemble`。这样每步产出的 f32 表与现在
     `real_adaln_fold` 的输出逐位相同。
   - **B（省事，有损）**：cache 直接存 post-fold bf16，p=1/4 多一次 RNE；只做 A/B，
     不要作为默认。
2. 改 `RealAdaLN`：`tab` 从 `std::vector<float>` 改成 bf16 存储（`uint16_t`/自定义 bf16），
   同步改 `bytes()`、`real_adaln_fold`、`real_adaln_assemble`、`real_main.cpp` 的分配与日志、
   `real_card.cpp` 的消费。日志统一 GiB/GB 口径，避免把 1.75 GiB 写成 1.90 GB。
3. 每步消费：`real_adaln_assemble` 做 bf16→f32 + p=1/4 norm fold 写入 `[layers][6][9][d]`；
   `CardRun::real_adaln` 仍上传 f32 `ada_tab`（device bf16 另立任务，不改默认）。
   测每步 assemble 的成本（现状 58 MB memcpy，0.1–0.4 s/step）。
4. 内存/性能：1.75→0.87 GiB 后检查 host 可用内存、`real_reservoir`（26.9 GiB pageable）
   和 26 GiB checkpoint page cache 的压力；precompute 38.5 s 是否有变化；49 步端到端。
5. A/B：`RT_ADALN_PRECOMP=0` CPU 路径、GPU precompute、bf16 cache 三条；
   `RT_DUMP_REAL` 的 `ada_l0_c0.bin`；完整 49 步 `v/a_v/x_out/a_x_out`；`RT_ADALN_PRECOMP=1`。

### 验收

- [x] T2VA 97 slots 的 host 表从 **1.75 GiB 降到 ~0.87 GiB**；I2VA/FL2VA 1.77→0.88 GiB。
- [x] 方案 A 下 `RT_DUMP_REAL` 的 layer-0 `ada_l0_c0.bin` 与当前 GPU precompute 路径**逐位相同**；
      49 步 `v/a_v/x_out/a_x_out` 逐位相同；precompute/step 不退化。
- [x] 未采用 B（选 A，不适用）。
- [x] `RT_ADALN_PRECOMP=0` CPU 参考路径仍可用；`PERF_adaln_and_fetch.md`/`REAL_INPUT.md` 更新数字。
- [x] 记录 precompute 时间、每步 assemble 时间、49 步墙钟、host RSS。

### 风险

- p=1/4 norm-fold 的二次舍入（最容易踩）；`norm1w/norm2w` 的精度/布局。
- 每步 bf16→f32 转换和 norm fold 增加成本；`real_adaln_assemble` 的并行度/缓存行为。
- `RealAdaLN` 的 `bytes()`、日志、`real_precompute_adaln`、`real_main` 分配；`pre.slots` 97/98 两档。
- `ada_tab` 设备端仍 f32；若改 device bf16 会牵动 kernel（本 TODO 不做）。
- `RT_DUMP_REAL`/`RT_ADALN_PRECOMP` 的 A/B 失败时如何降级；`real_ntab_tables` 的 norm_out 不在 cache。

---

## 2. Item 2 — bf16 cache 能不能编码成 cinfba 格式

### 要回答的问题

1. cinfba-12 的**元素 codec**（12-bit + escape）能不能无损编码这份 bf16 cache？
2. 用 A2A 的 **linear 8-value record**（不是 weight 的 16×16 tile/96B SoA）时，
   H 怎么选？escape 率/总字节是多少？
3. 编码后能否在每步 decode 回 f32 表并送 `ada_tab`，代价是否小于省下的 ~0.2 GiB host 内存/读带宽？
4. 若可行，是否值得做；若不可行，是否转而把 **AdaLN projection weights**（26 GB，目前不在 weight
   cinfba stream 里，`w_adaln=0`）编码成 cinfba，收益更大？

### 约束/已知

- rt 的 weight 路径是 cinfba scheme-B 12-bit（1.5 B/value），但 **16×16 tile/96B SoA 只是 GEMM
  weight load 的布局**。A2A 研究已把元素 codec 和 linear record 分开，证明对非 weight 的 bf16
  plane 可以逐位无损：H=59 时 1.5194% record escape、0.7652 ratio、codec 11 ALU/8 值。
- 这份 cache 是投影输出，**不是 GEMM 的 B 操作数**；不要套 weight tile layout。自然布局是线性
  8 值 record：`96,768/8 = 12,096` records/layer/slot；T2VA 97×50 = **58,665,600 records**，
  12 B/record → ~0.66 GiB；无 escape 时比 bf16 省 25%。
- 每 record escape 需 16 B sidecar（A2A 版本）；record 级 escape 率 r 时每 8 值 = `12+16r` B，
  对 bf16 的 break-even 是 **r < 25%**（`1.5+2r < 2`）。AdaLN 输出的实际 escape 必须测；
  不能拿 QKV H=59 的数字代替。
- 解码成本：A2A codec 约 11 ALU/8 值；每步只 decode 当前 2–3 个 timestep 的 9 行（T2VA 6 行），
  还是完整 0.7 GiB 都 decode，需要测；不能假设每步全量 decode。
- 消费端：`real_adaln_assemble` → f32 `[layers][6][9][d]` → `real_adaln` upload；decode 可在
  host/CPU 或 GPU；p=1/4 norm fold 仍要保留。若 decode 一次成 bf16 全表，host 内存又回到
  0.87 GiB，cinfba 只剩磁盘/冷存收益。

### 任务

1. **独立 probe**：读 Item 1 的 bf16 cache；用 A2A linear-record 12-bit codec；统计 AdaLN
   各层/各 tensor 的指数分布、H=55..60 的 escape、大小；全 469,324,800 值解码 bitwise 校验；
   存成可复现的 CSV/表。
2. **解码路径**：测 CPU host decode 的 GB/s 和每步时间；比较“只 decode 当前 2–3 个 slot”与
   “decode 全部 slot”；和 58 MB f32 memcpy、1.16 MB/layer upload 比占比；必要时试 GPU decode。
3. **集成原型**：cinfba cache（host/磁盘）→ `real_adaln_assemble` decode → f32 表 → `ada_tab`；
   49 步 A/B 对比 bf16 cache 和 f32 cache。
4. **决策记录**：go/no-go；H 表；escape/大小；每步 decode 成本；49 步端到端/RSS；
   若 no-go，给出 blocker 和下一步（AdaLN weights 的 cinfba stream 是否更值得）。

### 验收

- [x] 一份决策 note：T2VA 97 / I2VA 98 的 H、escape、最终字节（含 sidecar）、bitwise decode、
      每步 decode 时间、49 步是否可接受。
- [x] 若 go：原型 patch；cinfba cache 的 49 步 `v/a_v/x_out/a_x_out` 与 f32/bf16 参考逐位；
      host RSS 下降；端到端无退化；文档。
- [x] no-go 分支不适用（go）。
- [x] 独立结论：AdaLN projection weights（26 GB，`w_adaln=0`）用 cinfba 的收益是否大于 cache（见 §5.4）；
      如更大，另开任务。

### 风险

- AdaLN 输出指数分布可能比 QKV 宽，escape 率高，12-bit + sidecar 反而不比 bf16 省；
  不要先假定 0.66 GiB。
- 16×16 tile/SoA 与 linear record 混用；不要用 `weights.cpp` 的 tile encoder 直接套 cache。
- decode 成本/每步表重建可能吃掉 ~0.2 GiB 内存收益。
- 12-bit codec 的 bit-exact escape；`cinfbaB` 与 A2A codec 两套实现的语义/NaN/零/符号位边界。
- `w_adaln=0` 的 weight 流和 cache 输出是两件事；不要把 26 GB weight 读取的收益算到 cache 头上。
- h2d/`ada_tab` 仍 f32；cinfba cache 到 device 的消费路径未定。

---

## 3. 顺序/结论

1. **先做 Item 1**（bf16 cache）：收益确定、改动局部，也是 Item 2 的输入；逐位方案选 A
   （pre-fold bf16 + 每步 norm fold）。
2. **Item 2 是可行性/决策**，不是承诺：先在离线 probe 里量出 AdaLN 的 H/escape，再决定是否进 runtime。
3. 若 Item 2 no-go，先看 **AdaLN projection weights 的 cinfba stream**（26 GB，`w_adaln=0`），
   不要继续在 cache 上磨。

## 4. 复现/参考

- T2VA 49 步 rt 日志：`out/t2va_rt_sglang_cuda_embed_s49/run.log`（97 slots、1.75 GiB、38.5 s、
  0.1–0.4 s/step）。
- `PERF_adaln_and_fetch.md` §1/§1b（GPU precompute vs CPU；24.6 s/41 s；21/290,304）。
- `RESEARCH_a2a_cinfba.md` §2/§5/§8（12-bit codec、linear record、H/escape、11 ALU/8 值、A2A 实测）。
- `rt/src/real.cpp` `real_adaln_*`；`rt/src/real_card.cpp` `real_precompute_adaln`/`real_adaln`；
  `rt/src/real.h` `RealAdaLN`。
- `rt/test/adaln_gemm.cpp`（small-M cinfba vs plain oneDNN，98×2688×96768）。
- 注意：PERF 文的 98-slot/1.90 GB 是带 `t_cond` 的 I2VA/FL2VA 口径；T2VA 的 97-slot/1.75 GiB
  见上；本 TODO 两个都用。

---

## 5. 结果（2026-12-17）

环境：4×A750，host 62 GiB。完整日志/精确定时在
[`../research/adaln_cinfba/out_t2va97/runtime_full.txt`](../research/adaln_cinfba/out_t2va97/runtime_full.txt)
和 [`../research/adaln_cinfba/`](../research/adaln_cinfba/)。

### 5.1 Item 1 — bf16 cache（Option A，逐位）

- `RealAdaLN::tab` 改为 `uint16_t` pre-fold bf16；`real_adaln_fold` 只做 `+bias → bf16 RNE`；
  `real_adaln_assemble` 对 p=1/4 做 `normw * (1 + bf16)`；`RealTables`/CPU 路径不变。
- 表大小：

| case | f32 | bf16 | cinfba（runtime） |
|---|---:|---:|---:|
| T2VA 97 slots | 1,877,299,200 B / 1.748371 GiB | 938,649,600 B / **0.874186 GiB** | 705,734,116 B / **0.657266 GiB** |
| I2VA 98 slots | 1,896,652,800 B / 1.766396 GiB | 948,326,400 B / **0.883198 GiB** | 713,007,288 B / **0.664040 GiB** |

- 49 步 T2VA 逐位：`out/t2va_rt_sglang_cuda_embed_s49_bf16`（bf16）与
  `out/t2va_sglang_p4_s49_rollout`（旧 f32 97-slot）**199/199 个 `.npy` 完全相同**
  （49×v/a_v/x_out/a_x_out + 3 个 VAE 数组）。注意参考目录
  `out/t2va_rt_sglang_cuda_embed_s49` 用的是 `case-T2VA-sglang-5s-sglang-cuda-rt`
  的 prompt embedding，不是这个 bitwise 基线。
- 3 步、1 卡的 bf16/cinfba A/B：`ada_l0_c0.bin` 逐位相同；3 步全部输出逐位相同。
- precompute（4 卡 T2VA 97 slots）：31.2 s，read worker 25.13 s，h2d 2.68 s，d2h 0.49 s，
  fold 0.76 s；I2VA 98 slots 的一次 dump-only run 20.4 s（read 17.37 s、fold 0.50 s）。
  页缓存状态不同会显著影响这几个数（后续热缓存 I2VA run 只 12.0 s），主导项仍是
  26 GB checkpoint 读，不是 cache 写。
- 每步 `real_adaln_assemble`：bf16 **0.02 s**，cinfba **0.03 s**；`norm_out` 仍 ~0.07 s
  （step 0 0.27–0.37 s）。49 步 T2VA 全跑：bf16 1019.3 s（median 19.3 s/step），
  cinfba 1022.4 s（median 19.3 s/step），两者都开了 `RT_TRACE`；无 trace 的 4 步 P=4
  对照 steps 1–3 为 19.2/19.3/19.2 s，和旧 f32 的 19.1/19.4/19.1 s 一致。
- host RSS：完整 bf16 run 的 max RSS 63,244,196 KB（60.31 GiB），cinfba run
  62,506,808 KB（59.61 GiB）；但两次 run 的 prelude 页缓存状态不同，max RSS 被
  checkpoint prelude 主导。定向的 `RT_ADALN_CACHE_ONLY=1`、1 卡/1 resident、97-slot
  cache A/B 在 checkpoint release 后：bf16 **1.85 GiB**，cinfba **1.63 GiB**，
  差 **0.22 GiB**（与 `pre.bytes()` 差 0.217 GiB 一致）；cinfba 在压缩前后
  4.17 → 3.96 GiB，bf16 vector capacity 为 0。
- `RT_ADALN_PRECOMP=0` CPU 路径仍可运行（1 卡/1 block/1 step 测试通过）。
- 2026-12-17 起 `RT_ADALN_CINFBA` 默认关闭，默认仍是 bf16；开启方式见 §5.3。

### 5.2 Item 2 — cinfba-12 linear-record probe

- T2VA 97 slots：469,324,800 值 / 58,665,600 records；指数 mean 123.477、min 0、max 131、
  p50 124、p99 128。I2VA 98 slots：474,163,200 值 / 59,270,400 records；mean 123.479、
  min 0、max 131。两者都有 **0.44444% all-zero records**（T2VA 260,736；I2VA 263,424）：
  layer 49、text modality m=1、p=2/3/4/5 的 projection weight/bias 整行为 0（token tag: 0=video, 1=text, 2=audio）（已核对
  checkpoint），不是 cache/codec 错误。它们只在 H=0 时才不 escape。
- 全局 H（H=50..64 扫描，H=55..60 表）：

| H | T2VA escape | T2VA ratio | I2VA escape | I2VA ratio |
|---:|---:|---:|---:|---:|
| 55 | 54.43916% | 1.294392 | 54.46229% | 1.294623 |
| 56 | 10.53347% | 0.855335 | 10.54315% | 0.855432 |
| **57** | **1.05062%** | **0.760506** | **1.04964%** | **0.760496** |
| 58 | 2.32638% | 0.773264 | 2.32249% | 0.773225 |
| 59 | 7.46885% | 0.824689 | 7.45565% | 0.824556 |
| 60 | 22.62438% | 0.976244 | 22.59816% | 0.975982 |

- T2VA H-table 分组（字节含 sidecar 与 H 元数据，H=50..64）：
  global H=57 **0.664824 GiB / ratio 0.760506**；per component 0.663256 / 0.758713；
  per (layer,component) 900 项 **0.661158 GiB / 0.756313**；per row 87,300 项
  **0.661151 GiB / 0.756306**（只比上一种小 7 KB，不值得为离线表引入 87k 项）。
  I2VA 对应 per (layer,component) 0.667973 GiB / 0.756312，per row 0.667965 / 0.756303。
- runtime 的 per-row H 选 0..127（0 只给全零行；非零行仍为 56/57/58），全零行不再
  escape。T2VA：**103,726 escapes (0.1768%)、H 0..58、705,734,116 B = 0.657266 GiB、
  ratio 0.751861**；I2VA：**104,643 escapes (0.1766%)、713,007,288 B = 0.664040 GiB、
  ratio 0.751859**。相比 bf16 省 24.81%，相比 f32 省 62.41%。
- 逐位：codec bench 用 per-row H 表把整个 T2VA cache 解码回来，
  **0/234,662,400 个 32-bit word 不同**（469,324,800 个 bf16 值）；I2VA
  **0/237,081,600 word 不同**（474,163,200 值）。
- CPU decode（T2VA，1 线程）：344.92 ms（2.7 GB/s raw）；8 线程 61.04 ms（15.4 GB/s）。
  每步只解码 2 个 active slot（19.35 MB raw）：1 线程 **6.04 ms**，8 线程 1.00 ms。
  runtime 的 `real_adaln_assemble` 是单线程，包含 bf16→f32 norm-fold，实测 0.03 s/step，
  与 bf16 的 0.02–0.03 s/step 基本持平。

### 5.3 Runtime 原型 / go-no-go

`RT_ADALN_CINFBA=1`：precompute 后按 per-row H 压缩 bf16 cache；`real_adaln_assemble`
只解码当前 timestep 的 active rows 到原 f32 `[layers][6][9][d]` 表。压缩本身 T2VA
0.9 s / I2VA 0.8 s。T2VA 49 步 A/B 与 bf16 **199/199 数组逐位相同**，step median 同为
19.3 s，cache-only RSS 1.85 → 1.63 GiB。

**决定：go，但以可选路径交付**（`RT_ADALN_CINFBA=1`，默认关闭）。默认关闭的原因是
收益是 ~0.22 GiB 稳态 host RAM（cache 只占总 RSS 的一小部分），而 path 是新的 codec；
49 步 A/B 已证明逐位和性能都成立，若这台 26.9 GiB reservoir 的机器需要这 0.22 GiB，
把默认条件打开即可。若后续要默认开启，只需把 `cinfba_on` 的默认值改为 true
（并保留 `RT_ADALN_CINFBA=0` 关闭），无需再改 codec/汇编。

### 5.4 AdaLN projection weights 的独立结论

`w_adaln=0`，AdaLN projection 权重是 50×96,768×2,688 个 bf16 = **26.011 GB
（24.225 GiB）**，只在 precompute 读一次。12-bit cinfba 理论上是 19.508 GB（18.170 GiB），
省 **6.503 GB（6.058 GiB）/ 25%**；按本次 read worker ~25 s 计，可能省 ~6 s 读盘，h2d
2.68 s 最多再省 ~0.7 s，属于**每次 run 一次的 precompute/page-cache 优化**，不是 49 步
稳态内存。它还需要离线转码和 AdaLN projection 的 cinfba GEMM（当前 small-M cinfba
kernel 漏写第一行，改用 plain oneDNN）；工程量远大于 cache 这条已完成的路径。

就本 TODO 的稳态 host RAM 目标，**cache 的收益更直接，没有证据表明 weight stream
“更大”到应优先替换 cache**；如果以后 precompute 26 GB 读盘成为瓶颈，另开任务做
AdaLN weight stream，不要把它和 cache 的 0.22 GiB 收益混在一起。当前 `w_adaln=0`
保持不变。

### 5.5 验收勾选

- [x] Item 1：T2VA 97 slots 1.75 → **0.87 GiB**；I2VA 98 slots 1.77 → **0.88 GiB**。
- [x] Option A：layer-0 `ada_l0_c0.bin` 逐位、49 步 `v/a_v/x_out/a_x_out` 逐位；precompute/step 无实质退化。
- [x] 未采用 B（所以 B 的损失说明不适用）。
- [x] `RT_ADALN_PRECOMP=0` CPU 路径仍可用；`PERF_adaln_and_fetch.md` / `REAL_INPUT.md` / `README.md` 已更新。
- [x] 记录 precompute、每步 assemble、49 步墙钟、host RSS（§5.1）。
- [x] Item 2 决策 note：T2VA/I2VA 的 H、escape、最终字节、bitwise decode、每步 decode、49 步 A/B。
- [x] go 原型：`RT_ADALN_CINFBA=1`；49 步输出逐位；host RSS 1.85 → 1.63 GiB（cache-only A/B）；
      step median 19.3 s 不变；文档已更新。
- [x] no-go 分支不适用。
- [x] AdaLN projection weights 的独立结论见 §5.4。
