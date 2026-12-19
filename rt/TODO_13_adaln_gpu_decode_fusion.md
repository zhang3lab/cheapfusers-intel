# TODO 13 — GPU 解压 cinfba + RMSNorm + scale/shift 融合（2026-12-17）

**问题**：AdaLN cache 现在是 host cinfba-12（0.657 GiB T2VA，见 `TODO_12`）。
每步 host 把 active slot 解码成 f32 `[layers][6][9][d]`，每层上传 1.16 MB，再由
`rms_ada_rows` 融合 RMSNorm+scale/shift、`res_gate_rows` 做 gated residual。
能否把 cinfba 解压搬到 GPU，并和 RMSNorm+scale/shift 融成一个 kernel？

**状态**：完成，且默认路径已切换为 **host encode + GPU decode**（2026-12-18；`RT_ADALN_GPU_DECODE` 默认开启，`RT_ADALN_GPU_DECODE=0` 回到 bf16 + host f32 表）。GPU decode-to-table 和向量化 f32 norm/gate 已接入 runtime；默认 2 步、`RT_ADALN_GPU_DECODE=0` 2 步、以及完整 49 步（GPU encode+decode）均逐位验证；默认配置没有重跑完整 49 步（用户要求不跑）；GPU encode 做了原型（`RT_ADALN_GPU_ENCODE=1`），简单 per-layer 传输版比 host encode 慢（kernel 本身 0.01 s，瓶颈是 704 MB rec 分配/清零和 per-layer 传输）。per-token fusion 没有接入，测量不支持。

## 0. 现状（2026-12-17，4xA750，T2VA 97 slots，P=4）

host 路径：
- `real_adaln_assemble`（bf16 0.02 s/step，cinfba 0.03 s/step）
- `real_adaln` 每层 H2D 1.16 MB f32（`ada_tab`）
- `real_norm_ada` 每层两次 `rms_ada_rows`，读 f32 a/b
- `real_res_gate` 每层两次 `res_gate_rows`，读 f32 gate
- 一个 step 是 50 层；T2VA 卡 0 的 `tpc` 是 9472

刚加的 per-op 计时（`../research/adaln_gpu_decode/runtime_baseline_2step.log`，P=4，2 步）：
- `ada`（f32 表 H2D + wait）：**0.58–0.62 ms/层**（约 30 ms/step）
- `norm`（两次）：**1.48–1.52 ms/层**（约 75 ms/step）
- `res`（两次 gate）：**2.38–2.43 ms/层**（约 120 ms/step）
- 整个 layer 323–326 ms，step 19.2 s；三项合计约 225 ms/step（约 1.2%）

## 1. 候选设计

- **A. GPU decode-to-table**：active rows 的 cinfba 记录按 step 打包上传（T=2 约
  14.5 MB/step，而不是 58 MB f32），每层一个极小的 decode kernel 写入现有
  `ada_tab`，norm/gate 不变。解码只做一次/row。
- **B. 每 token 融进 norm/gate**：kernel 内直接解码 a/b 或 gate；省掉 `ada_tab`
  和每层 H2D，但同一 AdaLN row 被很多 token 复用，decode 会被重复。
- **C. group-local 融合**：按 `ada_idx` 分组，每个 workgroup 把 2 个 bf16 行解码到
  local memory，再处理该组的多个 token。decode 一次/workgroup，true fusion。
  需要 group 调度和 local memory（21.5–43 KB）。
- **D. 只做 norm，gate 保持 f32**：不能省掉 `ada_tab` 上传；收益只有 norm 那一半。

## 2. 约束/正确性

- cache 是 **pre-fold bf16**：scale p=1/4 在 GPU 上必须 `normw*(1+v)`；shift
  p=0/3 和 gate p=2/5 是直通 bf16→f32。
- p=1/4 的 fold 在 host 是 f32；GPU 端要保持同样的 f32 舍入，目标逐位。
- 一个 row 的 RMS 归约顺序不能变（`rms_ada_rows` 的
  `j=lid; j<d; j+=nt` + tree）。融合 kernel 可保留同样的 sum pass，只把
  output pass 改成按 record 解码（每元素独立，不改 inv）。
- sidecar 是 32-bit 全局 index；active-row 打包要么 remap，要么整份 side 上传
  （T2VA 全 side ~1.66 MB，很小）。H 是 per-row，runtime 用 H=0 给全零行。
- norm/gate 的 active row 有 6 个 p × local `t*3+m`；H3 的 tag 0=video、1=text、
  2=audio。

## 3. 要测的

1. baseline：`ada`/`norm`/`res` 的 ms/层（已测）。
2. B：`rms_ada_cinfba_rows`（保留 sum 顺序）和 `res_gate_cinfba_rows` 的
   逐位正确性与 ms/层。
3. A：GPU decode-to-table 的 ms/层和上传量；和 B 的重复 decode 成本比较。
4. C（若 B 太慢）：group-local decode 的 local memory/occupancy 限制和速度。
5. 结论：host decode + f32 upload 是否值得替换；是 A 还是 B/C；默认开关。

---

## 4. 结果（2026-12-17）

### 4.1 微基准（`rt/test/adaln_fuse_bench.cpp`，rows=9472，d=5376，TR=6，R=672）

输入是合成的真实形状数据；六个分量的 package 共 60 个 escape（norm/gate 对用的
a/b/g 各 10 个），每个分量有一个 H=0 的全零 row。输出全部与 f32-table 参考逐位相同：

- fused norm vs scalar baseline：0/50,921,472 bf16 值不同
- fused gate vs scalar baseline：0/50,921,472 不同
- vec-f32 vs scalar norm/gate：0/50,921,472 不同
- GPU decode-to-table: 193,536 个 f32 值 **bitwise identical**（60 个 sidecar 也走通）

| kernel | scalar-f32 | vec-f32（无压缩） | cinfba 每 token 融合 |
|---|---:|---:|---:|
| norm 1 次 | 0.719 ms | 0.624 ms | 0.644 ms |
| gate 1 次 | 1.137 ms | 0.742 ms | 1.080 ms |
| norm+gate 2 次/层 | 3.71 ms | 2.73 ms | 3.45 ms |
| decode6（6 p × 6 rows）/层 | — | 0.031 ms | — |
| 合计/层 | 3.71 ms | 2.76 ms | 3.45 ms |

- **per-token 融合的 norm 比 vec-f32 慢 3%**（0.644 vs 0.624），**gate 慢 46%**
  （1.080 vs 0.742）。原因是同一个 AdaLN row 被上千 token 复用，融合把 decode 重复了
  上千次；gate 本身是 res/delta 的带宽 dominant kernel，重复 decode 直接亏。
- **vec-f32 单独的收益最大**：norm 13%、gate 35%。这不是 compression 的功劳，而是把
  原 scalar 的 `j=lid; j<d; j+=nt` 输出 pass 改成连续 8 值/线程 + vector load/store。
- **decode-to-table（A）很便宜**：6 个 p × 6 个 active rows 一层只 0.031 ms
  （50 层约 1.5 ms/step），因为每个 row 只 decode 一次。
- 保持逐位的关键：融合 norm 的 sum pass 保持原 `j=lid; j<d; j+=nt` 的归约顺序，
  只改 output pass 为按 record 输出。若把 sum pass 也向量化，f32 `inv` 的舍入会变，
  输出就不再逐位（本测试未这样做）。

### 4.2 runtime A/B：`RT_ADALN_VEC=1`（2 步，P=4，9472 rows）

`rms_ada_vec_rows` / `res_gate_vec_rows` 作为可选 kernel 接入
`real_norm_ada`、`real_res_gate`、`real_heads` 的 norm_out；默认关闭。运行
`RT_ADALN_VEC=1`：

- step 1（warm）：`norm` 1.48 → **1.29 ms/层**，`res` 2.38 → **1.57 ms/层**；
  合计 **−1.00 ms/层 ≈ −50 ms/step**。`ada` H2D 不变（0.57–0.61 ms/层）。
- `v_0/a_v_0/x_out_0/a_x_out_0/v_1/a_v_1/x_out_1/a_x_out_1` 全部逐位相同。
- 完整 49 步没有重跑；微基准已覆盖 50.9M 值逐位，2 步 real A/B 覆盖了实际
  `ada_tab`/`ada_idx`/norm_out 路径。

### 4.3 如果要把 decode 搬离 host：A 比 B 好

当前 host 侧：
- `real_adaln_assemble`：bf16 0.02 s/step，cinfba 0.03 s/step
- `ada` H2D：0.57–0.61 ms/层，约 **29–30 ms/step**

A（decode-to-table）只需要 0.031 ms/层的 decode kernel（约 1.5 ms/step），
把 per-layer f32 表 H2D 换成 active-row cinfba package 的 gather/upload。GPU 侧
比当前 scalar-f32 省约 **47 ms/step**（vec-f32 省 50 ms/step，减 decode 1.5 ms），
host 侧预计还能省掉 0.03 s/step 的 decode 和大部分 30 ms/step 的 H2D；package
gather/upload 尚未集成，具体数字待测。B 想在 GPU 侧拿到同一份收益，pay 的
per-token decode 在 gate 上就已经 +34 ms/step，明显不如 A。

**结论/建议**：
1. **不要把 per-token cinfba decode 融进 norm/gate 作为默认路径**。它逐位可做，
   但比 vec-f32 慢；真正的低风险收益是 vectorize 现有 f32 kernel。
2. 先启用/默认化 `RT_ADALN_VEC=1` 这一档（省 ~50 ms/step，逐位）。本 TODO 保持
   可选，避免未经 49 步 A/B 就改默认。
3. 如果目标是把 host decode + H2D 拿掉，做 **A：GPU decode-to-table**，不要做
   B。A 的 decode 成本只有 1.5 ms/step，且 norm/gate 继续用 vec-f32。需要新增
   active-row package 的 gather 和一次上传；这是下一步集成工作。
4. **C（group-local fusion）** 未实现。它能把 decode 摊销到 group，但当前 f32 表
   只有 1.16 MB、本身就在 L2，gate 的瓶颈是 res/delta 带宽；预计最多再省
   ~10–20 ms/step，复杂度和 local memory/occupancy 风险不值得。等 A 落地后再看。

### 4.4 复现

```bash
cd rt
source /opt/intel/oneapi/setvars.sh
make kernels
make -j build/adaln_fuse_bench
./build/adaln_fuse_bench 9472 5376 30

# runtime optional vectorized kernels
RT_ADALN_VEC=1 ./build/rt --real --cards 4 --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 --rollout --real-out /tmp/todo13_vec
```
日志/数据：[`../research/adaln_gpu_decode/`](../research/adaln_gpu_decode/)。



---

## 5. 运行时集成（2026-12-18）

§4 推荐的 A（decode-to-table）已在这里接入 runtime；per-token B 仍未集成。

### 5.1 实现

`RT_ADALN_GPU_DECODE` **默认开启**（隐含 cinfba；`=0` 关闭，默认回到 bf16 + host f32 表）：

- host 每步只抓 active timesteps 的 cinfba 记录：`real_adaln_pack_gpu` 生成
  `[layers][6 p][TR][R][3]` 的 package + `[layers][6 p][TR]` 的 H，sidecar 仍用
  全局 `pre.side`（record 里的 index 不变）。
- 每步每卡一次 H2D：package rec + H + 全局 side + 全部层 `normw`（`real_begin_step`）。
- 每层 `real_adaln` 不再上传 1.16 MB f32 表，而是启动 `adaln_decode_layer`，把
  本层 active rows 解码到现有 `ada_tab`。
- GPU decode 路径强制使用 `rms_ada_vec_rows` / `res_gate_vec_rows`（`sh->real_gpu_decode`
  或 `RT_ADALN_VEC=1`）。新增 kernel `adaln_encode_layer` 供 GPU encode 实验。
- GPU decode 默认开启并自动打开 cinfba；`RT_ADALN_GPU_DECODE=0` 关闭 GPU decode
  （默认回到 bf16 + host f32 表，除非 `RT_ADALN_CINFBA=1`）。`RT_ADALN_GPU_ENCODE=1`
  仍默认关闭，且也可单独使用。GPU decode 需要 `rc.T <= 3`（device package 按 TR=9
  分配），更大 T 的 step 自动回退到 host f32 表。
- 当前 H3 布局按设计只需要 T<=3：t_video/t_audio 各一个 timestep tag，t_clean
  （当前代码的 cond/clean 行）的 1–3 个 tag 在所有步恒定，不增加 per-step distinct
  timesteps。`[6][9][d]` 的 9 行 = 3 timesteps × 3 tags 就是设计上限；`T<=3`
  检查和回退只是防御，不需要扩 T。

### 5.2 2 步 A/B（P=4，9472 rows）

| | scalar f32 表 | vec-f32 表 | GPU decode-to-table |
|---|---:|---:|---:|
| `ada`/层 | 0.57–0.61 ms（H2D） | 0.61 ms（H2D） | **0.04 ms**（decode kernel） |
| `norm`/层（2 次） | 1.48 ms | 1.29 ms | **1.28 ms** |
| `res`/层（2 次） | 2.38 ms | 1.57 ms | **1.59 ms** |
| step 1 AdaLN package 构建 | — | — | **0.005 s**（host assemble 0.03 s） |
| step 1 package H2D | — | — | **3.94 ms**（rec 14.52 MB + side 0.05 MB + normw 2.15 MB + H 1.8 KB） |

- 8 个输出数组（`v/a_v/x_out/a_x_out`, step 0/1）与 vec-f32 基线 **全部逐位相同**。
- 完整 97-slot run 里每步 package upload **4.3 ms**（含 side 1.66 MB + normw 2.15 MB），
  package 构建 5 ms，49 步均值 `ada` 0.040、`norm` 1.247、`res` 1.546 ms/层；与
  2-step 一致。
- 旧路径每步 AdaLN 约 0.03 s host decode + 30 ms H2D；新路径约 5 ms package 构建 +
  4 ms H2D + 2 ms decode（50 层）≈ 11 ms，约省 **47 ms/step**。再加上 norm/gate
  向量化的 ~50 ms/step，合计约 **~100 ms/step**。
- 2 步 step 1 的 wall time：scalar 19.6 s、vec 19.2 s、GPU decode 19.1 s；fetch
  波动使 wall time 不适合做精确 A/B，per-op 数字更可靠。
- `RT_DUMP_REAL` 的 layer-0 f32 `ada_l0` dump 在 GPU decode 路径跳过（host 表不存在）；
  输出数组的逐位比较是这里的验收标准。

### 5.3 GPU encode 原型（`RT_ADALN_GPU_ENCODE=1`）

先用 host 选 H（0.08 s/97 slots，本来就很便宜），GPU 只做 per-record 的 bit packing：

- 97-slot host encode 基线：H-select **0.08 s**，encode **0.80 s**，合计 **0.87–0.88 s**。
- GPU encode（简单串行 per-layer，18.8 MB bf16 upload + 14.1 MB rec download）：
  H-select 0.08 s，upload 0.24 s，kernel **0.01 s**，download 0.16 s，total **1.16 s**
  （cache-only；完整 49 步 run 中 1.23 s）。records / escapes / bytes 与 host encode
  完全一致（58,665,600 / 103,726 / 705,734,116 B）。
- 新版计时（cache-only 97 slots）：H-select 0.08、setup 0.02、resize **0.59**、
  upload 0.25、kernel **0.01**、download 0.16、free 0.09、total 1.19 s。
  `resize` 的 0.59 s 是 `pre.rec.resize` 对 704 MB vector 的零初始化；host encoder
  的 0.80 s encode 里也含它自己的 704 MB vector 分配/清零。GPU 真正省的是 bit
  packing（kernel 0.01 s；host 纯 bitpack 远小于 0.80 s），但多付了 0.41 s 的
  per-layer PCIe + host staging。setup 只有 0.02 s，pinned/device 分配不是问题。
- **结论**：GPU 的 bit packing 只要 0.01 s，但 per-layer 的 PCIe + host staging 让
  简单版比 host encode 慢。公平口径是外层：host `compressed in 1.0 s`（包含释放
  bf16 cache），GPU `done in 1.2 s`，约慢 0.2 s；上面的 0.87 s split 不含 host 的
  bf16 释放，GPU 的 total（1.16–1.19 s）包含 setup、rec 分配和释放。它目前只适合作为
  实验开关，不建议作为默认。要让 GPU encode 真正赢，应该把 bf16 fold + encode 融进
  **precompute**（C 还在 GPU 上时直接产出 cinfba，避免 0.87 GiB bf16 cache
  的 host 往返和 0.94 GB upload），而不是“预计算后”再上传 bf16。
- GPU encode 的 sidecar 是全局 atomic 顺序，因此压缩字节不保证和 host encode
  相同；record 的 index 指向正确 sidecar。2 步 decode 输出已逐位验证；完整 49 步见 §5.4。

### 5.4 完整 49 步 A/B

`out/t2va_rt_sglang_cuda_embed_s49_gpu`，`RT_ADALN_GPU_ENCODE=1 RT_ADALN_GPU_DECODE=1`，P=4：

- 49×4 个 step 输出（`v/a_v/x_out/a_x_out`）和 `decode_48` 的三个 VAE 输出
  （`audio_rt`/`pixels_rt`/`pixels_rt_fp32`）与 `..._cinfba` 和 `..._bf16` 两个基线
  **全部逐位相同**（`research/adaln_gpu_decode/compare_full.py`）。
- step sum **1016.9 s** vs cinfba 1022.4 / bf16 1019.3；step>=1 sum 919.5 vs
  926.3 / 923.7；avg(step>=1) **19.156 s** vs 19.298 / 19.244；step0 97.4 vs
  96.1 / 95.6。完整 wall 19:03.8 vs cinfba 19:17.5 / bf16 19:43.4（基线含
  `RT_TRACE=1`/旧 binary，per-op 2-step 更干净）。
- max RSS **59.43 GiB** vs cinfba 59.61 / bf16 60.31；启动 device allocations
  29.25 vs 29.21 GiB（+~40 MB，decode buffers）。
- 49 步 per-op 均值：`ada` 0.040、`norm` 1.247、`res` 1.546 ms/层；package
  upload 4.39 ms/step（step0 18.05；step>=1 为 rec 14.52 MB + side 1.66 MB +
  normw 2.15 MB + H 1.8 KB）。
- precompute 35.6 s，precompute+compressed 36.8 s（基线 precompute 时间受 page
  cache/旧 binary 影响，不能拿来比较 encode 快慢；内层 encode 是 host outer
  1.0 s vs GPU outer 1.2 s）。
- 完整 run 用的是 GPU encode+decode；默认配置 host encode+GPU decode 用新 binary
  的 2-step 也逐位（`runtime_hostencode_gpudecode_2step.log`），且 host encoder
  refactor 后的 97-slot 输出仍是 58,665,600 records / 103,726 escapes /
  705,734,116 B。新默认（不设 env）的 2 步也逐位（`runtime_default_2step.log`），
  `RT_ADALN_GPU_DECODE=0` 的 bf16 回退 2 步也逐位（`runtime_default_disabled_2step.log`）。
  默认配置没有重跑完整 49 步（按用户要求停止）；完整 49 步的逐位结果是 GPU encode+decode 那轮。

### 5.5 复现

```bash
cd rt
source /opt/intel/oneapi/setvars.sh
make kernels && make -j64 build/rt

# default: host cinfba encode + GPU decode (the explicit env is optional)
./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 --rollout --real-out /tmp/gpudecode

# optional GPU encode + GPU decode (experimental; default is host encode + GPU decode)
RT_ADALN_GPU_ENCODE=1 ./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 49 --step 0 --rollout --vae-decode \
  --real-out ../out/t2va_rt_sglang_cuda_embed_s49_gpu
```

### 5.6 5 步默认 run 的首步/稳态拆解（2026-12-18）

默认配置（host cinfba encode + GPU decode，无 env）跑 T2VA P=4 的 5 个 denoise step：

- step 0：**90.4 s**；step 1–4：**各 19.1 s**；5 步 denoise 合计 **166.8 s**，
  首步占 **54.2%**。稳态就是 **19.1 s/step**。
- step 0 的 `card0` fetch 是 **1387.5 ms/层（stage-wait 1337.0）**，step 1–4 的 fetch
  stage-wait 依次 669.5/446.9/335.7/268.9 ms/层，但 step wall 一直是 19.1 s：稳态
  下 fetch 被计算遮住；首步是 4.43 GiB 权重缓存冷填充，暴露约 **67 s**。
- 作为对照：2 步默认 run 在权重页缓存热时 step 0 = **23.3 s**，step 1 = 19.1 s；
  完整 49 步冷 run 的 step 0 = 97.4 s。所以“首步”对页缓存状态很敏感：
  冷首步 90.4–97.4 s，热首步 ~23.3 s，稳态 19.1 s。
- 5 步 run 的 pre-step 时间：`AdaLN precompute+compressed` 24.2 s（9 timesteps，
  host encode 0.09 s），初始 `cache warmed` 14.0 s（card0）；整个进程（prelude+
  steps，无 VAE decode）304.0 s。`step0` 的 90.4 s 不包含这些 pre-step 时间。
