# VAE attention: D64 vs D128（2026-12-20 复测）

这里说的 D64/D128 是 VAE **attention 核心 kernel** 的两种 codegen，不是 VAE 的 GEMM
dtype。D64 是 `gen_prod.cpp --d64` 出来的 `build/den64`；D128 是 `build/den`。
`VAE_ATTN=d128` / `pad` 选 D128，默认（不设或 `d64`）选 D64。两边 plane、layout、
9 参数 ABI、GEMM/combine/pad/unpack 都一样，D64 只是让 QK/PV 不读写每个 head 的高
64 维零填充。

## 0. 结论

- **输出逐位相同**：37 帧 T2VA 的 `pixels_rt.npy` sha256 为 `12237b35…`，192 帧 I2VA
  为 `0af72de3…`，D64/D128 完全一致；没有精度/画质差别。
- **D64 只省 attention partial kernel**：
  - kernel-only（`prod_whole`，32 heads × 29 panels × 57 tiles）：**0.78 → 0.66 ms/block
    （-15.4 %）**；
  - 完整 attention 段（pad 后的 partials + combine + unpack）：**1.57 vs 1.72 ms/clip-block
    （-8.8 %）**；
  - 整个 VAE block：**-2.5 % 左右**；
  - 整个 VAE decode：**约 -2 %**（本轮 37 帧/4 卡 11.50 → 11.27 s；192 帧/3 卡
    23.75 → 23.35 s）。
- 没有显存收益：stage A 仍用 D128 plane，D64 只是不算/不读高 64 维。原生 D64 布局
  （stage B）没有做，按 TODO_09 的判断也不值得做。
- 旧文档里的“D64 收益 0.7-0.8 s”是 **D64 + pinned pass buffer 等收尾的合计口径**
  （RESEARCH §17.14）；单独 D64 在本轮 A/B 里是 192 帧/3 卡 **-0.40 s**。计算卡时
  （所有 pass 的卡上时间之和）是 **-1.90 card-s/run**，除以 3 卡是约 0.63 s 的理论
  wall，其余被 stitch/系统噪声吃掉。

## 1. 1 卡 `VAE_PROF`：差异只在 attention

输入：`out/t2va_rt_sglang_cuda_embed_s49_gpu/x_out_48.npy`（37 latent frames），
`VAE_IMAGE=out/vae_w16.bin`，1 卡，`VAE_PROF=1`。196 个 clip-tile = 28 tiles × 7 clips。

| stage（g_prof） | D64 | D128 | 差 |
|---|---:|---:|---:|
| norm1 | 1054.5 ms | 1052.9 ms | 噪声 |
| qkv GEMM | 5093.3 | 5092.6 | 噪声 |
| pad | 30.6 | 31.2 | 噪声 |
| **attention** | **11086.0** | **12152.2** | **-1066.2 ms（-8.8 %）** |
| o GEMM | 1865.8 | 1867.9 | 噪声 |
| res1 | 904.5 | 905.3 | 噪声 |
| norm2 + w1 | 11375.8 | 11390.6 | 噪声 |
| silu + w2 + res2 | 9497.5 | 9515.6 | 噪声 |
| **sum** | **40908.0** | **42008.3** | **-1100.3 ms（-2.6 %）** |
| decode wall | 44.0 s | 45.1 s | -1.1 s（-2.4 %） |

按 196 clip-tile、36 block 折算：

| 指标 | D64 | D128 |
|---|---:|---:|
| attention / clip-block | **1.571 ms** | **1.722 ms** |
| 全部 block 之和 / clip | 208.7 ms | 214.3 ms |
| attention 占 block 比例 | 27.1 % | 28.9 % |

这和旧的 M3 单 clip 数字（attention 段 1.56 vs 1.75 ms/block）一致；当时单独测的
partials 是 0.78 → 0.66 ms/block（TODO_09 §实测）。

## 2. 4 卡 37 帧 T2VA A/B（3 对，交错）

同一输入、同一镜像、只切 `VAE_ATTN`：

| | D64 decode | D128 decode |
|---|---:|---:|
| run 1 | 11.2 s | 11.5 s |
| run 2 | 11.2 s | 11.5 s |
| run 3 | 11.4 s | 11.5 s |
| **均值** | **11.27 s** | **11.50 s** |

- wall：**-0.23 s（-2.0 %）**。
- 所有 pass 的卡上时间之和：**44.23 vs 45.39 card-s/run**，差 **-1.16 card-s/run**；
  折合每个 clip 约 **5.9 ms**，4 卡理论 wall 约 -0.29 s。
- 分 pass：
  - 2-clip pass：0.4398 vs 0.4507 s（-10.9 ms/pass）
  - 1-clip pass：0.2602 vs 0.2689 s（-8.7 ms/pass）
- 输出 sha256：`12237b35…`，逐位相同；sample `d760cc0a…` 也相同。

## 3. 3 卡 192 帧 I2VA A/B（4 对，交错）

输入：`case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy`，3 卡，同一镜像。

| | D64 decode | D128 decode |
|---|---:|---:|
| run 1 | 23.4 s | 23.5 s |
| run 2 | 23.5 s | 23.8 s |
| run 3 | 23.4 s | 23.9 s |
| run 4 | 23.1 s | 23.8 s |
| **均值** | **23.35 s** | **23.75 s** |

- wall：**-0.40 s（-1.7 %）**。
- 卡上时间之和：**68.57 vs 70.47 card-s/run**，差 **-1.90 card-s/run**；
  折合每个 clip 约 **6.2 ms**，3 卡理论 wall 约 -0.63 s。
- 输出 sha256：`0af72de3…`，逐位相同；`pixels_rt_fp32.npy` 也相同。
- 这轮 host stitch 均值 D64 2.58 s / D128 2.48 s（与卡上计算重叠，受系统噪声影响），
  所以 wall 收益（0.40 s）小于卡时折算的 0.63 s。

## 4. 为什么收益只有 ~2 %

VAE block 的大头仍是 GEMM：

- D128 的 attention 占 block 约 28.9 %；D64 把 attention 降了 8.8 %，对 block 的贡献约
  `0.289 × 0.088 ≈ 2.5 %`；
- GEMM（qkv/o/w1/w2/proj_out）及 norm/residual 约占其余 7 成，D64 完全不动它们；
- attention 的大头也不在“多算的 d 维”：29 WG × 57 tile 的工作点不是 DPAS 受限，
  而是 K 加载 / 每 tile 同步 / L2 延迟受限。TODO_09 的对照实验里把 PV 的 DPASW 全删
  只省 6 %，D64 的 15 % kernel 收益已经接近这类删除的上限。
- 所以 D64 是一个“默认开着、免费、逐位相同”的 ~2 % 收益；再往下要动的是 GEMM
  （~57 %）或 occupancy（当前 `requireGRF(256)` = 1 WG/subslice），而不是 stage B。

## 5. 复现

```bash
cd /mnt/dache/cheapfusers/rt

# kernel-only（注意：这个 bench 的日志名都写 D128；第二个传的是 den64）
./build/vae_attn_prod_bench 1797 32 30 build/den
./build/vae_attn_prod_bench 1797 32 30 build/den64

# 1 卡 stage profile，D64 / D128
mkdir -p ../out/vae_prof_d64 ../out/vae_prof_d128
VAE_IMAGE=../out/vae_w16.bin VAE_LAT_FRAMES=37 VAE_SKIP_FIRST=0 VAE_PROF=1 \
  ./build/vae_m4_test /mnt/dache/models/MiniMax-H3/vae \
  ../out/t2va_rt_sglang_cuda_embed_s49_gpu/x_out_48.npy ../out/vae_prof_d64 1
VAE_IMAGE=../out/vae_w16.bin VAE_ATTN=d128 VAE_LAT_FRAMES=37 VAE_SKIP_FIRST=0 VAE_PROF=1 \
  ./build/vae_m4_test /mnt/dache/models/MiniMax-H3/vae \
  ../out/t2va_rt_sglang_cuda_embed_s49_gpu/x_out_48.npy ../out/vae_prof_d128 1
```

- `VAE_PROF=1` 的 `g_prof` 计数器是全局无锁的，**多卡会丢数**，stage 表只看 1 卡。
- 端到端 A/B 的日志在 `out/vae_ab4_{d64,d128}/run_*.log`（37 帧/4 卡）和
  `out/vae_ab192_{d64,d128}/run_*.log`（192 帧/3 卡）。
- 当前 `g_attn_prof` 只有 `[3]` 被累计，内容是 `run_attention()` 的总量（`vae_m3_test`
  现在打印成 “attn total”）；它没有拆出 partials/combine/unpack，因为 unpack 后的
  `submit_wait` 才会把前面重叠的 dispatch 一起 drain。要看 attention 总量用
  `g_prof[3]`；本轮的 stage 表也是用 `g_prof[3]`。
