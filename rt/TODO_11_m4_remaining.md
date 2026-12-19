# TODO 11 — M4 剩余项（2026-12-13，2026-12-14 §4 收尾）

**一句话**：M4-B/C/D 三段都已落地，12-14 的 §4 性能收尾把 3 卡 video decode 从 **23.7 s** 压到
**21.9-22.0 s**（-7.5 %），输出与 12-14 基准**逐位相同**；音频 **2.5-2.8 s / 119.72 dB**。§16 的根因
也已修复（oneDNN 的 packed 面板 + `ze_command_queue` 少了 `IN_ORDER`，见
[`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md) 头部）。**M4 验收仍齐**：fp32 参考
重建完、整片对表通过、同一二进制两次逐位相同（§1/§2）、文档口径收口（§3）、§4 性能项收尾（§4）、
§5 的 P2 收尾（§5）、§6 的 M5 接入（§6，`--vae-decode`；单步冒烟通过，全 49 步命令见 REAL_INPUT）。

前置阅读：[`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md) §17（M4-B/D 的实测与优化）、§18（M4-C 音频）、
[`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md)（根因 + 诊断开关清单）。

---

## 0. 2026-12-13 复测（本文的数字来源）

| 量 | 值 |
|---|---|
| 3 卡整片 decode | **24.1 s**（host stitch 2.3 s、build 9.9 s、runners 2.9 s、total 41.4 s） |
| 同上、`RT_FFN1_TOKEN=0` | 也是 **24.1 s** ⇒ ~~这个 token 整片没有收益~~ **作废：该二进制里根本没有 token**（11:55 才加），见 §2/§4 |
| 两次同二进制 `pixels_rt.npy` | 差 **327,942 / 594,542,592 字节**（0.0552 %），max **1 LSB**；像素级 0.163 % |
| 两次 `pixels_rt_fp32.npy`（4 抽样帧） | **也不同** ⇒ 不是 uint8 舍入的锅 |
| 参考目录 | ~~`/tmp/vae_ref` 已不存在~~ → **2026-12-14 已重建回 `out/vae_ref/`**（见 §1） |

> **12-13 晚补测（重编后，见 §2）**：decode **23.7-23.9 s**；三次 `pixels_rt.npy` + `pixels_rt_fp32.npy`
> **逐位相同**。上表前三行是**旧二进制**（12-12 23:25 编，早于 §16 的两处修复）的数字，保留作对照。
>
> **12-14 复测（参考重建后，见 §1）**：decode **23.7 s**；对 fp32 参考 float **79.95 dB**、uint8 逐位
> **98.70 %**、>2 LSB **71 px**、max 8 LSB；`pixels_rt.npy` 的 sha256 与 12-13 五次逐位相同的那版**一致**
> ⇒ 输出跨了一天、跨了一次参考重建、跨了不同 pass→卡调度，仍然逐位相同。
>
> **12-14 §4 收尾后（见 §4）**：decode **21.9-22.0 s**；`pixels_rt.npy` sha256 仍是 `0af72de3…`、
> `pixels_rt_fp32.npy` `af76139d…`（与上一条基准逐位相同）；float 79.95 dB、uint8 逐位 98.70 %、
> >2 LSB 71 px；音频 2.5-2.8 s / 119.72 dB。同一二进制两次 `pixels_rt` / `pixels_rt_fp32` / `audio_rt`
> 都逐位相同。

---

## 1. P0-1 重建 fp32 参考，重跑整片验收 —— ✅ **已完成**（2026-12-14）

**结果**：参考重建到 `out/vae_ref/`（`--dtype fp32 --device cpu`，decode **2722 s = 45.4 min**，
17 核 / RSS 11.5 GB），随后整片验收跑到 `out/vae_m4_run2/`：

| 门槛 | 要求 | 本次（12-14） | 历史（§17.1） |
|---|---|---|---|
| float PSNR（4 抽样帧） | ≥ 76 dB | **79.95 dB** | 79.90-79.95 |
| uint8 逐位相同 | ≥ 98 % | **98.70 %** | 98.70 % |
| > 2 LSB | < 1e-4 比例 | **71 px**（1.2e-7） | 62-72 px |
| max LSB | 只作诊断 | 8 | 7-8 |
| 同一二进制两次 | 逐位相同 | ✅（与 12-13 的 5 次运行 sha256 相同） | — |

decode **23.7 s**（host stitch 1.9 s、build 9.5 s、runners 3.3 s、total 40.4 s），
`pixels_rt.npy` sha256 `0af72de3…`、`pixels_rt_fp32.npy` `af76139d…`。日志：
[`out/vae_m4_run2/acceptance_2026-12-14.log`](../out/vae_m4_run2/acceptance_2026-12-14.log)。
`VAE_M4_STRICT=1` 从此**可判断**（它要的 >76 dB 已满足）——**§17.1 那张表复核通过**。

**为什么曾经挡路**：`vae_m4_test` 的两个验收数字（float PSNR、uint8 LSB 分布）都要读参考；
参考丢了，§17.1 无法复核，`VAE_M4_STRICT=1` 也无从判断。

**参考是什么**：`rt/tools/vae_ref_decode.py --dtype fp32` 产出两个文件，M4 测试**两个都要**：

```
pixels_fp32.npy        # uint8 [192,768,1344,3]        → uint8 LSB 统计
pixels_fp32_fp32.npy   # [4,768,1344,3] f32 (抽样帧)   → float PSNR
```

**怎么重建**（下次参考再丢时照这个来）：

```bash
mkdir -p out/vae_ref
.venv-xpu/bin/python rt/tools/vae_ref_decode.py --dtype fp32 --device cpu --out out/vae_ref
#   CPU 上整片 ~45-60 min（实测 2722 s）；--device xpu 快但跨后端口径变了，验收不要用
cd rt && ./build/vae_m4_test /mnt/dache/models/MiniMax-H3/vae \
    ../fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy \
    ../out/vae_m4_run2 3 ../out/vae_ref        # 新目录！别覆盖 out/vae_m4
```

**对表口径**（RESEARCH §17.1 / §5.4，不变）：

| 门槛 | 值 |
|---|---|
| float PSNR（4 抽样帧） | ≥ 76 dB（历史 79.90-79.95） |
| uint8 逐位相同 | ≥ 98 %（历史 98.70 %） |
| > 2 LSB | < 1e-4 比例（历史 62-72 px） |
| max LSB | 只作诊断，不进门槛 |
| **同一二进制两次** | **逐位相同**（12-13 晚起可测，§2；`rt/tools/vae_repeat_check.sh`） |

**注意别踩**：`out/vae_m4/` 是 §18.6 说的 **M5 验收基准**（12-12 的结果），`vae_m4_test` 会覆盖它。
新跑一律写到 `out/vae_m4_run2/`（或先 `cp` 一份备份）；12-13 的复测已经证明 12-12 那版与重编后差 1 LSB
（0.06 % 字节），覆盖掉就没有历史对照了。`out/vae_ref/` 是**验收锚点**，别删也别覆盖（重建要 45 min）。

估时：**0.3 天** → 实际 ~1 小时（45.4 min 参考 + 45 s 验收）。

---

## 2. P0-2 第二个不确定源：整片两次差 0.055 % / 1 LSB —— ✅ **已解决**（12-13 晚）

**根因：跑的二进制太旧，不是数学、也不是调度。** 12-13 那两次 24.1 s 整片用的
`build/vae_m4_test` 编于 **12-12 23:25**，比 §16 的两处修复都早了半天以上：

* w1 的 gemmstone token（`src/gemm.h` 加参数 + `vae_run.cpp` 的 `tok_ff1()`）：12-13 **11:55-11:56**；
* 队列的 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`（`src/l0.cpp`）：12-13 **14:10**。

所以那两次是**未修复的代码**在跑。`VAE_SKIP=26` 的 11/36 → 0/60 是 `vae_jit_probe`（14:38 重编）的口径，
**从来没覆盖整片那条二进制** —— 原文"已排除 GEMM 读侧"因此不成立。

**重编后复测**（同一棵树、同一 kernels；每格都是独立整片）：

| 队列 `IN_ORDER` | w1 token | 整片次数 | 结果 | decode |
|---|---|---:|---|---:|
| ✅ 有（现状） | ✅ 有（默认） | 5 | **5/5 逐位相同**（`pixels_rt.npy` + `pixels_rt_fp32.npy`；后两次是脚本复跑） | 23.7-23.9 s |
| ✅ 有 | `RT_FFN1_TOKEN=0` | 2 | 2/2 逐位相同 | 23.6 s |
| ❌ `qd.flags=0`（对照） | ✅ 有 | 2 | 2/2 逐位相同 | 24.0 s |
| ❌ `qd.flags=0` | `RT_FFN1_TOKEN=0` | 2 | **2/2 互不相同**：306,263 B（0.0515 %）、107/192 帧、max 1 LSB | 24.0-24.1 s |

第三/四行是**只回退那行 flag** 的对照二进制（把 `src/l0.cpp` 的 `qd.flags` 改回 `0`，用同一份
`g++` 命令行单独编到 `/tmp`，其余同一棵树；`/tmp/l0_noinorder.cpp` 是当时的副本）。第四行的签名
（0.0515 % / 107 帧 / 1 LSB / 窗口 0-21、35-55、69-89、120、137-157、171-191）与 §0 记录的
0.0552 % / 106 帧 / 1 LSB **是同一个** ⇒ 整片的不确定性和 §16 同一个根因：w1 形状走 oneDNN 的
重排路径，而队列不保证 in-order。

两种修法各自都能压住它：token 让这条 GEMM **不重排**（天然免疫），flag 让重排**真的有序**。
**验证 flag 时必须把 token 一起关掉**，否则 token 会把 flag 的回归藏起来（第三行就是这么"干净"的）——
这也是 §4 建议删 token 的原因之一。

**产物指纹**（`rt/tools/vae_repeat_check.sh` 一条命令可复跑，~1.5 min）：

```
pixels_rt.npy       sha256 0af72de3ee7d7b4bcbe7e4022ccf63bbedc8cf9dbebda756865ec25c71f12eaa
pixels_rt_fp32.npy  sha256 af76139dd43d47344096d44ccae1198447408eec72a5eb075e79f0f9b6974dd2
```

**不是"调度碰巧一样"**：三次运行的 168 个 pass 里，分别有 **75/168、69/168** 个 pass 落在**不同的卡**上
（28 个 tile 每个都跨了多张卡），输出仍然逐位相同 ⇒ 每个 pass 的数学与"它在哪张卡上跑"无关。

**原来 §2 的 4 条待验，现在全部关闭**：

1. 单卡跑两次 —— 不需要。多卡下调度都不一样了还是逐位相同，来源已钉在 GEMM 侧。
2. warmup 补 `M=1824` —— **实测不需要**：单 clip 尾 pass（M=1824）第一次就是 **0.26 s**，与后续 27 次
   一模一样，JIT 没有落进 decode。顺带发现 `Runner::warmup()` 里的 `kRowsPerClip`(1797) **不是任何一个
   GEMM 的 M**（pass 的 M 只有 3648 / 1824），是死重量；换成 1824 只是让注释成立，收益 ~0。
3. `attn` 的 pad 行残留 —— 不影响真行。`k_res`/norm/GEMM 全是**逐行**的，pad 行
   （`kRowsPerClip..kClipRows` = 1797..1823）只喂给 `o` GEMM 的同一批行，之后既不被 `qk_rope_pad`
   打包（它只读 0..1796），也不进 blend。`k_unpack` 的 grid 用的是 `ProdAttn::rows`=1797（不是
   Runner 的 rows），所以也没有越界写。可以不清零。
4. 同 tile 同卡连跑两次 —— 同上，不需要。

**判据已满足**，M4 验收因此**增加一条**：同一二进制两次 `pixels_rt.npy` / `pixels_rt_fp32.npy` 逐位相同
（见 §1 的表）。原估时 0.5-1 天，实际 ~1.5 小时（五次重跑 + 一组对照）。

---

## 3. P0-3 文档收口（六处口径打架）—— ✅ **已完成**（2026-12-14）

上面六处 12-14 都已改完（原计划保留在表里作对照）：

| 文件 | 原写法 | 现状 |
|---|---|---|
| `RESEARCH_vae_decode.md` §7 里程碑表 | M4-D「待做」 | 已改「**已完成**（§17.9：33.5 → 24.1 s；12-14 重测 23.7 s）」 |
| 同上 §16.9 标题 + §16.9.5/§16.9.10 | 「`norm` 的旧副本」作为结论 | 已加「**中间结论**」注（3 处：§16.9 头、§16.9.5、§16.9.10）；§16.9.6 的建议也标了"已被推翻"；方法学教训保留 |
| `README.md` "Two Level Zero details" | 两条（copy/kernel、dispatch/dispatch 不排序） | 已补第四条：`ZE_COMMAND_QUEUE_FLAG_IN_ORDER` + oneDNN `init_flags()` 的假设；标题去掉了数字 |
| `README.md` 开头 VAE 段 | 「两次同二进制差 0.05 %」「remaining kernel work（native D64）」 | 已改：参考重建后的验收是逐位相同（本文 §1/§2）；D64 阶段 A 已落地、默认仍是 D128、阶段 B 不做（TODO_09 §9） |
| `TODO_08_vae_decode.md` §6 第 7 条 | 「已定位…同步侧补救无效」 | 已换成最终结论 + 新验收口径（指向本文 §1/§2） |
| `RESEARCH` §16 item 7 / §16.8.4 第 1 条 | 「两次逐位相同不要写进验收」 | 已改：写进门槛，口径见 RESEARCH §16.10 |

估时：**0.2 天** → 实际落在 12-13/12-14 的两轮里，没单独占时间。

---

## 4. P1 性能余量 —— ✅ **已收尾**（2026-12-14）

**结果**：3 卡整片 decode **23.7 → 21.9-22.0 s**（-7.5 %，±0.2 s 噪声）；输出与 12-14 基准
**逐位相同**（`pixels_rt.npy` sha256 `0af72de3…`、`pixels_rt_fp32.npy` `af76139d…`）；整片验收仍为
float **79.95 dB**、uint8 逐位 **98.70 %**、>2 LSB **71 px**；同一二进制两次逐位相同。

| 项 | 状态 | 结果 / 备注 |
|---|---|---|
| **`tok_ff1`** | ✅ **尾 pass 专用** | 默认只在 `rows==kClipRows`(1824) 传 token；`RT_FFN1_TOKEN=0` 整片关掉，其他非空值强制全 M（A/B）。配对 pass 恢复无 token 的 oneDNN 路径，flag 回归不再被藏住。 |
| **attention：pad 核直接写 plane** | ✅ **默认** | 新增 `vae_qk_rope_pad_plane` / `vae_cast_v_plane`：从 f32 q/k/v 直接写 swizzled Q/K/V plane，不再写 `qkv`、不再跑 3 个 pack。`VAE_PAD=pack` 回退旧路径。 |
| attention：combine 合 1 个 dispatch | ✅ 已完成（§17.8） | `vae_combine_all` 早已是默认路径；本行只留作记录。 |
| **attention：D64** | ✅ **设为默认** | 12-12 阶段 A 落地；12-14 整片验证与 D128 **逐位相同**（同一 sha256），现为默认。`VAE_ATTN=d128`/`pad` 回退，`naive` 仍可选；阶段 B 按 TODO_09 不做。 |
| **norm 合并写** | ✅ **默认** | `VAE_NORM_VEC=0` 回退。默认前发现并修复了一个真 bug：res_rms 分支把 `d/eps` 写到 `k_res_rms` 而不是当前选中的 `rrms`，variant 用未初始化参数，整片只有 **20.52 dB**；修复后逐位相同。新增 [`test/vae_norm_v_test.cpp`](test/vae_norm_v_test.cpp) 做内核级对照。 |
| pass 尾部 D2H 双缓冲 | ❌ **试过，回退** | copy-only queue + 双 tile buffer 的异步 D2H 实测 **22.3-22.5 s**，比同步 + pinned pass 缓冲的 **21.9 s** 慢，且复杂度高，已回退；只保留 `passbuf`/`ovbuf` 改 pinned 的小改动。 |
| 音频（原 2.3 s） | ⏸ **未优化** | 12-14 集成实测 **2.5-2.8 s**（含 ~0.9 s runner init）/ 119.72 dB。im2col chunk 放大 4×（256/32 MiB）测得 2.7 s、119.65 dB，无收益，已回退；"末两级 N=16/8 直算"未做。 |

**分步实测**（同一台机器，±0.2 s 噪声）：

| 步骤 | decode |
|---|---:|
| 12-14 基准（§1） | 23.7 s |
| + tok 尾 pass + norm 默认 + warmup 1824 | 23.4 s |
| + pad 直写 plane | 22.7 s |
| + D64 默认 + pinned pass 缓冲 | **21.9-22.0 s** |

四个回退开关同时打开（`VAE_PAD=pack VAE_ATTN=d128 VAE_NORM_VEC=0 RT_FFN1_TOKEN=0`）跑一次：
**23.5 s**，两个 `pixels_rt*.npy` 的 sha256 仍是 `0af72de3…` / `af76139d…`，说明旧路径没有被改坏。
各步原始日志保留在 [`out/vae_m4_perf_logs/`](../out/vae_m4_perf_logs/)。

估时：原估 **2 天**；实际约半天（不含音频的末两级直算 kernel，本轮未做）。

---

## 5. P2 收尾 —— ✅ 全部完成

1. **诊断缓冲**：✅ **已完成**。`Runner::init` 里的 `ncopy` 改成**按需分配**（只有
   `VAE_JIT_CONFIRM` / `VAE_DBG_KEEP_A1` 才建），默认整片省 **114 MiB/card**（device/card
   5.39 → **5.26 GiB**）。诊断开关仍按旧尺寸 `rows*kFF*2` 分配，`VAE_JIT_CONFIRM` 拷 `ff1`
   不会被截断；默认路径的 `pixels_rt*.npy` sha256 不变，`VAE_JIT_CONFIRM`/`VAE_DBG_KEEP_A1` 的探针
   （`vae_jit_probe 1 1`）也跑通。
2. **开关索引**：✅ **已完成**。README diagnostics 段已加一句，指向 SUSPECT §5 的完整开关表（18 个；
   除 `VAE_NORM_VEC` 现为默认开外，其余默认关）。
3. **Makefile**：✅ **已完成**。`vae_ffn_race` 之外又扫出 `vae_block_test`、`vae_attn_prod_bench`、
   `vae_attn_prod_test`、`vae_attn_bench`、`gemm_f16_bench` 缺 `$(VAEHDRS)`，都已补；所有直接规则的
   编译命令从 `$^` 改成 `$(filter %.cpp,$^)`，头文件只当依赖、不再被当源文件编译，`#pragma once in
   main file` 警告清零。顺带修了 `test/vae_attn_prod_test.cpp` 里旧的 `ProdAttn::init/run` 调用
   （缺 `max_clips` 参数），现在能编译并跑通。
4. **一次性开销**：✅ **已核到 M5**。host 权重 build 是**一次** 8.7-10.2 s（不是"3 卡各 9.9 s"）；
   M5 的 VAE build 也是一次 13.2 s（3 卡共享），runner init 3 卡并行 2.8 s，audio runner 2.8 s。
   没有与 denoise 重叠（会与 6.5 GB/s 的权重 fetch 争资源），但已满足"build 一次广播"。
5. **`Runner::warmup()` 的 `warm_rows`**：✅ **已完成**。已从 `{kMaxRows, kRowsPerClip}`(3648/1797)
   改成 `{kMaxRows, kClipRows}`(3648/1824)，与 pass 的 M 对齐；实测收益 ~0。

---

## 6. M5 交接 —— ✅ 已接入（2026-12-14）

* **`run_real` 的 `--vae-decode`**：在写完最后一步的 `x_out_*.npy` 之后，先释放 denoise 的设备/host
  状态（`CardRun::shutdown` + `runs.clear()`、A2A pinned、26.9 GiB reservoir、AdaLN 表），复用同
  3 张卡跑 M4 的 video+audio decode；产物在 `<real-out>/decode_<step>/`：
  `pixels_rt.npy`、`pixels_rt_fp32.npy`、`audio_rt.npy`。
* **日志**：`M5: released ...` / `M5: video decode ... total = unpat + build + runners + decode ...` /
  `M5: audio decode ...`；可选 `--vae-ref` / `--audio-ref` 打 float PSNR / LSB / 音频 SNR；`decode_video`
  的 tile/pass 进度照旧。注意 `--vae-ref` 的参考是从 CUDA 参考 latent 解的，rt 梯子的 `x_out_48` 与它
  差 ~0.3 %，所以 M5 的这两个数是信息性的，M4 的 79.95 dB / 119.72 dB 仍是 VAE 单段验收。
  用现有完整梯子 `rt_ladder49_p3/x_out_48.npy` 解一次：**56.10 dB / 44.39 dB**；同一 latent 经
  `vae_m4_test` 和 `--vae-decode` 是逐位相同的，差别全在 denoise latent。这份完整梯子的解码产物在
  [`out/m5_ladder_decode/`](../out/m5_ladder_decode/)。
* **冒烟（2026-12-14，`--step 48 --nsteps 1 --vae-decode`）**：release 2.1 s；video total **42.1 s** =
  build 13.2 + runners 2.8 + decode **21.9**（stitch 1.9）+ write 0.3；audio **2.8 s**；三个产物完整。
  注意单步的 AdaLN precompute 是 1 slot（GEMM 形状与 49 slot 不同），所以这次 `x_out_48` 与全梯子的
  latent 略有差异；最终产物仍以全 49 步为准。
* **全 49 步**：命令见 [`REAL_INPUT.md`](REAL_INPUT.md) 的 M5 节（~43 min）；本轮没有重跑全梯子，
  denoise 全梯子已有 42m33s 的记录。`tools/mux_mp4.py` 用 ffmpeg 把 decode 目录封成 mp4。
* **一次性开销**：VAE 权重 build 是**一次** 13.2 s（3 卡共享，不是每卡各 build），runner init 3 卡并行
  2.8 s，audio runner 2.8 s；没有与 denoise 重叠（会与 6.5 GB/s 的权重 fetch 争资源）。

---

## 7. 本文用到的复现命令

```bash
# 整片（3 卡）+ 验收；参考见 §1（输出写到新目录，别覆盖 out/vae_m4）
cd rt && ./build/vae_m4_test <vae_dir> <x_out_48.npy> ../out/vae_m4_final 3 ../out/vae_ref

# P0-2 判据：同一二进制跑两次、逐位对比（脚本自建临时目录，默认跑完删；VAE_KEEP=1 保留）
rt/tools/vae_repeat_check.sh rt/build/vae_m4_test <vae_dir> <x_out_48.npy> 3

# §4 收尾后的 A/B 开关（默认值见 §4 表）
RT_FFN1_TOKEN=0 ./build/vae_m4_test ...      # 尾 pass 的 token 也关掉（验队列 flag 时必须）
VAE_PAD=pack ./build/vae_m4_test ...         # 旧的 qkv + pack 路径
VAE_ATTN=d128 ./build/vae_m4_test ...        # padded D128 attention（默认 D64）
VAE_NORM_VEC=0 ./build/vae_m4_test ...       # scalar-store norm（默认合并写）

# M5：49 步 + decode 一次跑完（~43 min；产出在 ../out/m5/decode_48/）
cd rt && ./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 49 --step 0 \
    --vae-decode --real-out ../out/m5
# 冒烟：只跑 step 48，但走同一段 loop-end + decode 路径
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 1 --step 48 \
    --vae-decode --real-out /tmp/m5_s48

# mp4（需要 PATH 里有 ffmpeg；--dry-run 只检查输入形状）
../.venv-xpu/bin/python tools/mux_mp4.py ../out/m5/decode_48

# 单卡（看单卡时延用；P0-2 已经不需要它了）
./build/vae_m4_test <vae_dir> <x_out_48.npy> /tmp/m4_1card 1

# 抖动回归（根因修复的敏感链；VAE_SKIP=0 全链干净说明不了问题）
VAE_SKIP=26 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 3
```

---

## 8. 风险 / 注意

* **参考重建是唯一的硬依赖**（45-60 min CPU）。在它回来之前，任何"看起来没变差"的说法都没有依据。
* **跑整片前先看二进制的 mtime**：§2 的坑就是拿 12-12 23:25 编的 `vae_m4_test` 去验 12-13 14:10 的修复。
  `ls -l build/vae_m4_test` 对 `ls -l src/l0.cpp src/gemm.h src/vae_run.cpp`，任何一个源新过二进制就先
  `make build/vae_m4_test`（一条命令 ~40 s）。
* **不要再用 `VAE_SKIP=0` 做抖动验收**：命中率随链长变化，全链干净是预期结果（SUSPECT 头部第 1 条）。
* **默认路径已切换**：D64 attention、pad 直写 plane、norm 合并写、w1 token 只在尾 pass；旧口径 A/B 用 §7 的
  四个开关。D64 与 pad 直写都验证过整片逐位相同。
* **验证队列 flag 时必须 `RT_FFN1_TOKEN=0`**：尾 pass 仍会用 token；要覆盖 w1 形状的重排路径就把它也关掉（§2）。
* **M5 的 `--vae-ref` 不是端到端验收**：`out/vae_ref` 是从 CUDA 参考 latent 解的；rt 梯子 `x_out_48` 与它
  差 ~0.32 %，所以 M5 的 PSNR/SNR 低于 M4 是 latent 差。denoise 精度看 REAL_INPUT，VAE 单段看 M4；
  同一 latent 经 M4 和 `--vae-decode` 解码逐位相同。
* `/tmp` 只剩 27 G，整片 npy 594 MB/次；P0 系列的输出统一放 `out/`，跑完清理 `/tmp/m4_*`。
  新验收要跑两次（~1.3 G），`vae_repeat_check.sh` 默认会自己删。
* 单卡跑两次要 ~3 min，别在 3 卡机器上并发跑（会互相踩显存/带宽，时间不可比）。
