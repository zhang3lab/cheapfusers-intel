# TODO 14 — 预计算 cinfba 权重 / AdaLN 包（2026-12-18）

**问题**：冷启动每次都要做 26.9 GiB 权重 reservoir 的 exponent scan + encode，
以及 26 GiB AdaLN 权重的 precompute。与其继续优化冷读，不如允许把这两步的
结果保存成包：提供包就直接读，没提供就现场算。

**状态**：已实现并验证（2 步、部分包、完整 97-slot AdaLN 包、schedule
mismatch）。默认行为（不提供包）不变。

> **2026-12-25 更新（TODO_19）**：新包格式为 v2（magic `CINFBAW2` /
> `CINFBAA2`），header 增加 variant、composition、共享 `model_tag` 和每包
> `generation_tag`，并在旁边写 `<pkg>.manifest.json`。`--model-variant` 解决
> FL2VA/Ref2VA 同 metadata 签名碰撞；**v1 包格式已退役**，v1 magic 会被明确
> 拒绝，FL2VA 的 active 包已按 v2 重新生成（新 tag 见 TODO_19 §8.4）。详见
> [`TODO_19_package_generation_tags.md`](TODO_19_package_generation_tags.md)。
> **2026-12-25 wait 调查**：当时 card3 的 PCIe 上游只训练到 x1 Gen3
> （~0.7 GB/s vs 其他三卡 ~10 GB/s），4-card 运行的 A2A barrier wait 主要是
> 等 card3；旧 19.2 s 与快卡临界路径一致。**04:07 复查已恢复**：root port
> 回到 x16 Gen3，copy_bench card3 9.71/10.76 GB/s，4-card T2VA 1-step
> 19.2 s、Ref2VA 1-step 38.6 s。详见
> [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)。

## 1. CLI / 行为

新增：

```
--weight-pkg PATH       # 读预计算 cinfba scheme-B 权重 reservoir
--adaln-pkg PATH        # 读预计算 cinfba-12 AdaLN cache
--dump-weight-pkg PATH  # 生成权重包（在 reservoir 建好之后）
--dump-adaln-pkg PATH   # 生成 AdaLN 包（在 cinfba compress/GPU encode 之后）
--model-variant auto|fl2va|ref2va  # v2: 解析/校验 checkpoint partition（TODO_19）
--pkg-info PATH         # v2: 不加载 checkpoint，查看 header/manifest 身份
```

- 提供 `--weight-pkg`：跳过 `scan_hrep` 和 `real_reservoir`，把包 mmap 成只读
  reservoir；`hrep`、geometry、`weight_scale`、模型 metadata 签名、resident
  都来自/校验于包。
- 提供 `--adaln-pkg`：跳过 `real_precompute_adaln` / host encode / GPU encode，
  直接装载 `pre.rec/side/hrow/ts`；校验 `d/layers/slots/ts`、模型签名、数据大小。
- 没提供包：完全走原来的现场计算路径（默认 GPU decode + host cinfba encode）。
- `--dump-weight-pkg`/`--dump-adaln-pkg` 生成包。配合
  `RT_ADALN_DUMP_ONLY=1` 可在 AdaLN 阶段后退出（产生完整 schedule 的 AdaLN 包
  时不需要跑任何 denoise step）。
- AdaLN 包必须含本次 run 的 timesteps；包里的 ts 是超集时可用（每个 run 的
  timestep 都要在包里）。包里的 AdaLN 数值是生成时的 schedule 数值：用full
  97-slot 包跑 2 步，step 0/1 会匹配 full 49-step baseline，而不是 3-slot
  2-step baseline（见 §4）。这是“包是数值来源”的预期行为；要匹配某个 schedule，
  就在那个 schedule 下生成包。

## 2. 包格式

两个文件都是 4096 B header + 数据；little-endian，magic/version 校验。当前只有
v2（magic `CINFBAW2` / `CINFBAA2`，见 TODO_19）；下面几何字段沿用 v1 的描述，
v2 额外包含 `PkgIdentity`，并对 checkpoint 签名/模型变体做更严格校验。v1
magic 会被明确拒绝，不再有兼容读取路径。

**权重包**（`pkg_t2va_w.cinfba`）：

- header: `CINFBAW2`, version=2, header_bytes, `d`, `layers`, `resident`,
  `hrep[5]`, `weight_scale`, `w_qkv/w_out/w_ff/w_down/w_adaln/w_layer/w_total`,
  `data_bytes`, `PkgIdentity`（含 variant/composition/model_sig/model_tag/
  generation_tag/payload_sha256）.
- 数据：`resident * w_layer` 字节的 cinfba scheme-B reservoir。
- 加载使用 `mmap(PROT_READ, MAP_SHARED)` 直接作为 `Reservoir.host`（`Buf` 新增
  `MAP` kind，析构 `munmap`），不拷贝到 26.9 GiB 匿名内存；文件页是 clean page
  cache，可回收。

**AdaLN 包**（`pkg_t2va_a.cinfba` / `pkg_t2va_a49.cinfba`）：

- header: `CINFBAA2`, version=2, `d`, `layers`, `slots`, `nesc`, `ts_count`,
  `rec_words/side_words/hrow_bytes`, `rec/side/hrow/ts` offsets, `PkgIdentity`.
- 数据：cinfba-12 `rec`（3×u32/8 values）、`side`（4×u32/escape）、`hrow`
  （1 B/row）、`ts`（f32/slot）。
- 加载读进 `RealAdaLN` 的 `rec/side/hrow/ts`，`cinfba=true`、`tab` 为空；
  `pre.find()` 和现有 host/GPU decode 路径不变。

**模型签名**：`RealWeights::model_signature()` 对 checkpoint 的 shard basename/
size、所有 tensor 的 name/dtype/shape/nbytes，以及 variant 做 FNV-1a。它绑定
的是 checkpoint 的 metadata，不是 61 GiB 权重内容的哈希；换权重（即使
shape/shard size 相同）需要重新生成包。包几何、H、weight_scale、resident 也逐一
校验。

## 3. 实现位置

- `rt/src/real_pkg.cpp`：两个包的 header/format、dump/load、`model_signature`。
- `rt/src/l0.h`/`l0.cpp`：`Buf` 的 `MAP` kind + `adopt_map`。
- `rt/src/real_main.cpp`：`--weight-pkg`/`--adaln-pkg` 分支；包 load 时跳过
  scan/reservoir/precompute；`--dump-*`；`scan_hrep` 的 `skip_adaln`。
- `rt/src/real.cpp`/`real.h`：`scan_hrep(..., skip_adaln)`、包 API 声明。
- `rt/src/main.cpp`/`rt.h`：CLI/Config 字段。
- `rt/Makefile`：加入 `real_pkg.cpp`。

## 4. 测量/验证

2-step T2VA，P=4，`--resident 50 --blocks 50`。包的生成用默认 GPU decode +
host cinfba encode：

| 项 | 结果 |
|---|---:|
| 权重包（50 layers） | 26.92 GiB；写包 48.5 s |
| 3-slot AdaLN 包 | 21 MiB；AdaLN encode 0.04 s |
| 97-slot AdaLN 包 | 674 MiB；precompute 24.3 s + package 0.4 s（带权重包，无 scan/reservoir） |
| 2-step 默认（无包）总进程 | 118.8 s |
| 2-step 两个包（3-slot AdaLN） | **80.1 s**（prelude 23.5 + step0 35.4 + step1 19.2） |
| 2-step 仅权重包 | 84.7 s（其中 AdaLN precompute 20.4 s） |
| 2-step 仅 AdaLN 包 | 180.0 s（现场 scan + reservoir；step0 84.7 s） |
| 2-step 权重包 + 97-slot AdaLN 包 | 67.3 s（最终 binary 热页缓存时 64.0 s；step0 23.2 s） |

- 所有 2-step 包的 8 个输出数组都与基线逐位相同。3-slot 包匹配 2-step 基线；
  97-slot 包匹配 full 49-step 基线的 step 0/1（`|v|` 1.3456/1.1484）。
- 2-step 两个包（3-slot）的 `step0` 35.4 s、`step1` 19.2 s；权重包文件页冷时
  首步有 page fault，页缓存热后 `step0` 23.2 s。节省来自跳过 scan（17–45 s）、
  reservoir encode（26–32 s）和 AdaLN precompute（20–24 s）；text prelude 仍在。
- schedule mismatch 测试：用 3-slot 包跑 5 步，`--real-out /tmp/pkg_mismatch`，
  exit 2，`FATAL: AdaLN package: schedule mismatch: timestep 0.00353354216 not in ...`。
- 仅权重包时 AdaLN 现场 precompute 20.4 s；仅 AdaLN 包时 `scan_hrep` 跳过
  adaln type（log `adaln [0,0]->H=56`），权重 H 只算 4 类。
- 不提供包时路径完全不变（`RT_ADALN_GPU_DECODE` 默认、host encode、输出 bitwise）。

## 5. 复现

生成（一次）：

```bash
cd rt
# full 97-slot AdaLN 包，带 weight 包（不重复 scan/reservoir）
RT_ADALN_DUMP_ONLY=1 ./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 49 --step 0 \
  --weight-pkg ../out/pkg_t2va_w.cinfba \
  --dump-adaln-pkg ../out/pkg_t2va_a49.cinfba
```

首次生成 weight 包（同时生成 2-step AdaLN 包）：

```bash
RT_ADALN_DUMP_ONLY=1 ./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 \
  --dump-weight-pkg ../out/pkg_t2va_w.cinfba \
  --dump-adaln-pkg ../out/pkg_t2va_a.cinfba
```

消费：

```bash
./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 --rollout \
  --weight-pkg ../out/pkg_t2va_w.cinfba \
  --adaln-pkg ../out/pkg_t2va_a49.cinfba \
  --real-out /tmp/pkg_run
```

日志：[`../research/precomputed_packages/`](../research/precomputed_packages/)。
测试包：`out/pkg_t2va_w.cinfba`（26.92 GiB）、`out/pkg_t2va_a.cinfba`（3-slot）、
`out/pkg_t2va_a49.cinfba`（97-slot）。

## 6. 备注

- 权重包是只读 `mmap`；不占 26.9 GiB 匿名内存，也不需要在加载时拷贝。首步仍会
  按 miss window 读取包文件页；页缓存状态决定首步 23–35 s。当前没有自动 prefault
  （已删除之前的 `RT_RESERVOIR_PREFAULT` 实验；对包 mapping 的 prefault 反而
  变慢）。
- 包不是“必须提供”的依赖；没有包时不用改命令。生成后可以长期复用，只要
  checkpoint 的 metadata/内容没变。
- 完整 49-step 的包消费 run 没有重跑；97-slot 包用 2-step 子集验证了 step 0/1
  与 full 基线逐位，且包的 schedule 校验/回退行为已覆盖。


## 7. 稳态 19.2 s 的拆解（package run，step 1）

`real_main` 现在每步多打一行 `host split`。97-slot 包、2-step 的 step 1
（19.2 s）拆解：

| 阶段 | 秒 | 占 step |
|---|---:|---:|
| `layers`（50 层，含 prefetch） | **18.68** | 97.3% |
| 其中 per-layer compute（card0 323.7 ms×50） | 16.18 | 84.3% |
| 其中 weight fetch（53.0 ms×50；stage-wait 仅 2.3 ms/层） | 2.65 | 13.8% |
| `heads`（4 卡输出头） | 0.28 | 1.5% |
| step setup（case 0.035 + tables 0.075 + begin 0.028 + pack 0.014 + normout_tab 0.002） | 0.154 | 0.8% |
| `tail`（四卡读出/拼装、Euler/schedule、写 npy、anchor 检查） | 0.07 | 0.4% |

`layers` 18.68 ≈ compute 16.18 + fetch 2.65（重叠约 0.15 s）。

Per-layer compute 的 50 层合计：

| 层内阶段 | s | 占 19.2 |
|---|---:|---:|
| attention | 7.45 | 38.8% |
| FFN | 3.06 | 15.9% |
| QKV GEMM | 1.42 | 7.4% |
| QKV A2A h2d | 1.27 | 6.6% |
| QKV A2A d2h | 1.16 | 6.0% |
| O A2A h2d | 0.59 | 3.0% |
| out projection | 0.49 | 2.5% |
| A2A waits（main wait + O wait） | 0.40 | 2.1% |
| pack | 0.16 | 0.8% |
| norm/res/ada/qk/o-d2h | ~0.16 | 0.8% |
| **weight fetch** | **2.65** | **13.8%** |

- step 0（同一 run）是 **23.1 s**：多出的主要是 `pack +2.978 s`（首步输入
  pack/upload；稳态 0.014 s）、`heads 0.99 s`（稳态 0.28 s）、`layers 18.98 s`
  （稳态 18.68 s）。包文件页冷时 step0 还会因为 page fault 到 35.4 s。
- 5 步默认 run 的稳态 19.1 s 与这个 step 的层内构成相同；它的 fetch 计数器
  （719.9 ms/层，stage-wait 669.5）比 package run（53.0 ms/层）高，是因为
  anonymous reservoir 的 producer 等待计入了 fetch，不能当作额外 wall time。
  稳态 step 由 attention 7.45 s、FFN 3.06 s 和权重 fetch/copy 主导。
- **225 W 功率墙（xpu-smi 四卡均显示 Pwr Cap 225W）**：同一 package run 的 step 1
  仍为 **19.2 s**（card0 323.6 ms/层，attention 149.0、FFN 61.4、fetch 52.9
  ms/层，heads 0.28、setup 0.155、tail 0.05 s），与未加此功率墙的 19.2 s 在噪声
  内一致，输出逐位不变；225 W 对这个稳态 step 不是限制因素。step 0 为 23.2 s
  （pack 2.992、heads 1.02、layers 18.97 s）。
