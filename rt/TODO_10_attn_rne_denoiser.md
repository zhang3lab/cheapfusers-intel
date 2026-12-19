# TODO 10 — 去噪侧的 `attn_combine` 也切到 RNE

**一句话**：`attn_combine` 的 f32→bf16 O 写现在是**截断**（向零）；VAE 已经改成 RNE 了（`rne` 参数），
去噪侧还留着截断。把去噪侧也切到 RNE，让整条链路只有一个舍入口径。

前置：RESEARCH_vae_decode.md §15.3 第 3 条。VAE 的实测：截断 → O 平面系统性偏小 0.29%（最优补偿系数
1.00287），RNE 之后偏差消失（1.000062），attention 输出 rel 4.15e-3 → 2.96e-3。

> **状态（2026-12-14）：已完成，去噪侧已切 RNE。** 代码删除了 `split_combine` /
> `attn_combine` / `vae_combine_all` 的 `rne` 参数，`f2bf_o`/`vae_f2bf` 只剩 RNE；新 49 步基线
> `fixtures/h3/case-I2VA/rt_ladder49_p3_rne`（`rt_ladder49_p3_rne_m1` 是 A/B 中间量）。
> 全梯子严格 `--tol-v 0.04` 从 **49/49** 到 **48/49**（v step 2 = 4.192e-2），attention 层直接 A/B
> 明确更好；按用户 2026-12-14 的决定继续切 RNE。M0–M4 结果、哈希和验收对照见 §7。

---

## 0. 为什么值得做

1. **无偏**：截断的期望偏差是半个 bf16 ulp（~0.39%），它会沿着残差/bf16 通路累积。VAE 上这 0.3% 的偏
   在 36 层里值 0.44 dB（虽然那 0.44 dB 也被误差实现的噪声掩盖，但方向是确定的）。
2. **口径统一**：PyTorch 的 `.to(bfloat16)` 是 RNE。参考实现用 RNE、我们用截断，等于给自己造了一个
   "永远对不上参考"的系统差。REAL_INPUT.md 里那些"逐位对齐"的结论是在截断口径下得到的——
   换了 RNE 之后如果还是逐位，说明截断本来就没起作用（不可能）；大概率会看到少量 ULP 变化。
3. **少一个特例**：现在 `split_combine(..., rne)` 有两个口径，VAE 走 RNE、去噪走截断，读代码的人要
   查两处才知道。切齐之后 `rne` 参数可以直接删掉。

---

## 1. 现在的状态

| 位置 | 现状 |
|---|---|
| `kernels/pack.cl` 的 `f2bf_o(x, rne)` | 已经在，`rne=0` 走 `u >> 16`（截断），`rne=1` 走 RNE |
| `src/attn.cpp` `Attn::split_combine(..., pad_keys, bool rne = false)` | 默认 `false` |
| `src/vae_attn.cpp` | 显式传 `true` |
| `src/card.cpp:716/718/733`（去噪侧三个调用点） | 用默认值 → **截断** |
| `src/attn.h` 的 `Kernel kcombine_` | 来自 `pack_dg2.bin`（8 参数 ABI） |

所以这个 TODO 的代码改动只有一行（`card.cpp` 传 `true`，或者把默认改成 `true`），
**真正的工作量在回归**。

---

## 2. 影响面（先想清楚再动）

* 去噪侧每一层、每个 token 的 O 平面都会变大 ~0.29%（均值），逐元素是 ±半 ulp 的重新舍入。
* O 平面接下来是 `o_d2h_head` → 主机 staging → 下一层的 out-GEMM（cinfba, bf16），
  所以差异会以"bf16 最低位翻转"的形式传播，和现有 REAL_INPUT.md 里记的那类 1-ulp 翻转同量级。
* **会变的东西**：`x_out` / `v` / `a_v` 的逐位哈希、`tools/ladder_table.py` 和
  `tools/real_compare.py` 输出的 PASS 表、以及 REAL_INPUT.md / TODO_07 里"逐位"的表述。
* **不会变的东西**：确定性（同一个输入两次跑仍应逐位相同）、性能（RNE 是两个整数加法和一次移位，
  在 8 dword 的 store 前做，实测 VAE 侧无差异）。

---

## 3. 步骤

| 阶段 | 内容 | 验收 |
|---|---|---|
| M0 | **基线**：当前（截断）跑一遍 49 步梯子，把 `x_out`/`v`/`a_v` 存下来并记哈希（`tools/ladder_table.py`） | 得到一份可对比的基线 |
| M1 | 改代码：`card.cpp` 三处传 `true`（先不动默认值，便于 A/B）；跑一遍 49 步 | 跑通，且**同一进程内两次跑逐位相同** |
| M2 | 对比：(a) 与 PyTorch 参考的 relL2/逐位统计（`tools/real_compare.py`）；(b) 与 M0 基线的差异分布 | 与参考的误差**不增大**（理想是减小）；与基线的差异集中在 bf16 最低位 |
| M3 | 若 M2 达标：把 `split_combine` 的默认改成 `true`，删掉 `rne` 参数（VAE 也不用再传），更新 REAL_INPUT.md / TODO_07 / RESEARCH §15.3 的表述，重跑一次全量留新基线 | 文档里的"逐位"结论换到 RNE 口径，49/49 仍 PASS |
| M4（可选） | 单步 A/B：同一步、同一个输入，分别用截断/RNE 跑，量化"参考更靠近哪一个" | 给出一个数字，决定是否值得留在 RNE |

**估时**：M0-M2 半天（主要是梯子跑一遍的时间），M3 半天（文档 + 全量重跑）。M4 可跳过。

---

## 4. 验收

1. **确定性**：同一进程内两次跑同一批 token，`x_out` 逐位相同（现在的口径必须保住）。
2. **对齐参考**：`tools/real_compare.py` 的 relL2 相对 M0 不增大；49 步 PASS 数不减少。
3. **量级**：与 M0 的差异应只在 bf16 最低位（如果出现成片的 1e-3 量级差异，说明哪里接错了）。
4. **性能**：49 步的墙钟与 M0 持平（±1%）。
5. **文档**：REAL_INPUT.md 的 "49/49 逐位" 表述改成 RNE 口径并附新哈希；TODO_07 的 phasecode/pad 说明
   里凡是提到 combine 舍入的地方同步。

---

## 5. 风险

1. **"逐位"结论会失效**：REAL_INPUT.md 里 36/37/46 行那几处"anchors pinned bitwise / 49/49"是截断口径的产物。
   换成 RNE 后如果与参考不再逐位，需要判断是"RNE 更接近参考但仍有 ULP 差"还是"哪里接错了"——
   M2 的差异分布（是否集中在最低位）就是判据。
2. **A2A staging 的哈希**：`o_d2h_head` 之后如果有按字节比较的传输校验，也会跟着变。
3. **不要在同一个 commit 里同时改 RNE 和别的数值路径**（比如 VAE 的 1.00287 补偿还没删干净的话），
   否则梯子对不上时分不清是谁。
4. 如果 M2 显示"与参考的误差反而变大"，那就**保持截断**、把这条 TODO 关掉，并在 RESEARCH §15.3 里
   记一句"去噪侧暂不切，原因是…"——这同样是一个有效结论。

---

## 6. 涉及文件

* 代码：`kernels/pack.cl`（`f2bf_o`）、`src/attn.h`/`src/attn.cpp`（`split_combine` 的参数）、
  `src/card.cpp`（三个调用点）、`src/real_card.cpp`（文本 refiner 的第四个调用点）、
  `src/vae_attn.cpp`（去掉显式 `rne` 参数并更新 `vae_combine_all` 的参数下标）、`kernels/vae.cl`（`vae_f2bf` / `vae_combine_all`）。
* 文档：`REAL_INPUT.md`（逐位表述与哈希）、`TODO_07_attn_tile_dispatch.md`（combine 的舍入说明）、
  `RESEARCH_vae_decode.md` §15.3。
* 工具：`tools/ladder_table.py`、`tools/real_compare.py`。


---

## 7. 完成情况（2026-12-14）

**决定**：去噪侧已切 RNE（用户 2026-12-14 确认）。按 M2 的字面判据，全梯子 `real_compare.py --tol-v 0.04`
的 v 从 M0 的 49/49 变成 48/49（step 2 = 4.192e-2，M0 = 3.872e-2）；但同一 planes 的 attention 层 A/B
（§7.1）明确显示 RNE 更接近 fp64、截断的 1.00278 补偿系数消失，所以这是全梯子 bf16 累积噪声里的边际变化，
不是接错。若以后要严格按“PASS 数不减少”回退，旧截断梯子仍完整保留在 `rt_ladder49_p3`。

### 7.1 attention 层直接 A/B（M4）

- 同一 planes（`test/attn_ref.py`，S=2048，4 段，262,144 个 O 值），`build/den` prod kernel +
  `build/kernels/pack_dg2.bin`。
- **确定性**：RNE 同进程跑两遍，0 个值不同。
- **差异只在最低位**：截断 vs RNE 有 130,710 个值不同（49.86%），**全部是 bf16 编码 +1**（RNE 比截断大
  1 LSB），`-1`/其他位翻转 0 个；`max|diff| = 2.441e-4`。
- **对 fp64 参考**（blocks 0/1/4/16/31）：rms relL2 8.2498e-3 → **5.2862e-3**（−36%）；最优 O 补偿系数
  1.002779 → **0.999981**；单位范数比 0.997225 → **1.000016**；mean signed error 2.7487e-6 →
  **3.1427e-8**。
- 结论：接对了，RNE 无偏；截断的 ~0.3% 系统性偏小与本 TODO 前置的 VAE 实测一致。

### 7.2 全梯子 A/B（M1）

- 改动：`src/card.cpp` 三个调用点 + `src/real_card.cpp` 的文本 refiner 调用点（TODO 原文只列了前三个；
  refiner 是真实路径里的第四处 `split_combine`，不一起改 M1 的文本流会和 M3 不同；最终 M3 删除参数后
  它也自然是 RNE）。
- 中间量：`rt_ladder49_p3_rne_m1`（42.22 min = prelude 72.9 s + AdaLN 24.8 s + 49 步；步中位 48.4 s，
  min 48.3 / max 103.5，step 0 103.5 s）。M0 文档 42 min 33 s，差 −0.8%，在 ±1% 内。
- M1 vs M0 对 CUDA 参考（`analyze_rne.py`，49 步，median 是各自 49 步分布的中位数，paired median 是逐 step
  比值的中位数）：

| tensor | M0 median | M1 median | M1/M0 paired median | M1 closer | M0 max | M1 max |
|---|---:|---:|---:|---:|---:|---:|
| `v` | 1.245e-2 | 1.239e-2 | 1.0070 | 16/49 | 3.883e-2 | 4.192e-2 |
| `a_v` | 1.209e-2 | 1.202e-2 | 1.0139 | 21/49 | 2.509e-2 | 2.459e-2 |
| `x_out` | 1.085e-4 | 1.132e-4 | 1.0084 | 17/49 | 3.217e-3 | 3.227e-3 |
| `a_x_out` | 2.429e-4 | 2.594e-4 | 1.0139 | 21/49 | 2.628e-3 | 2.575e-3 |

- 与 M0 的差异（M1-M0 relL2 中位数）：`v` 1.121e-2、`a_v` 1.001e-2、`x_out` 9.913e-5、`a_x_out` 2.112e-4
  ——量级与上述 bf16 累积噪声一致。
- `tools/ladder_table.py`：`v` median 1.24e-2（max 4.19e-2）；`a_v` median 1.20e-2、47/49 inside 2e-2
  （M0 46/49）；`x_out` within `max(band, predicted)` 49/49；`a_x_out` 48/49；anchors 49/49、Euler 49/49。
- `tools/real_compare.py --tol-v 0.04`：M0 PASS 49/49（worst v 3.883e-2）；M1 **48/49**（worst v 4.192e-2，
  唯一 FAIL 是 v step 2）；`x_out`/`a_x_out`/anchors/Euler 其余判据全过。
- 隔离 refiner：临时把 `real_card.cpp` 改回截断、只跑 steps 0–2，step 2 v = 4.165e-2，仍 > 0.04；
  所以步 2 的带外不是 refiner 那一路引起的。

### 7.3 最终代码（M3）

- 删除 `src/attn.h`/`src/attn.cpp` 的 `rne` 参数（kernel arg 7）、`kernels/pack.cl` 的 `attn_combine` `rne`
  参数与 `f2bf_o` 分支、`kernels/vae.cl` 的 `vae_combine_all` `rne` 参数与 `vae_f2bf` 分支；
  `src/vae_attn.cpp` 的 head/plane stride 参数下标从 8–11 改成 7–10。`make kernels && make -j` 通过。
- VAE attention 回归：`build/vae_attn_prod_test 1797` 的 O 平面在改 ABI 前后 sha256 都是
  `509df6939308ef75f5c5c319aa7ed1b02971ba9889c7be9ac6af527f30718849`，逐位相同。
- 最终梯子 `rt_ladder49_p3_rne`：196 个 `v/a_v/x_out/a_x_out` `.npy` 与 M1 中间量**逐位相同**；manifest
  sha256 `6fbeb0f9d5877d5d183830c0a66ba977713648a13b11b0adec58eae6b5826f14`。代表哈希：`v_0`
  `9aae1b212fc7e85c0ca2351cec7fc9a72a889df6b74e175008b94ead812ccfd4`、`x_out_48`
  `5c57c392c8c7343e0638424f294f8dcaba8d08d0af1187bb2f8e1b7bf5de2a5b`、`a_v_0`
  `d896ddec32856518a5a60c482c073d47eb0350e44770c903a4cdaefdbebb9ad5`。M0 截断梯子的 manifest
  `5e3074c41e4a72400aeed90055e6c82cb948160d3d195cf3e61923bd40017dcd`（`v_0` `7c25c6cf…`）。
- 最终 M3 重跑比 M1 慢（57.13 min，步中位 74.0 s）：慢在 A2A `wait`（card0 从 4.3 ms/layer 涨到 ~190 ms/layer，
  step 12 之后稳定；各计算段 qkv 60.7 / attn 520.7 / ffn 129.1 ms/layer 与 M1 相同）。没有继续定位主机/卡调度
  层面的原因；性能判据用同一 RNE 算术的 M1：42.22 min 对 M0 42.55 min（−0.8%）。

### 7.4 验收对照

| 项 | 结果 |
|---|---|
| 确定性 | ✅ RNE combine 同进程两遍 0/262,144 不同；最终 M3 的 196 个文件与 M1 逐位相同；合成 P=1 vs P=3 仍逐位（22,020,096 个值） |
| 对齐参考 | ⚠️ 严格判据未满足：`--tol-v 0.04` 的 v 从 49/49 到 48/49；attention 层 rms relL2 −36%、补偿系数 1.002779→0.999981；按用户决定继续 RNE |
| 量级 | ✅ O 差异 49.86%，全部 bf16 +1 LSB，无其他位翻转 |
| 性能 | ✅ M1 42.22 min vs M0 42.55 min（−0.8%）；最终 M3 重跑有主机侧 wait 变慢，见 §7.3 |
| 文档 | ✅ REAL_INPUT.md / README.md / TODO_07 / RESEARCH §15.3 / 本文件已更新，新哈希已记录 |
