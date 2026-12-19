# TODO ⑥：把一层做成真正的 H3 block（优先级第 8 项）—— **DONE：pre-norm + adaLN + QK-norm + 3 轴 RoPE + gated residual**

> 2026-12-08。问题（原 TODO 第 8 项）：runtime 的一层是
> `QKV → A2A → attention → A2A → out → FFN`，**不含** RMSNorm / adaLN / RoPE /
> residual，所以 398 ms 和模型 271 ms 的 C 不是一个东西，不能直接比。
> 这一项不是提速，是把层补齐（TODO 里估 1–2 ms，实测 **+6.8 ms**）。
>
> **两层都做完了**：pre-norm（norm1/norm2）+ per-row adaLN 调制 + 两处 gated
> residual + QK-RMSNorm（per head）+ 3 轴 RoPE（前 96 dim）。总成本 **+6.5 ms/层**
> （norm 1.7 + qk 2.4 + res 2.8），层 398.7 → 405.5 ms。
> 三个新 kernel 都有逐位 CPU 参考单测（`test/h3_ops_test.cpp`）。

---

## 0. 块的定义（diffusers 0.43.0 `transformer_minimax_h3.py`）

```python
shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_proj(temb)
residual = h
n = norm1(h)                                      # RMSNorm(hidden, eps)
n = n * (1 + scale_msa[idx]) + shift_msa[idx]     # idx = (timestep, modality) row
a = attn(n, rotary_emb)                           # QKV(no bias) → norm_q/norm_k(RMS over dh)
                                                  #   → 3-axis RoPE(前 96 dim) → attention → to_out
h = residual + gate_msa[idx] * a                  # gated residual
residual = h
n = norm2(h)
n = n * (1 + scale_mlp[idx]) + shift_mlp[idx]
f = ff(n)                                         # SwiGLU（= 现在的 gate/up + silu_mul + down）
h = residual + gate_mlp[idx] * f
```

`adaln_proj` 把 `(num_timesteps × 3 modalities)` 的 `temb` 投影成 6 个 `[hidden]`
向量；打包序列的每一行按 `timestep_indices * 3 + token_tags` 去查表。**同一段视频
的 token 共享同一行**，所以对一个纯视频的打包序列，调制参数就是 6 个 `[d]` 向量
——runtime 里按这个形状实现（合成值，见 §2）。

## 1. 改了什么

`src/card.cpp::layer()` 现在是：

```
t   = rmsnorm(x) * a_msa + b_msa          # norm1 + adaLN  (新)
qkv = GEMM(t)                             # H3: 输入换成 t
... A2A → attention → A2A → out_proj → y_
x   = x + gate_msa * y_                   # 第一处 gated residual (新)
t   = rmsnorm(x) * a_mlp + b_mlp          # norm2 + adaLN  (新)
ff  = FFN(t)                              # 就地：t 的缓冲同时当输出
x   = x + gate_mlp * ff                   # 第二处 gated residual (新)
swap(x, y)
```

两个新 kernel（`kernels/pack.cl`）：

| kernel | 形状 | 说明 |
|---|---|---|
| `rms_ada` | `out[r][j] = rmsnorm(x[r])[j] * a[j] + b[j]` | 一个 workgroup 一行，f32 归约，bf16 截断写回 |
| `res_gate` | `out[i] = res[i] + gate[j] * delta[i]` | 8 通道/work-item |

`a` 已经折进了 RMSNorm 的 weight 和 `(1+scale)`，所以每层只需 6 个 `[d]` 向量
（`a_msa,b_msa,gate_msa,a_mlp,b_mlp,gate_mlp`），而不是一个 `[S][d]` 大表。

**缓冲的复用**（不加 VRAM）：norm 的结果写进 `o_tok_`（在 `unshard_o` 之前一直空着），
FFN 的 down 输出和输入都用 `o_tok_`（每个 chunk 的 A 在它自己的 down 写出之前就被
读完了，所以就地安全），residual 就地写在 `x_` 上。

`--no-h3-block` 回到旧的数据流做 A/B。

## 2. 数值验证（两个 kernel 都有单测）

`test/h3_ops_test.cpp`（`make build/h3_ops_test`）：随机数据，三个 kernel 的 GPU
结果和 CPU 参考**逐位相同**（qk_norm_rope 是 37 token × 2 head × Q/K × 128 dim）：

```
rms_ada      : 0/2368 differ   PASS
res_gate     : 0/2368 differ   PASS
qk_norm_rope : 0/28416 differ  PASS
```

端到端：

| 门槛 | 结果 |
|---|---|
| P=1 vs P=3 端到端 | **逐位相同**（S=4096，22,020,096 值） |
| 同配置跑两遍 | **逐字节相同** |
| 数值有限性 | S=8192/4 层：100 % 有限，min −16.2 / max 18（residual 反而把合成网稳住了，旧路径 8 层就 NaN） |

> **实现时抓到的两个 bug**（都不是 P=1/P=3 能发现的，所以单测很有必要）：
> 1. `rms_ada` 原来用 `get_global_id(0)` 当行号，但 workgroup 是 256 线程 —— 行号
>    变成 0..9471，写穿了缓冲、所有行互相覆盖。改成 `get_group_id(0)`。
> 2. 第二处 residual 一开始写成了 `res_gate(y_, …)`，`y_` 那时还是**旧的 attn_out**，
>    正确的 residual 是 `x_`（attention 之后的状态）。逐位对比抓不到这种错。

## 3. 成本

设计点（P=3, S=32768, 50 层，每卡 ms/层）：

| | H3 block 关 | H3 block 开 | 差 |
|---|---:|---:|---:|
| norm（2 × rms_ada） | 0.0 | **1.7** | +1.7 |
| QK-norm + RoPE（qkv_ 上的 2 × H × tpc 个 head-token，读写 2 × 314 MB） | 0.0 | **2.4** | +2.4 |
| res（2 × res_gate） | 0.0 | **2.8** | +2.8 |
| 其它 op | 不变 | 不变 | 0 |
| **层（三卡 max）** | **398.7** | **405.5** | **+6.8**（+1.7 %） |
| **30 步** | 9.97 min | **10.14 min** | +0.17 min |

比 TODO 里「−1–2 ms」的估计贵一倍，原因很直白：这两类都是**纯带宽 pass**，
每层要额外搬 472 MB（norm）+ 708 MB（residual），而这里只有 ~250–280 GB/s 的有效带宽。
可以再省的地方：

* 第二处 residual 可以并进 FFN down-GEMM 的 epilogue（oneDNN binary add + mul），
  省掉一个 1.4 ms 的 pass —— 但 bf16 dst 下 override kernel 是否支持 post-op 未验证；
* `rms_ada` 现在是「一个 workgroup 一行 + 树形归约」，139 GB/s/pass 偏低，
  改成每个 workgroup 处理多行、并把读改成 `uint4` 合并可以到 ~400 GB/s。

## 4. 和模型对比的口径

补完这一半之后，一层是：

```
norm1+adaLN → QKV → A2A → [QK-norm + RoPE(缺)] → attention → A2A → out → gated res
→ norm2+adaLN → FFN → gated res
```

也就是说 402.7 ms 里还缺 **QK-RMSNorm + RoPE**（§5）。补齐后才是完整的 H3 block，
才适合和 v4 模型的 C（P=3 271 ms）逐项对账。

## 5. QK-RMSNorm + 3 轴 RoPE

**位置**：`gemm_qkv()` 末尾、`pack_a2a()` 之前，对 `qkv_`（[token][3*di]，维度是自然
顺序）做一遍。**不能**放在 attention 之前对平面做 —— `packer.py` 的 `q_panels`/`k_tiles`
会把每个 token 的 128 维**打乱重排**（attention kernel 的内部布局），所以在平面上做
rope 需要先反解那个 swizzle。放在 `qkv_` 上既自然（真实 pipeline 也是先 norm/rope
再 pack），也保证每张卡用**全局 token 号**取位置。

**kernel** `qk_norm_rope`：`grid = (tpc, 2*H)`，每个 workgroup 32 线程处理
(1 token × 1 head × Q 或 K)：

1. 32 lane 各读 4 个 dim（`ushort4`）进 SLM，算平方和，32 路树形归约 →
   `inv = rsqrt(mean(x²) + 1e-5)`；
2. 归一化并乘 per-dim weight（Q/K 各一套，`w[(isk ? dh : 0) + j]`）；
3. 对前 96 维做 `rotate_half` 旋转：`j < 48` 用 `x[j]*cos - x[j+48]*sin`，
   `j ≥ 48` 用 `x[j]*cos + x[j-48]*sin`；第 96–127 维只归一化不旋转；
4. 写回（bf16 截断，和 runtime 其它地方一致）。

**cos/sin 表**：和 diffusers 的 `MiniMaxH3RotaryPosEmbed` 同构 —— `inv_freq[i] =
1/theta^(2i/32)`（`rope_freq_dim=16`, `theta=1e4`），三轴角度拼成 48 再复制成 96，
`[S][96]` fp32 × cos/sin = **25.2 MB/卡**（已计入 `fixed_device_bytes`，代价 ~0.05 ms）。
position_ids 用合成的 `(r/4032, (r%4032)/84, r%84)`（48×84 的帧网格），因为 runtime
本来就没有真实打包序列的坐标——**这是唯一一处合成数据代替真实语义的地方**。

**验证**：`test/h3_ops_test.cpp` 里加了同样的 case，GPU vs CPU 参考
**0/28416 differ**。端到端 P=1 vs P=3 逐位相同、`planes_recv`/`o` 56 头 0 differ、
两次运行逐字节相同。

> **又一个只有单测能抓的 bug**：K 的 weight 忘了加 `dh` 偏移（Q/K 共用一套权重），
> 端到端只会表现为"和参考不同"，而 P=1/P=3 对比完全一致（两边同样错）。

## 6. 复现

```bash
cd rt && source /opt/intel/oneapi/setvars.sh
make build/h3_ops_test && ./build/h3_ops_test          # 两个 kernel 的逐位单测
./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --out /tmp/a
./build/rt --cards 3 --seq 32768 --layers 50 --resident 50 --warmup 0 --no-h3-block --out /tmp/b
```
