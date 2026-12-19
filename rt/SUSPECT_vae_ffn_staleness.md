# 怀疑范围：VAE FFN 的「读侧旧副本」（2026-12-13）

> ## ✅ 已解决（2026-12-13）：确实是「读到了旧副本」—— 但不是 `norm` 的，是 oneDNN 自己重排出来的那份
>
> 绕了三圈，最终答案的**方向**和本文 S1 一样：GEMM 真的读了一份还没写完的 A 的副本。
> 只是那份副本不是我们的 `norm`，而是 `jit:xe_hp:gemm`（= `xe_hp_systolic`）为这个大形状
> **每次调用都先重排出来的 packed 面板**。pack kernel 与紧接其后的 GEMM 之间没有任何屏障
> 或事件，这个依赖只有在 command list 真的 in-order 时才成立 —— 而 `src/l0.cpp` 建队列时
> 没带 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`，oneDNN 的 `stream_impl_t::init_flags()` 又把
> 「应用传进来的 list」无条件标成 in_order（它自己的注释写着：ze API 查不出来）。
>
> **修复是一行**：`src/l0.cpp` 的 `qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;`。
> 效果：出问题的形状 399/400 → **0/400**；VAE 的 6-op 链 11/36 → **0/60**，而且此时
> GEMM **没有**钉 token。上游 issue 稿（含 180 行可复现程序）：
> `lossless_gemm_a750/docs/ISSUE_onednn_immediate_list_race.md`。
>
> 另外保留的 gemmstone token（`src/gemm.cpp` 的 `run_plain(..., const char *token)` +
> `src/vae_run.cpp` 的 `tok_ff1()`）现在**是性能选择**而不是修复：gate+up 单发
> 2.42 → 1.78 ms（1.36×），顺带让这一发不重排、天然免疫。
> `RT_FFN1_TOKEN=0` 可关掉做 A/B。
>
> 复现工具：`lossless_gemm_a750/probe/fp16_det/`（`ge_race2` / `ge_race3` +
> `repro_onednn_immediate_list_race`）。
>
> **为什么本文三轮都排不掉它（方法学，最值得记住的部分）：**
>
> 1. **E1 的负结果没有统计功效。** 命中率 0.5–3 %，24 次全对在概率上是
>    0.97²⁴ ≈ 48 %（1 % 时为 79 %）—— 「24/24 逐位相同」是**预期**结果，不是反证。
> 2. **`gemm_det_test` / `plain_gemm_race` 的 A 生产者每次从同一份源重新转换**，陈旧读
>    读回来的字节和新内容一模一样 —— `plain_gemm_race.cpp` 的头注释自己就写了这条局限。
> 3. **最关键的一条：「两个读者一致」「`norm` 的哈希没错」都不能排除"副本没写完"。**
>    E7/E8/E10 哈希的是 `norm`，而 GEMM 读的是它的重排副本；两个读者一致只说明
>    "那一刻内存里就是这个值"。要看见它必须问：GEMM 的输入里有没有一份**刚被别的
>    kernel 写过、就摆在它前面的中间缓冲**？只看用户缓冲永远看不出来。
> 4. 触发条件是**形状**而不是 dtype：m·n 越过 oneDNN 8 MiB 的 no-copy 阈值 ⇒ 走重排路径。
>    f16 dst 4/400、无 bias 2/400、f32 dst 12/400 都抖；N ≤ 3072 的其余形状 400 发全清。
>    缓存屏障无效（3/400、2/400）—— 缺的那道依赖在 oneDNN 内部，在我们最后一次 append 之后。

这份文档只做一件事：把 `RESEARCH_vae_decode.md` §16.8 → §16.9.10 的排查结果**按"已排除 / 还在怀疑"
两栏摊开**，每条怀疑都写清"为什么还活着、怎么证死、成本多少"。结论性叙述看 RESEARCH，动手请看这里。

复现工具、最小链、全部开关见 §5。

---

## 0. 一句话现状

**（已过时，保留作记录）** `ff1 = w1 · norm + b1` 这个 oneDNN GEMM 偶尔会**把 `norm` 的旧内容读进寄存器**：
输入逐位相同（下发那一刻哈希过）、算术确定（背靠背两次逐位相同）、两个读者一致（不是观测假象），
但它写出来的值就是不同。**已确定**：错在 GEMM 的读侧、不是整行替换；**怀疑（S1，未证）**：具体是
n 侧（B 面板）的 load，粒度比 cache sector 更细（≈每行 1-2 个元素）。概率 ~5-17 %/block。

**现在的答案**：输入确实逐位相同、两个读者也确实一致 —— 但「背靠背两次逐位相同」是错的
（那是本文 E1 的统计功效不足造成的误判）。真相是 GEMM 自己在这条形状上不确定，
与读侧缓存无关。见文首框。

影响面：修复前整片两次解码 PSNR 81.3 dB / 1 LSB（§16.8.3）。**2026-12-13 晚复测：修复 + 重编后整片
5/5 逐位相同**（RESEARCH §16.10）—— 此前那次"差 1 LSB"是拿 12-12 23:25 编的旧二进制跑的，
它比本文的修复早半天。

---

## 1. 已排除（每条都有实验，不是推理）

| # | 假设 | 怎么排除的 | 关键数字 |
|---|---|---|---|
| E1 | GEMM 原子归约 / split-K | 策略 dump：6 个 VAE 形状全部 `kParallel=0`；同一份 A 连跑两次写两个 dst | 24/24 次逐位相同，0/29,884,160 个 f16 不同 **← 已被推翻：这条负结果没有功效。命中率 0.5–3 %，24 发全对本来就是 48–79 % 的期望。真实的 `kParallel` 不是 0，见 §6/§7：400 发里 4 发不同（f16 dst）、12 发不同（f32 dst）** |
| E2 | 生产者没跑完（fence 早返） | 每个 kernel 后 host 睡眠 0/0.2/2 ms | 事件 3→2→1（12×4），2 ms 窗口不可能"没跑完" |
| E3 | 换写入引擎能解决 | A 换成 blitter D2D 拷贝 / compute kernel 拷到全新缓冲 | 症状一样（拷贝本身也在读 `norm`） |
| E4 | 缺同步（barrier / wait） | `dev_barrier`+`submit_wait`、`zeCommandListAppendMemoryRangesBarrier`（A/C 区间） | 7→5→4（12×4），方向对、统计不足以定论，但**加同步到极致（A 逐 block 哈希）事件照样发生** |
| E5 | `norm` 一 block 被写两次是触发条件 | 把 stage-0 输出拆到独立 `normq` | baseline 6/8/13 vs split 1/3/43 ⇒ 排除该具体机制 |
| E6 | norm kernel 实现有 bug（归约/barrier/写粒度） | 三个变体：串行无 SLM、16 B 合并写（逐位等价）、原版 | 14/135、5/135、12/135，全都抖 |
| E7 | `norm` 自己的内容不对 | 同时哈希 `norm` 和 `ff1` | `ff1` 报 18 次差异，`norm` **0 次** |
| E8 | 观测假象（D2H 读到没落盘的写） | 命中时用 compute kernel 拷一份再 D2H，两个读者对比 | **17/17 一致**，都不等于基线 |
| E9 | GEMM 读到的是"重写前"整行（stage-0 norm1） | `VAE_DBG_KEEP_A1` 留住 stage-0 内容，整行前向重算 | `rms(A_stage0-got)` 4-8e-2 vs `rms(A_now-got)` 3-5e-3，**差 10-20 倍** |
| E10 | 输入（W/bias）被改写 | 命中时哈希 W=`w1[b]`(64 MB)、bias=`b1[b]`(32 KB) | 与迭代 0 逐位相同 |
| E11 | 把链拆到 2 个 dispatch 还能复现 | `VAE_SKIP=443`（h 无人写） | 0/135 —— 且这是**预测中的**负对照（旧副本 == 新值，不可见） |

**E11 值得单独强调**：它是这套证据里唯一的"预测后被验证"的负结果，说明"差异来自旧副本"这个模型
是自洽的，不是事后编的。

---

## 2. 还在怀疑的（按概率排序）

> **已关闭（2026-12-13），但方向和 S1 一致。** 有「旧副本」，只是它不在
> `norm` 上：`xe_hp_systolic` 每次调用都先把 A/B 重排进 scratchpad，pack kernel 与 GEMM
> 之间没有屏障，队列又不是 in-order，于是 GEMM 读了没写完的那份面板。
> S1 的具体猜测（n 侧 B 面板、L1-only、粒度 1-2 元素）不对；S2（我们的 store 没落盘）也不对。
> 两个位置的内存区间屏障无效（3/400、2/400），恰好证明缺的依赖不在"我们的 kernel → GEMM"
> 这一段，而在 oneDNN 内部。下面的内容保留作历史记录。

### S1（最可能）n 侧 B 面板的 load 命中了旧 cache line

* **为什么还活着**：错误由 A 的**行**筛出来（4 个连续行、4 对齐），在 C 的**列**方向是一段连续、
  256 对齐、**宽度可变**（240…12514 列）的区间；而 gemm 的轴是 `m=16384 (=w1 的 N)` /
  `n=1824 (=我们的行)`，所以"按 A 行筛 + 按 workgroup 分批"正好是 **n 侧（B）面板的装载**；
  A 在"下发那一刻"逐位正确、fence 早已返回 ⇒ 只能是 load 侧的 cache 视角。
* **怎么证死**：给 f16/f32 matmul 写一个 cinfba kernel-override token，把 **n 侧操作数的 caching
  改成 L2-only**（绕过 L1）；或者临时把 B 面板的 load 换成 `.cv`/`.cg`。干净 ⇒ S1 成立。
* **成本**：写 token 半天；跑 3×15×3 = 2 分钟。
* **现状**：未做（这是最高优先级的一条）。

### S2 写侧：`norm` 的 store 进了 L1 而没及时失效/落盘

* **为什么还活着**：§16.9.9 的 A 哈希是 **host D2H**（走 blitter），它看到的是 L2/内存视角；
  如果 store 还在 L1（写回），host 看到的是"已经对了"（因为 12 次哈希完全一致），而 GEMM 的 load
  在另一个 EU 上可能命中旧 line。E4 的"区间屏障"没治好也说明**屏障不一定带 L1 invalidate**。
* **怎么证死**：把 `norm` 的写改成 **`.wt`/L2-only**（ocl 里没有直接写法，可以 `intel_...` 扩展或用
  一条 `atomic_work_item_fence` 试），或者把 norm 改成"写两次同一值"（第二次写强制走一遍流水）。
* **成本**：改 kernel + 重编 zebin，半小时。
* **注意**：S1 和 S2 是同一枚硬币的两面，做 S1 的 token 实验时顺手把 norm store 的策略也看一下，
  哪边改完干净就是哪边。

### S3 驱动/硬件：两个 command list 之间的 RAW 不保证（已知同类问题的第三种表现）

* **为什么还活着**：README 已经记录了同一驱动的两个更严重的表现（copy vs kernel 不排序、两个
  dispatch 不排序）。"极少数 sector 的旧读"是同一族缺陷的第三档，只是**没有 host 侧手段能修**。
* **怎么证死**：把 GEMM 和我们的 kernel 放到**同一条 command list**（RESEARCH §16.8.4 (b)）。
  干净 ⇒ S3 成立（但也说明只能靠换 list 结构来规避）。
* **成本**：中（要绕过 oneDNN 的 imm list 用法）。
* **现状**：未做；优先级低于 S1/S2，因为即使成立也没有便宜的修法。

### S4 真实权重下的数据依赖（解释"随机权重从不复现"）

* **为什么还活着**：独立最小链用**随机权重 0/800+**，换**真实权重 1/592**；真实 `h` 也没让它变多。
  可能是真实 w1 的数值分布让"1-2 个 A 元素变旧"的影响更容易越过 f16 输出阈值（幅度/抵消）。
* **怎么证死**：这条不是"故障机理"而是"为什么只有真实数据能触发"，**优先度低**：它与 S1/S2 不冲突，
  修好 S1/S2 后如果独立链还能复现，再回头看它。
* **现状**：独立链（`vae_ffn_race`）稀有 ~0.2 %/轮，比 Runner 低 ~150 倍，剩下的差异未定位。

### S5 反解所需的正交性（方法学限制，不是怀疑）

`d[c] = Σₖ dA[k]·W[k][c]` 的反解在真实 w1 上**不可用**（列强相关，top-k 拟合的 explained 甚至为负），
所以"到底哪几个 k 的 A 是旧的"目前未知。要钉死需要 2048×2048 正规方程 + 正则化最小二乘（一次性 1-2 分钟），
或者换正交权重（但那样不复现）。

---

## 3. 两个已知但未解释的反常（不阻塞修复，但值得记着）

> **两个都有答案了（2026-12-13）。**
>
> 1. **为什么只有 FFN 中招**：准确说是**只有 w1**，因为 w1 是解码器里唯一 N = 16384 的
>    GEMM。触发条件是形状（大 N ⇒ 3 万多个 work-group 的尾波），不是 dtype —— 同形状下
>    f16/f32 dst、带/不带 bias 都抖；w2 / o / qkv / proj_out（N ≤ 3072）400 发全清。
>    w2 并没有中招，本文把它一起算进去是错的。
> 2. **为什么是 4 行**：4 行是 `xe_hp` 在这条形状上的一个输出 tile 高度，band 就是
>    "某一个 work-group 的那几行 + 它负责的列段"。与 `wg[LoopN]=4` 的巧合不用再深究 ——
>    不是 B 面板分块，是那一个 tile 的 K 归约被翻了一档。

---

## 4. 判据与数字（复现时对表用）

| 量 | 值 |
|---|---|
| 事件形态 | 4 个连续行（4 对齐）× 一段连续、256 对齐的列区间（宽 240…12514），区间内 5-25 % 元素翻位 |
| 幅度 | 单元素 0.3-40 %（接近抵消的元素相对差可以上百倍）；整行 rms 5.7e-4 … 5.5e-3（信号 rms ~0.3-0.4）→ dot product 偏 ~1 % |
| 命中率（3-op 链，`VAE_SKIP=442`，15 轮×3 block） | 2-7 个离群 / 45（≈5-7 %/block） |
| 命中率（6-op 链，`VAE_SKIP=26`） | 15 / 90（≈17 %/block，**验收对照用这个**） |
| 链长 | 1 block ≈1 %，2 blocks ≈10 %，3 blocks ≈19 %，4 blocks ≈11 % |
| 自然噪声下限 | 主机 f64 重算 vs GPU 的差 8e-5；坏的样本 1.4e-3 → **20-30 倍** |

---

## 5. 测试台（照抄即可）

```bash
# 最小复现（3 个 dispatch/block，2-3 个 block；~5-7 %/block）
VAE_SKIP=442 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 3

# 验收对照（6 个操作，命中率最高；~17 %/block）
VAE_SKIP=26 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 3

# 命中时做取证：三个输入全哈希 + 主机侧重算 + stage-0 前向检验
VAE_SKIP=442 VAE_DBG_KEEP_A1=1 VAE_JIT_HASH_INPUTS=1 VAE_JIT_ONLY=ff1 \
    ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 12 3
#   输出：[A-hash]（下发那刻的 A）、[inputs]（A/W/bias 哈希 + 主机重算）、[forensics]（稀疏反解，现在不可用）、
#         [forward]（A_now vs A_stage0 谁更像 GEMM 用的那行）

# 双读者判定（排除"观测假象"）
VAE_SKIP=442 VAE_JIT_CONFIRM=1 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out> 15 3

# 独立最小链（不要模型目录，随机权重；验证某个修复时当数值对照）
./build/vae_ffn_race 80 1824 3 2                      # 最小链（随机权重，从不复现）
VAE_WEIGHTS=<vae_dir> ./build/vae_ffn_race 80 1824 3 2 # 真实权重（1/592）
```

相关开关一览（`VAE_NORM_VEC` 12-14 起默认开、`=0` 回退；其余全在 env 后面，默认关）：
`VAE_SKIP` / `VAE_STOP` / `VAE_JIT_ONLY` / `VAE_JIT_HASH_INPUTS` / `VAE_JIT_CONFIRM` /
`VAE_JIT_DOUBLEREAD` / `VAE_DBG_HASH_A` / `VAE_DBG_KEEP_A1` / `VAE_NORM_SEQ` / `VAE_NORM_VEC` /
`VAE_SLEEP_US` / `RT_GEMM_RANGE_BARRIER` / `VAE_WEIGHTS` / `VAE_H_FILE` / `VAE_PAD_MB` /
`VAE_FILL_GIB` / `VAE_BIGBUF` / `VAE_HASH_EACH`。

---

## 6. 修复候选（按"能不能同时证死 S1/S2"排序）

> **已落地（2026-12-13）：不是第 1 行，比它便宜得多 —— 一行队列 flag。**
> `src/l0.cpp` 建 queue/immediate list 时加 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`。
> 这一条同时修掉**所有**走重排路径的 GEMM（不只是 w1），实测出问题的形状
> 399/400 → 0/400，VAE 的 6-op 链 11/36 → 0/60（此时 GEMM 未钉 token）。
>
> 另外仍然保留了 gemmstone token 通道（`src/gemm.h` 的 `const char *token`、
> `src/gemm.cpp` 把 token 并进 primitive 缓存键并调
> `dnnl_impl_gpu_intel_set_kernel_override`、`src/vae_run.cpp` 的 `tok_ff1()`），
> 但它的定位变成**性能**：gate+up 单发 2.42 ms → 1.78 ms（1.36×），
> 且因为 gemmstone 不重排，这一发天然不受上面那条依赖影响。
> 数值上没代价：钉住的 kernel 与 `xe_hp` 对同一份双精度参考的最大相对偏差都是 4.8e-4。

| 方案 | 覆盖 | 代价 | 备注 |
|---|---|---|---|
| **给 w1 的 f16 matmul 传 gemmstone token** | 已修复 | 半天 | **已做**。实测 0/400（改前 4/400），且 1.36× 更快 |
| **w1 + silu + w2 融成一个 kernel** | 结构性消除 | 1-2 天 | 不再有必要（根因不在跨 dispatch），但如果为了省 ~0.3 ms/block 仍值得做 |
| 让 GEMM 和我们的 kernel 共用一条 command list | 无 | 中 | 已证伪：屏障无效，说明不是列表排序问题 |
| 加 barrier / 加 wait / 拆缓冲 | 无 | — | 已逐条证伪（E2/E4/E5 + 本次 3/400、2/400），**不要再投入** |
| 把 w1 的 dst 改回 f32 + 单独 cast | 已修复（备选） | 低 | 能修（f32 dst 也一样抖，但钉住后不需要）；代价是 C 流量翻倍，不如 token |

验收口径：float PSNR ≥76 dB + uint8 ≥98 % 逐位 + >2 LSB <1e-4；**"同一二进制两次逐位相同"从
2026-12-13 起也写进门槛**（修复 + 重编后整片 5/5 逐位相同，RESEARCH §16.10；
`rt/tools/vae_repeat_check.sh`）。验证队列 flag 时要 `RT_FFN1_TOKEN=0` —— token 会绕开重排路径，
把 flag 的回归藏起来。

---

## 7. 修复验证（2026-12-13，A750，oneAPI 2026.1）

探针 `lossless_gemm_a750/probe/fp16_det/`，形状 `1824×2048:2048×16384`，各 400 发：

| 配置 | 有差异的调用 |
|---|---|
| auto，f16 dst + bias | 4 / 400 |
| auto，f16 dst，无 bias | 2 / 400 |
| auto，f32 dst + bias | 12 / 400 |
| auto + 内存区间屏障（kernel 列表侧） | 3 / 400 |
| auto + 内存区间屏障（GEMM 的 imm 列表侧） | 2 / 400 |
| **gemmstone gateup token** | **0 / 400** |
| w2 形状 auto / token | 0 / 400、0 / 400 |

VAE 侧（`VAE_SKIP=26 VAE_JIT_ONLY=norm,ff1 12 3`，6-op 最小链）：

| | 抖动块次 |
|---|---|
| 改前（及 `RT_FFN1_TOKEN=0`） | 11 / 36（早前一次 7 / 45） |
| 改后 | **0 / 36**，加长到 30 轮为 **0 / 90** |

w1 单发（`VAE_PROF=1`，M=1824，36 块里取 3 次）：2.42 / 2.42 / 2.42 ms → 1.98 / 1.74 / 1.78 ms。

### 7.1 真正的根因修复：队列 in-order flag（`src/l0.cpp`）

| 量 | 加 flag 前 | 加 flag 后 |
|---|---|---|
| 形状 `M=2048 K=2048 N=16384`，400 发 | 399 / 400 | **0 / 400** |
| 形状 `M=1824 K=2048 N=16384`，400 发 | 4 / 400 | **0 / 400** |
| VAE 6-op 链，20 轮 × 3 块（**GEMM 未钉 token**） | 11 / 36 | **0 / 60** |

上游 issue 稿：`lossless_gemm_a750/docs/ISSUE_onednn_immediate_list_race.md`
（含约 180 行可复现程序，只用 oneDNN 公开 C++ API + Level Zero；
三种模式 0/40、40/40、0/40 直接把变量锁在 queue flag 上）。

注意：整块 36 block 全链（`VAE_SKIP=0`）在改前也是 0/36 —— 命中率随链长变化（§4），
所以**验收必须用 `VAE_SKIP=26` 这条敏感链**，全链干净说明不了问题。

---

## 7. 与其它文档的关系

* [`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md) §16.8/§16.9 —— 现象、证据链、最小链的完整叙述；
  本文是它的"怀疑范围"摘出。
* [`TODO_08_vae_decode.md`](TODO_08_vae_decode.md) 第 6 节第 7 条 —— 待办与最小验收命令。
* [`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md) —— M4 收尾（验收重跑 / 第二个不确定源 / 文档收口）。
* [`README.md`](README.md) "Level Zero details" —— 同一驱动的几族已知缺陷（copy/kernel 不排序、
  dispatch 不排序、immediate list 不捕获参数、**队列不带 `IN_ORDER` 时 oneDNN 的 pack→GEMM 不排序**），
  本文的 S3 属于最后这一族。
* 相关代码：[`kernels/vae.cl`](kernels/vae.cl)（norm 两版 + 跨 lane fence 的注释）、
  [`src/vae_run.cpp`](src/vae_run.cpp)（诊断开关）、[`test/vae_jit_probe.cpp`](test/vae_jit_probe.cpp)、
  [`test/vae_ffn_race.cpp`](test/vae_ffn_race.cpp)。
