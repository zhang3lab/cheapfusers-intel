# A2A 通信用 cinfba-12 压缩的可行性

日期：2026-12-15（2026-12-16 起默认开启）。状态：**QKV-only cinfba-12 原型已接入
`rt`（默认开启；`--no-qkv-cinfba` / `RT_QKV_CINFBA=0` 关闭），逐位无损；单层 real step 0、合成
cached-weight A/B、固定 H 与 raw fallback 验证见 §10。真实 49 步 A2A QKV 直方图已
跑完；`RT_QKV_HIST` 诊断保留；O 方向未压缩。** 早期独立原型 codec 在
[`../research/a2a_cinfba/`](../research/a2a_cinfba/)，数据、日志和复现命令见 §8。

**一句话结论**：可行，而且可以做到**逐位无损**（cinfba 的 escape 模式，不丢 bf16 位）。
最大的收益在 **QKV A2A**（不是 attention 之后的 O 方向）：当前每卡每层 QKV 收发
578.3 + 594.0 MB，占 A2A 字节的 75%、暴露拷贝时间的 84%。真实 49 步直方图显示
**固定 H=59 是最佳单值**（record escape 1.5194%，压缩比 0.7652，字节省 23.5%）；按层
选 H 可到 0.9539%/0.7595，按 tensor 选 H 可到 0.5441%/0.7554，**按层+按 tensor 联合
选 H 可到 0.2552%/0.7526**。固定 H=59 的 A2A 拷贝省约 **27.3 ms/层**，codec 约
**5.0 ms/层**，预计净省 **~22.3 ms/层**（约 **2.3 % step**）；按层 H 约 23.0 ms/层
（2.4 %）；联合层+tensor 约 **23.8 ms/层（2.46 %）**。静态 50×3 H 表即可，按 step
再细分只到 0.2529%。O 方向净收益只有 ~3.4 ms/层且会动目前已经藏在 attention 里的
O-d2h，建议不做。

2026-12-15 运行时原型实测（real step 0，单层）：QKV d2h+h2d 116.7 → 92.0 ms/层，
层时间 899.2 → 874.8 ms（**−24.4 ms，−2.71%**），`v/a_v/x_out/a_x_out` 逐位不变；
合成 cached-weight A/B（3×1 层，S=32768）层时间 353.0 → 340.3 ms（−3.6%）。详见 §10。

---

## 1. 先对齐数据流：该压的是 QKV，不是（或不仅是）O

当前 Ulysses 的 A2A 有两段，方向和位置不同：

| 方向 | tensor | 每卡每层字节 | 暴露的拷贝时间（M1 step 48） | 说明 |
|---|---|---:|---:|---|
| 发（本卡 token → peer head owner） | Q/K/V | 578.3 MB | d2h 54.4 ms | 在 QKV GEMM + QK-norm/RoPE 之后、attention 之前 |
| 收（peer token → 本卡 head owner） | Q/K/V | 594.0 MB | h2d 61.9 ms | 解压/拷贝后进 attention |
| 发（本卡 head → peer token owner） | O | 198.0 MB | d2h 已被 `o_overlap` 藏掉（计数器只露 0.6 ms） | attention 之后 |
| 收（peer head → 本卡 token owner） | O | 192.8 MB | h2d 21.5 ms | 进 `unshard_o` / out-proj |

（`S=61056`, P=3, 每卡 `tpc=20352`, heads 19/19/18；数值来自 M1 的 step 48 汇总。
QKV 的 d2h+h2d 是 116.3 ms；加上 O-h2d 的 21.5 ms，A2A 暴露时间约 137.8 ms/layer，
对 896.6 ms/layer 是 15.4%。QKV 自己占 A2A 总字节 1.563 GB 的 75%，也占暴露拷贝时间的 84%。）

因此：

* 「**解压完了送进 attention**」对应的是 **QKV 方向**，这是有收益的目标；
* 「**attention 算完压缩**」字面上对应 **O 方向**，但 O 的 d2h 已经免费、只剩 21.5 ms
  H2D 可省，压 O 的净收益远小于 QKV（见 §6）。当前代码里 O 也不直接进入下一个
  attention，中间还有 out-proj / FFN / AdaLN / QKV。

另外，前面两个 TODO 已经证明：A2A 拷贝本身在硬件 floor 上，**按 head/chunk 和计算
重叠没有收益**（QKV 的源是冷 DRAM），P2P 是唯一能整段拿掉拷贝的路，但这台机器不支持。
所以「减少 A2A 字节」是目前剩下的唯一现实杠杆；cinfba 正是在做这件事。

---

## 2. cinfba 是什么、能复用多少

当前 rt 的权重流是 **A750 scheme-B cinfba，12-bit/值**（1.5 B/值）：

* 一个 record = 4 行 × 1 个 k-pair = 8 个 bf16 值 = **12 B**（原来是 16 B）；
* 每个值：符号 1 bit + mantissa 7 bit + 相对指数 3 bit `q` + 指数 LSB 1 bit；
  `E = 2(H+q) + p`，`H` 是流级常量（窗口是 16 个连续 bf16 指数，即值域 2^15）；
* 低字节原样保存；高字节由 `q`/sign 重建。A750 权重的 decode 是 11 条 ALU / 8 值；
* 放不下的 8 值 record 整体走 **escape**：`code == 0xFFFFFFFF`，sidecar 存原 16 B
  的 bf16；不丢任何位。权重路径还提供 snap（把指数 clamp 到窗口内）的**有损**模式。
  原型把 escape 的 sidecar index 放在 record 的第一个 u32（32-bit），比权重路径的
  16-bit 更宽松；record 仍是 12 B。

这里要区分两件事：

1. **12-bit 元素编码 + escape**：可以逐位无损，这是本方案要复用的部分；
2. **GEMM 的 16×16 tile / 96 B SoA 流布局**：它是为了 gemmstone 的 A 操作数加载形状
   设计的，对 A2A 没有意义。A2A 的 plane slice 本身就是一段连续的 bf16 字节（见 §5），
   所以原型改用**线性 record 顺序**：每 8 个连续 bf16 值直接对应一个 12 B record；
   同样的 12-bit 元素语义、同样的 decode 11 条，只是容器顺序不同。

原型没有用 per-row H（gfx1200 prod 变体），也没有用 snap；H 是每个 stream 一个全局值，
escape 保底。这样既不需要 centers 表，也不需要 per-row H 的额外 0.5 % 字节，且实测
escape 率已经很低（§3）。

---

## 3. 真实 49 步 A2A QKV 的指数直方图

数据来自 `RT_QKV_HIST=1` 的完整 49 步 × 50 层 × 3 卡
（`fixtures/h3/case-I2VA/rt_ladder49_p3_rne_hist`）。统计对象是**实际 A2A 发送的
remote QKV 平面 slice**：head-major Q|K|V，8 个连续 bf16 值 = 1 条 record，正是
codec 的 record 分组，不是逻辑 row。总计 **2,144,482,099,200** 个值 /
**268,060,262,400** 条 record，每个 tensor 714,827,366,400 个值。这轮 196 个
`v/a_v/x_out/a_x_out` 输出与 RNE 基线**逐位相同**；hist kernel 自身使 d2h 54.4 → 60.2
ms/layer（约 +5.7 ms），整轮墙钟变慢是 A2A `wait` 的系统状态（step 中位 74 s），
不用于性能评估。

（早期用 step0/block0 的 64-token 样本得到 H=58、0.54%；全量直方图显示 V 的分布随层
上移，H=58 对 V 有 39.8% 的 record escape。下面的全量数据取代早期估计；样本仍可用于
§4 的 codec 吞吐和逐位正确性测试。）

用 A750 规则（8 值 record 内任一值 `E ∉ [2H,2H+15]`，或整个 record 是
`sign=1 & q=7` 的 sentinel）：

| tensor | mean E | E range | p0.1 | p1 | p50 | p99 | p99.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q | 126.187 | 0..135 | 117 | 121 | 127 | 129 | 129 |
| K | 126.177 | 0..135 | 117 | 121 | 127 | 129 | 130 |
| V | 128.905 | 0..137 | 119 | 122 | 129 | 133 | 134 |

（`E=0` 占 0.02834% 的值，来自最后 17 行 pad/零值；p 值是按值统计的百分位。）

按 record 统计的真实 escape 率（%）：

| H | Q | K | V | total |
|---:|---:|---:|---:|---:|
| 55 | 99.2103 | 99.4008 | 99.9414 | 99.5175 |
| 56 | 71.3966 | 77.8582 | 95.1600 | 81.4716 |
| 57 | 0.5243 | 0.9339 | 64.5014 | 21.9865 |
| 58 | 0.2916 | 0.3272 | 39.7897 | 13.4695 |
| **59** | 0.9271 | 0.9682 | 2.6628 | **1.5194** |
| 60 | 3.5463 | 3.5987 | 1.0136 | 2.7195 |

结论：

* **V 是异类**：Q/K 被 QK-RMSNorm 拉回单位尺度（mean E 126.2，p99 129）；V 没有
  norm（mean E 128.9，p99 133），而且 mean E 随层从 ~126 升到 >131
  （`qkv_hist_by_layer.csv`），层 48 在 H=59 下 escape 9.04%。所以按 step 统计
  **固定 H=59** 最好；按层选 H 能把平均 escape 从 1.52% 降到 **0.9539%**
  （22 层选 H=58、20 层选 H=59、8 层选 H=60）。
* **不需要按 step 调 H**：49/49 个 step 的最优 H 都是 59；H=59 的 per-step escape
  为 1.3784–1.6122%（median 1.5111%，worst step 45）；按层 / 按 (step,layer) 选 H
  分别是 0.9539% / 0.9488%。
* **按 tensor 选 H（全局，不分层）**：Q/K 最优 H=58（0.2916%/0.3272%），V 最优
  H=60（1.0136%），合计 0.5441%；需要把 H 做成 Q/K/V 三个（或传 3 个 H），但不需要
  拆 stream；联合表用同一套机制再按层细分。
* **按层+按 tensor 联合选 H（推荐）**：Q/K/V 各自按层选 H，合计 escape **0.2552%**
  （ratio 0.75255）。50×3 表见 `qkv_H_table.csv`：Q/K 多数选 57/58（Q 12/37 层，
  K 13/36 层，各另 1 层选 59），V 随层选 58/59/60（17/14/19 层）；这正好跟 V 的
  平均指数随层上移对应，也把层 48 的 9% escape 消掉了。按 step 继续细分到
  per-(step,layer,tensor) 只能到 0.2529%，96.1% 的 slice 与静态表选同一个 H，因此
  **静态表就够**。最坏层是 layer 49，总 escape 1.285%（K 单 tensor 2.744%，在
  H=59），仍远低于 slack。表在 `qkv_H_table.csv`，逐 slice 的 H/rate 在
  `qkv_bestH_layer_tensor.csv`。
* **record escape 高于 value-level**：H=59 时按值看窗外比例只有 Q 0.1413%、
  K 0.1466%、V 0.4500%，但 8 值 record 只要一个值在外就整条 escape，record escape
  是 1.5194%。这也是必须用真实 record 分组来量、不能用单值直方图代替的原因。
* 0 值（pad）在 H=59 下全部 escape；占 0.02834% 的值，已包含在上面的 record 计数里。

直方图/统计产物：`research/a2a_cinfba/real_hist/`（`qkv_hist_summary.txt`、
`qkv_hist_overall.csv`、`qkv_hist_aggregate.npz`、`qkv_exp_hist.png`、
`qkv_layer_escape.csv`、`qkv_step_escape.csv`、`qkv_H_table.csv`、
`qkv_bestH_layer_tensor.csv`、`projection_real.txt`）；
原始 per-card `.npy` 在 `rt_ladder49_p3_rne_hist/qkv_hist_c*.npy` /
`qkv_esc_c*.npy`（`qkv_hist` 是 `[49,50,3,256]`，`qkv_esc` 是 `[49,50,3,6]`，
对应 H=55..60；还有 `qkv_hist_meta.txt`）。

---

## 4. 原型实测：12-bit codec 本身很便宜

原型是 [a2a_codec.cl](../research/a2a_cinfba/a2a_codec.cl) +
[a2a_codec_host.c](../research/a2a_cinfba/a2a_codec_host.c)，在 A750 上用 OpenCL 跑；
数据是早期那 64 个 token 的样本重复到与 A2A 相同的规模（`594.5 MB`），record 顺序
是线性 8 值，不是 16×16 tile。重复**是为了放大到 layer 规模**，每个 2.75 MB 样本内部的
8 值分组没有被跨样本切断。**这张表只测 codec 的吞吐和逐位正确性，不是生产分布**；
固定单值 H 由 §3 的 49 步直方图给出，是 H=59（真实 record escape 1.5194%），更紧的
按层+tensor 表也是 §3 给出的（0.2552%）。

| 数据 | raw | H | escape record | encode | decode | 逐位正确性 |
|---|---:|---:|---:|---:|---:|---|
| QKV postnorm | 594.5 MB | 58 | 0.541 % | 2.478 ms | 2.401 ms | 0 / 594,542,592 字节不同 |
| QKV postnorm | 594.5 MB | 59 | 1.771 % | 2.637 ms | 2.410 ms | 0 不同 |
| QKV postnorm | 594.5 MB | 57 | 3.277 % | 2.553 ms | 2.438 ms | 0 不同 |
| QKV pre-norm | 594.5 MB | 58 | 0.488 % | 2.473 ms | 2.395 ms | 0 不同 |
| O | 198.2 MB | 58 | 0.438 % | 0.845 ms | 0.788 ms | 0 / 198,180,864 字节不同 |

（单卡 A750，OpenCL event 计时，5 次平均；`encode` 含 16 B sidecar 写入和 atomic
计数，`decode` 含 escape 读取；完整日志在
[`bench_qkv_h58.txt`](../research/a2a_cinfba/bench_qkv_h58.txt)、
[`bench_qkv_h59.txt`](../research/a2a_cinfba/bench_qkv_h59.txt)、
[`bench_qkv_h57.txt`](../research/a2a_cinfba/bench_qkv_h57.txt)、
[`bench_o_h58.txt`](../research/a2a_cinfba/bench_o_h58.txt)。）

读法：

* encode / decode raw 吞吐约 **240 / 248 GB/s**；按实际读写字节（12 B 读 + 16 B 写，
  约 421–433 GB/s）看，它已经接近 memory-bound；
* escape 率从 0.5 % 涨到 3.3 %（H=59 样本是 1.77 %），codec 只从 4.88 ms 到
  5.05 ms，说明 escape 分支和 sidecar 都不是主要成本；
* 8 值 record 的输入（3×u32，12 B）和输出（u32x4，16 B）都是连续、合并的访问；比现有权重 `cinfba_esc.cl`
  的 tiled/转置输出快很多（那个是 GEMM 形状的参考实现，不可直接拿来当 A2A 吞吐）。

---

## 5. 接入方案：复用 `send_dev`，不用新增显存

当前 A2A 的布局其实非常适合这个压缩：

* 发送侧 `pack_a2a` 把 remote heads 的 Q/K/V 写进 `send_dev`，每个 destination 一段
  连续区域（`qkv_off[src][d]`，长度 `qkv_dbytes[src][d]`）；每个 head 内 Q|K|V 三段，
  每段 `qsz = tpc[src]*256` 字节，是 16 B 的整数倍；
* 接收侧每个 source 的每个 head、每个 tensor 的 plane slice 也是连续的：Q plane
  的 `t0[src]/64*16384` 起、长度 `qsz`，K/V plane 的 `t0[src]/32*8192` 起、长度 `qsz`；
* `send_dev` 是 `a_q_send = 875.3 MB`；remote QKV 实际用 `qkv_bytes = 578.3–594.0 MB`，
  **slack 有 281–297 MB**，足够放 escape sidecar（联合层+tensor 表平均约 1.5 MB/
  card/layer，最坏层约 7.6 MB；固定 H=59 最坏层约 53 MB）；接收侧在 barrier 后自己的
  `send_dev` 也是空闲的，可以当压缩接收 buffer。

建议的落地形态（先做 QKV-only）：

1. **发送卡**：`pack_a2a` 之后，对每个 destination 的连续 QKV 区域跑一次 encode；
   payload 就写回区域开头（固定 12 B / 16 B raw，**原地前向压缩安全**），sidecar 写到
   `send_dev` 的 slack。写一个极小的 metadata（当前层 Hq/Hk/Hv、escape 数）；host
   读回 metadata，D2H payload（固定 0.75R 字节）和 sidecar（escape_count × 16 B）。
   H 用真实直方图的 **按层+按 tensor 表**：`qkv_H_table.csv`（50×3，平均 record
   escape 0.2552%，按 step 不需要变化）。encode/decode 只需要按 record 下标算
   `t = (i / rpt) % 3`（和 `qkv_hist` 一样），然后选 `Hq/Hk/Hv`；record/sidecar
   格式、拷贝布局和长度都不变。静态表时 sender/receiver 共用同一张表，metadata 里
   的 3 个 H 也可以不传；想动态选 H 时再传。固定 H=59 是简单退路（1.52%）。
2. **接收卡**：barrier 后，把每个 source 的压缩 payload/sidecar H2D 进自己空闲的
   `send_dev`；在 `send_dev` 里解码，**输出直接写进 q/k/v planes**，不经过整块 bf16
   中转 buffer。
   解码 kernel 可以做成 2D grid：`x` 是该 region 内的 record（`qsz/16` 个），`y` 是
   `head × {Q,K,V}`；region 输出指针表只有 `3 × heads_c[c]` 项（Q/K/V plane 基址 +
   token offset），record 的 payload 下标是线性的，escape sidecar 用 record 内嵌
   的 32-bit index。这样不需要把解出来的 bf16 先写一份再拷到 plane。decode 用同一张
   H 表，按 `t` 选 H，不需要 per-record metadata。
3. **同步**：`pack → encode → D2H` 和 `H2D → decode → attention` 都要有显式的
   `submit_wait` / `dev_barrier`；特别是 **decode 和 attention 是两个 kernel**，不能
   只靠一条 command list 的顺序（这是本项目已经踩过的坑）。copy 自带的
   `copy_*` engine barrier 不能替代 kernel-kernel barrier。
4. **内存**：payload 固定 `0.75 × raw`，sidecar 约 raw 的 0.26 %（联合层+tensor
   真实平均；固定 H=59 约 1.5%）；`send_dev` 原 size 不改，接收侧复用同一缓冲；
   **没有新增 600 MB 级 device buffer**。host staging 的 `max_bytes` 现在是 594 MB，
   压缩后 payload+sidecar 约 447 MB（联合表）/ 455 MB（固定 H=59）/
   451 MB（按层 H），顺带可回收约 147 / 140 / 143 MB/card 的 pinned 内存（可选，
   不影响 throughput）。
5. **H / escape 保底**：H 是（层,tensor）常量；escape 模式逐位无损。联合表平均
   sidecar 约 1.5 MB/card/layer，最坏层（layer 49）总 escape 1.285% ≈ 7.6 MB；
   固定 H=59 的最坏层是 layer 48 约 9% ≈ 53 MB。slack 281 MB 都放得下；更坏分布
   时按层/tensor 选 H 或 fallback 到 raw，不改变模型结果。
6. **确定性**：decode 出来的 plane 逐位等于原 bf16，所以模型输出（`v`/`a_v`/P=1 vs
   P=3）应保持逐位不变。原型用 global atomic 分配 sidecar index，escape record 的
   sidecar 顺序可能跨 run 变化，但每个 record 的 index 自洽，**decoded plane 是确定的**；
   如果以后要对压缩 buffer 本身做逐位哈希，再换成确定性 prefix-sum 的 index 分配。

[`a2a_codec.cl`](../research/a2a_cinfba/a2a_codec.cl) 仍是标量 H 的独立原型；运行时原型
已在 [`kernels/pack.cl`](kernels/pack.cl) 中加入按 record 的 `t` 选 `Hq/Hk/Hv` 的
`qkv_comp_encode/decode`，record/sidecar 格式不变，并在 §10 重测了吞吐。

原型用 OpenCL runtime 计时；`rt` 的 kernel 是 ocloc AOT 到 zebin、L0 加载，落地时按
`kernels/*.cl` + `Kernel/Module` 接口重编，算法和访存形式不变，但 launch/sync 开销要
按 `rt` 的方式再测。

---

## 6. 收益 projection（不是实测）

用真实 49 步直方图（§3）和 M1 的拷贝时间（QKV d2h+h2d 116.3 ms；固定 H=59 时
QKV 1172.3 MB → 896.9 MB，省 275.3 MB；codec 按 H=59 样本的 225/247 GB/s 缩放为
4.97 ms/层）：

| H 选择 | record escape | 压缩比 | 预计净省/层 | 折算 step（50 层 / 48.4 s） |
|---|---:|---:|---:|---:|
| **固定 H=59** | 1.5194% | 0.7652 | **约 22.3 ms** | 约 1.12 s，**2.3 %** |
| 按层 H | 0.9539% | 0.7595 | 约 23.0 ms | 约 1.15 s，2.4 % |
| 按 tensor H（Q/K/V 三个 H，不分层） | 0.5441% | 0.7554 | 约 23.5 ms | 约 1.17 s，2.4 % |
| **按层+按 tensor（推荐）** | **0.2552%** | **0.7526** | **约 23.8 ms** | 约 1.19 s，**2.46 %** |

固定 H=59 的拆解：A2A 拷贝省 `116.3 × (1 − 0.7652) = 27.3 ms`，codec 4.97 ms，
净 22.3 ms/层；49 步约省 1 min。按层 H 约再省 0.7 ms/层；联合层+tensor 省约
1.5 ms/层（23.8 ms/层）。按 tensor H 和联合表使用同一套“按 tensor 选 H”的机制；
一旦做了这个机制，联合表额外只是一张 50×3 表，收益更大。静态 50×3 表与
per-(step,layer,tensor) 只差 0.0022% escape，所以不需要按 step 变 H。

如果连 O 也压（按同一 H=59 ratio 0.7652）：O-h2d 21.5 ms 只省 5.05 ms，codec 约
1.6 ms，净约 **3.4 ms/层**；QKV+O 合计约 25.7 ms/层（约 2.7 % step）。但 O 的 d2h
目前是靠 `o_overlap` 免费藏在 combine/attention 里的；加一次 O encode 会改变这个
重叠，实际收益可能低于 3.4 ms。所以建议**先 QKV-only**，O 作为后续可选项。

这些都是 projection，未包含：

* host metadata 的小 D2H / 拷贝次数变化的开销（预计 < 1 ms/层）；
* 三卡并发、weight prefetch、pack 和 attention 的资源竞争（codec 是 device-local，
  但它和 pack/attention 会共用 GPU 内存带宽）；
* encode 能否和 `pack_a2a` 合并（合并后可再省一次 594 MB read，约 2.4 ms/层）。

原型 codec 是单卡、OpenCL、独立进程测的；**集成后要再量一次端到端**。

---

## 7. 风险、工作量和建议

**剩余风险 / 未知数**

1. 真实 packed plane 的 49 步直方图已经跑了（§3）：**联合层+tensor 表**把平均
   record escape 降到 **0.2552%**，静态 50×3 表即可（per-step 细分只到 0.2529%）；
   最坏层是 layer 49 的 1.285%。固定 H=59 是简单退路（1.5194%）。如果换输入或换
   模型，H 的绝对位置可能移动；H 选偏只影响压缩率，不影响逐位正确性。落地时用
   联合表，或先用固定 H=59、再按小样本校准。
2. 集成开销：metadata D2H、每层 2 个 source/destination stream 的 copy 次数、
   `submit_wait`/`dev_barrier`、host 线程同步。
3. 三卡并发 / codec 与 pack、weight prefetch、attention 的带宽竞争；独立 codec 的
   4.97 ms 是理想值。
4. `send_dev` 复用和 sidecar slack 的生命周期（sender 的 D2H 完成后才能被 receiver
   覆写；decode 完成后才能用于 O 的 d2h）。
5. 联合表最坏层 1.285% record escape（sidecar 约 7.6 MB）；固定 H=59 最坏层 9%
   （约 53 MB）。两者都在 281 MB slack 内；更坏分布时按层/tensor H 先降，必要时
   fallback 到 raw（或增大 sidecar capacity）。
6. 如果目标其实是 **O 方向**：按真实 H=59 只有 **~3.4 ms/层**净收益，且会动 O-overlap，
   不建议作为第一个落地点。
7. **pad 不传**：研究见 §9；收益只有 ~0.008% step，不建议改 A2A 几何。

**工作量（QKV-only，原型已有 + 49 步直方图已完成）**：约 **4–6 天**。

* 把原型 codec 接进 `rt`（kernel、2D grid、sidecar/header、50×3 H 表/metadata）：
  1–2 天；
* 运行时 host 侧（per-destination stream、copy layout、`send_dev` 复用、barrier）：
  2–3 天；
* 真实 49 步 / P=1 vs P=3 / 逐位与性能回归：1 天（49 步直方图 run 已给出输出逐位
  相同的基线，压缩实现后可直接对比）。

**Go / no-go**

* 先做一个 one-layer 的端到端 A/B（建议用合成 P=3 或 step 0 real）：要求
  **输出逐位不变**（`v`/`a_v`/`x_out` 哈希，P=1 vs P=3），且 step 时间至少改善
  **1 %**（目标 2–2.5 %）。
* 如果 metadata/同步/竞争吃掉一半以上的 22.3 ms（固定 H=59）或 23.8 ms（联合表），
  或者实际 escape 率让 ratio 劣化到不足以覆盖 codec，就停止；P2P 仍是唯一的大杠杆
  但硬件不支持。
* 另一个更大的方向（不在本研究中）：把 QKV GEMM 的并行方式从 token-split 改成
  head-split，A2A 传 hidden state（`d=5376`）而不是 QKV（`3·di=21504`）——每卡 A2A
  字节也会少约 25 %，并且每卡只取自己 heads 的 QKV 权重，可能顺带省 QKV 权重 fetch；
  但这是 GEMM 重排 + 额外 hidden-state 常驻，属于另一个工程，不是这次 cinfba 的
  drop-in。

---

## 8. 复现

原型目录：[`../research/a2a_cinfba/`](../research/a2a_cinfba/)（来源是真实 M1 step 0、
block 0 的 64-token dump；`qkv_postnorm_c0.bin` 是近似 postnorm，V/O 是原值）。

从仓库根目录：

```bash
cd research/a2a_cinfba
gcc -O2 -std=gnu11 a2a_codec_host.c -o a2a_codec_host -lOpenCL

# 594.5 MB = 每卡 QKV receive 规模；216 次重复 2.75 MB 的样本
./a2a_codec_host a2a_codec.cl qkv_postnorm_c0.bin 216 58 5
./a2a_codec_host a2a_codec.cl qkv_postnorm_c0.bin 216 59 5   # 真实直方图给出的 H
./a2a_codec_host a2a_codec.cl qkv_postnorm_c0.bin 216 57 5   # H 偏一点的对照
./a2a_codec_host a2a_codec.cl o_rows_c0.bin 216 58 5         # O 方向，仅作参考

python3 analyze_exponents.py                                 # 早期 64-token 样本，仅对照
```

真实 49 步直方图（从仓库根目录；`RT_QKV_HIST` 诊断默认关闭；输出与 RNE 基线逐位相同）：

```bash
cd rt
RT_QKV_HIST=1 ./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 49 --step 0 \
    --real-out ../fixtures/h3/case-I2VA/rt_ladder49_p3_rne_hist
python3 ../research/a2a_cinfba/analyze_real_hist.py \
    ../fixtures/h3/case-I2VA/rt_ladder49_p3_rne_hist \
    ../research/a2a_cinfba/real_hist
../.venv/bin/python ../research/a2a_cinfba/plot_real_hist.py \
    ../research/a2a_cinfba/real_hist
```

* `a2a_codec.cl`：线性 8 值/12 B record 的 encode/decode 原型（A750 scheme-B 元素
  语义 + escape + 32-bit sidecar index）。
* `a2a_codec_host.c`：GPU 计时、escape 统计、逐位验证。
* `qkv_rows_c0.bin` / `qkv_postnorm_c0.bin` / `o_rows_c0.bin`：早期样本；
  `bench_*.txt`、`projection.txt`、`exponent_stats.txt` 是保存的输出。
* `real_hist/`：49 步真实直方图汇总（`qkv_hist_summary.txt`、`qkv_hist_overall.csv`、
  `qkv_hist_aggregate.npz`、`qkv_exp_hist.png`、`qkv_layer_escape.csv`、
  `qkv_step_escape.csv`、`qkv_H_table.csv`、`qkv_bestH_layer_tensor.csv`、
  `projection_real.txt`、`pad_analysis.txt`）；原始 per-card `.npy` 在
  `fixtures/h3/case-I2VA/rt_ladder49_p3_rne_hist/`。

---

## 9. 小优化：pad 不传值得吗？

这里按“最后 17 行序列 pad 不传，decode 时补零”理解（不是 codec record 内部 padding）。
`S_real=61039`，`S=61056`，17 行 pad 只落在最后一张卡（card2：`t0=40704`,
`tpc=20352`，第 20335..20351 行）；`real_zero_pad` 已把它们 Q/K/V 全清零。
它们在 src2 的 38 个 remote heads 的每个 Q/K/V slice 末尾，不是整条 stream 的一个尾巴。

关键数字（真实 49 步直方图 / joint 层+tensor H 表）：

| 项 | 数值 |
|---|---:|
| pad record 数（每层每 tensor / 全 tensor） | 10,336 / 31,008 |
| pad raw A2A QKV tx / tx+rx | 496,128 B / 992,256 B per layer |
| 当前压缩后 pad tx / tx+rx（全部 escape） | 868,224 B / 1,736,448 B per layer |
| pad 占 QKV tx+rx raw | 0.02834 % |
| pad 占压缩后 QKV tx+rx | 0.06590 % |
| 去掉 pad 后 H 表变化 | 0 / 150 个 (layer,tensor) 单元 |
| 去掉 pad 后 escape / ratio（剩余数据） | 0.2269 % / 0.75227（原 0.2552 % / 0.75255） |
| 实际拷贝时间节省 | ~0.077 ms/层，~3.8 ms/step，占 48.4 s 的 0.0079 % |

为什么这么小：17 行只占所有 A2A QKV 值的 0.02834%；但每个全零 record 在任何 H 下
都 escape（成本 12 B payload + 16 B sidecar，比 16 B raw 还贵）。去掉 pad 后
escape 率看起来从 0.2552% 降到 0.2269%，但实际字节只省原 raw 的 0.0496% /
原压缩流量的 0.0659%。而且 pad 不是 0.02834% 的 **remote head 个数**问题：card2
有 38 个 remote heads，card0/1 各 37 个，头数差异约 2.7%；pad raw 只占 card2 QKV
tx 的 0.0835%，去掉 pad 不会改善现在看到的 A2A wait/负载不均。

实现上比“decode 时补零”这句话复杂得多：

* `make_a2a` / `pack_a2a` / `d2h_qkv` / `h2d_qkv` / `qkv_hist` 都按 `tpc[src]` 算
  QKV 的 `qkv_off`、`qkv_dbytes`、`qkv_bytes`；要改成 per-source 的有效 tpc（最后一张
  卡少 17 行），并同步改每个 head/tensor slice 的偏移和 copy 长度；
* pad 行在每个 slice 末尾，不是一次截断；接收侧必须对 src2 的每个 remote head/tensor
  的 17 行尾部补零，且要在 attention 前完成——否则残留的旧 K/V 会让 `pad_keys=17`
  的分母修正直接算错；
* 如果压缩同时接入，record 数从 `rpt` 变成 `rpt_real`，tensor 类型/H 表查找、decode
  输出指针和 zero tail 都要改；
* O 方向、refiner、P=1、不同 pad 归属（不同 `S_real`）都要 audit；工作量比收益大。

如果只是想消掉全零 record 的 sidecar（不是为了省 12 B payload），有一个低风险替代：
在 codec 里保留 `code=0xFFFFFFFF`，用保留的 sidecar index（如 `0xFFFFFFFF`）表示
all-zero record，decoder 直接输出 0，不分配 sidecar。这样不改 A2A 几何，只省每个
全零 record 的 16 B sidecar（约 raw 的 0.02834%），但仍会传 12 B payload；收益依然
很小。

**结论**：不建议为 pad 改 A2A 几何；现在继续传 17 行 pad，只需在 codec 里按 joint
表处理它们的 escape。若以后发现全零 record 的 sidecar 数量值得单独处理，再考虑
zero-record marker。详细计算在
[`../research/a2a_cinfba/real_hist/pad_analysis.txt`](../research/a2a_cinfba/real_hist/pad_analysis.txt)。

---

## 10. QKV-only 原型落地与实测（2026-12-15）

### 10.1 落地形态

运行时原型默认开启（2026-12-16 起），由 `--no-qkv-cinfba`（或 `RT_QKV_CINFBA=0`）
关闭；`RT_QKV_H=<n>`
可绕过 50×3 表强制一个 H（例如 59，作为简单退路）。默认 H 表就是
[`../research/a2a_cinfba/real_hist/qkv_H_table.csv`](../research/a2a_cinfba/real_hist/qkv_H_table.csv)
的 50×3 表，直接内嵌在 [`src/card.cpp`](src/card.cpp)，sender/receiver 共用，不在
record 里传 H。

实现位置：

* [`kernels/pack.cl`](kernels/pack.cl)：新增 `qkv_comp_encode` / `qkv_comp_decode`。
  record 仍是线性 8 个 bf16 值 → 12 B，escape record 的 32-bit sidecar index 放在
  record 第一个 u32；encode 按 `t = (i / rpt) % 3` 选 `Hq/Hk/Hv`。decode 用 2D grid
  （x = head/tensor slice 内的 record，y = `head*3 + {Q,K,V}`），输出直接写进
  `q/k/v_planes_`，不经过整块 bf16 中转 buffer。record/sidecar 格式与 §2 一致。
* [`src/card.cpp`](src/card.cpp)：`qkv_comp_send_dest()` 把一个 destination 的连续
  raw QKV 区域 encode 到 `send_dev` 尾部 slack，然后 D2H payload+sidecar；h2d 侧把
  payload+sidecar H2D 进自己的 `send_dev`，再启动 decode。原 raw QKV/`send_dev` 尺寸
  不变，没有新增 600 MB 级 device buffer；新增的只有每卡 4 KB counter（device）+
  4 KB pinned 计数回读。
* [`src/card.h`](src/card.h)、[`src/rt.h`](src/rt.h)、[`src/main.cpp`](src/main.cpp)、
  [`src/real_main.cpp`](src/real_main.cpp)：开关、per-layer metadata、counters 和
  A/B 统计行。
* **同步**：sender 每个 destination 先 `fill_zero(counter) + dev_barrier + encode +
  counter D2H + submit_wait` 拿到 escape 数，再 D2H 该 destination 的
  payload+sidecar 并 wait；receiver 先 H2D 全部 source、wait，再 decode、wait。
  attention 在 decode 的 submit 完成之后才发起，显式隔开 kernel-kernel 依赖。
* **保底**：如果 escape 数超过该 destination 的 sidecar 容量（取 host raw slot 与
  `send_dev` slack 的较小者，最多 raw 的 1/4），sender 不改 raw 源，直接 D2H 原始流；
  metadata 写 `0xFFFFFFFF`，receiver 走原来的 raw H2D 路径。因此容量不足只损失压缩
  率，不改变结果。

### 10.2 正确性

* real step 0（50 blocks、3 cards、S=61039 padded）：`v_0`、`a_v_0`、`x_out_0`、
  `a_x_out_0` 与 RNE ladder baseline 以及同二进制无 codec 的 baseline **逐位相同**。
* synthetic `--dump-planes`（S=4096、1 layer）：P=3 codec vs P=1，56 个 head 的
  `planes_recv` 和 `o` 全部相同（168 head-planes，0 differ）；`RT_QKV_H=40` 强制
  raw fallback 时同样 0 differ。
* synthetic end-to-end：S=4096/1 层的 P=1 vs P=3（22,020,096 bf16 值）和
  S=32768/3×1 层的 P=1 vs P=3（176,160,768 bf16 值）逐位相同；`RT_QKV_H=59` 和
  `RT_QKV_H=40` 也逐位相同。

### 10.3 性能（real step 0，单层，3 cards）

同二进制、同 fixtures、只切换 codec 开关（当时用 `--qkv-cinfba` 开启；现在默认开启，
关闭用 `--no-qkv-cinfba` 或 `RT_QKV_CINFBA=0`），card 0 分层统计：

| 指标（每层） | codec off | codec on | delta |
|---|---:|---:|---:|
| layer | 899.2 ms | **874.8 ms** | **−24.4 ms（−2.71%）** |
| QKV d2h（含 encode） | 54.5 ms | 43.6 ms | −10.9 ms |
| QKV wait | 5.1 ms | 4.3 ms | −0.8 ms |
| QKV h2d（含 decode） | 62.2 ms | 48.4 ms | −13.8 ms |
| QKV tx | 578.3 MB | 435.0 MB（433.7 payload + 1.3 sidecar） | −143.3 MB |
| QKV rx | 594.0 MB | 447.0 MB（445.5 payload + 1.5 sidecar） | −147.0 MB |
| record escape | — | 0.219%（50 层合计 3,956,509 条） | — |
| codec encode / decode | — | 2.59 / 2.43 ms | — |

`0.219%` 是 step 0 的 50 层平均，低于 49 步直方图的平均 0.2552%（§3）；没有 raw
fallback。该轮两次运行的一步墙钟（65.4 s vs 114.7 s）不可比：weight fetch 分别是
347.1 和 1358.8 ms/层（host I/O 状态）。按层分项，QKV d2h+h2d 从 116.7 降到
92.0 ms/层；24.4 ms/层折算到 50 层是 1.22 s，约为 48.4 s 参考 step 的 **2.52%**。

**合成 cached-weight A/B**（S=32768、3 cards、3×1 层、resident 1 + 0.6 GiB cache，
weights 全命中，消除 fetch 噪声）：

| 指标 | codec off | codec on | delta |
|---|---:|---:|---:|
| card 0 layer | 353.01 ms | **340.34 ms** | **−12.67 ms（−3.59%）** |
| max-over-cards layer | 357.34 ms | **344.20 ms** | **−13.14 ms（−3.68%）** |
| QKV tx | 311.0 MB | 233.2 + 0.3 MB | −77.5 MB |
| QKV rx | 318.5 MB | 238.8 + 0.3 MB | −79.4 MB |
| record escape | — | 0.103% | — |
| codec encode / decode | — | 1.32 / 1.31 ms | — |

这轮输出 `y` 与无 codec baseline 逐位相同；`RT_QKV_H=59`（固定 H）时合成数据
escape 为 1.02–1.04%，输出仍逐位相同；`RT_QKV_H=40` 强制全部 escape 时走 raw
fallback，输出也逐位相同。

### 10.4 结论与后续

QKV-only 原型达到 §7 的 Go 条件：输出逐位不变，A2A QKV 字节从 1172.3 降到
882.0 MB/层，层时间实测省 24.4 ms（2.71%），合成 cached-weight 端到端层时间省
3.59–3.68%，高于 1% 的门槛。O 方向仍未压缩。49 步完整 compressed ladder 尚未跑；
当前验证是 step 0 全 50 层 + 多组合成 A/B。后续可做的明确项：

1. 把 encode 与 `pack_a2a` 融合/重叠，省一次 raw read（§6 的 2.4 ms 估计）以及
   sidecar count 的 D2H round-trip；
2. 如果以后压缩 buffer 本身需要跨 run 哈希，再把 atomic sidecar index 换成确定性
   prefix-sum；
3. O 方向仍按 §6 的建议不做；若以后要动，先处理它和 attention/O-d2h overlap 的
   生命周期。

日志、完整命令和逐位比较结果在
[`../out/a2a_cinfba/qkv_only_proto/`](../out/a2a_cinfba/qkv_only_proto/)（其中
`README.md` 有复现命令，`compare.txt` / `planes_*.txt` 是逐位比较输出）。
