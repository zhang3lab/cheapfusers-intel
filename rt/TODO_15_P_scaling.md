# TODO 15 — P=2..8 理论 scaling（2026-12-18）

基准：当前 package run（weight 包 + 97-slot AdaLN 包），225 W 功率墙，
T2VA 5s case，S=37,760，50 层，P=4 实测 steady step 19.2 s。
P=2/3 可直接用当前 4 卡机器；P=5..8 需要更多卡，下面的数是理论外推。

## 结论

| P | max token/card | max heads/card | steady step | 49 steps（cold step0） | 完整 case（49 步+VAE+prelude/cache warm，cold） | 完整 case（warm step0） |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 18,880 | 28 | 33.0 s | 1634 s | **1693 s（28.2 min）** | 1680 s（28.0 min） |
| 3 | 12,608 | 19 | 24.2 s | 1204 s | **1259 s（21.0 min）** | 1247 s（20.8 min） |
| 4 | 9,472 | 14 | 19.2 s | 955 s | **1011 s（16.9 min）** | 999 s（16.6 min） |
| 5 | 7,552 | 12 | 16.6 s | 828 s | **885 s（14.8 min）** | 874 s（14.6 min） |
| 6 | 6,336 | 10 | 14.4 s | 724 s | **784 s（13.1 min）** | 772 s（12.9 min） |
| 7 | 5,440 | 8 | 12.5 s | 630 s | **693 s（11.6 min）** | 682 s（11.3 min） |
| 8 | 4,736 | 7 | 11.4 s | 573 s | **639 s（10.6 min）** | 627 s（10.4 min） |

- P=2→8：step 2.91×，完整 case 2.65×；P=4→8：step 1.69×，完整 case 1.58×。
- P=4 完整 case 的 1011 s 是模型外推；当前 4 卡、无包默认实测 49 步完整
  case 是 1157.3 s（含 prelude 70.5 + AdaLN 23.8 + step0 97.4 + 48×steady +
  VAE 32.3+2.6），包方案把 prelude/AdaLN/step0 的固定开销降下来。
- 完整 case 包含 49 次 denoise（step0 + 48 steady）、prelude/cache warm、
  AdaLN package load、video VAE decode 和 audio VAE decode。49 steps 列只到
  最后一步，不含 prelude/VAE。

## 模型

当前 parallelization：权重 **replicated**；序列按 64 行切到 P 卡；attention
是 Ulysses：按 head 切到 P 卡。于是每卡：

- attention ∝ max heads/card；
- FFN/QKV/out/pack/norm/res 等 ∝ max token/card（取 max_tpc，不按平均）；
- QKV A2A ∝ token/card × (P-1)/P；
- O A2A ∝ heads/card × (P-1)/P；
- weight fetch 每卡每层约 483 MB，P=4 实测 53.0 ms；本模型假设它固定
  （不随 P 放大）；
- 每步还有固定的 heads 0.28 + setup 0.155 + tail 0.05，减去与 fetch 重叠
  0.15 s。

以 225 W 实测 step1 的 50 层计算 16.18 s 为锚，分解为：

| 部分 | P=4 秒 | scaling |
|---|---:|---|
| attention | 7.45 | max_heads/14 |
| token-linear（FFN/QKV/out/pack/norm/res/other） | 5.32 | max_tpc/9472 |
| QKV A2A（h2d+d2h+main wait） | 2.63 | tpc*(P-1)/P / (9472*0.75) |
| O A2A（h2d+wait+d2h） | 0.78 | heads*(P-1)/P / (14*0.75) |
| fetch | 2.65 | 固定（假设） |
| heads+setup+tail−overlap | 0.335 | 固定 |

`step(P) = 7.45*heads_ratio + 5.32*tok_ratio + 2.63*qkv_a2a_ratio +
0.78*o_a2a_ratio + 2.985`。P=4 回算 19.16 s，实测 19.2 s。

切分的 head/token 取整也是 P=3/5/6/7 偏离理想 1/P 的原因（max_heads 分别是
19/12/10/8，而不是 18.67/11.2/9.33/8）。

完整 case 的其它项：

- prelude/cache warm：5.0 + 3.88*P 秒（当前 cache warm 按卡串行，P=4 实测
  20.5 s；P=8 是 36 s）；
- AdaLN package load：0.5 s；
- step0 = steady + 3.9 s（首步 input pack/head/layer）；cold 包页再 +12.3 s；
- video VAE：21.5 + 43.2/P 秒（P=4 实测 build 14.5 + runners 3.9 + decode
  10.8 + stitch/write 1.6；只把 decode 按卡数缩放）；audio VAE 2.6 s 固定；
- 48 steep 步 + step0；49 步是 49 次更新。

计算脚本：[`../research/p_scaling/calc.py`](../research/p_scaling/calc.py)。

## 重要假设/风险

1. **fetch 固定 = 乐观**。每卡每层 483 MB 是 replicated 权重，P 卡合计每层
   P×483 MB（P=4 约 1.93 GB/层，P=8 约 3.86 GB/层）。P=4 实测 aggregate
   ~36.5 GB/s；若 host/PCIe/内存带宽成为瓶颈，fetch 会随 P 增大：
   - 若按 host aggregate 固定（fetch 时间 ∝ P/4）：P=8 step 14.0 s，
     完整 case ~12.8 min；P=2 step 31.7 s，完整 case ~27.1 min。
   - 固定 fetch 是下界；P=6..8 的数应当看成乐观估计。
2. **P=2 的 225 W**：P=2 每卡 compute 约 2×，可能触到 225 W 功率墙；P=4 实测
   225 W 不限制，但 P=2 的 33 s 可能偏乐观。
3. **P=8 host memory**：8 卡各 warm 4.43 GiB cache，共 35.4 GiB，另外还有
   26.9 GiB weight package page cache 和 checkpoint 映射；当前 host 只有
   62 GiB。P=8 需要确认 host 内存/页缓存压力。
4. **prelude 的 cache warm 受 host pageable H2D 带宽限制**（TODO_16 已测）：
   并行 warm 实测 4 卡每卡 3.8→14.3 s、aggregate ~1.2 GiB/s，prelude 20.5→20.9 s，
   没有收益。pinned staging 已在 TODO_16 的 2026-12-19 后续实现：warm 包页时
   4 卡每卡 cache warm ~1 s、prelude 8.3 s；但 cold package 首次 host 页 warm
   要 ~99–104 s（当前文件最后 ~3 GiB 的 extent 区只有 ~0.04 GB/s），所以 P=2..8
   表里 cold-case 的 prelude 数字需要按新实测重算。P=8 的 pinned cache warm
   尚未实测（memlock 更紧，可能退回 pageable）。
5. **VAE scaling** 只对 decode 部分按卡数缩放；build/runners/stitch/write 固定。
   P=8 的 video decode 固定开销仍在。
6. P=5..8 需要超过当前 4 卡的硬件；P=2/3 可直接在现有机器上跑。
7. 上面是 package run；无包默认的 P=4 完整 case 实测 1157.3 s，包方案 P=4
   模型 1011 s。无包时 scan/reservoir/AdaLN precompute 和 step0 的固定开销
   不随 P 缩放，P=2..8 的收益会更差。
