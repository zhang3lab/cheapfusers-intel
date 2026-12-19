# TODO ①：checkpointed 注意力（4 段）—— **已修复（v1.1 + v1.2）**

> 2026-12-08 初稿 / 同日 **resolved**。
> 配套：`rt/README.md`、`design/` 的 v4 §10、`cheapattention-intel-xe_hpg/prod/README.md`。
>
> **结论**：不是 kernel 里 SLM / restore 的竞争，而是 **Level Zero 命令列表不保证
> 相邻两次 kernel dispatch 之间的顺序** —— `middle`/`last` 在入口 load 上一段的 fp32
> checkpoint，很多 WG 读到的是写了一半的数据。
> 修复分两步：
> * **v1.1（正确性）**：段间插 `zeCommandListAppendBarrier`，并删掉每 head 一次的
>   `fill_zero`（死代码 + 同样不受顺序保护）。4 段与 `whole` **逐位相同**，可复现。
>   代价：barrier 把 dispatch 之间的重叠去掉了，attention 160.8 ms。
> * **v1.2（把重叠拿回来）**：拆掉“段与段之间的依赖”本身 —— 4 段各自用 `first`
>   kernel 跑自己那段 key range、写自己的 checkpoint slot（互不读写），再用一个
>   `attn_combine` kernel 把 4 份 `(m, l, O)` 归约。段之间再无依赖，dispatch 重新
>   可以重叠，每层只剩 19 条 barrier。
>   attention **149.4 ms**，层 442.2 ms，30 步 **11.17 min**（`whole`：169.6 / 466.3 / 11.77）。
>   代价：归约多读 1.3 GB/层（5.6 ms），checkpoint 缓冲 2×4×16.5 MiB = 134 MB；
>   并且不再与 `whole` 逐位相同（求和顺序不同，差 ≤1 bf16 ULP）。
> **验收第 5 条（层 ≤ 435 ms / 10.9 min）仍未达到**（442.2 均值 / 447.0 最大），
> 见 §6。

---

## 0. 目标、收益、验收（原始）

**现象**：`--attn-segments 4`（first / middle / middle / last，按 256 tile 切）比 `whole`
（1 次 dispatch 跑全部 1024 tile）快 **24 ms/层（-5%）**：

| | 4 段 | whole | 差 |
|---|---:|---:|---:|
| attention / 19 head（P=3, S=32768） | 136.6 ms | 160.5 ms | **-23.9** |
| 层（+其它 op） | 432 ms | 456 ms | -24 |
| 30 步 | 10.8 min | 11.4 min | -0.6 |

**阻塞**：同一份 Q/K/V planes，同一组 4 段 dispatch，**多次运行结果不同**。

---

## 1. 根因（已定位）

Level Zero 的命令列表**只保证提交顺序，不保证两次 kernel dispatch 在设备上互斥**：
前一个 kernel 的 WG 还没退完，后一个 kernel 的 WG 就可以被发射到空出来的 EU 上
（`rt/README.md` 里“copy 与 kernel 之间要显式 barrier”是同一个坑的另一面）。
4 段路径的 `middle`/`last` **入口就 load** 上一段写出的 fp32 O 累加器和 m/l
checkpoint，于是：

* 段 k+1 的某个 WG 读到段 k 同名 WG 只写了一半的 `state`（32 KiB/WG）
  或 `ml`（1 KiB/WG）；
* 结果 = 那一块的 64×128 输出整片错掉，幅度 ≈ 值的 50%，**每次运行错的块不同**。

S=8192（128 个 WG，约 2 个 wave）时重叠最严重：**24–34/128 块**错；
S=32768（512 个 WG，约 9 个 wave）时实测十几轮都没触发 —— 但这是调度的运气，
不是正确性（同一份代码在 128 WG 下必错）。

### 证据

**A. 一条命令列表里连发 4 段（= 修好前的 `Attn::dispatch`），S=8192，跨进程 3 次**
（`attn_ck_test` 的 `ATTN_SYNC` 矩阵，输出 `o` 平面的 md5 去重）：

| 段间同步 | 3 次运行的 unique `o` |
|---|---:|
| `none`（原状态） | **3**（每次都不一样） |
| `zeCommandListAppendBarrier` | **1** |
| host `submit_wait` | **1** |
| host `submit_wait` + 把 checkpoint D2H 回来 | **1** |

**B. 分段串行重放（每段之间 host 同步、checkpoint 走 host 中转）：逐位一致**
`test/attn_ck_test` 单独跑某一段、从文件读入 checkpoint → 段 0/1/2/3 的
`state`/`ml`/`o` 在两进程间全部 bitwise 相同，说明
**每个段自己是确定的，checkpoint 的写/读布局也是精确的**，
唯一的问题就是“两次 dispatch 之间没有顺序”。

**C. 修好之后（`attn_test --scheme chain --segments 4`，段间 barrier）**

| S | pass1 vs pass2 | 4 段 vs whole | 跨进程 dump |
|---|---:|---:|---:|
| 4096 | 0/524288 | **0/524288** | — |
| 8192 | 0/1048576 | **0/1048576** | 3 次逐位相同 |
| 32768 | 0/4194304 | **0/4194304** | 2 次逐位相同 |

4 段和 `whole` **逐位相同**：checkpoint 是 fp32，存/取精确，所以分段链做的算术和
一次 dispatch 完全一样 —— 这也正是 `prod/README.md` §4 说的“4 segments vs 1
dispatch: bit-identical”。它在 prod 里之所以成立，是因为 `prod/launcher` 走
**OpenCL in-order queue**，dispatch 之间天然串行。

**D. 旧实验 (3)(4)(7) 全部无效（这是当初误判的原因）**

旧版 `attn_test` 只在**第二遍**（repeat pass）里响应 `ATTN_BARRIER` / `ATTN_HOSTSYNC`，
而 `ATTN_DUMP` 抓的是**第一遍**（没有 barrier 的那遍）。所以“加 barrier 还是不一致”
实际测的是“没加 barrier 的第一遍”。只有 (9)（段间多做一次 `o` 的 D2H）偶然有效 ——
因为 `l0.cpp::copy_ck()` 在每次 copy 前后各插了一条 `engine_barrier()`。

---

## 2. 修复内容

### v1.1 正确性

| 文件 | 改动 |
|---|---|
| `rt/src/attn.cpp` | 段间、以及 head 之间（`last` 读 / `first` 写同一个 checkpoint 缓冲）插 `zeCommandListAppendBarrier`；`whole`（1 段）不需要。 |
| `rt/src/card.cpp` | 删掉每 head 一次的 `fill_zero(state)`/`fill_zero(ml)`。`first` 段根本不 load checkpoint，那 16.5 MiB/head 的 fill 是纯浪费；而 `zeCommandListAppendMemoryFill` 同样**不受命令列表顺序保护**，会擦掉上一个 head 还在用的 checkpoint。删掉后输出逐位不变（已核对）。 |

### v1.2 去掉依赖（`RT_ATTN_SCHEME=split`，默认）

| 文件 | 改动 |
|---|---|
| `rt/src/attn.cpp` | 新增 `split_partial()`：用 **`prod_first_uc.bin`**（不 restore、只 checkpoint(false)）跑 `iters = seg_tiles \| (first_tile<<16)`，checkpoint 指针偏移到 `slot` —— **kernel 一行没改**，`first` 本来就是“算一份 partial 并写出 `(m,l,O)`”。新增 `split_combine()`：调 `attn_combine`。旧的 chain 保留为 `chain()`。 |
| `rt/kernels/pack.cl` | 新增 `attn_combine`：每 head 一次，128 线程/WG、一 WG 一个 query block；每线程 = (reader SG, lane)，把 4 个 slot 的 8 个 dword 用 `float8` 读进来、按 `α_j = exp2(m_j − M)` 加权、除 `l`、写 16 B `ushort8`。`m/l` 先协作搬到 SLM（4 KiB），因为相邻 reader 会重复读同一份 ml。 |
| `rt/src/card.cpp` | `attention()` 三条路径：`whole` / `split`（默认）/ `chain`（A/B）。split：每 head 发 4 个 partial（**之间没有任何 barrier**）→ 一条 `dev_barrier` → 发 combine。两层 slot 轮转（head 奇偶各一套），所以 head h 的 combine 与 head h+1 的 partial 可以重叠、却不碰同一套 slot，每层仍然只有 19 条 barrier。 |
| `rt/src/rt.h`、`rt.cpp` | `Shapes::attn_slots = 2 × segments`，`fixed_device_bytes` / `alloc_bufs` 按 slot 数分配（S=32768 时 134 MB，fixed 3.67 → 3.79 GiB）。 |
| `rt/test/attn_test.cpp` | 直接用 `Attn` 类（和 runtime 同一条码路）；`--segments` / `--scheme split\|chain\|whole` / `--barrier 0\|1` / `--timing`。 |
| `rt/test/attn_ref.py` | 生成 0/1/4/mid/last 五个块的 fp64 参考 + `ref_blocks.txt`。 |
| `rt/test/attn_ck_test.cpp`、`test/ck_chain.sh` | 新增：单段 + 显式 checkpoint 进出 / 分段链重放，就是用来做 §1 B 的定位。 |
| `rt/test/compare_planes.py` | 新增：`--dump-planes` 的逐 head 比较（A2A 后的 Q/K/V + O）。 |
| `rt/Makefile` | `attn_test` / `attn_ck_test` 也进 `all`。 |

`prod/gen_prod.cpp` **一行没动** —— 生成器本来就是对的，`prod` 的 OpenCL launcher
也一直是串行的。

---

## 3. 归约的数学（v1.2 为什么和 chain 等价）

每个 partial 段 j 自己算一份 softmax 的分块结果：
`m_j` = 该段 key range 内的 score 最大值（同一 token 的两个 score-owner SG 共享，
实测逐位相等），`den_j` = 该段相对 `m_j` 的指数和——**就是生成器 `finish()` 归一化用的
那个 raw 分母**（在生成器内部由两个 score-owner SG 的 SLM 行相加得到，见
`denominator()`），`O_j` = 相对 `m_j` 的加权 V 和。reader 只读导出的 `den`，
不再关心 SG 角色。
合并就是标准的 split-KV 归约：

```
M   = max_j m_j
α_j = exp2(m_j − M)
den = Σ_j α_j den_j[token]        // den 由生成器导出（raw，见 TODO_02），
O   = Σ_j α_j O_j / den          // 不再从 ml 读单个/两个 l
```

`state`/`ml`/`den` 的布局见 §9；`attn_combine` 用的就是 `finish()` 里那套
token/d/SG 映射，分母换成 **生成器导出的 `den[token]`**（`finish()` 实际归一化用的
那个 raw 值，见 [`TODO_02_den_export.md`](TODO_02_den_export.md)）。

---

## 4. 验收结果（对照 §0 的原始清单）

| # | 验收项 | 结果 |
|---|---|---|
| 1 | `attn_test ... 8192 uc --segments 4` 连跑 3 次跨进程逐位相同 | ✅ 3 次 `o` md5 相同；进程内两遍 0/1048576 |
| 1b | 同上 S=4096 / 32768 | ✅ 0/524288、0/4194304，跨进程一致 |
| 2 | 4 段与 `whole` 差在 bf16 带内，块 0/1/中/末块对 fp64 `cos>0.9999`、`max|diff| < 2e-3 + 6e-3|v|` | ✅ 5 块全部 `out-of-band = 0`、`cos ≈ 0.9999973`；4 段 vs `whole`：`max|diff|` 1.2e-4（S=8192）/ 6.1e-5（S=32768），即 ≤1 bf16 ULP（约 60% 的值差最后一位）。`--scheme chain` 下则是**逐位相同**。 |
| 3 | `rt --attn-segments 4 --dump-planes`：56 head 的 Q/K/V 与 O 平面 P=1 / P=3 一致 | ✅ `planes_recv` 56/56、`o` 56/56 逐位相同（`compare_planes.py`，S=32768）。`planes`（A2A **之前**）本来就只是本卡 shard，按设计不同。 |
| 4 | 端到端 P=1 vs P=3 逐位一致（S=4096/8192/32768） | ✅ 22020096 / 44040192 / 176160768 值全部 `bitwise IDENTICAL` |
| 4b | P=3 设计点连跑 3 次 | ✅ `y_p3.bin` 3 次同一 md5 |
| 5 | 性能：P=3 / S=32768 层 ≤ 435 ms，30 步 ≤ 10.9 min | ❌ 442.2 ms（mean）/ 447.0 ms（max），30 步 11.17 min —— 见 §6 |
| 6 | `rt` 默认切回 `--attn-segments 4` | ✅ |
| 7 | `pack_test /tmp/packref build/kernels` 仍逐位 PASS | ✅ q/k/v 三个 plane 全 PASS |

回归命令：

```bash
cd rt
# 段级：确定性 + fp64 带 + 4 段 vs whole（0/1/4/中/末块）
./build/attn_test /tmp/attn8k  /tmp/prod_ablate 8192  uc --segments 4
ATTN_DUMP=/tmp/a1.bin ./build/attn_test /tmp/attn8k /tmp/prod_ablate 8192 uc --segments 4
ATTN_DUMP=/tmp/a2.bin ./build/attn_test /tmp/attn8k /tmp/prod_ablate 8192 uc --segments 4
cmp /tmp/a1.bin /tmp/a2.bin                       # 逐位
./build/attn_test /tmp/attn8k /tmp/prod_ablate 8192 uc --segments 4 --scheme chain --barrier 0  # 对照：必错
ATTN_TIMING=1 ./build/attn_test /tmp/attn32k /tmp/prod_ablate 32768 uc --segments 4  # partial/combine 拆开计时
# 端到端
./build/rt --cards 1 --seq 8192 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/c1
./build/rt --cards 3 --seq 8192 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/c3
python3 test/compare.py /tmp/c1/y_p1.bin /tmp/c3/y_p3.bin
# planes
mkdir -p /tmp/pl1 /tmp/pl3
./build/rt --cards 1 --seq 32768 --layers 1 --steps 1 --resident 4 --cache-gib 0.6 \
    --warmup 1 --attn-segments 4 --dump-planes --out /tmp/pl1
./build/rt --cards 3 --seq 32768 --layers 1 --steps 1 --resident 4 --cache-gib 0.6 \
    --warmup 1 --attn-segments 4 --dump-planes --out /tmp/pl3
python3 test/compare_planes.py /tmp/pl1 /tmp/pl3
```

参考数据：`python3 test/attn_ref.py /tmp/attn8k 8192`；`/tmp/prod_ablate` 用
`prod/gen_prod /tmp/prod_ablate` 生成，或直接把 bins 参数指到 `prod/out`。

---

## 5. 性能实测（3 × A750, 8 GiB, S=32768, `--resident 50`, 3 次中位数）

| 配置 | attention 19 head | 层（mean） | 层（max） | 50 层/步 | 30 步 | `y_p3.bin` |
|---|---:|---:|---:|---:|---:|---|
| `--attn-segments 1`（whole） | 169.6 ms | 466.3 | 470.9 | 23.55 s | 11.77 min | 逐位 = chain |
| `RT_ATTN_SCHEME=chain`（v1.1，barrier） | 160.8 ms | 453.9 | 458.4 | 22.90 s | 11.46 min | 逐位 = whole |
| **split（v1.2，默认）** | **149.4 ms** | **442.2** | **447.0** | **22.35 s** | **11.17 min** | 3 次逐位相同 |
| `RT_ATTN_SCHEME=chain RT_ATTN_BARRIER=0`（原始，错） | 138.6 ms | 438.1 | — | 21.9 s | 10.95 min | — |

split 的分解（`ATTN_TIMING=1`，单 head，S=32768，隔离测量）：

| 部分 | 时间 | 说明 |
|---|---:|---|
| 4 个 partial（back-to-back，互相重叠） | ~9.0–9.6 ms | 每段单独 2.50 ms |
| `attn_combine` | 0.293 ms/head | 69 MB 读 + 8.4 MB 写 → **236 GB/s** |
| 每层 barrier | 19 条 | 每 head 一条（chain 是 4 条/head = 76 条） |

段数：4 和 8 打平（attn 149.4 vs 149.1），2 更差（154.6，8 MiB 的 K/V 窗口已经
不那么 L2 友好）。保留 4（v4 §10 / D3 要的 4 MiB/段 H2D 粒度）。

---

## 6. “24 ms”去哪了 / 为什么还没到 435

| 项 | ms/层 |
|---|---:|
| 原始（错的）chain，无 barrier | 138.6 |
| └ 那个数字里“相邻 dispatch 重叠”的部分 | −16 .. −20（**必须放弃**）|
| v1.1 chain + barrier | 160.8 |
| └ 去掉依赖省下的 barrier（76 → 19 条） | −5.7 |
| v1.2 split partials | 149.4 |
| └ v1.2 归约多读 4 个 slot | +5.6 |
| **v1.2 实测 attention** | **149.4** |

`RT_ATTN_BARRIER=0` 的 138.6 ms 里有 ~20 ms 是相邻 dispatch 的重叠，而那个重叠
正是读到半写 checkpoint 的原因 —— 它不是“还能拿回来的优化”，是**用错误换来的**。
v1.2 拿回来的是其中“合法”的那部分（段之间真正没有依赖，可以重叠），
但每 head 仍然必须有一条 barrier（combine 要等自己那 4 个 partial），
而且归约本身要读 1.3 GB/层。

差 435 还有 7 ms（mean 442.2）。可选的下一个 1–4 ms：

1. **slot 环更深**（4 个 head in flight 而不是 2）：每层 19 → ~10 条 barrier，
   约 −3 ms，代价是 checkpoint 缓冲 134 → 268 MB（cache −0.13 GiB，fetch +~15 MB ≈ +0.2 ms）；
2. **归约 kernel 更快**：目前 236 GB/s，若到 350 GB/s 则 −1.5 ms；
3. **别处的 8 GiB VRAM 账**（README「Next」2：chunk QKV/out 激活省 ~0.7 GiB
   → fetch −16 MB/layer ≈ −0.2 ms；真正的量在 copy 侧）。

再往下就是设计层面的事了（段数、K/V 窗口、H2D 粒度）。

---

## 7. 已作废的假设

原 §3 的四条假设全部**不是**根因，留档避免重复：

| 假设 | 判定 | 依据 |
|---|---|---|
| H1 `state`/`ml` store 没落到一致点 | 方向对了一半：**是“顺序”问题，不是写缓冲**。kernel 结束时写是可见的；真正缺的是 dispatch 之间的顺序 | §1 A/B |
| H2 `last` 的 `finish()` 与 restore 竞争（SLM 分母） | 否 | 段级重放逐位一致（§1 B） |
| H3 未初始化 SLM / GRF | 否 | 同上；`whole` 与 chain 逐位相同 |
| H4 `ml` 的 max 舍入 | 否 | 段级重放逐位一致；实测同一 token 的两个 SG 的 m 逐位相等 |

原 §4 的实验计划：E1/E2 已做（`attn_ck_test` + `ck_chain.sh`）；E3（cache policy
矩阵）不再需要；E4/E5 不再是方向。

---

## 8. 后续（可选，1–4 ms 级别）

见 §6 的三条。另：`attn_combine` 可以把 4 个 slot 的读和 `a2a_o` 的 O gather
合并考虑（现在是 combine 写 bf16 `o`、`a2a_o` 再 D2H），若把归约融进 gather 的
D2H 之前也许能省一次 8 MiB/head 的写+读往返。

---

## 9. 代码锚点（更新）

| 位置 | 内容 |
|---|---|
| `rt/src/attn.cpp` | `split_partial` / `split_combine` / `chain` / `whole`；`RT_ATTN_BARRIER` |
| `rt/src/card.cpp` `CardRun::attention()` | 三条路径；slot 轮转；`RT_ATTN_SCHEME` |
| `rt/kernels/pack.cl` `attn_combine` | 4 段 partial 归约 → bf16 O |
| `cheapattention-intel-xe_hpg/prod/gen_prod.cpp` L667–696 | `checkpoint(bool restore)`：`state` + `ml` 的 load/store |
| 同上 L699–724 | `oMessage` / `denMessage` / `tokenAddr`：token/d 地址的唯一来源 |
| 同上 L726–738 | `denominator()`：两行 SLM 相加 → raw 分母（`finish()` 与导出共用） |
| 同上 L740–747 | `exportDenominator()`：把 raw 分母写到 `den[token]`（first/middle 出口） |
| 同上 L748–790 | `finish()`：`denominator()` → `max(1,·)`/`inv` → bf16 O → nGEN epilogue |
| 同上 L843 / L881–884 | 段入口 `checkpoint(true)` / first-middle 出口 `checkpoint(false); exportDenominator()` |
| ABI（`den` 落地后，实际实现） | `state`：[wg][sg][block][lane][8 dwords]，per head = blocks × 32 KiB；`ml`：[wg][sg][lane][max, l]，per head = blocks × 1 KiB（归约只用 `m`）；**`den`：fp32[blocks × 64]，按 head 的 token 索引，per head = blocks × 256 B，是 `finish()` 实际归一化用的 raw 分母**（`first`/`middle` 出口由 `denominator()` 写出）；`iters` = 段内 tile 数 \| (首个绝对 tile << 16)；`block k = 2*b + e`（`b` = d 分块 0..3，`e` = token 分块 0..1） |
| token / d | `token = wg*64 + (sg%4)*16 + e*8 + lane`；`d = (sg/4)*32 + b*8 + j`；归约 `den = Σ_j α_j den_j[token]`、`O = Σ_j α_j numer_j / den` |
