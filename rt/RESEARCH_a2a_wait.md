# RESEARCH — A2A wait 为什么高（4xA750，card3 的 PCIe 上游只有 x1；04:07 已恢复）

> 日期：2026-12-25  
> 相关：TODO_19 的 1-step/50-block 测量，TODO_18 §6.3 的 Ref2VA 性能记录  
> 结论：**`wait` 不是 A2A 传输时间，而是 barrier 空转；4 张卡里 card3
> （PCIe `0000:8e:00.0`）的 host<->device 拷贝只有 ~0.7 GB/s，其他三卡
> ~10 GB/s。它每次到达 barrier 都晚 1 s 左右，其他卡在等它。实际 A2A copy
> 仍按 S 增长、attention 按 S² 增长，和理论一致；把 card3 从卡集合里去掉后
> T2VA 1-step 从 93.8 s 降到 23.9 s。**
>
> **2026-12-25 04:07 恢复复测：已恢复。** root port `0000:80:03.0` 回到
> x16 Gen3；`copy_bench` card3 9.71/10.76 GB/s；4-card T2VA 1-step 19.2 s、
> Ref2VA 1-step 38.6 s（barrier wait 2.6/7.1 ms）。详见 §8。

## 1. 问题

之前的记录里有一个直觉矛盾：

- attention 的计算量/时间 ∝ S²；
- QKV/O 的 A2A 数据量 ∝ S；
- 因此 S 从 37760（T2VA 5 s）增加到 58880（Ref2VA 90+90 帧）时，A2A 的
  占比应该下降；
- 但日志里的 `wait` 很大：T2VA 约 1068 ms/layer，Ref2VA 约 1371 ms/layer，
  而且 `waito` 也有 425/666 ms/layer。

要区分两个概念：

| 字段 | 含义 |
|---|---|
| `d2h` / `h2d` | A2A 真正的 D2H / H2D 拷贝时间（QKV 或 O） |
| `wait` / `waito` | 在 `bar_qkv` / `bar_o` 上的 barrier 空转时间；不是传输时间 |

如果 `d2h`/`h2d` 按 S 增长，而 `wait` 不按 S² 增长，那么高 `wait` 大概率不是
attention/A2A 工作量，而是**某张卡到 barrier 的时间太晚**。

## 2. 实验

固定 4xA750，`--real --cards 4 --resident 50 --blocks 50 --nsteps 1 --step 0`，
weight/AdaLN packages 使用 v2；日志在 `.tmp/`。

- 4-card T2VA：`t2va_cardstats_b50.log`，`RT_CARD_STATS=1`；
- 4-card Ref2VA：`ref2va_pkg_step1_b50.log`（LineartAnime strength=1）；
- 3-card T2VA / Ref2VA（只使用 card 0/1/2，去掉 card3）：
  `t2va_cardstats3_b50.log`、`ref2va_cardstats3_b50.log`；
- 独立拷贝带宽：`build/copy_bench`（256 MiB pinned host，H2D/D2H 各取 3 次最好值）；
- PCIe 链路：`/sys/bus/pci/devices/.../current_link_width`、`xpu-smi topology -m`。

## 3. 结果

### 3.1 理论缩放：card0 的 copy 确实 ∝ S，attention 确实 ∝ S²

| 指标（card0，ms/layer） | T2VA S=37760 | Ref2VA S=58880 | 比值 | 理论 |
|---|---:|---:|---:|---|
| `attn` | 149.2 | 358.2 | **2.40** | S² = 2.43 |
| QKV `d2h` | 23.1 | 35.9 | **1.55** | S = 1.56 |
| QKV `h2d` | 25.3 | 39.2 | **1.55** | S = 1.56 |
| A2A tx bytes（含 O） | 331.2 MB | 515.5 MB | **1.56** | S = 1.56 |
| `(d2h+h2d)/attn` | 0.324 | 0.210 | **下降** | 应下降 |
| `wait` | 1068.4 | 1370.6 | 1.28 | 不是 A2A |
| `waito` | 425.3 | 666.2 | 1.57 | 不是 attention S² |

结论：**真正的 A2A copy 占比确实随 S 下降**，attention/copy 的数值都符合理论。
`wait` 的比值既不是 S 也不是 S²，说明它主要不是这些工作量之一。

### 3.2 分卡计数：card3 是唯一晚到的卡

T2VA 4-card（`RT_CARD_STATS=1`，每项 ms/layer）：

| card | total | fetch | wait | waito | d2h | h2d | attn | h2do | qkv | ffn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1811.1 | 52.2 | 1068.4 | 425.3 | 23.1 | 25.3 | 149.2 | 11.9 | 28.1 | 62.3 |
| 1 | 1811.2 | 52.2 | 1068.3 | 425.2 | 23.2 | 25.4 | 149.2 | 11.9 | 28.1 | 60.7 |
| 2 | 1810.2 | 53.1 | 1067.5 | 423.9 | 22.6 | 26.1 | 149.8 | 12.0 | 28.1 | 60.8 |
| 3 | 1174.2 | **691.7** | **0.0** | **0.0** | **323.0** | **328.9** | **270.9** | **145.4** | 28.1 | 60.0 |

- card 0-2 的 `wait` 很大，card3 的 `wait` 是 0：card3 是最后到达 barrier 的
  straggler；其他卡在等它。
- card3 的 `qkv`/`ffn` 与三张快卡一样（28.1 ms / 60 ms），**不是算力慢**；
  慢的是 host<->device 拷贝：fetch 691.7 vs 52.2、d2h 323.0 vs 23.1、
  h2d 328.9 vs 25.3、h2do 145.4 vs 11.9。
- `attn` 慢 122 ms：`o_overlap` 的 O 拷贝在 attention 的 command list 里，card3
  的 O D2H 走慢链路，所以 attention 的时间也包含这段慢拷贝。
- 注意 `total` **不包含 fetch**（`fetch_weights` 在 `real_layer` 外）：
  card3 的 `fetch + total = 691.7 + 1174.2 = 1865.9 ms/layer`，与整个 50 层
  step = 93.8 s（1876 ms/layer）一致；card 0-2 的 1811 ms 主要被 wait 填满。
- 把 waito 分解：card3 的 h2d 慢 `328.9-25.3=303.6 ms`，attention 慢
  `270.9-149.2=121.7 ms`，合计 **425.3 ms ≈ card0 的 waito 425.3 ms**。
  bar_qkv 在 h2d 之前，所以 h2d 的慢会直接变成下一段 `waito`。
- 把 bar_qkv 的 wait 分解：card3 的 fetch 差 639.5 + d2h 差 299.9 + 上一层的
  h2do 差 133.5 ≈ **1072.9 ms ≈ card0 的 wait 1068.4 ms**。也就是说，QKV
  barrier 的等待主要是 card3 的慢 fetch + 慢 D2H + 上一层慢 O-H2D；其中最大
  的一项是 **weight fetch（639.5 ms）**，不是 A2A。
- 总账：card0 的 `wait + waito = 1493.7 ms/layer`；card3 的五个慢 phase 的
  额外时间 `fetch 639.5 + d2h 299.9 + h2d 303.6 + h2do 133.5 + attn(O D2H)
  121.7 = 1498.2 ms/layer`，几乎完全闭合。4 卡比“健康快卡”多出的时间全部
  来自 card3 的 host<->device 拷贝。
- 结论：**barrier wait 是 card3 慢拷贝的同步代价，不是 A2A 数据量本身。**

### 3.3 隔离拷贝带宽：card3 只有 ~0.7 GB/s

`build/copy_bench`（256 MiB pinned host → device → host）：

| card | H2D GB/s | D2H GB/s |
|---|---:|---:|
| 0 | 9.78 | 10.81 |
| 1 | 9.78 | 10.81 |
| 2 | 9.60 | 10.78 |
| 3 | **0.70** | **0.71** |

card3 的拷贝带宽约为其他三卡的 1/14。这解释了 fetch/d2h/h2d/h2do 的同比
1/14 退化，以及 attention 里 O 拷贝的额外 ~122 ms。

### 3.4 PCIe 链路

四张卡的 BDF：card0 `08:00.0`、card1 `0f:00.0`、card2 `88:00.0`、card3
`8e:00.0`。它们各自的 PCIe root port：

| root port | 下游 card | current width / speed |
|---|---|---|
| `0000:00:02.0` | card0 | **x16** Gen3 |
| `0000:00:03.0` | card1 | **x16** Gen3 |
| `0000:80:02.0` | card2 | **x16** Gen3 |
| `0000:80:03.0` | card3 | **x1 Gen3** |

card3 的上游 root port `0000:80:03.0` 只训练到 x1 8.0 GT/s（max 支持 x16），
理论单向 ~0.98 GB/s；实测 0.70-0.71 GB/s，吻合。其他 root port x16 Gen3 理论
~15.75 GB/s，实测 9.6-10.8 GB/s，也吻合。

`xpu-smi topology -m` 显示 card2/card3 都在 NUMA node1、都通过 PHB 连接；card2
却很快，所以这不是“跨 socket/NUMA”导致的。瓶颈在 card3 的具体 PCIe 路径
（root port / 转接卡 / switch 上联）。端点自身的 `current_link_*` 在这台机器上
四张卡都报 x1 2.5 GT/s，不能单独作为判据；root port 的 x1 差异和 copy bench
的结果一致。

### 3.5 控制实验：去掉 card3

| 运行 | cards | prelude s | step 0 s | 备注 |
|---|---:|---:|---:|---|
| T2VA 4-card | 4 | 15.8 | **93.8** | card3 拖慢 |
| T2VA 3-card（0/1/2） | 3 | 7.5 | **23.9** | 没有 card3 |
| Ref2VA 4-card（LoRA s=1） | 4 | 29.4 | **140.1** | card3 拖慢 |
| Ref2VA 3-card（LoRA s=1） | 3 | 76.6 | **52.2** | 没有 card3；prelude 受页缓存影响 |

（3-card 的 prelude 比 4-card 长/短与页缓存/卡初始化有关，不用于比较；看 step。）

去掉 card3 后 T2VA step 直接降到 23.9 s，Ref2VA 降到 52.2 s；3-card 的数值
与 4-card 的 |v|/|a_v| 相同（输出正确性不受影响）。3-card 需要每个卡多承担
heads（19/19/18 vs 14/14/14/14）和更大 A2A，所以它比“健康的 4-card”略慢：
4-card 快卡的非 wait 临界路径约为 fetch 52 + (1811-1068-425)=370 ms/layer，
50 层约 18.5 s；这与 TODO_14 历史上的 19.2 s 一致。Ref2VA 的 4-card 快卡
临界路径约为 55 + (2725-1371-666)=743 ms/layer，50 层约 37 s（这是**估计**，
需要修好 card3 后复测）。当前 140 s/step 的 4-card 数字不能代表健康机器。

## 4. 结论

1. **用户的理论是对的**：真正 A2A copy 的时间占比随 S 下降；attention 的
   S² 缩放也被实测验证（2.40x vs S² 2.43x）。
2. **高 `wait` 不是 A2A 的 S 缩放问题**：`wait` 是 barrier 空转，几乎全部
   由 card3 的 PCIe x1 链路造成的慢 fetch/D2H/H2D 解释。
3. 只要 card3 还在 4 卡集合里，无论 attention 多快，其他三张卡都会在
   bar_qkv/bar_o 上等它；继续调 attention/A2A 算法在这个状态下不会解决
   `wait`，应优先修链路/换卡或暂时用 3 卡。
4. 旧的 19.2 s T2VA 与“四张快卡”的临界路径一致；当前 93.8 s 可由 card3 的
   x1 链路解释。修好链路后应复测 TODO_14 和 TODO_18 的数字。

## 5. 建议

- **先修硬件/拓扑**：检查 `0000:80:03.0`（card3 = `0000:8e:00.0`）的插槽、
  转接卡/riser、PCIe switch 上联和 BIOS bifurcation；目标是 root port 训练到
  x16 Gen3，拷贝带宽应回到 ~10 GB/s。
- **临时 workaround**：用 `--cards 3`（当前枚举为 card0/1/2），T2VA 1-step
  23.9 s、Ref2VA 1-step 52.2 s；比当前 4 卡快 3-4 倍。注意这是 P=3 的 head
  分布，不是健康 4 卡的等价替代。
- **不要基于当前 4 卡 `wait` 调整 attention/A2A kernel**；这是同步等待，不是
  计算瓶颈。可以先修链路后再看 4 卡等待是否降到 ms 级。
- **运行时自检（可选）**：启动时用 `build/copy_bench` 的同样方法对每卡做一次
 小拷贝，若某卡明显慢于中位数则告警并提示 `--cards 3`；也可以在日志里打印
  每卡的 copy 带宽。当前诊断入口：`RT_CARD_STATS=1`（逐卡 phase 统计）和
  `build/copy_bench`。把 card index 映射到 BDF 需要额外查询，暂未做自动 BDF
  定位。
- 如果暂时不能修硬件，可考虑减少 card3 的 payload（例如只让它做少量工作），
  但当前 A2A/head 切分是静态的，3 卡模式更直接。

## 6. 复现

```bash
cd /mnt/dache/cheapfusers/rt
# 隔离拷贝带宽（256 MiB，best of 3）
make -s build/copy_bench
./build/copy_bench

# 4 卡、逐卡 phase 统计（T2VA）
RT_CARD_STATS=1 ./build/rt --real --cards 4 ... --nsteps 1 --step 0 \
  --weight-pkg ../out/pkg_t2va_w.cinfba \
  --adaln-pkg ../out/pkg_t2va_a49.cinfba

# 去掉 card3
RT_CARD_STATS=1 ./build/rt --real --cards 3 ... --nsteps 1 --step 0 \
  --weight-pkg ../out/pkg_t2va_w.cinfba \
  --adaln-pkg ../out/pkg_t2va_a49.cinfba

# PCIe root port 宽度
for bdf in 00:02.0 00:03.0 80:02.0 80:03.0; do
  echo -n "$bdf "; cat /sys/bus/pci/devices/0000:$bdf/current_link_width
done
xpu-smi topology -m
```

日志：`.tmp/t2va_cardstats_b50.log`、`.tmp/t2va_cardstats3_b50.log`、
`.tmp/ref2va_cardstats3_b50.log`、`.tmp/ref2va_pkg_step1_b50.log`。

## 7. 相关代码/改动

- `src/real_main.cpp`：`RT_CARD_STATS=1` 会打印每张卡的 phase 平均值
  （fetch/total/wait/waito/d2h/h2d/attn/...），本次调查靠它定位到 card3。
- `test/copy_bench.cpp` + Makefile `build/copy_bench`：每卡 pinned H2D/D2H
  带宽基准。
- 本次调查没有修改 A2A/attention 算法，也没有改变 package 的身份/格式。

## 8. 恢复复测（2026-12-25 04:07）

硬件/链路修复后复测：

- root port `0000:80:03.0`（card3）现在是 **x16 Gen3**；四个 root port 都是
  x16 8.0 GT/s。
- `build/copy_bench`：

```text
card 0: H2D 9.83 GB/s, D2H 10.82 GB/s
card 1: H2D 9.83 GB/s, D2H 10.82 GB/s
card 2: H2D 9.71 GB/s, D2H 10.82 GB/s
card 3: H2D 9.71 GB/s, D2H 10.76 GB/s
```

- 4-card T2VA 1-step（50 blocks，`RT_CARD_STATS=1`）：step **19.2 s**，
  prelude 17.5 s；card0 321.8 ms/layer（wait 2.6、o-wait 3.9），四卡
  total 319-322 ms/layer 基本平衡。日志
  `.tmp/t2va_cardstats_recovered.log`。
- 4-card Ref2VA 1-step（50 blocks，packages + LineartAnime strength=1）：
  step **38.6 s**，prelude 45.7 s；card0 698.3 ms/layer（wait 7.1、o-wait 3.6），
  四卡 total 695-698 ms/layer 基本平衡；`|v|=1.0281`、`|a_v|=0.8178` 与之前
  相同。日志 `.tmp/ref2va_cardstats_recovered.log`。
- 之前 4-card 的 93.8 s / 140.1 s 是 card3 x1 链路造成的；恢复后 T2VA 回到
  TODO_14 的历史 19.2 s，Ref2VA 回到当时估计的 ~37 s（实测 38.6 s）。3-card
  workaround 不再需要。
- `--cards 3` 仍可用于其他降级场景，但健康 4 卡现在明显更快。
- 复测日志：`.tmp/pcie_recovered.log`、`.tmp/copy_bench_recovered.log`、
  `.tmp/t2va_cardstats_recovered.log`、`.tmp/ref2va_cardstats_recovered.log`。
