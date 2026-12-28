# TODO 16 — cache warm 并行（2026-12-19）

## 改了什么

`real_main.cpp` 里原来：

```cpp
for (int c = 0; c < cfg.P; ++c) runs[c]->warm_cache();
runs[0]->real_text_emb(...);
```

改成每卡一个线程并行 warm；card0 warm 完成后立刻启动 text prelude，其它卡
继续 warm（`runs[0]` 的 text 只需 card0）。输出已验证逐位不变。

## P=4 实测（package run，2-step，weight+97-slot AdaLN 包）

| | 串行（旧） | 并行（新） |
|---|---|---|
| card0 cache warm | 3.83 s | 14.33 s |
| card1 | 3.65 s | 14.35 s |
| card2 | 4.02 s | 14.66 s |
| card3 | 4.03 s | 14.68 s |
| 4 卡 warm 总 wall | 15.5 s | 14.7 s |
| aggregate 带宽 | ~1.14 GiB/s | ~1.20 GiB/s |
| prelude | 20.5 s | 20.9 s |

**结论：并行 warm 没有收益。** 4 张卡并行时每张卡从 3.8 s 变成 14.3 s，
aggregate 仍只有 ~1.2 GiB/s。card0 的 text 与其它卡 warm 只重叠了 ~0.3 s。

## 原因

`CardRun::warm_cache()` 直接 `copy_h2d` 从 **host pageable 的包 mmap** 拷到
每张卡；这条路径的 aggregate host→device 带宽只有 ~1.2 GiB/s，4 卡共享。
而 step 里的 fetch 路径走 pinned staging，package run 实测是 ~9 GB/s。
所以 cache warm 不是“每卡 H2D 引擎慢”，而是 **pageable 源 + 共享拷贝路径**
限住了；把 4 个 warm 线程并行只是在 4 张卡之间分同一份带宽。

同样，card0 text 5 s 与其它卡 14.7 s 的 warm 重叠只有 ~0.3 s；card0 自己的
14.3 s warm 不能被 text 隐藏（同一张卡，warm 先在 card0 上完成）。

## 本次 run 的其它数字

- **step0 76.2 s**：这次 26.9 GiB weight package 的文件页已不在 page cache，
  step0 从包文件读 miss；card0 fetch 1118 ms/层（stage-wait 1066 ms，
  0.43 GB/s/卡）。step1 18.7 s（steady 19.2 s）。
- 输出 8 个数组与 full 49-step baseline 逐位相同。
- step0 的 76.2 s 是 package 页缓存冷读，不是并行 warm 造成的；之前 warm
  页缓存时 step0 是 23.1 s（225 W run），第一次冷包是 35.4 s。
- 因此 P=4 package 完整 case：prelude 20.9 + step0 76.2 + 48*19.2 + VAE
  34.9 ≈ 1054 s（cold package pages）；step0 热时约 1000 s。

## 2026-12-19 后续：pinned staging cache warm + step0 host warm（已做）

### 改动

1. **cache warm 走 pinned staging**（`CardRun::warm_cache`）
   - 正常路径直接借用 `PinnedStage` 的两个 pin ring buffer：producer 在 init
     时已经预 fault 它们（新增 `faulted` / `warm_buffers`），而 cache warm 发生
     在任何 layer request 之前，两个 buffer 空闲，不需要额外 memlock。
   - 每个 tensor 的 cached prefix 按 ≤64 MiB 切块；host memcpy 下一块与上一块
     的 copy-queue H2D 重叠，每卡一个线程。
   - 没有 ring（`--overlap-fetch`、reservoir 已 pinned、ring 分配失败等）时用
     私有 2×32 MiB pinned buffer；再失败才退回旧的 pageable H2D。
     `RT_NO_WARM_PIN=1` 强制旧 pageable 路径做 A/B。
2. **step0 host 权重 warm**（`real_weight_pkg_warm`）
   - package mmap 整段用 `mincore` 找缺失的 16 MiB chunk，只对缺失 chunk 用
     4 线程 `pread` + `POSIX_FADV_WILLNEED` 读进 page cache，再用
     `MADV_POPULATE_READ` 填本进程 PTE；已 resident 时只做 PTE pass。
   - 在 package load 后、card init 前启动后台线程，在 cache warm 之前 join。
     先前实测 host warm 与 cache warm 同时冷读同一 mmap 会把磁盘压到
     ~0.25 GB/s（8 条不同顺序的流），所以两者串行：先让 package 页进
     page cache，cache warm 直接读内存。
   - `RT_NO_PKG_WARM=1` 关闭 host warm，`RT_PKG_WARM_THREADS=N` 调线程数。
3. **step0 GEMM primitive 预热**（`Gemm::prepare/prepare_plain` +
   `CardRun::warm_step_gemms`）
   - `run/run_plain` 的 oneDNN primitive 创建拆成 `ensure_*`；prelude 里按本卡
     实际 chunk 序列预建 QKV/out/FF/input-pack/heads/audio 的所有 shape（只建
     primitive，不 launch GEMM）。
   - 卡 1+ 在 cache warm 后、卡 0 在 text prelude 后并行建。否则 step0 第一次
     pack/head GEMM 的 oneDNN JIT 会落在 step0 上（实测 pack +3.0 s、
     heads +0.7 s、首层 +0.3 s）。

### P=4 package 2-step 实测（97-slot AdaLN 包）

| | 旧（并行 pageable，cold 包页） | 新（warm 包页） | 新（cold 包页） |
|---|---:|---:|---:|
| prelude | 20.9 s | 8.3 s | 104.9 s |
| 每卡 cache warm | 14.3–14.7 s | 1.15–1.79 s（多次 0.84–1.8） | 1.08–1.25 s |
| step GEMM prewarm（在 prelude 内） | — | 1.09–1.43 s | 1.02–1.46 s |
| step0 | 76.2 s（cold）/ 23.1 s（warm 页） | 19.2 s | 19.1 s |
| step1 | 19.2 s | 19.2 s | 19.2 s |
| step0 pack | 3.006 s | 0.023 s | 0.022 s |
| step0 heads | 0.99 s | 0.29 s | 0.24 s |
| step0 layers | 72.04 s | 18.72 s | 18.71 s |
| 2-step total | 135.4 s（cold） | 47.6 s | 144.1 s |

- warm 包页：step0 19.2 s = step1 19.2 s，**step0 已等于稳态**；输出 8 个数组
  （2 步）与旧 baseline 逐位相同；cold 包页的新 run 也逐位相同。
- host warm 自身：
  - 已 warm：26.92 GiB 全 resident，只做 PTE pass，PTE pass 0.76 s、函数内
    total 1.2 s；从 package load 到 join 约 2.6 s。
  - cold：26.92 GiB 全读，99.1 s，page cache 0 → 26.92 GiB，PTE pass 0.79 s。
    慢点不均匀：前 ~24 GiB 约 2.6 GB/s，最后 ~3 GiB 只有 ~0.04 GB/s。
    `filefrag -v` 显示这段最后 3 GiB 位于物理 4K block
    447,985,664–449,786,432（约 1.835–1.842 TB，磁盘总容量 2.048 TB 的
    89.6–89.9%）。同物理区间的 `pkg_t2va_a49.cinfba`（449.88M blocks 起）
    也是 ~37 MB/s，而 checkpoint shard 在 362–386M blocks 是 ~0.46–1.7 GB/s；
    `dd iflag=direct`（4/16/64 MiB block）同速，`pread` 线程数 4→16 不变，
    page cache 已 drop 且 direct I/O 也慢。`journalctl -k` 在重读期间还出现
    `nvme nvme0 ... timeout, aborting req_op:FLUSH/WRITE`。这指向**该物理
    LBA 区间的盘/media/firmware 问题**（不是文件 extent 微碎、page cache、
    readahead 或线程数）。SMART 结果（2026-12-19）却是：critical_warning 0、
    media_errors 0、num_err_log_entries 0、available_spare 100%、
    percentage_used 0%、温度 19/29°C。short self-test 结果 `Operation Result 0`
    （通过，code 1，POH 0x2a5e=10846 h）。也就是说 SMART/self-test 都看不到
    坏块/磨损/过温/媒体错误。
  - 进一步 A/B：旧 package 尾段 256 MiB `iflag=direct` 仍要 6.8 s（~38 MiB/s）；
    但在同一个 `out/` 目录新写 256 MiB（zeros、random、以及把旧尾段 256 MiB
    拷进去）得到的物理 extent 在 450.0–450.2M blocks（比旧尾段还高），
    direct 读只要 0.10 s（~2.5 GiB/s）。因此不是“高 LBA 区间都慢”，慢的是
    **旧 package 当前占用的这批物理块/盘内映射状态**；SMART 看不到成功但
    需要内部重试的慢读。fresh copy 可能仍在 SLC 写缓存，需在更大写入/掉电后
    复测才能确认长期有效。
  - 处理建议：短期 cold 包页 run 用 `RT_NO_PKG_WARM=1` 避免 ~99 s prelude；
    若要保持 host warm，把 package 重写/拷到新文件（换新 extent），再复测
    尾段速度。代码只负责跳过已 resident 的 chunk。
  - 最小复现：`research/nvme_slow/run.sh`（单线程 `O_DIRECT`、24 GiB 偏移、
    256 MiB、4 MiB block；实测慢尾 36.8 MiB/s，同文件头部 2115 MiB/s）。
  - 2026-12-19 清理空间（盘用量降到 ~54%）、TRIM、固件 `ZTA10613` ->
    `ZTA10667` 后复测：旧 package 尾段仍 ~37.3 MiB/s，`filefrag` 仍是同样的
    317 extents（物理范围没变）；新写 256 MiB 文件落在物理 ~7.8M blocks，
    `O_DIRECT` 读 ~0.10 s（~2.5 GiB/s）。清理/TRIM 不会迁移已分配文件块，
    固件升级也不会重写旧数据；要修复只能把 package 重写到新 extent。
  - 随后已重写：`cp --reflink=never` 到新文件（116.5 s），`cmp` 逐字节相同，
    新文件 2390 extents，慢偏移处现在 2494 MiB/s（头部 2599 MiB/s）。新文件
    已替换 `out/pkg_t2va_w.cinfba`，旧文件保留为
    `out/pkg_t2va_w.old.cinfba`；最小复现 `run.sh` 默认改读旧备份，仍 37.3
    MiB/s。旧备份删除后慢读复现就随之消失（新包不再复现）。
  - **2026-12-25（TODO_19）**：v1 包格式兼容已删除；`pkg_t2va_w.old.cinfba`
    仅作为慢读复现的原始文件保留（不能再被 rt 加载）；active
    `out/pkg_t2va_w.cinfba` 已按 v2 重新生成。
  - 重写后 P=3 1-step 验证（当时只有 3 张卡可用）：prelude 11.5 s（package
    warm 0 GiB missing，仅 PTE 0.73 s），cache warm 3.68 GiB/卡 1.4–1.8 s，
    step0 24.1 s（P=3 稳态模型 ~24.2 s）；4 个输出数组与
    `out/t2va_sglang_p3_s49_s0`、`out/t2va_sglang_p4_s49_s0` 都逐位相同。
  - 重写后 cold package（先 `posix_fadvise(DONTNEED)` 整个新包）P=3 1-step：
    package warm 读 26.92 GiB 用 10.8 s（~2.5 GiB/s）、page cache
    0→26.92 GiB、PTE 0.81 s；prelude 15.5 s，cache warm 0.78–0.86 s/卡，
    step0 24.1 s，总 40.5 s。输出与 warm run、P=3/P=4 参考全部逐位相同。
    修复前同一 cold 场景的 host warm 是 ~99–104 s（旧包尾段 ~0.04 GB/s）。
- 结论：
  - pinned cache warm 把 4 卡 cache warm 从 ~15 s 降到 ~1 s；warm 包页时
    prelude 从 20.9 s 降到 8.3 s。
  - step0 的 package 页冷读和首步 GEMM JIT 都被移到 prelude，step0 与稳态
    持平。
  - **代价**：旧 package 字节落在慢 extent 时，cold host warm 要 ~99–104 s
    （尾段 ~0.04 GB/s），2-step total 从 135.4 s 变成 144.1 s；把 package
    重写到新 extent 后，cold host warm 已降到 10.8 s，cold P=3 1-step 总时
    40.5 s。日常入口 `run_t2va_sglang.sh` 现在默认启用
    `out/pkg_t2va_w.cinfba` + `out/pkg_t2va_a49.cinfba`（`WEIGHT_PKG=` /
    `ADALN_PKG=` 设空可退回 on-the-fly）；`RT_NO_PKG_WARM=1` 仍可关闭 host
    warm，`RT_NO_WARM_PIN=1` 可关闭 pinned cache warm。
  - `TODO_15` 的 P=2..8 表里依赖旧 pageable prelude 的数字需要按新实测更新；
    P=8 的 pinned cache warm 未实测（host memlock 会更紧，ring/私有 pinned
    buffer 都可能分配失败并退回 pageable）。

日志：
[`../research/precomputed_packages/pkg_pinned_warm_2step.log`](../research/precomputed_packages/pkg_pinned_warm_2step.log)、
[`../research/precomputed_packages/pkg_pinned_warm_2step_cold.log`](../research/precomputed_packages/pkg_pinned_warm_2step_cold.log)。
