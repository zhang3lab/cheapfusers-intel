# TODO 19 — Package 生成标记机制（variant / composition / generation tag）

> 日期：2026-12-25  
> 状态：**package format v2、variant/composition/model_tag/generation_tag、
> sidecar manifest 已实现；Ref2VA weight/AdaLN package 已生成；FL2VA active
> packages 已按 v2 重新生成，v1 兼容已删除。** 多 LoRA / 混合权重的 recipe
> 字段和校验策略已设计，但当前只接受 `composition=base` 的包。

## 0. 结论先行

1. **package 是派生工件，不能再只靠 checkpoint 的 metadata 签名认身份。**
   FL2VA 和 Ref2VA 的 config、key 集合、shard 名、shape 完全相同，现有
   `model_signature()` 对两者输出相同值。v2 把 `variant` 混进签名，并记录在
   package header/manifest 里；v1 package format 已退役，旧文件会被明确拒绝。
2. **把“权重状态”和“这次打包”分开标记：**
   - `model_tag`：权重状态的身份（variant + composition + 元数据签名 +
     transform recipe digest）。weight package 和 AdaLN package 对同一个权重
     状态共享这个 tag；
   - `generation_tag`：具体 package 的身份（`model_tag` + package kind +
     format + generator version + geometry / schedule）。
3. **header 只放固定大小、加载时能校验的 tag；完整 recipe/来源放 sidecar
   `<pkg>.manifest.json`。** 加载时重算 `model_tag` / `generation_tag` 与 header
   比对；manifest 如果存在，也逐字段校验。manifest 记录 model 目录、variant
   来源、argv、host、时间、几何参数和 schedule ts。
4. **LoRA 的默认语义不变：`--lora` 是 runtime attach，package 仍是 base-only。**
   将来若做“合并后打包”，必须显式把 composition 设为 `lora_merged` /
   `weight_mixed`，把 ordered adapter recipe 的 digest 写进 `transform_digest`；
   runtime 收到非 base 包时会拒绝，直到有匹配的 policy。这样不会把已烘焙的 LoRA
   再 attach 一遍。
5. **weight package 与 AdaLN package 成对使用时要校验 `model_tag` 相同。**
   这能防止“base 权重包 + 带 LoRA 的 AdaLN 包”或“不同 mixed generation 的
   两个包”混用。两个包都必须是 v2；tag 一定存在。
6. **`payload_sha256` 是可选的 payload 完整性摘要，默认不计算**（写包时
   `RT_PKG_DIGEST=1` 才计算；读取时 `RT_VERIFY_PKG_DIGEST=1` 校验）。
   **它不是 recipe tag 的一部分**：generation 的身份来自 recipe，payload
   digest 只用于发现损坏/替换。
7. `--model-variant` 现在有显式入口；不传时从 `<model_dir>/h3_variant.json`
   或父目录 `model_index.json` 推断（详见 §5）。无法推断、或显式值与权威
   metadata 冲突时报错，不做“按文件名猜”。
8. **v1 包格式已退役**：不再有 legacy 读取路径，v1 magic 会被明确报错要求
   重新生成。旧 FL2VA 的 active 包（`out/pkg_t2va_w.cinfba`、
   `out/pkg_t2va_a.cinfba`、`out/pkg_t2va_a49.cinfba`）已按 v2 重新生成；
   `out/pkg_t2va_w.old.cinfba` 是 TODO_16 的慢读历史备份，保留为不可加载的
   原始文件。

## 1. 问题是什么

### 1.1 已存在的碰撞

- FL2VA `transformer/` 和 Ref2VA `transformer_ref/` 的 `config.json` 相同，
  tensor 名/数量/形状相同；`RealWeights::model_signature()` 对 shard basename、
  文件大小、tensor name/dtype/shape/nbytes 做 FNV-1a，因此两者同签。
- 旧的 v1 package header 只有 `model_sig`，没有 variant、composition、recipe。
  FL2VA 包会在 Ref2VA 下通过旧签名检查，导致“跑得起来但权重全错”。
- 这个问题在 TODO_18 中已经列为 P0 安全项；本次补上。

### 1.2 未来会出现的更多碰撞

用户可能生成：

- base + LoRA-A（strength 0.5 / 1.0）；
- base + LoRA-A + LoRA-B 的不同混合顺序/权重；
- 多个 checkpoint 的 weight mix / tensor-wise mix；
- 同一 base、不同 AdaLN LoRA 合并程度的 AdaLN 表；
- 同一份权重重新编码成不同 resident/geometry/schedule 的包。

这些权重状态的 tensor 名、shape、dtype、shard 结构通常完全一样。**metadata
签名无法区分，也不能由文件名可靠推断**（文件会被复制/重命名）。

### 1.3 runtime 侧的具体风险

- 拿错 variant：FL2VA package 配 Ref2VA checkpoint（已发生）。
- 拿错 composition：以为 package 是 base，实际已把 LoRA merge 进去；runtime
  `--lora` 会再叠加一遍。
- 配对错误：weight package 是 base，AdaLN package 是 merged，或反之。
- stale schedule：AdaLN package 没有本次 run 的 timestep（已有 `find()` 检查）。
- 陈旧格式/重新编码：header 版本、geometry、H 对不上（已有部分检查）。
- 误用已加载包重 dump：从 package 读出再写一个宣称来自 checkpoint 的新包，
  会把旧 recipe 洗掉。

## 2. 需求与非目标

必须满足：

1. **加载时快速失败**：只检查 header + 少量已知字段；不默认读 27 GiB 算哈希。
2. **variant 显式且可审计**：模型目录/元数据与 package 不能矛盾。
3. **权重状态身份可复用**：weight 与 AdaLN 能证明来自同一个 base/配方。
4. **为多 LoRA / 混合预留**：header 固定字段 + manifest 可扩展 recipe；旧 reader
   遇到未知 composition/格式要拒绝，而不是默默忽略。
5. **向后兼容**：旧 FL2VA 包不必重生成；Ref2VA 下旧包必须拒绝。
6. **生成过程可重现**：记录 argv、generator version、model 路径、schedule、
   geometry；同 recipe 同 tag。
7. **不能依赖文件名**：同路径可被不同内容覆盖（包内的 `payload_sha256`/manifest
   可发现一部分问题）。

非目标（本版）：

- 不提供密码学签名或恶意模型防护。tag 是**身份与误用防护**，不是安全边界；
  真正防篡改需要签名/attestation（见 §7.6）。
- 不计算 checkpoint 全量内容哈希（metadata 签名 + variant + 未来 adapter
  digest 目前够用；全量 hash 的代价见 §7.5）。
- 不实现 LoRA merge 或 weight mix 生成器；只定义它们写入 header/manifest 的
  约定和 runtime 拒绝策略。

## 3. 已有模型/标准的启示

| 系统 | 做法 | 对本项目的启示 |
|---|---|---|
| OCI image | tag 可移动，digest 不可变；manifest/config 分层 | 人读名字放外面，身份放不可变 digest/tag；不要把安全判断绑在文件名上 |
| Docker labels/annotations | 可改、可缺、通常不参与调度 | 人类 provenance 可以放 manifest，但不能替代加载校验 |
| SLSA / in-toto | 记录材料、builder、步骤，生成 attestation | recipe（材料+操作+工具版本）应与产物一起保存；签名是后续层 |
| safetensors metadata / HF model card | 说明性 metadata，加载器不强制 | 可读信息不能假定被验证；关键字段必须在 header 里参与检查 |
| Sigstore model signing / C2PA | 对文件/清单做签名和透明度记录 | payload digest + manifest 是签名前的自然输入；本版先不做签名 |

结论：把“人读标签”“recipe 身份”“产物完整性”“可信声明”拆成四层，分别放进
文件名/manifest、`model_tag`/`generation_tag`、`payload_sha256`、未来的
签名/attestation。不要让一个字符串同时承担全部职责。

## 4. 设计

### 4.1 权重状态（weight state）

一次 weight package 编码的输入是某个**权重状态**：

```text
base checkpoint (variant, metadata signature)
  + optional transform recipe
    = weight state
```

- variant：`fl2va` / `ref2va`（v2 header 同时存 enum 和 16-byte 名字）。
- composition：
  - `base`：原 checkpoint，无变换；
  - `lora_merged`：一个或多个 LoRA 在编码前 merge 进权重；
  - `weight_mixed`：多个 checkpoint / tensor 按 recipe 混合；
  - `other`：未知/扩展，reader 必须拒绝。
- transform recipe：未来 LoRA/mix 的完整有序描述；v2 header 只存它的
  16-byte digest（`transform_digest`），base 时为全 0。
- 元数据签名：v2 `model_signature()` = 旧签名 + variant（见 §6）。
- **model_tag** = SHA-256(
  `"h3pkg/model.v1"` + identity schema + variant name + composition name +
  model_sig + transform_digest) 的前 16 字节。

`model_tag` 描述“这堆权重是什么”，与包类型无关；weight package 和 AdaLN
package 从同一个权重状态生成时，`model_tag` 相同。这是配对校验的基础。

### 4.2 package generation（一次打包）

一次打包还包含：

- package kind：weight / adaln；
- package format version（magic/header 布局）；
- generator version（编码/打包实现版本；格式不变但数值路径变化时 bump）；
- 几何：d、layers、resident、H[5]、weight_scale、stream sizes（weight）；
  d、layers、slots、ts_count、rec/side/hrow sizes（AdaLN）；
- schedule：AdaLN 的 `ts` 列表（已排序、去重）；
- 可选 payload digest。

**generation_tag** = SHA-256(
`"h3pkg/generation.v1"` + identity schema + kind + generator version +
`model_tag` + magic + format + geometry [+ schedule ts]) 的前 16 字节。

同一个 `model_tag` 可以对应多个 `generation_tag`（不同的 resident、不同 schedule）。
加载时用 header 中已存的字段重算 tag，能发现 header 被改坏或自相矛盾；它不
替代 payload 校验。

### 4.3 包文件

weight package：

```text
4096 B header (magic CINFBAW2, version 2, geometry, PkgIdentity)
payload: resident * w_layer 字节 cinfba scheme-B reservoir
sidecar: <path>.manifest.json
```

AdaLN package：

```text
4096 B header (magic CINFBAA2, version 2, geometry/offsets, PkgIdentity)
payload: rec | side | hrow | ts
sidecar: <path>.manifest.json
```

`PkgIdentity` 固定 136 B，放在两个 header 里，字段：

```text
u32 schema              (目前 1)
u32 variant_id          1=fl2va, 2=ref2va
u32 composition_id      0=base, 1=lora_merged, 2=weight_mixed, 3=other
u32 generator_version
char variant_name[16]   zero-padded
char composition_name[16]
u64 model_sig           v2 签名
u8  transform_digest[16] 全 0=base
u8  model_tag[16]
u8  generation_tag[16]
u8  payload_sha256[32]  全 0=未记录
```

package magic：v2 用 `CINFBAW2` / `CINFBAA2`；v1 的 `CINFBAW1` / `CINFBAA1`
不再解析，load / `--pkg-info` 会直接报错要求重新生成。

### 4.4 manifest

示例字段（weight）：

```json
{
  "schema": "h3.pkg.manifest.v1",
  "kind": "weight",
  "path": "../out/pkg_ref2va_w.cinfba",
  "bytes": 28901380096,
  "header_bytes": 4096,
  "payload_bytes": 28901376000,
  "package_format": 2,
  "generator": {"name":"rt","generator_version":1,"identity_schema":1},
  "identity": {
    "variant":"ref2va",
    "composition":"base",
    "model_metadata_signature":"0x...",
    "transform_recipe_digest":null,
    "model_tag":"...32 hex...",
    "generation_tag":"...32 hex...",
    "payload_sha256":null
  },
  "model": {"dir":"/mnt/.../transformer_ref","variant":"ref2va",
            "variant_source":"model_index.json:transformer_ref",
            "metadata_signature":"0x..."},
  "recipe": {"kind":"base","adapters":[],
             "note":"base weights only; runtime --lora attachments are not baked"},
  "layout": { "...": "geometry" },
  "created_utc": "2026-12-25T...Z",
  "host": {"hostname":"...","kernel":"...","machine":"x86_64"},
  "argv": ["..."]
}
```

AdaLN manifest 的 `layout` 额外带 `schedule_ts`。

**manifest 是说明性/审计性文件**：header 里的 variant/composition/tag 是加载
判断依据。manifest 存在时会和 header 做一致性检查；不一致直接失败。manifest
本身目前没有签名，不能单独作为可信声明。

### 4.5 Canonical tag 序列化

为了能由外部工具独立重算（未来 Python/registry 校验），identity schema 1 的输入已固定：

- hash：SHA-256，取前 16 字节；domain 字符串按 ASCII 字节写入，**不带 NUL**；
- 整数 little-endian（u32 4 B、u64 8 B）；float 用 IEEE-754 位模式（weight_scale
  用 f64，schedule ts 用 f32）；name 字段为 16 B、zero-padded；
- 不用 enum id 参与 `model_tag`（用 canonical name，避免未来 enum 重编号），
  schema 用当前 identity schema；
- `payload_sha256` 不参与任何 recipe tag。

字段顺序：

```text
model_tag:
  "h3pkg/model.v1"
  u32 schema
  char variant_name[16]
  char composition_name[16]
  u64 model_sig
  u8  transform_digest[16]

generation_tag (weight, kind=1):
  "h3pkg/generation.v1"
  u32 schema
  u32 kind
  u32 generator_version
  u8  model_tag[16]
  char magic[8]
  u32 version
  u32 d, layers, resident
  i32 hrep[5]
  f64 weight_scale
  u64 w_qkv, w_out, w_ff, w_down, w_adaln, w_layer, w_total
  u64 data_bytes

generation_tag (adaln, kind=2):
  "h3pkg/generation.v1"
  u32 schema
  u32 kind
  u32 generator_version
  u8  model_tag[16]
  char magic[8]
  u32 version
  u32 d, layers, slots, ts_count
  u64 rec_words, side_words, hrow_bytes
  f32 ts[ts_count]
```

`nesc`、实际 payload 长度等数据依赖字段不进入 generation tag；它们仍参与文件
大小/几何检查和可选 payload digest。

## 5. 运行时规则

### 5.1 variant 解析

优先级：

1. `--model-variant fl2va|ref2va`（显式）；
2. `<model_dir>/h3_variant.json` 的 `variant` 或 `partition`；
3. 父目录 `model_index.json` 的 `_minimax_h3.partition`（`FL2VA/`、`Ref2VA/` 原生布局）；
4. 顶层 Diffusers pipeline 的 entry 约定：`transformer_ref` → ref2va；
   `transformer` 且同一 index 里存在 `transformer_ref` → fl2va。

显式值与 2/3/4 推出的值冲突时失败。无法推断且没有显式值时失败，提示传
`--model-variant`。`h3_variant.json` 是给重组/改名的 checkpoint 留的显式
metadata 入口。

### 5.2 读取规则（v2-only）

| 情况 | 行为 |
|---|---|
| v2 包 + 匹配 variant/signature | 校验几何、H/scale、composition=base、tags、可选 manifest/digest 后加载 |
| v1 包 | **拒绝**；提示用当前 runtime 重新生成 |
| v2 包 + 不匹配 variant | 拒绝 |
| v2 composition != base | 当前拒绝；未来由 composition policy 处理 |
| weight package + AdaLN package | 额外要求两者 `model_tag` 相同 |
| 非 base package 参与 dump | 当前不可能（dump 从 checkpoint）；禁止加载包再 dump 同类型包 |

### 5.3 与 LoRA 的关系

- runtime `--lora` 仍是 attach，不改变 base package 的 `composition` /
  `model_tag`。也就是说，权重包 + LoRA 是合法的 base+attach 组合。
- 未来 baked package 必须声明 `lora_merged` + adapter recipe digest。
  - 只有 baked 包、没有 `--lora`：可接受（需明确的 policy/开关）；
  - baked 包 + 同/不同 `--lora`：拒绝，避免二次应用；
  - base 包 + `--lora`：继续支持。
- weight package 与 AdaLN package 若来自不同 recipe，`model_tag` 不同，拒绝配对。
- dump package 时如果命令行有 `--lora`，日志明确
  `[LoRA] package output is base-only`；manifest 的 recipe 也是 `base`。

### 5.4 `--pkg-info`

不加载 checkpoint/GPU，直接读 header 打印：

```text
./build/rt --pkg-info ../out/pkg_ref2va_w.cinfba
```

输出 kind、format、variant、composition、model_sig、model_tag、generation_tag、
payload digest（是否记录）、geometry、manifest 是否存在。v1 包会直接报错。

## 6. 实现位置

- `rt/src/real.cpp`
  - `RealWeights::load(model_dir, variant_request, err)`；
  - variant 解析：`h3_variant.json`、父 `model_index.json`、entry 约定；
  - `model_signature()` 混入 variant（v2-only）。
- `rt/src/real.h`
  - `RealWeights::variant/variant_source/model_dir`；
  - `PkgComposition`、`PkgIdentity`（136 B）；
  - package API 增加 identity 输出参数。
- `rt/src/real_pkg.cpp`
  - v2 header 结构与 magic；v1 magic 明确拒绝；
  - 两个 tag 的 canonical SHA-256（内含 `sha256.h`，无新 link 依赖）；
  - v2 dump/load、geometry/signature/tag 检查；
  - manifest 写入 + 与 header 的一致性检查；
  - optional `RT_PKG_DIGEST` / `RT_VERIFY_PKG_DIGEST`；
  - `real_pkg_info()`。
- `rt/src/real_main.cpp`
  - 传 `--model-variant`；禁止 load+dump 同种包；`model_tag` 配对检查；
  - `--lora` + dump 的 base-only 日志。
- `rt/src/main.cpp` / `rt/src/rt.h`
  - `--model-variant`、`--pkg-info`。
- `rt/src/real_io.h/.cpp`
  - 小 JSON metadata 读取（model_index / h3_variant.json）。
- `rt/src/sha256.h`
  - 无依赖 SHA-256，用于 tag 和可选 payload digest。

## 7. 未来：多 LoRA / weight mix 的 recipe

### 7.1 建议的 recipe 字段

`composition=lora_merged` 时，manifest 的 `recipe` 至少包含：

```json
{
  "kind": "lora_merged",
  "base": {"variant":"ref2va","model_tag":"...","metadata_signature":"..."},
  "adapters": [
    {"order":0,"path":"...","file_sha256":"...","format":"DIFFSYNTH_PEFT",
     "component":"transformer","strength":1.0,"qkv_layout":"per-head",
     "compute":"f32","delta_dtype":"f32","alpha_source":"fallback"},
    {"order":1,"path":"...","file_sha256":"...", "...": "..."}
  ],
  "merge": {"tool":"...","tool_version":"...","mode":"bf16_f32_add",
            "round":"base+delta -> bf16 -> cinfba", "warnings":["..."]},
  "result": {"tensor_count":638,"weight_sha256":"optional"}
}
```

`composition=weight_mixed` 用 `sources[]` 取代 `adapters[]`，每个 source 记录
checkpoint/package 的 variant/model_tag/文件 hash/每 tensor 的混合系数或选择规则。

`transform_digest` 应由**同一份 canonical recipe**生成，而不是 hash manifest
文件本身（manifest 含时间/argv，不可重复）。建议在代码里用固定顺序的 typed
fields 序列化；文本 JSON 只用于人读。

### 7.2 顺序与强度

- adapter 列表必须有序；不同顺序可能产生不同结果。
- strength 写进 recipe/tag；0.5 的 baked 包不能在运行时当作 1.0 用。
- 不要从路径或文件名推断 adapter；用文件 SHA-256 + 格式/组件/strength。
- 多 adapter 的 alpha 语义按 loader 的 report/fallback 记录；如果作者文件无
  alpha，需要把 `alpha_source` 和 fallback 值写进 recipe。

### 7.3 runtime policy

本版只接受 `base`。未来建议新增显式 policy，例如：

```text
--weight-state base | baked
```

规则：

- `base` 包 + `--lora`：attach；
- `baked` 包：禁止 `--lora`，或者只允许声明“在 baked 上继续 attach”的新模式
  （需要先证明 base/recipe 兼容）；
- 同名/不同 recipe 的包只通过显式路径选择，不自动 glob；
- weight/AdaLN 必须同 `model_tag`；
- 生成 `baked` 包时必须重新编码（不要在 cinfba 上 dequant→merge→requant，见
  TODO_17 §4.5 的精度损失警告）。

### 7.4 是否把 recipe 放进 header

不建议放完整 recipe：header 是固定 4 KiB、加载路径只做快速校验；adapter 列表
和文件路径可能很长，而且会被 human metadata 的变更影响。header 放 digest /
枚举/必要 geometry；完整 recipe 放 manifest，未来签名覆盖 manifest + payload。

### 7.5 基础 checkpoint / 产物的强内容哈希

当前 `model_sig` 是 metadata-only；variant 和 recipe digest 解决了已知碰撞，但
没有证明“权重确实来自声称的 checkpoint”。可选的未来工作：

- 生成 package 时对 checkpoint tensor 做 streaming SHA-256/Merkle，存
  `base_content_id`；
- 对 package payload 计算并行 chunk Merkle（当前单线程 SHA-256 约 177 MB/s，
  27 GiB 约 2.7 min；可后续优化/并行）；
- runtime 默认只校验 header/tag；`--verify` 才读全量；
- 对可信模型注册表/签名使用 content ID。

### 7.6 manifest 签名/attestation

`payload_sha256` + header identity 是签名的自然输入。未来可：

- 用 Sigstore/cosign-like 方式签 manifest 或 package；
- 把 builder（rt 版本/git SHA）、命令、host 写入 in-toto/SLSA 风格 attestation；
- 在加载时按策略要求签名/透明度记录。

本版没有签名；`--pkg-info` 和日志用于人工审计。

## 8. 验证记录

### 8.1 合成包单元测试（无 GPU/checkpoint）

用最小 d=8 / 2 layers 的 `RealAdaLN` 和 `Reservoir` 测试了：

- v2 AdaLN dump → load → `--pkg-info`；manifest 为合法 JSON；
- `RT_PKG_DIGEST=1` 计算 payload SHA-256，`RT_VERIFY_PKG_DIGEST=1` 验证；
- payload digest 与独立 Python `hashlib.sha256` 一致；
- v2 weight dump → load，payload 字节逐位一致；
- v2 header 的 `model_tag` / `generation_tag` 在 load 时重算一致；
- manifest 的 tag/kind/variant/composition 与 header 一致。

### 8.2 Ref2VA 生成与加载

（结果见 §8.3；生成命令见 `dump_ref2va_packages.sh`。）

### 8.3 生成结果（2026-12-25）

命令：`rt/dump_ref2va_packages.sh`（等价于 `RT_ADALN_DUMP_ONLY=1
RT_PKG_DIGEST=1 ./build/rt --real --cards 4 --model
/mnt/dache/models/MiniMax-H3/transformer_ref --model-variant ref2va --case
../out/case-Ref2VA-lineart --steps-dir .../denoise_steps_0_b50 --resident 50
--blocks 50 --nsteps 20 --step 0 --dump-weight-pkg ../out/pkg_ref2va_w.cinfba
--dump-adaln-pkg ../out/pkg_ref2va_a20.cinfba`）。日志：
`../.tmp/pkg_ref2va_gen.log`。

| 对象 | 结果 |
|---|---|
| `out/pkg_ref2va_w.cinfba` | 28,901,380,096 B（26.92 GiB）；resident 50；H = `[58,57,58,58,57]`；写包 278.8 s（含 payload SHA-256） |
| `out/pkg_ref2va_a20.cinfba` | 283,731,720 B（0.26 GiB）；39 slots × 50 layers；40,373 escapes；写包 1.8 s；AdaLN precompute 21.0 s、cinfba 压缩 0.4 s |
| 共享 model_tag | `f9c6ccb69583bc6bcfaf53b6136f8f1f` |
| weight generation_tag / payload_sha256 | `dd7bd3d40656293e0ebbbb6ddbb6d181` / `6aa481aea358c45dd0986757cab65f951f4278f84ab772670408ca01ec432215` |
| AdaLN generation_tag / payload_sha256 | `243a175aa67a24b24b87d98553fa17f8` / `40dce092e367c5bcbbd50f608f7f16a2d61ae53411baa569c61d95fd59bbc171` |
| model metadata signature | `0xf3efaff7a1cc3750`（v2，含 ref2va variant） |
| 生成日志 | `../.tmp/pkg_ref2va_gen.log`；prelude 367.7 s（scan 25.2 + reservoir 34.7 + 写 weight 包 278.8 等） |

两个 manifest 都已写入；用 Python `hashlib.sha256` 独立重算 payload，两个
`payload_sha256` 均与 manifest/header 一致。

加载验证（LineartAnime strength=1，`NSTEPS=1 BLOCKS=1`，日志
`../.tmp/ref2va_pkg_smoke.log`）：

- weight package 以 ref2va v2 加载，AdaLN package 的 39-slot schedule 覆盖
  step 0；两者 `model_tag` 一致；
- prelude 38.9 s，step 0（1 block）3.5 s，VAE video 24.0 s、audio 2.6 s，
  总 71.3 s；exit 0，输出有限（1-block/1-step 仅结构 smoke，不是质量样例）；
- 50-block/1-step（无 VAE decode；同一组 packages + LineartAnime strength=1）：
  prelude 29.4 s、step 0 140.1 s、总计 170.5 s；50 层全部执行，`|v|=1.0281`、
  `|a_v|=0.8178`，`anchors moved by 0`；card0 2725.2 ms/layer（其中
  wait 1370.6 + attn 358.2 + o-wait 666.2 ms）。日志
  `../.tmp/ref2va_pkg_step1_b50.log`。该 140.1 s 受 card3 PCIe x1 Gen3 链路
  限制；3-card（去掉 card3）为 52.2 s。2026-12-25 04:07 修复链路后 4-card
  1-step 恢复正常，实测 **38.6 s**（日志
  `../.tmp/ref2va_cardstats_recovered.log`）。见
  [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)；
- v1 兼容已删除：v1 magic 被 load / `--pkg-info` 明确拒绝（`pkg_t2va_w.old.cinfba`
  实测 exit 2）；
- 交叉拒绝：v2 Ref2VA 包在 FL2VA 下 exit 2，错误信息明确给出
  package/checkpoint variant；
- `build/pkg_test`（无 GPU/checkpoint）通过：variant 改变 v2 签名、v2 AdaLN/weight
  dump+load、payload 摘要、manifest 篡改拒绝、v1 magic 拒绝。

### 8.4 FL2VA active packages 按 v2 重新生成（2026-12-25）

命令：`rt/dump_t2va_packages.sh`（等价两步：先用 checkpoint 生成 weight + 2-step
3-slot AdaLN，再用新 weight package 生成 49-step 97-slot AdaLN）。日志：
`../.tmp/pkg_t2va_gen_w_a.log`、`../.tmp/pkg_t2va_gen_a49.log`。

| 对象 | 结果 |
|---|---|
| `out/pkg_t2va_w.cinfba` | 26.92 GiB；50 layers / resident 50；H = `[58,57,58,58,57]`；写包 260.7 s（含 payload SHA-256）；日志 prelude 347.9 s |
| `out/pkg_t2va_a.cinfba` | 3 slots × 50 layers；0.02 GiB；3042 escapes；AdaLN precompute 21.2 s；写包 0.2 s |
| `out/pkg_t2va_a49.cinfba` | 97 slots × 50 layers；0.66 GiB；103726 escapes；precompute 27.0 s；写包 4.7 s |
| 共享 model_tag | `58352eeb65f46af8811df04fec7f890b` |
| model metadata signature | `0x6c802fe9f5094896` |
| weight generation_tag / payload_sha256 | `9b996c6823743ef27fb0ed92fa6dd4e2` / `541c9806f1dda82c4c209f0250997c495ceacce53209322838cd9d6f8a488afd` |
| 3-slot generation_tag / payload_sha256 | `e91b3e126543f55cbab23750478ff49c` / `1d63729bd4a464ed428c1d0ba92bcabee4deb64b300729ee4aa4cdd960197be5` |
| 49-slot generation_tag / payload_sha256 | `d01ac9ea326555b1aae245eec3270523` / `2a9d0e4869c0822fb6af983c7860793b183cede109bbdf784842259a4ca89090` |

验证：

- 三个 manifest 的 payload SHA-256 均用 Python `hashlib.sha256` 独立重算通过；
- 旧 v1 包与新 v2 包的 payload SHA-256 逐位相同（weight `541c…`、3-slot `1d63…`、
  49-slot `2a9d…`）：重新生成只改了 v2 header/identity，权重与 AdaLN 数据
  完全一致；
- weight + 3-slot package 以 `nsteps=2`、`RT_ADALN_DUMP_ONLY=1` 加载，`model_tag`
  一致，exit 0（日志 `../.tmp/t2va_v2_a3_load.log`）；
- weight + 49-slot package 跑 T2VA 1-step smoke（`run_t2va_sglang.sh NSTEPS=1`），
  exit 0，输出有限（日志 `../.tmp/t2va_v2_pkg_smoke.log`）。本次 step 0 = 93.9 s
  （weight fetch 51.7 ms/layer 正常；card0 wait 1069.2 + o-wait 425.4 ms/layer）。
  根因已定位为 card3 的 PCIe 上游 x1 Gen3：卡 3 的 fetch/d2h/h2d 只有约
  0.7 GB/s，其余三卡约 10 GB/s；去掉 card3 的 3-card T2VA 1-step 为 23.9 s。
  2026-12-25 04:07 修复链路后 4-card T2VA 1-step 恢复到 **19.2 s**（wait
  2.6 ms，日志 `../.tmp/t2va_cardstats_recovered.log`）。详见
  [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)；
- `out/pkg_t2va_w.old.cinfba` 是 TODO_16 的 v1 原始备份，保留但不被 runtime
  加载（v1 兼容已删除）。

## 9. 开放问题

1. 是否给 v2 package 强制要求 manifest？当前 manifest 缺失只警告；若要求可
   追溯性，后续可加 `--require-manifest` 或默认要求。
2. 是否把 `variant` 的推断限制为显式 `--model-variant`（特别是顶层
   `transformer` 的 entry 约定目前是启发式但来自 Diffusers pipeline 结构）。
3. 是否需要 checkpoint 全量内容 hash；它会把包生成时间再拉长，但能加强等价
   性证明。
4. 多 LoRA/mix 的 canonical recipe 跨工具（SGLang/DiffSynth/rt）如何共享；
   当前只定义字段，尚未形成统一格式。
5. 是否把 weight package + AdaLN package 组成一个 set manifest（一个 tag 下
   两个文件），避免用户只拷走一个包。
6. 是否在加载时默认校验 payload digest；代价是每 step 0 前多读一遍 27 GiB。
7. package registry / 文件命名约定（建议带 variant/composition/tag 前缀，但
   安全判断不依赖文件名）。

## 10. 参考

- `TODO_14_precomputed_cinfba_packages.md`：原 package 格式与测量；
- `TODO_18_ref2va.md`：Ref2VA、variant 碰撞问题、模型/package 安全；
- `TODO_17_h3_lora.md`：LoRA attach 语义、为什么不默认 merge、AdaLN 包策略；
- `src/real_pkg.cpp`、`src/real.h`、`src/real.cpp` 当前实现；
- `/mnt/dache/models/MiniMax-H3/model_index.json`、
  `MiniMax-H3/Ref2VA/model_index.json`：partition/entry metadata；
- OCI image spec、SLSA/in-toto、Sigstore model signing：仅作设计对照，不在本项目
  依赖中。
