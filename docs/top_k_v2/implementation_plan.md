# top_k_v2 实施计划（ascend910b 特化模板增量修改）

> 由 plan_writer 基于 design.md 和 spec.json 自动生成
> implementer 必须按 Task 顺序逐步执行，每个 Task 完成后编译验证
> **工作模式：modification** — 仅新增 ascend910b 分支，不修改已有 ascend950/mc62cm12a 代码

**目标平台**: ascend910b
**编程范式**: membase（LocalTensor / TPipe / TQue）
**设计文档**: output/top_k_v2/design.md
**规格文档**: output/top_k_v2/spec.json
**编译命令**: `bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16`

**已存在文件（不变）**:
- `op_host/top_k_v2_def.cpp` — 算子定义（ascend950 + mc62cm12a）
- `op_host/top_k_v2_infershape.cpp` — shape 推导
- `op_host/arch35/top_k_v2_tiling_arch35.h` — ascend950 TilingData 定义 + `REGISTER_TILING_DATA_CLASS(TopKV2, TopKV2TilingDataSimd)`
- `op_host/arch35/top_k_v2_tiling_arch35.cpp` — ascend950 tiling 逻辑
- `op_host/config/ascend950/top_k_v2_binary.json` — ascend950 binary 配置（22 种）
- `op_host/config/ascend950/top_k_v2_simplified_key.ini`
- `op_kernel/top_k_v2_apt.cpp` — kernel 入口（TILING_KEY_IS 1001~14002 分支）
- `op_kernel/arch35/*` — 20 个 regbase kernel 头文件
- `CMakeLists.txt` — 当前仅 `SUPPORT_COMPUTE_UNIT="ascend950"`

**代码目录**: `/mnt/workspace/cheng-ziyang2/code/ops-math/math/top_k_v2/`

---

## 关键约束提醒

1. **indices 直接用 int32 输出**，不需要 cast 到 int64（total_elements=154256400 < INT32_MAX）
2. **核数动态获取**（Host 侧 `GetCoreNumAiv()`），不要写死 48
3. **REGISTER_TILING_DATA_CLASS 冲突风险**：已有 `REGISTER_TILING_DATA_CLASS(TopKV2, TopKV2TilingDataSimd)` 在 `arch35/top_k_v2_tiling_arch35.h` 中。910b 的 TilingData 不能再次用 `TopKV2` 作为第一个参数注册。解决方案：910b tiling 文件中使用 `REGISTER_TILING_DATA_CLASS(TopKV2_910b, TopKV2TilingData910b)` 或直接使用裸 struct + `GET_TILING_DATA_WITH_STRUCT` 方式（参考 ops-math 风格），不走宏注册
4. **Path-Only 修改**：所有变更都是增量追加（additive），已有代码不做任何功能性修改

---

## Milestone M1：结构完整 + 编译通过

目标：所有新增文件创建完毕，已有文件增量修改完成，`bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16` 编译通过。kernel 计算逻辑为 stub 空体。

---

## Phase 1: Host + Kernel 骨架

### Task 1.1: 创建 910b TilingData 定义文件

**操作类型**: create
**目标文件**: `op_host/top_k_v2_tiling.h`
**保护约束**: 不修改 `op_host/arch35/top_k_v2_tiling_arch35.h`
**变更内容**:

创建 910b 特化模板的 TilingData 头文件。

**Files:**
- Create: `op_host/top_k_v2_tiling.h`

**实现要点:**
- 定义 `TopKV2TilingData910b` 结构体，包含 8 个字段：`coreNum`(uint32_t)、`perCoreElements`(uint32_t)、`tailCoreElements`(uint32_t)、`numTileDataSize`(uint32_t)、`tileNum`(uint32_t)、`tailTileSize`(uint32_t)、`topKApiTmpSize`(uint32_t)、`mergeStages`(uint32_t)
- 使用 `BEGIN_TILING_DATA_DEF` / `END_TILING_DATA_DEF` 宏定义
- **不使用 `REGISTER_TILING_DATA_CLASS(TopKV2, ...)`**：因为已有 `arch35/top_k_v2_tiling_arch35.h` 中注册了 `TopKV2`。改为使用裸 struct 方式，kernel 侧用 `GET_TILING_DATA_WITH_STRUCT` 读取
- 定义 `TopKV2CompileInfo910b` 结构体（`uint32_t coreNum; uint64_t ubSize;`）
- 参考: `docs/knowledge/910b/api_reference_host.md` §4 TilingData 宏
- 参考算子: `segsum/op_host/segsum_tiling.h` 的结构体定义模式

**已知 Pitfall:**
- `REGISTER_TILING_DATA_CLASS` 宏同一算子名只能注册一次（`docs/knowledge/910b/pitfalls_tiling.md` §14）。910b 必须避开此冲突，使用裸 struct + `SaveToBuffer` 手动序列化方式

**验证:**
```bash
# 仅头文件，无需独立编译验证，Task 1.2 一起验证
```

**TDD 检查点:** 头文件语法正确，被 Task 1.2 的 cpp 文件 include 后编译通过

**依赖:** 无

---

### Task 1.2: 创建 910b Tiling 计算逻辑

**操作类型**: create
**目标文件**: `op_host/top_k_v2_tiling.cpp`
**保护约束**: 不修改 `op_host/arch35/top_k_v2_tiling_arch35.cpp`
**变更内容**:

创建 910b 特化模板的 tiling 计算文件。

**Files:**
- Create: `op_host/top_k_v2_tiling.cpp`

**实现要点:**
- `#include "top_k_v2_tiling.h"`
- 在 `namespace optiling` 中实现
- 定义编译期常量：`TOTAL_ELEMENTS = 154256400`, `K = 794880`, `NUM_TILE_DATA = 7680`
- `TilingPrepare4TopKV2_910b(gert::TilingParseContext* context)`:
  - `context->GetCompiledInfo<TopKV2CompileInfo910b>()` 获取编译信息指针
  - `platform_ascendc::PlatformAscendC(context->GetPlatformInfo())` 获取平台
  - `compileInfo->coreNum = platform.GetCoreNumAiv()` — **动态获取核数，不硬编码**
  - `platform.GetCoreMemSize(CoreMemType::UB, compileInfo->ubSize)`
- `Tiling4TopKV2_910b(gert::TilingContext* context)`:
  - 从 `GetCompileInfo()` 读取 `coreNum`
  - 计算 `perCoreElements = TOTAL_ELEMENTS / coreNum`
  - 计算 `tailCoreElements = TOTAL_ELEMENTS - perCoreElements * (coreNum - 1)`
  - `numTileDataSize = NUM_TILE_DATA` (7680)
  - `tileNum = (perCoreElements + numTileDataSize - 1) / numTileDataSize`
  - `tailTileSize = perCoreElements % numTileDataSize`（如果为 0 则等于 numTileDataSize）
  - `topKApiTmpSize` 暂设为经验值（如 10240），后续 Phase 2 可调
  - `mergeStages = ceil(log2(coreNum))`
  - workspace 计算：`localResultSize = coreNum * K * (2 + 4)` + `mergeBufferSize = 3 * K * (2 + 4)` + 对齐
  - `context->SetBlockDim(coreNum)`
  - `context->SetTilingKey(5002)`
  - 使用 `tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), ...)` 序列化
  - `context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize())`
  - workspace 通过 `context->GetWorkspaceSizes(1)` 设置
- 注册：`IMPL_OP_OPTILING(TopKV2).Tiling(Tiling4TopKV2_910b).TilingParse<TopKV2CompileInfo910b>(TilingPrepare4TopKV2_910b);`
- 参考: `docs/knowledge/910b/api_reference_host.md` §3 Tiling API, §8 GetCoreNumAiv
- 参考算子: `segsum/op_host/segsum_tiling.cpp` 完整 tiling 模式（TilingPrepare + Tiling + SaveToBuffer + IMPL_OP_OPTILING）

**已知 Pitfall:**
- `GetCompileInfo()` 返回 `const void*` 需要 `reinterpret_cast`（`docs/knowledge/910b/api_reference_host.md` §12）
- 属性读取位置必须与 `_def.cpp` 声明顺序一致（`docs/knowledge/910b/pitfalls_tiling.md` §3.2）：sorted=0, dim=1, largest=2, indices_dtype=3
- **注意**：`IMPL_OP_OPTILING(TopKV2)` 可能与 arch35 的注册冲突。如果 arch35 也有 `IMPL_OP_OPTILING(TopKV2)`，需要使用 `REGISTER_OPS_TILING_TEMPLATE` 模板注册机制来区分。需要检查 arch35 tiling 的注册方式

**验证:**
```bash
# 与 Task 1.3~1.6 一起编译验证
```

**TDD 检查点:** tiling 函数语法正确，host 侧编译通过

**依赖:** Task 1.1

---

### Task 1.3: 创建 910b binary.json 和 simplified_key.ini

**操作类型**: create
**目标文件**:
- `op_host/config/ascend910b/top_k_v2_binary.json`
- `op_host/config/ascend910b/top_k_v2_simplified_key.ini`
**保护约束**: 不修改 `op_host/config/ascend950/*`
**变更内容**:

创建 ascend910b 平台的 binary 配置文件。

**Files:**
- Create: `op_host/config/ascend910b/top_k_v2_binary.json`
- Create: `op_host/config/ascend910b/top_k_v2_simplified_key.ini`

**实现要点:**

`top_k_v2_binary.json`:
- 仅 1 条配置（特化模板：bf16 input + int32 indices）
- `op_type`: `"TopKV2"`
- `bin_filename`: `"TopKV2_bfloat16_int32_910b"`（或类似命名）
- inputs: x(bfloat16, ND, shape=[-2]), k(int32, ND, shape=[-2])
- outputs: values(bfloat16, ND, shape=[-2]), indices(int32, ND, shape=[-2])
- attrs: sorted(bool,true), dim(int,-1), largest(bool,true), indices_dtype(int,3)
- 参考: 已有 `op_host/config/ascend950/top_k_v2_binary.json` 的格式
- 参考算子: `segsum/op_host/config/ascend910b/segsum_binary.json` 的简单格式

`top_k_v2_simplified_key.ini`:
- `[TopKV2]\ndefault=0`
- 与 ascend950 版本格式一致

**已知 Pitfall:**
- binary.json 中的 dtype 名称必须用小写（`bfloat16` 不是 `bf16`）
- `paramType` 必须是 `"required"` 不是 `"REQUIRED"`

**验证:**
```bash
# JSON 语法检查
python -c "import json; json.load(open('op_host/config/ascend910b/top_k_v2_binary.json'))"
```

**TDD 检查点:** JSON 格式正确，字段完整

**依赖:** 无

---

### Task 1.4: 创建 kernel 侧 TilingData 和 TilingKey 头文件

**操作类型**: create
**目标文件**:
- `op_kernel/top_k_v2_tiling_data.h`
- `op_kernel/top_k_v2_tiling_key.h`
**保护约束**: 不修改 `op_kernel/arch35/*` 任何文件
**变更内容**:

创建 kernel 侧使用的 TilingData 结构体定义和 TilingKey 常量。

**Files:**
- Create: `op_kernel/top_k_v2_tiling_data.h`
- Create: `op_kernel/top_k_v2_tiling_key.h`

**实现要点:**

`top_k_v2_tiling_data.h`:
- 与 host 侧 `top_k_v2_tiling.h` 中的 `TopKV2TilingData910b` 结构体**完全一致**
- 使用 `BEGIN_TILING_DATA_DEF` / `END_TILING_DATA_DEF` 宏
- 放在 namespace 外或使用合适的命名空间（kernel 侧不能用 `optiling::`，参考 `docs/knowledge/910b/api_whitelist.md` §H）
- 参考: `docs/knowledge/910b/api_reference.md` §1 kernel 侧 TilingData 读取

`top_k_v2_tiling_key.h`:
- 定义 `constexpr uint64_t TILING_KEY_910B_BF16_INT32 = 5002;`
- 预留扩展空间（5xxx 系列给 910b）

**已知 Pitfall:**
- kernel 侧 TilingData 不能使用 `optiling::` 命名空间限定（`docs/knowledge/910b/api_whitelist.md` §H 幻觉 API）
- `GET_TILING_DATA_WITH_STRUCT` 不支持 namespace 限定（`docs/knowledge/910b/pitfalls_tiling.md` §21）

**验证:**
```bash
# 头文件，与 Task 1.5 一起编译验证
```

**TDD 检查点:** 头文件被 kernel 代码 include 后编译通过

**依赖:** 无

---

### Task 1.5: 创建 910b 特化 kernel 类骨架（stub 空体）

**操作类型**: create
**目标文件**: `op_kernel/top_k_v2_910b_specialized.h`
**保护约束**: 不修改 `op_kernel/arch35/*` 任何文件
**变更内容**:

创建 ascend910b membase 特化 kernel 类，所有方法为 stub 空体（仅声明 + 最小可编译占位）。

**Files:**
- Create: `op_kernel/top_k_v2_910b_specialized.h`

**实现要点:**
- `#include "kernel_operator.h"`
- `#include "top_k_v2_tiling_data.h"`
- `using namespace AscendC;`
- 类 `TopKV2Specialized910b` 包含：
  - **编译期常量**: `TOTAL_ELEMENTS=154256400`, `K=794880`, `BF16_SIZE=2`, `INT32_SIZE=4`, `BLOCK_ALIGN=32`
  - **公共方法**: `Init(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)`, `Process()`
  - **私有方法 (stub)**: `PhaseLocal()`, `CopyInTile(uint32_t, uint32_t)`, `LocalTopK(uint32_t, uint32_t)`, `CoreAggregate()`, `PhaseMerge()`, `MergePair(uint32_t, uint32_t, uint32_t)`, `WriteFinalOutput()`
  - **成员变量**: TPipe, TQue (VECIN/VECOUT depth=1), TBuf (VECCALC), GlobalTensor (inputGm_, valuesGm_, indicesGm_), workspace GlobalTensors, tiling 字段缓存
- `Init` 方法实现：
  - `GET_TILING_DATA_WITH_STRUCT(TopKV2TilingData910b, tilingData, tiling)` 读取 tiling
  - 缓存 tiling 字段到成员变量
  - `inputGm_.SetGlobalBuffer(...)`, `valuesGm_.SetGlobalBuffer(...)`, `indicesGm_.SetGlobalBuffer(...)`
  - workspace GM tensor 设置
  - `pipe.InitBuffer(...)` 初始化 TQue 和 TBuf
- `Process` 方法 stub：调用 `PhaseLocal()` + `SyncAll()` + `PhaseMerge()` 的框架，但内部方法为空体
- 所有私有方法为空体（`{}` 或仅 `return;`）
- 参考: `docs/knowledge/910b/api_reference.md` §1-§3（核函数基础、TPipe/TQue、GlobalTensor）
- 参考算子: `segsum/op_kernel/segsum.h` 的类结构模式

**已知 Pitfall:**
- TBuf 不能用于 GM DataCopy 数据搬入/搬出，只能用于 UB 内部中间计算（`docs/knowledge/910b/api_reference.md` §2 TBuf vs TQue 选择规则）
- `SyncAll()` 用于跨核同步（`docs/knowledge/910b/api_whitelist.md` §B 同步 API）

**验证:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16
# 预期: exit 0（编译通过，kernel 为 stub 空体）
```

**TDD 检查点:** 编译通过 + 生成 ascend910b 平台 bin 文件

**依赖:** Task 1.4

---

### Task 1.6: 修改已有文件（_def.cpp + _apt.cpp + CMakeLists.txt）

**操作类型**: modify
**目标文件**:
- `op_host/top_k_v2_def.cpp`
- `op_kernel/top_k_v2_apt.cpp`
- `CMakeLists.txt`
**保护约束**:
- `_def.cpp`: 已有的 `AddConfig("ascend950", ...)` 和 `AddConfig("mc62cm12a", ...)` 行不得修改
- `_apt.cpp`: 已有的 `TILING_KEY_IS(1001)` ~ `TILING_KEY_IS(14002)` 所有分支不得修改
- `CMakeLists.txt`: 已有的 `add_all_modules_sources` 参数结构不变
**变更内容**:

在三个已有文件中追加 ascend910b 支持。

**Files:**
- Modify: `op_host/top_k_v2_def.cpp` (行 70-71 之后追加)
- Modify: `op_kernel/top_k_v2_apt.cpp` (行 362-363 之间追加新分支)
- Modify: `CMakeLists.txt` (SUPPORT_COMPUTE_UNIT 和 SUPPORT_TILING_DIR 追加)

**实现要点:**

`top_k_v2_def.cpp`:
- 在 `this->AICore().AddConfig("mc62cm12a", aicoreConfig);` 之后追加：
  ```
  OpAICoreConfig aicoreConfig910b;
  aicoreConfig910b.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(false)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .ExtendCfgInfo("opFile.value", "top_k_v2_apt")
      .ExtendCfgInfo("opInterface.value", "top_k_v2");
  this->AICore().AddConfig("ascend910b", aicoreConfig910b);
  ```
- 参考: segsum 的 `this->AICore().AddConfig("ascend910b");`（简写形式也可）
- 参考: `docs/knowledge/910b/api_reference_host.md` §1 算子定义

`top_k_v2_apt.cpp`:
- 在文件开头添加 `#include "top_k_v2_910b_specialized.h"` 和 `#include "top_k_v2_tiling_data.h"`
- 在最后一个 `else if (TILING_KEY_IS(14002))` 分支之后、函数结尾的 `}` 之前，追加：
  ```
  else if (TILING_KEY_IS(5002)) {
      TopKV2Specialized910b op;
      op.Init(x, k, values, indices, globalWorkGm, tiling);
      op.Process();
  }
  ```
- 参考: `docs/knowledge/910b/api_reference.md` §1 TilingKey 分发

`CMakeLists.txt`:
- 修改 `SUPPORT_COMPUTE_UNIT` 从 `"ascend950"` 改为 `"ascend950;ascend910b"`
- 修改 `SUPPORT_TILING_DIR` 从 `"arch35"` 改为 `"arch35;."` （910b tiling 文件在 op_host/ 根目录，用 `.` 表示）
- **两个列表必须等长**（`docs/design.md` 回归风险分析）
- 参考算子: 检查 segsum 的 CMakeLists 模式（segsum 只有 910b，用外层 CMakeLists.txt 遍历子目录）

**已知 Pitfall:**
- `SUPPORT_COMPUTE_UNIT` 和 `SUPPORT_TILING_DIR` 列表必须严格等长，否则编译配置错乱（design.md 回归风险分析）
- `_apt.cpp` 新分支中使用 `GET_TILING_DATA_WITH_STRUCT` 读取 910b tiling 时，不能与已有 `GET_TILING_DATA(tilingData, tiling)` 冲突（已有代码在模板函数内部读取，不影响外层 if-else 分支）

**验证:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16
# 预期: exit 0
bash build.sh --pkg --soc=ascend950 --ops=top_k_v2 -j16
# 预期: exit 0（回归验证，确保 ascend950 编译不受影响）
```

**TDD 检查点:** 双平台编译均通过，无回归

**依赖:** Task 1.1, 1.2, 1.3, 1.4, 1.5

---

## Phase 2: Kernel 计算逻辑

### Task 2.1: 实现 Init 方法 + PhaseLocal 数据搬入循环

**操作类型**: modify
**目标文件**: `op_kernel/top_k_v2_910b_specialized.h`
**保护约束**: 不修改 `op_kernel/arch35/*`，不修改类声明的 constexpr 常量
**变更内容**:

填充 `Init` 方法的完整实现（GM tensor 设置、workspace 布局、pipe 初始化）和 `CopyInTile` 方法。

**Files:**
- Modify: `op_kernel/top_k_v2_910b_specialized.h`

**实现要点:**
- `Init`:
  - 读取 tiling 数据到成员变量
  - `inputGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x, TOTAL_ELEMENTS)`
  - `valuesGm_.SetGlobalBuffer((__gm__ bfloat16_t*)values, K)`
  - `indicesGm_.SetGlobalBuffer((__gm__ int32_t*)indices, K)`
  - workspace 布局：
    - `wsLocalValues_[coreIdx * K]` — 每核的局部 Top-K values
    - `wsLocalIndices_[coreIdx * K]` — 每核的局部 Top-K indices
    - merge 区域在 `coreNum_ * K` 之后
  - `pipe.InitBuffer(inQueueX_, 1, numTileData_ * sizeof(bfloat16_t))` — 32B 对齐
  - `pipe.InitBuffer(outQueueValue_, 1, ...)` 和 `pipe.InitBuffer(outQueueIndex_, 1, ...)`
  - `pipe.InitBuffer(topKApiTmpBuf_, topKApiTmpSize_)`
- `CopyInTile(uint32_t tileIdx, uint32_t tileSize)`:
  - `auto xLocal = inQueueX_.AllocTensor<bfloat16_t>()`
  - 使用 `DataCopyPad` 搬入 tileSize 个元素，填充值为 BF16 最小值
  - `inQueueX_.EnQue(xLocal)`
- `PhaseLocal()` 框架（循环调用 CopyInTile + LocalTopK，但 LocalTopK 仍为 stub）
- 参考: `docs/knowledge/910b/api_reference.md` §2 TQue 生命周期, §3 GlobalTensor, §4 数据搬运
- 参考算子: `segsum/op_kernel/segsum.h` 的 Init 和 CopyIn 模式

**已知 Pitfall:**
- DataCopy count 必须 32B 对齐（bf16 对齐到 16 元素）（`docs/knowledge/910b/api_reference.md` §4）
- TQue VECIN 用于 GM->UB 搬入，不能用 TBuf（`docs/knowledge/910b/api_reference.md` §2 TBuf vs TQue 规则）

**验证:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16
# 预期: exit 0
```

**TDD 检查点:** 编译通过，Init 和 CopyInTile 逻辑完整

**依赖:** Task 1.5

---

### Task 2.2: 实现 LocalTopK + CoreAggregate（每核局部 Top-K）

**操作类型**: modify
**目标文件**: `op_kernel/top_k_v2_910b_specialized.h`
**保护约束**: 不修改 Init 和 CopyInTile 的已有实现
**变更内容**:

填充 `LocalTopK` 和 `CoreAggregate` 方法的完整实现。

**Files:**
- Modify: `op_kernel/top_k_v2_910b_specialized.h`

**实现要点:**
- `LocalTopK(uint32_t tileIdx, uint32_t tileSize)`:
  - `auto xLocal = inQueueX_.DeQue<bfloat16_t>()`
  - 由于 K(794880) >> numTileData(7680)，每批的 TopK 实际是全量排序保留
  - 调用 AscendC `TopK` 高阶 API（参考 `docs/knowledge/910b/api_whitelist.md` §A+ 排序 API）
  - 或者由于 K > tileSize，直接将整批数据搬到 workspace（等效于全量保留）
  - 索引加上 tileStart 偏移：`Adds(indexLocal, indexLocal, (int32_t)(tileIdx * numTileData_), tileSize)`
  - 将排序后的 values 和 indices 写入 workspace
  - `inQueueX_.FreeTensor(xLocal)`
- `CoreAggregate()`:
  - 本核处理完所有 tile 后，从 workspace 读回各 tile 的结果
  - 由于每个 tile 全量保留（K > tileSize），核内汇总就是对 perCoreElements 个排序后的候选做 Top-K 选出 K 个
  - 需要多轮处理（因为 perCoreElements ~3.2M >> UB 容量）
  - 使用 TopK API 或 Sort API 分批归并
  - 最终结果写入 workspace 的核结果区域：`wsLocalValues_[coreIdx * K]` 和 `wsLocalIndices_[coreIdx * K]`
- 参考: `docs/knowledge/910b/api_whitelist.md` §A+ 排序：`TopK`, `Sort`
- 参考: design.md Phase Local 伪代码

**已知 Pitfall:**
- TopK 高阶 API 的签名和参数需要查阅 CANN 头文件确认（`docs/knowledge/910b/api_whitelist.md` 中列出了 TopK 但未提供详细签名，需 Grep CANN 头文件）
- BF16 的 TopK API 内部会处理符号位翻转（design.md BF16 特殊处理章节）
- 每次 DataCopy count 必须 32B 对齐

**验证:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16
# 预期: exit 0
```

**TDD 检查点:** 编译通过，局部 Top-K 逻辑完整

**依赖:** Task 2.1

---

### Task 2.3: 实现 PhaseMerge（跨核归并）

**操作类型**: modify
**目标文件**: `op_kernel/top_k_v2_910b_specialized.h`
**保护约束**: 不修改 PhaseLocal 相关方法
**变更内容**:

填充 `PhaseMerge`、`MergePair`、`WriteFinalOutput` 方法。

**Files:**
- Modify: `op_kernel/top_k_v2_910b_specialized.h`

**实现要点:**
- `PhaseMerge()`:
  - `PipeBarrier<PIPE_ALL>()` + `SyncAll()` 确保所有核的 PhaseLocal 完成
  - 分层归并：`mergeStages_` 轮
  - 每轮：`groupSize = 2^(stage+1)`, `pairCount = coreNum / groupSize`
  - 如果 `GetBlockIdx() < pairCount`：调用 `MergePair(srcA, srcB, dstSlot)`
  - 每轮结束后 `SyncAll()`
  - 最后由 core 0 调用 `WriteFinalOutput()`
- `MergePair(uint32_t srcA, uint32_t srcB, uint32_t dst)`:
  - 从 workspace 读取两组 K 个候选（values + indices）
  - 分批加载到 UB（K=794880 >> UB 容量，需多批处理）
  - 使用 TopK API 或 Sort+Merge 逻辑从 2K 个候选中选出 Top-K
  - 结果写回 workspace 的 dst 位置
- `WriteFinalOutput()`:
  - 从 workspace 读取最终 Top-K 结果
  - 分批 DataCopy 到 `valuesGm_` 和 `indicesGm_`
  - **indices 直接写 int32，不需要 cast 到 int64**
- 参考: `docs/knowledge/910b/api_whitelist.md` §B 同步 API（SyncAll, PipeBarrier）
- 参考: design.md Phase Merge 伪代码

**已知 Pitfall:**
- `SyncAll()` 必须在 `PipeBarrier<PIPE_ALL>()` 之后调用，确保所有 pipe flush 完毕
- 跨核通信只能通过 workspace（GM）进行
- 最终 DataCopy 写出也需要 32B 对齐

**验证:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16
# 预期: exit 0
```

**TDD 检查点:** 编译通过，完整计算流程已实现

**依赖:** Task 2.2

---

### M1 精度验证

Task 2.3 完成后执行 M1 smoke test：
1. `bash build.sh --pkg --soc=ascend910b --ops=top_k_v2 -j16` — 全量编译
2. 运行 smoke test：dtype=bf16, shape=(154256400,), K=794880, sorted=true, largest=true
3. 验证 values (bf16) 和 indices (int32) 精度
4. 失败 → 在 M1 范围内修复
5. 通过 → M1 达成

---

## Milestone M2：功能完整版本

当前特化模板仅支持固定参数（bf16, K=794880, shape=154256400），M2 范围内无额外 dtype/TilingKey 分支需要补全。M2 关注点：

- 边界处理完善（尾核、尾批的对齐和填充）
- 精度测试全面通过
- 性能优化（double buffer、pipeline overlap 等）

---

## 附录：关键知识引用

| 知识文件 | 相关章节 | 对应 Task |
|---------|---------|----------|
| `docs/knowledge/910b/api_reference_host.md` | §3 Tiling API | Task 1.2 |
| `docs/knowledge/910b/api_reference_host.md` | §4 TilingData 宏 | Task 1.1, 1.2 |
| `docs/knowledge/910b/api_reference_host.md` | §8 GetCoreNumAiv | Task 1.2 |
| `docs/knowledge/910b/api_reference_host.md` | §12 GetCompiledInfo vs GetCompileInfo | Task 1.2 |
| `docs/knowledge/910b/api_reference.md` | §1 核函数基础 | Task 1.5, 1.6 |
| `docs/knowledge/910b/api_reference.md` | §2 TPipe/TQue/TBuf | Task 1.5, 2.1 |
| `docs/knowledge/910b/api_reference.md` | §3 GlobalTensor/LocalTensor | Task 2.1 |
| `docs/knowledge/910b/api_reference.md` | §4 数据搬运 | Task 2.1 |
| `docs/knowledge/910b/api_reference.md` | §7 同步 | Task 2.3 |
| `docs/knowledge/910b/api_whitelist.md` | §A+ 高阶 API（TopK, Sort） | Task 2.2, 2.3 |
| `docs/knowledge/910b/api_whitelist.md` | §B 同步 API | Task 2.3 |
| `docs/knowledge/910b/api_whitelist.md` | §H 不存在 API | Task 1.4, 1.5 |
| `docs/knowledge/910b/pitfalls_tiling.md` | §3 Tiling 陷阱 | Task 1.2 |
| `docs/knowledge/910b/pitfalls_tiling.md` | §14 Tiling API 正确用法 | Task 1.2 |
| `docs/knowledge/910b/pitfalls_tiling.md` | §21 GET_TILING_DATA_WITH_STRUCT namespace | Task 1.4 |
| `docs/knowledge/910b/pitfalls_dtype.md` | §2 Dtype 相关 | Task 1.3, 2.2 |
| `segsum/op_host/segsum_tiling.cpp` | 完整 tiling 模式 | Task 1.2 |
| `segsum/op_host/segsum_tiling.h` | TilingData 定义 | Task 1.1 |
| `segsum/op_host/segsum_def.cpp` | AddConfig 追加模式 | Task 1.6 |

## 附录：REGISTER_TILING_DATA_CLASS 冲突解决方案

已有代码中 `arch35/top_k_v2_tiling_arch35.h` 已注册：
```cpp
REGISTER_TILING_DATA_CLASS(TopKV2, TopKV2TilingDataSimd)
```

910b 新增 TilingData 结构体 `TopKV2TilingData910b` 不能再次用 `TopKV2` 注册。

**推荐方案**：910b tiling 文件不调用 `REGISTER_TILING_DATA_CLASS`，而是在 tiling 函数中使用 `SaveToBuffer` + `SetDataSize` 手动序列化（参考 segsum 的做法）。kernel 侧使用 `GET_TILING_DATA_WITH_STRUCT(TopKV2TilingData910b, tilingData, tiling)` 读取。

**IMPL_OP_OPTILING 冲突解决**：需要检查 `arch35/top_k_v2_tiling_arch35.cpp` 末尾是否有 `IMPL_OP_OPTILING(TopKV2)` 注册。如果有，910b 的 tiling 不能再次注册同名算子。解决方案是使用 `REGISTER_OPS_TILING_TEMPLATE(TopKV2, TopKV2Tiling910b, priority)` 模板注册机制，通过 priority 区分。或者将 910b tiling 函数集成到已有的 tiling 入口函数中，通过平台判断分派。
