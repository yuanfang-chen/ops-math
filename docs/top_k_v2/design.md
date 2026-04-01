# TopKV2 算子设计（ascend910b 特化模板增量修改）

## 基本信息
- 算子名: top_k_v2
- 类名: TopKV2
- 类别: math
- 目标 repo: ops-math
- 目标平台: ascend910b（新增），ascend950 / mc62cm12a（已有，不变）

## 编程范式: membase
选择理由: ascend910b 平台固定使用 membase 范式（LocalTensor / TPipe / TQue），与已有 ascend950 regbase 代码完全隔离。

## 变更说明

### 已有架构概述

当前 top_k_v2 算子仅支持 ascend950 / mc62cm12a 平台，采用 regbase 编程范式。核心架构如下：

**数据流**：
- Host 侧 `top_k_v2_tiling_arch35.cpp` 根据输入 shape、K 值、dtype 等动态选择执行模式（SingleBlock / SingleCore / MultiCoreOptim / MultiCore / MergeSort）
- Kernel 侧 `top_k_v2_apt.cpp` 通过 `TILING_KEY_IS()` 按 dtype+indices_dtype 分派到对应模板
- 核心算法：Radix Sort Top-K（基于 AscendC TopK 高阶 API，内部使用 RADIX_SELECT 算法）
- 多核模式（MULT_CORE_OPTIM_MODE=4）：各核独立对分片数据做局部 TopK，然后收集局部结果到单核做全局 TopK

**TilingKey 编码**：
- `1001~1004`: 有符号整数（int8/16/32/64），按字节数编码
- `2001~2004`: 无符号整数（uint8/16/32/64）
- `3002~3003`: 浮点（fp16=3002, fp32=3003）
- `4002`: bf16
- `13002/13003/14002`: MergeSort 模式（fp16/fp32/bf16）
- indices_dtype 通过编译宏 `DTYPE_INDICES` 区分 int32/int64

**TilingData 结构**：`TopKV2TilingDataSimd`，包含 isLargest、isSort、sortLoopTimes、numTileDataSize、topKRealValue、lastAxisNum 等 21 个字段。

**文件结构**：
```
op_host/
  top_k_v2_def.cpp          — 算子定义（ascend950 + mc62cm12a）
  top_k_v2_infershape.cpp   — shape 推导（与平台无关）
  arch35/
    top_k_v2_tiling_arch35.h   — TilingData 定义 + CompileInfo
    top_k_v2_tiling_arch35.cpp — 多种模式的 tiling 逻辑
  config/ascend950/
    top_k_v2_binary.json       — 22 种 bin 配置
    top_k_v2_simplified_key.ini
op_kernel/
  top_k_v2_apt.cpp             — kernel 入口（TILING_KEY_IS 分派）
  arch35/                      — 20 个 regbase kernel 头文件
    radix_sort_top_k.h
    radix_sort_top_k_inter_core_template_optimization.h
    radix_sort_top_k_single_block.h
    radix_sort_top_k_single_core.h
    top_k_merge_sort.h / top_k_merge_sort_simd.h
    radix_sort_topk_b8/b16/b32/b64.h
    top_k_radix_block_sort_b8/b16/b32/b64.h
    radix_topk_constant.h / radix_topk_util.h
    top_k_constant_var_simd.h / top_k_util_type_simd.h
CMakeLists.txt                — SUPPORT_COMPUTE_UNIT="ascend950"
```

### 变更点列表

| # | 文件 | 变更内容 |
|---|------|---------|
| 1 | `op_host/top_k_v2_def.cpp` | 新增 `AddConfig("ascend910b", aicoreConfig910b)`，910b 的 config 同样指向 `top_k_v2_apt` |
| 2 | `op_host/top_k_v2_tiling.h` | **新增文件**：ascend910b 特化模板的 TilingData 定义（`TopKV2TilingData910b`），与 arch35 的 `TopKV2TilingDataSimd` 并存 |
| 3 | `op_host/top_k_v2_tiling.cpp` | **新增文件**：ascend910b 特化模板的 tiling 逻辑（极简：所有参数编译期已知） |
| 4 | `op_host/config/ascend910b/top_k_v2_binary.json` | **新增文件**：ascend910b 的 bin 描述（仅 bf16+int32 一种配置） |
| 5 | `op_host/config/ascend910b/top_k_v2_simplified_key.ini` | **新增文件**：简化 key 配置 |
| 6 | `op_kernel/top_k_v2_apt.cpp` | 新增 910b 特化 TilingKey 分支（`TILING_KEY_IS(5002)`），路由到 membase kernel |
| 7 | `op_kernel/top_k_v2_910b_specialized.h` | **新增文件**：ascend910b membase 特化 kernel（使用 AscendC TopK API + 跨核归并） |
| 8 | `op_kernel/top_k_v2_tiling_data.h` | **新增文件**：kernel 侧 TilingData 结构体定义（供 GET_TILING_DATA 使用） |
| 9 | `op_kernel/top_k_v2_tiling_key.h` | **新增文件**：TilingKey 常量定义 |
| 10 | `CMakeLists.txt` | SUPPORT_COMPUTE_UNIT 追加 `"ascend910b"`，SUPPORT_TILING_DIR 追加对应目录 |

### 不变点列表

| 文件/模块 | 说明 |
|-----------|------|
| `op_host/top_k_v2_infershape.cpp` | shape 推导逻辑与平台无关，完全不变 |
| `op_host/arch35/top_k_v2_tiling_arch35.h` | ascend950 TilingData 定义不变 |
| `op_host/arch35/top_k_v2_tiling_arch35.cpp` | ascend950 tiling 逻辑不变 |
| `op_host/config/ascend950/*` | ascend950 binary.json / simplified_key.ini 不变 |
| `op_kernel/arch35/*` （全部 20 个文件） | ascend950 regbase kernel 完全不变 |
| `op_kernel/top_k_v2_apt.cpp` 已有分支 | 已有的 TILING_KEY_IS(1001~14002) 分支全部不变 |

### 新增文件列表

1. `op_host/top_k_v2_tiling.h` — 910b TilingData 定义
2. `op_host/top_k_v2_tiling.cpp` — 910b tiling 计算
3. `op_host/config/ascend910b/top_k_v2_binary.json`
4. `op_host/config/ascend910b/top_k_v2_simplified_key.ini`
5. `op_kernel/top_k_v2_910b_specialized.h` — 特化 kernel 类
6. `op_kernel/top_k_v2_tiling_data.h` — kernel 侧 TilingData
7. `op_kernel/top_k_v2_tiling_key.h` — TilingKey 常量

### 回归风险分析

| 风险 | 等级 | 缓解措施 |
|------|------|---------|
| `_def.cpp` 新增 AddConfig 影响已有 ascend950 路径 | 低 | AddConfig 是追加式，不影响已有配置 |
| `_apt.cpp` 新增分支导致 ICache 增大 | 中 | 新增特化 TilingKey 5002 的代码量较小（仅一个分支入口），且在 910b 上编译时 arch35 的模板不会实例化 |
| `CMakeLists.txt` 双平台列表不等长 | 中 | 必须确保 SUPPORT_COMPUTE_UNIT 和 SUPPORT_TILING_DIR 等长列表 |
| 新 TilingData 与已有 `TopKV2TilingDataSimd` 冲突 | 低 | 使用独立结构体名 `TopKV2TilingData910b`，各自 REGISTER 不同 TilingKey |

## 计算流程

### membase 设计（ascend910b 特化模板）

本特化模板针对固定参数配置：1D shape=(154,256,400)，BF16，K=794,880，sorted=true，largest=true，indices_dtype=int32。所有参数在编译期以 constexpr 固化。

**算法概览**：两阶段 Radix-Select + 归并排序

**阶段 1：多核并行局部 Top-K（Phase Local）**

每个 AIV 核处理自己的数据分片，使用 AscendC TopK 高阶 API（RADIX_SELECT 算法）在分片内选出局部 Top-K。

```
Init:
  - constexpr 固化 TOTAL_ELEMENTS=154256400, K=794880
  - CORE_NUM 从 tiling 动态获取（不硬编码）
  - perCoreElements = TOTAL_ELEMENTS / CORE_NUM  (= 3,213,675)
  - 尾核处理 tailElements = TOTAL_ELEMENTS - perCoreElements * (CORE_NUM - 1)
  - 每核输出: localTopK values[K] + localTopK indices[K]

CopyIn (分批):
  - 每核数据量 ~6.1MB >> UB 192KB
  - 每批搬入 numTileData 个 BF16 元素到 UB
  - numTileData = 7680（与已有 ascend950 逻辑一致的默认 tile 大小）
  - 使用 DataCopyPad + 填充 min_value 处理尾部不对齐

Compute (每批):
  - 调用 AscendC::TopK<bfloat16_t, ...> API
  - TopKConfig: algo=RADIX_SELECT, sorted=true
  - 对每批分片做局部 TopK
  - 局部结果写入 workspace 的对应核区域

结果汇总 (核内):
  - 扫完所有分批后，从 workspace 读回各批的局部 Top-K 结果
  - 对 tileNum * K 个候选做二次 TopK，得到本核的最终 Top-K
  - 索引需加上全局偏移（tileOffset）
```

**阶段 2：跨核归并（Phase Merge）**

```
SyncAll(): 所有核的 Phase Local 完成

单核（core 0）归并:
  - 从 workspace 读取 CORE_NUM 个核的局部 Top-K 结果
  - 共 CORE_NUM * K 个候选（如 48 核时为 38,154,240）
  - 多次归并（AscendC::TopK API 或 MergeSort API）
  - 由于候选数量巨大 (~38M)，需要分批加载、多级归并:
    Level 1: 每次从 workspace 读取若干核的结果做 TopK，输出到 workspace 新区域
    Level 2: 对 Level 1 的结果再做 TopK
  - 最终输出: sorted values[K] (bf16) + indices[K] (int64)

CopyOut:
  - 将 values 写入 output values GM
  - 将 int32 indices 直接写入 output indices GM
```

**BF16 特殊处理**：
- BF16 元素在 TopK 比较时需要符号位翻转处理（与 ascend950 已有逻辑一致）
- BF16 的位模式: 将 bf16 reinterpret_cast 为 uint16_t，若符号位=1（负数）则取反全部位，否则仅翻转符号位（XOR 0x8000）
- 这样处理后，uint16_t 的自然序与 bf16 的数值序一致，可直接做无符号 Radix Sort
- 已有 `radix_sort_topk_b16.h` 中有此逻辑的 regbase 实现，membase 版本需用等效向量操作实现
- 由于使用 AscendC TopK 高阶 API，符号位翻转由 API 内部处理，kernel 代码无需手动实现

**索引处理**：
- 154,256,400 < INT32_MAX (2,147,483,647)，直接使用 int32 输出，无需 cast 到 int64

## 性能策略

### 数据分片策略

| 参数 | 值 | 计算 |
|------|-----|------|
| TOTAL_ELEMENTS | 154,256,400 | 固定 |
| CORE_NUM | 动态获取 | 通过 tiling 传入（Host 侧 GetCoreNumAiv()），不硬编码 |
| perCoreElements | 3,213,675 | TOTAL_ELEMENTS / CORE_NUM |
| tailCoreElements | 3,213,675 | TOTAL_ELEMENTS - perCoreElements * 47 = 3,213,675（恰好整除时尾核同大小） |
| perCoreDataBytes | 6,427,350 | perCoreElements * 2 (bf16) |

注意：核数通过 Host 侧 GetCoreNumAiv() 动态获取，不硬编码。tiling 必须处理不整除的情况（尾核多处理余数部分）。

### 每核局部 Top-K 算法

使用 AscendC TopK 高阶 API，与已有 ascend950 的 `RadixSortTopKMultiCoreOptimization` 模板逻辑一致：

1. **分批加载**：每核数据 ~6.1MB，UB 192KB（预留 32KB 给 SIMT = 160KB 可用），每批加载 numTileData 个元素
2. **每批 TopK**：对当前批次的 numTileData 个元素调用 TopK API，选出局部 Top-K
3. **局部结果暂存**：每批的 Top-K 结果写入 workspace
4. **核内汇总**：读回所有批次的 Top-K 候选（tileNum * K 个），做二次 TopK 得到本核 Top-K

### UB Buffer 规划

UB 总容量 192KB，预留 32KB 给 SIMT，可用 160KB = 163,840 bytes。

```
// Phase Local - 每批处理
inQueueX_:             numTileData * 2 bytes (bf16 输入)        = 15,360 B (7680 elements)
inQueueIndexX_:        numTileData * 4 bytes (int32 索引)       = 30,720 B
topkOutValueQueue_:    K_per_tile * 2 bytes (bf16 TopK 输出值)  = 动态
topkOutIndexQueue_:    K_per_tile * 4 bytes (int32 TopK 输出索引) = 动态
topKApiTmpBuf_:        由 GetTopKMaxMinTmpSize() 返回           = 动态

// K_per_tile 的取值:
// 每批 numTileData=7680 个元素中选 min(7680, K=794880) = 7680 个
// 由于 K > numTileData，每批是全量通过（所有元素都是"Top-K"候选）
// 实际 K_per_tile = min(numTileData, K) = 7680
```

由于 K=794,880 >> numTileData=7680，每批的局部 TopK 实际上选出全部 numTileData 个元素。这意味着 Phase Local 退化为"全量搬运 + 排序"。

**优化策略**：既然 K/N 比值 ~0.52%（全局），但每批 K > tileSize，Phase Local 可简化为直接搬运每批数据到 workspace 并排序，或者调大 numTileData 以减少批次数。

**实际 numTileData 选择**：
- UB 可用 160KB
- 每个元素需要：2 bytes (bf16 data) + 4 bytes (int32 index) = 6 bytes
- 另需 TopK API 临时空间
- numTileData = 7680 是已有代码的经验值（保守估计）
- 由于 K > numTileData，TopK API 退化为 Sort，每批等价于对 numTileData 个元素排序后全量保留

**更优方案**：由于 K >> numTileData，Phase Local 可以不做 TopK 而是直接做数据搬运，在 Phase Merge 阶段再做 TopK。但这需要 workspace 存储全部 ~294MB 原始数据，超出合理 workspace 范围。

**折中方案（推荐）**：
- 保持 numTileData=7680 的分批加载
- 每批调用 TopK API（实际为全量 Sort，因为 K > tileSize）
- tileNum = ceil(3,213,675 / 7680) = 419 批
- 核内汇总：对 419 * 7680 = 3,217,920 个排序后的候选做归并，选出 Top-794,880
- 核内汇总也需要多轮（因为 419 * 7680 > UB 容量）

### 跨核 Merge 策略

**方案：分层归并**

Phase Merge 需要从所有核各 794,880 个候选中选出全局 Top-794,880。

```
Stage 1: 配对归并
  - N 核 → N/2 对，每对 2 * 794,880 = 1,589,760 个候选
  - 每对用 TopK API 或 MergeSort 选出 Top-794,880
  - 输出 24 组

Stage 2: 继续配对
  - 24 → 12 → 6 → 3 → 2 → 1
  - 共 log2(48) ≈ 6 轮

Stage 3: 最终输出
  - 最后一轮的 794,880 个 sorted 结果写入 values GM
  - indices (int32) 直接写入 indices GM
```

**内存需求**：每轮归并的输入/输出各需 794,880 * (2+4) = 4,769,280 bytes ≈ 4.5MB 在 workspace 中。

**执行方式**：
- Stage 1 可以多核并行（每核做一对的归并）
- Stage 2 起逐渐减少参与的核数
- 使用 SyncAll() 在各 Stage 之间同步

### workspace 规划

```
Phase Local 区域:
  每核保存局部 Top-K:
  - values: K * 2 bytes (bf16) = 1,589,760 bytes
  - indices: K * 4 bytes (int32) = 3,179,520 bytes
  - 每核: 4,769,280 bytes ≈ 4.55 MB
  - N 核: N * 4,769,280 bytes（48 核时 ≈ 218.3 MB）

Phase Merge 临时区域:
  - 配对归并需要: 2 * K * (2+4) + K * (2+4) ≈ 3 * 4.55 = 13.65 MB
  - 多级归并需复用空间，每级需约 13.65 MB（读两组 + 写一组）

总 workspace: ~232 MB（240 MB 保守取整）
```

workspace 大小 = 251,658,240 bytes（240MB）

workspace 大小与核数成正比，Host tiling 根据实际核数动态计算。

### Double Buffer 方案

- Phase Local 的 CopyIn 阶段：inQueueX_ 使用 depth=1（因 UB 空间有限，优先保证 TopK API 临时空间）
- Phase Merge 的 CopyIn 阶段：可以使用 depth=2 double buffer（此时数据量较小，UB 空间充足）
- outQueue 使用 depth=1（Phase Local 结果写 workspace，不需要与计算重叠）

## Tiling 策略

- 框架: 手写 tiling（custom）
- TilingKey 方案:
  - 5002: ascend910b 特化模板（bf16 + int32 indices，固定参数）
  - 已有 1001~14002: ascend950 路径（完全不变）
- Workspace: 251,658,240 bytes（240MB）
- BlockDim: GetCoreNumAiv()（48 for 910B1/B2，40 for 910B3）

### TilingData 结构（910b 特化）

```cpp
BEGIN_TILING_DATA_DEF(TopKV2TilingData910b)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);           // 实际使用的核数
    TILING_DATA_FIELD_DEF(uint32_t, perCoreElements);    // 每核处理的元素数
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreElements);   // 尾核处理的元素数
    TILING_DATA_FIELD_DEF(uint32_t, numTileDataSize);    // 每批搬入的元素数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);            // 每核的批次数
    TILING_DATA_FIELD_DEF(uint32_t, tailTileSize);       // 尾批的元素数
    TILING_DATA_FIELD_DEF(uint32_t, topKApiTmpSize);     // TopK API 临时空间大小
    TILING_DATA_FIELD_DEF(uint32_t, mergeStages);        // 归并轮数
END_TILING_DATA_DEF;
```

由于是特化模板，大量参数（TOTAL_ELEMENTS、K、dtype 等）在 kernel 中以 constexpr 固化，TilingData 仅传递运行时才能确定的参数（核数、分片大小）。

### TilingKey 设计

| TilingKey | 平台 | 含义 |
|-----------|------|------|
| 1001~4002 | ascend950 | 已有 dtype 分派（不变） |
| 13002~14002 | ascend950 | 已有 MergeSort 分派（不变） |
| 5002 | ascend910b | 特化模板：bf16 + int32 indices |

选择 5002 的理由：
- 5xxx 系列预留给 ascend910b 分支
- 后两位 02 与 bf16 的编码惯例一致（如 4002=bf16 radix）
- 不与已有 1001~14002 冲突

## 内存估算

### UB 内存（Phase Local，每核）

| Buffer | 大小 | 说明 |
|--------|------|------|
| inQueueX_ (bf16 data) | 15,360 B | 7680 * 2 |
| inQueueIndexX_ (int32 idx) | 30,720 B | 7680 * 4 |
| topkOutValueQueue_ (bf16) | 15,360 B | 7680 * 2（K > tileSize 时全量保留） |
| topkOutIndexQueue_ (int32) | 30,720 B | 7680 * 4 |
| topKApiTmpBuf_ | ~10,000 B | 由 GetTopKMaxMinTmpSize() 确定 |
| **合计** | **~163,600 B** | < 160KB 可用空间 |

### Workspace

| 区域 | 大小 | 说明 |
|------|------|------|
| 局部 Top-K results (48 cores) | ~218 MB | 48 * 794,880 * (2+4) bytes |
| Merge 临时区域 | ~14 MB | 3 * 794,880 * (2+4) bytes |
| 对齐和预留 | ~8 MB | 32B 对齐 padding |
| **合计** | **~240 MB** | 251,658,240 bytes |

## Dtype 分发

| dtype | indices_dtype | 计算类型 | TilingKey | 平台 |
|-------|--------------|---------|-----------|------|
| bf16 | int32 | bf16 (TopK API 内部处理) | 5002 | ascend910b |
| 其他 | int32/int64 | 原有 | 1001~14002 | ascend950 |

## 文件清单

### 修改的已有文件

| 文件 | Phase | 变更 |
|------|-------|------|
| `op_host/top_k_v2_def.cpp` | Phase 1 | 新增 `AddConfig("ascend910b", ...)` |
| `op_kernel/top_k_v2_apt.cpp` | Phase 1 | 新增 `TILING_KEY_IS(5002)` 分支 |
| `CMakeLists.txt` | Phase 1 | 双平台支持 |

### 新增文件

| 文件 | Phase | 说明 |
|------|-------|------|
| `op_host/top_k_v2_tiling.h` | Phase 1 | 910b TilingData 定义 |
| `op_host/top_k_v2_tiling.cpp` | Phase 1 | 910b tiling 计算 |
| `op_host/config/ascend910b/top_k_v2_binary.json` | Phase 1 | bin 描述（bf16+int32） |
| `op_host/config/ascend910b/top_k_v2_simplified_key.ini` | Phase 1 | 简化 key |
| `op_kernel/top_k_v2_910b_specialized.h` | Phase 2 | 特化 kernel 类（membase） |
| `op_kernel/top_k_v2_tiling_data.h` | Phase 1 | kernel 侧 TilingData |
| `op_kernel/top_k_v2_tiling_key.h` | Phase 1 | TilingKey 常量 |

### 不变文件

- `op_host/top_k_v2_infershape.cpp`
- `op_host/arch35/top_k_v2_tiling_arch35.h`
- `op_host/arch35/top_k_v2_tiling_arch35.cpp`
- `op_host/config/ascend950/*`
- `op_kernel/arch35/*`（全部 20 个文件）

## 参考算子

- `top_k_v2`（自身 ascend950 实现）: 复用 Radix-Select Top-K 算法思路、多核分片策略、跨核归并框架。membase 版本的 Phase Local 逻辑与 `RadixSortTopKMultiCoreOptimization` 模板一一对应
- `segsum`（membase 910b 实现）: 参考 TQue/TBuf 使用模式、CopyIn/Compute/CopyOut 三阶段流程、分批处理循环结构

## Phase 1: Host + Skeleton

### 1.1 Tiling 策略详解

**tiling 逻辑**（极简，因所有参数编译期已知）：
```
输入: context (包含 platform info)
1. 获取 coreNum = GetCoreNumAiv()
2. constexpr TOTAL = 154256400, K = 794880
3. perCoreElements = TOTAL / coreNum
4. tailCoreElements = TOTAL - perCoreElements * (coreNum - 1)
5. numTileData = 7680  // 与已有 ascend950 保持一致
6. tileNum = ceil(perCoreElements / numTileData)
7. tailTileSize = perCoreElements % numTileData
8. 调用 GetTopKMaxMinTmpSize() 获取 topKApiTmpSize
9. mergeStages = ceil(log2(coreNum))
10. 计算 workspace:
    localResultSize = coreNum * K * (sizeof(bf16) + sizeof(int32))
    mergeBufferSize = 3 * K * (sizeof(bf16) + sizeof(int32))
    workspace = ALIGN_UP(localResultSize + mergeBufferSize, 32)
11. context->SetBlockDim(coreNum)
12. context->SetTilingKey(5002)
13. context->SetWorkspaceSize(workspace + SYS_WORKSPACE_SIZE)
```

**TilingData 字段清单**：

| 字段 | 类型 | 用途 |
|------|------|------|
| coreNum | uint32_t | 实际核数（48 或 40） |
| perCoreElements | uint32_t | 每核处理的元素数 |
| tailCoreElements | uint32_t | 尾核处理的元素数 |
| numTileDataSize | uint32_t | 每批搬入 UB 的元素数 |
| tileNum | uint32_t | 每核的批次数 |
| tailTileSize | uint32_t | 尾批的元素数 |
| topKApiTmpSize | uint32_t | TopK API 临时空间 |
| mergeStages | uint32_t | 归并轮数 |

**TilingKey 定义**：

| TilingKey | schMode | 含义 |
|-----------|---------|------|
| 5002 | 910b_specialized | bf16 input + int32 indices，特化模板 |

### 1.2 Kernel 骨架

**_apt.cpp 新增入口**（添加到已有分支末尾）：
```
GM_ADDR 参数列表: x, k, values, indices, workspace, tiling
新增分支:
  else if (TILING_KEY_IS(5002)) {
      TopKV2Specialized910b kernel;
      kernel.Init(x, k, values, indices, workspace, tiling);
      kernel.Process();
  }
```

**kernel 侧 TilingData (top_k_v2_tiling_data.h)**：
```
namespace optiling {
BEGIN_TILING_DATA_DEF(TopKV2TilingData910b)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);
    TILING_DATA_FIELD_DEF(uint32_t, perCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, numTileDataSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailTileSize);
    TILING_DATA_FIELD_DEF(uint32_t, topKApiTmpSize);
    TILING_DATA_FIELD_DEF(uint32_t, mergeStages);
END_TILING_DATA_DEF;
}
```

**Kernel 类声明 (top_k_v2_910b_specialized.h)**：
```
class TopKV2Specialized910b {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR k, GM_ADDR values,
                                GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    // Phase Local
    __aicore__ inline void PhaseLocal();
    __aicore__ inline void CopyInTile(uint32_t tileIdx, uint32_t tileSize);
    __aicore__ inline void LocalTopK(uint32_t tileIdx, uint32_t tileSize);
    __aicore__ inline void CoreAggregate();

    // Phase Merge
    __aicore__ inline void PhaseMerge();
    __aicore__ inline void MergePair(uint32_t srcA, uint32_t srcB, uint32_t dst);
    __aicore__ inline void WriteFinalOutput();

    // 编译期常量
    static constexpr uint32_t TOTAL_ELEMENTS = 154256400;
    static constexpr uint32_t K = 794880;
    static constexpr uint32_t BF16_SIZE = 2;
    static constexpr uint32_t INT32_SIZE = 4;
    static constexpr uint32_t BLOCK_ALIGN = 32;

    // TPipe & Buffers
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueIndex_;
    TQue<QuePosition::VECOUT, 1> outQueueValue_;
    TQue<QuePosition::VECOUT, 1> outQueueIndex_;
    TBuf<TPosition::VECCALC> topKApiTmpBuf_;

    // GM Tensors
    GlobalTensor<bfloat16_t> inputGm_;
    GlobalTensor<bfloat16_t> valuesGm_;
    GlobalTensor<int32_t> indicesGm_;

    // Workspace
    GlobalTensor<bfloat16_t> wsLocalValues_;
    GlobalTensor<int32_t> wsLocalIndices_;
    GlobalTensor<bfloat16_t> wsMergeValues_;
    GlobalTensor<int32_t> wsMergeIndices_;

    // Tiling
    uint32_t coreNum_;
    uint32_t perCoreElements_;
    uint32_t numTileData_;
    uint32_t tileNum_;
    uint32_t tailTileSize_;
    uint32_t topKApiTmpSize_;
    uint32_t mergeStages_;
};
```

### 1.3 Phase 1 编译验证要点

- 预期编译产物: `TopKV2_bfloat16_int64_k_int32` (ascend910b 平台 bin)
- 已知风险:
  - TilingData 结构体名冲突：确保 `TopKV2TilingData910b` 与已有 `TopKV2TilingDataSimd` 不冲突
  - `REGISTER_TILING_DATA_CLASS` 宏：910b 需要独立注册，但 class name 都是 TopKV2，需要确认框架是否支持同一算子注册多个 TilingData class
  - 解决方案：910b tiling 文件仍使用 `TopKV2TilingDataSimd` 结构体（复用已有定义），但填充不同的字段值。或者使用条件编译 `#ifdef ASCEND910B` 区分

## Phase 2: Kernel Implementation

### 2.1 计算逻辑

**数据流**：
```
GM (bf16, 154M elements)
  ↓ DataCopy (分批, 每批 7680 elements)
UB (inQueueX_)
  ↓ TopK API (RADIX_SELECT, sorted)
UB (outQueueValue_ + outQueueIndex_)
  ↓ DataCopy
Workspace (每核: K values + K indices)
  ↓ SyncAll()
Workspace (读所有核结果)
  ↓ 多级 TopK 归并
UB (final Top-K)
  ↓ DataCopy
GM (values: bf16[K], indices: int32[K])
```

### 2.2 实现细节

**Phase Local 伪代码**：
```
Init:
  myCore = GetBlockIdx()
  myStart = myCore * perCoreElements
  myElements = (myCore == coreNum-1) ? tailCoreElements : perCoreElements

for tileIdx in 0..tileNum-1:
  tileStart = tileIdx * numTileData
  tileSize = min(numTileData, myElements - tileStart)

  // CopyIn
  xLocal = inQueueX_.AllocTensor<bfloat16_t>()
  Duplicate(xLocal, BF16_MIN_VALUE, ALIGN_UP(tileSize))  // 填充 min 值
  V-MTE2 sync
  DataCopyPad(xLocal, inputGm_[myStart + tileStart], ...)
  inQueueX_.EnQue(xLocal)

  // Compute
  xLocal = inQueueX_.DeQue<bfloat16_t>()
  topkValues = outQueueValue_.AllocTensor<bfloat16_t>()
  topkIndices = outQueueIndex_.AllocTensor<int32_t>()
  tmpBuf = topKApiTmpBuf_.Get<uint8_t>()

  TopKConfig cfg{RADIX_SELECT, UNSET, true}
  TopKInfo info{.outter=1, .inner=ALIGN_UP(tileSize), .n=tileSize}
  TopK<bfloat16_t, false, false, false, TOPK_NORMAL, cfg>(
    topkValues, topkIndices, xLocal, ...,
    min(tileSize, K), ..., info, true/*largest*/)

  // 索引加偏移
  Adds(topkIndices, topkIndices, (int32_t)tileStart, min(tileSize, K))

  // CopyOut to workspace
  outQueueValue_.EnQue(topkValues)
  outQueueIndex_.EnQue(topkIndices)
  wsOffset = myCore * K * tileNum + tileIdx * K  // 或等效布局
  DataCopy(wsLocalValues_[wsOffset], ...)
  DataCopy(wsLocalIndices_[wsOffset], ...)

  inQueueX_.FreeTensor(xLocal)

// 核内汇总: 对 tileNum * K_per_tile 个候选做 TopK
CoreAggregate()  // 从 workspace 读回，做多轮 TopK，输出到 workspace 的核结果区
```

**Phase Merge 伪代码**：
```
PipeBarrier<PIPE_ALL>()
SyncAll()

// 分层归并 (在较少核上执行)
for stage in 0..mergeStages-1:
  groupSize = 2^(stage+1)
  pairCount = coreNum / groupSize  // 递减
  if myCore < pairCount:
    srcA = myCore * 2
    srcB = myCore * 2 + 1
    MergePair(srcA, srcB, myCore)  // 读两组 workspace，TopK 后写回
  SyncAll()

// Core 0 写最终结果
if myCore == 0:
  WriteFinalOutput()  // 从 workspace 读 Top-K，Cast indices，写 GM
```

**边界条件处理**：
- 尾批 tileSize < numTileData：使用 Duplicate 预填充 BF16_MIN_VALUE，DataCopyPad 覆盖有效数据，TopK API 的 n 参数传实际数据量
- 尾核 elements < perCoreElements：通过 tiling 的 tailCoreElements 字段传入
- 核数差异：通过 tiling 动态传入 coreNum，kernel 使用 tiling 值而非硬编码
- 对齐：所有 DataCopy 的 count 对齐到 32B（bf16 对齐到 16 元素，int32 对齐到 8 元素，int64 对齐到 4 元素）

## Smoke Test（M1 验证用）

- dtype: bf16
- shape: (154256400,)（完整特化场景）
- K: 794880
- sorted: true
- largest: true
- indices_dtype: int64
- 预期行为: 从 154,256,400 个 bf16 元素中选出最大的 794,880 个，按降序排列输出 values (bf16) 和 indices (int32)
