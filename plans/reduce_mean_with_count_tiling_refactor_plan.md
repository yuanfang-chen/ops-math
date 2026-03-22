# ReduceMeanWithCount Tiling 重构计划

## 1. 重构目标

仅对 [`reduce_mean_with_count_tiling.cpp`](experimental/math/reduce_mean_with_count/op_host/reduce_mean_with_count_tiling.cpp) 进行代码组织优化，提高可维护性：

1. **添加函数分组注释** - 用清晰的注释分隔不同功能模块
2. **优化代码布局** - 统一空行和缩进风格
3. **提高可读性** - 使代码结构更清晰

**限制条件**：
- 不修改变量名
- 不修复现有Bug
- 不修改tiling.cpp以外的文件
- 不添加测试和文档

## 2. 代码功能模块分析

| 模块 | 函数 | 行号范围 | 职责 |
|------|------|----------|------|
| 常量定义 | - | 35-44 | 输入/输出/属性索引常量 |
| 平台信息 | `GetPlatformInfo` | 47-58 | 获取UB大小和核心数 |
| 输入验证 | `GetShapeInfo` | 61-118 | 验证输入shape和数据类型 |
| 维度处理 | `MergeAxes` | 128-226 | 合并和规范化axes |
| 损失计算 | `CalcVectorScore`, `CalcCacheScore` | 228-267 | 计算性能得分 |
| 块搜索 | `SearchS`, `SearchSmallBlockInfo` | 269-510 | 搜索最优小块划分 |
| 坐标计算 | `DuplicateBitset`, `BitsetToMask`, `BitsetToMask2`, `FillMaskAndACoordLen`, `FillBlockCoordInfo` | 303-466 | 计算坐标和掩码 |
| 损失函数 | `LossA`, `LossB`, `GoNext`, `CalcC`, `Search_nr_na` | 513-583 | 计算损失和搜索最优参数 |
| 工作空间 | `AllocateWorkSpace` | 585-612 | 分配工作空间 |
| 主函数 | `ReduceMeanWithCountTilingFunc` | 615-685 | tiling分发入口 |
| 注册 | `TilingParseForReduceMeanWithCount`, 注册宏 | 687-694 | tiling注册 |

## 3. 重构方案

### 3.1 添加模块分隔注释

在代码中添加清晰的分隔注释，将不同功能的函数分组：

```cpp
// ============================================================================
// 常量定义
// ============================================================================
static constexpr int64_t INPUT_INDEX_X = 0;
...

// ============================================================================
// 平台信息获取
// ============================================================================
static ge::graphStatus GetPlatformInfo(...) { ... }

// ============================================================================
// 输入验证
// ============================================================================
static ge::graphStatus GetShapeInfo(...) { ... }

// ============================================================================
// 维度处理
// ============================================================================
struct MergedDimInfo { ... };
static ge::graphStatus MergeAxes(...) { ... }

// ============================================================================
// 性能得分计算
// ============================================================================
template <bool isTune = false>
static double CalcVectorScore(...) { ... }
template <bool isTune = false>
static double CalcCacheScore(...) { ... }

// ============================================================================
// 小块搜索
// ============================================================================
static void SearchS(...) { ... }
static SmallBlockInfo SearchSmallBlockInfo(...) { ... }

// ============================================================================
// 坐标计算
// ============================================================================
static void DuplicateBitset(...) { ... }
static void BitsetToMask(...) { ... }
static void BitsetToMask2(...) { ... }
static void FillMaskAndACoordLen(...) { ... }
static void FillBlockCoordInfo(...) { ... }

// ============================================================================
// 损失函数和参数搜索
// ============================================================================
static double LossA(...) { ... }
static double LossB(...) { ... }
static inline int64_t GoNext(...) { ... }
static inline uint64_t CalcC(...) { ... }
static int64_t Search_nr_na(...) { ... }

// ============================================================================
// 工作空间分配
// ============================================================================
static ge::graphStatus AllocateWorkSpace(...) { ... }

// ============================================================================
// Tiling 主函数
// ============================================================================
static ge::graphStatus ReduceMeanWithCountTilingFunc(...) { ... }

// ============================================================================
// Tiling 注册
// ============================================================================
static ge::graphStatus TilingParseForReduceMeanWithCount(...) { ... }
IMPL_OP_OPTILING(ReduceMeanWithCount)...
```

### 3.2 优化代码布局

1. **统一空行规则**：
   - 函数之间保留1个空行
   - 模块之间保留2个空行
   - 逻辑块之间保留1个空行

2. **统一缩进风格**：
   - 保持现有的4空格缩进
   - 确保大括号位置一致

3. **优化长函数**：
   - 在逻辑块之间添加空行
   - 在关键步骤添加注释

### 3.3 代码格式统一

1. **函数声明格式**：
```cpp
static ge::graphStatus FunctionName(
    ParamType1 param1,
    ParamType2 param2,
    ParamType3 param3
)
```

2. **条件语句格式**：
```cpp
OP_CHECK_IF(
    condition,
    OP_LOGE(context, "message"),
    return ge::GRAPH_FAILED
);
```

## 4. 重构后的代码结构

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

/*!
 * \file reduce_mean_with_count_tiling.cpp
 * \brief ReduceMeanWithCount算子的tiling实现
 */

#include ...

namespace optiling {

// ============================================================================
// 常量定义
// ============================================================================

struct ReduceMeanWithCountCompileInfo {};

static constexpr int64_t INPUT_INDEX_X = 0;
static constexpr int64_t INPUT_INDEX_COUNT = 1;
static constexpr int64_t INPUT_INDEX_COUNT_SUM = 2;

static constexpr int64_t ATTR_INDEX_AXES = 0;
static constexpr int64_t ATTR_INDEX_KEEP_DIMS = 1;

static constexpr int64_t OUTPUT_INDEX_Y = 0;

static constexpr size_t MAX_DIM_SIZE_X = 64;


// ============================================================================
// 平台信息获取
// ============================================================================

/**
 * @brief 获取平台信息（UB大小和核心数）
 * @param context Tiling上下文
 * @param ubSize 输出：UB大小
 * @param coreNum 输出：核心数
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int32_t& coreNum)
{
    ...
}


// ============================================================================
// 输入验证
// ============================================================================

/**
 * @brief 检查输入并获取shape信息
 * @param context Tiling上下文
 * @param inputShapeX 输出：输入X的shape
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus GetShapeInfo(
    gert::TilingContext* context,
    gert::Shape& inputShapeX
)
{
    ...
}


// ============================================================================
// 维度处理
// ============================================================================

/**
 * @brief 合并后的维度信息
 */
struct MergedDimInfo {
    size_t dimSize = 0;
    std::array<size_t, MAX_DIM_SIZE_X> dim;
    std::array<bool, MAX_DIM_SIZE_X> isR;
    size_t ylen;
};

/**
 * @brief 合并axes并规范化维度
 * @param context Tiling上下文
 * @param axesData axes数据
 * @param axesSize axes数量
 * @param inputShapeX 输入X的shape
 * @param out 输出：合并后的维度信息
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus MergeAxes(
    gert::TilingContext* context,
    const int64_t* axesData,
    size_t axesSize,
    const gert::Shape& inputShapeX,
    MergedDimInfo& out
)
{
    ...
}


// ============================================================================
// 性能得分计算
// ============================================================================

/**
 * @brief 计算向量得分
 * @param s 小块大小
 * @param F 前面维度乘积
 * @param e 当前维度大小
 * @param elementSize 元素大小
 * @return 向量得分
 */
template <bool isTune = false>
static double CalcVectorScore(int64_t s, int64_t F, int64_t e, size_t elementSize)
{
    ...
}

/**
 * @brief 计算缓存得分
 * @param F 前面维度乘积
 * @param e 当前维度大小
 * @param elementSize 元素大小
 * @return 缓存得分
 */
template <bool isTune = false>
static double CalcCacheScore(int64_t F, int64_t e, size_t elementSize)
{
    ...
}


// ============================================================================
// 小块搜索
// ============================================================================

/**
 * @brief 搜索最优s值
 * @param cacheScore 缓存得分
 * @param elementSize 元素大小
 * @param smallBlockLenUpper 小块长度上限
 * @param smallBlockLenLower 小块长度下限
 * @param now_F 当前F值
 * @param e 当前维度大小
 * @param maxScore 输入输出：最大得分
 * @param res_F 输出：最优F值
 * @param res_dim_e 输出：最优维度索引
 * @param res_s 输出：最优s值
 */
static void SearchS(
    double cacheScore,
    size_t elementSize,
    const int smallBlockLenUpper,
    const int smallBlockLenLower,
    int64_t now_F,
    size_t e,
    double& maxScore,
    int64_t& res_F,
    int64_t& res_dim_e,
    int64_t& res_s
)
{
    ...
}

/**
 * @brief 小块信息
 */
struct SmallBlockInfo {
    int64_t f;
    int64_t dim_e;
    int64_t s;
};

/**
 * @brief 搜索最优小块划分
 * @param elementSize 元素大小
 * @param dimInfo 合并后的维度信息
 * @return 最优小块信息
 */
static SmallBlockInfo SearchSmallBlockInfo(
    size_t elementSize,
    const MergedDimInfo& dimInfo
)
{
    ...
}


// ============================================================================
// 坐标计算
// ============================================================================

/**
 * @brief 复制bitset到指定位置
 * @param bitset 位集合
 * @param stride 步长
 * @param current_len 当前长度
 */
static void DuplicateBitset(
    std::bitset<SMALL_BLOCK_LEN_UPPER>& bitset,
    size_t stride,
    size_t current_len
)
{
    ...
}

/**
 * @brief 将bitset转换为掩码
 * @param low64 低64位掩码
 * @param bitset 位集合
 * @param mask 输出掩码
 * @param maxLen 最大长度
 */
static void BitsetToMask(
    const std::bitset<SMALL_BLOCK_LEN_UPPER>& low64,
    const std::bitset<SMALL_BLOCK_LEN_UPPER>& bitset,
    uint64_t mask[2][2],
    const int maxLen
)
{
    ...
}

/**
 * @brief 将bitset转换为二维掩码
 * @param r_coord_bitset R坐标bitset
 * @param a_coord_bitset A坐标bitset
 * @param mask 输出掩码
 * @param maxLen 最大长度
 */
static void BitsetToMask2(
    const std::bitset<SMALL_BLOCK_LEN_UPPER>& r_coord_bitset,
    const std::bitset<SMALL_BLOCK_LEN_UPPER>& a_coord_bitset,
    uint64_t mask[][2][2],
    const int maxLen
)
{
    ...
}

/**
 * @brief 填充掩码和A坐标长度
 * @param dim_e 维度索引
 * @param s 小块大小
 * @param dimInfo 维度信息
 * @param mask 输出掩码
 * @param maxLen 最大长度
 */
static void FillMaskAndACoordLen(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo& dimInfo,
    uint64_t mask[][2][2],
    const int maxLen
)
{
    ...
}

/**
 * @brief 填充块坐标信息
 * @param dim_e 维度索引
 * @param s 小块大小
 * @param dimInfo 维度信息
 * @param out 输出：tiling数据
 */
static void FillBlockCoordInfo(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo& dimInfo,
    ReduceMeanWithCountTilingData* out
)
{
    ...
}


// ============================================================================
// 损失函数和参数搜索
// ============================================================================

/**
 * @brief 计算方法A的损失（并行算R，二叉树归约）
 * @param K 核心数
 * @param N_r R轴数量
 * @param N_a A轴数量
 * @param C 容量
 * @param n_r 每轮R数量
 * @return 损失值
 */
static double LossA(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t C, uint64_t n_r)
{
    ...
}

/**
 * @brief 计算方法B的损失（顺序算R）
 * @param K 核心数
 * @param N_r R轴数量
 * @param N_a A轴数量
 * @param C 容量
 * @param n_r 每轮R数量
 * @return 损失值
 */
static double LossB(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t C, uint64_t n_r)
{
    ...
}

/**
 * @brief 计算下一个搜索点
 * @param k 当前值
 * @param x 目标值
 * @return 下一个搜索点
 */
static inline int64_t GoNext(int64_t k, int64_t x)
{
    return (k / (k/x)) + 1;
}

/**
 * @brief 计算容量C
 * @param ubSize UB大小
 * @param elementSize1 元素大小1
 * @param elementSize2 元素大小2
 * @param sfa sfa值
 * @return 容量
 */
static inline uint64_t CalcC(uint64_t ubSize, uint64_t elementSize1, uint64_t elementSize2, uint64_t sfa)
{
    return Ops::Base::FloorDiv((ubSize - 2*sfa)/4*3, (12*elementSize1 + 7*elementSize2)*sfa);
}

/**
 * @brief 搜索最优n_r和计算方法
 * @param C 容量
 * @param coreNum 核心数
 * @param N_r R轴数量
 * @param N_a A轴数量
 * @param optimumMethod 输出：最优方法
 * @return 最优n_r值
 */
static int64_t Search_nr_na(
    uint64_t C,
    int64_t coreNum,
    int64_t N_r,
    int64_t N_a,
    int& optimumMethod
)
{
    ...
}


// ============================================================================
// 工作空间分配
// ============================================================================

/**
 * @brief 分配工作空间
 * @param context Tiling上下文
 * @param coreNum 核心数
 * @param elementSize 元素大小
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus AllocateWorkSpace(gert::TilingContext* context, int32_t coreNum, int elementSize)
{
    ...
}


// ============================================================================
// Tiling 主函数
// ============================================================================

/**
 * @brief ReduceMeanWithCount算子的tiling分发入口
 * @param context Tiling上下文
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus ReduceMeanWithCountTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行信息
    ...

    // 2. 检查输入，获取shape
    ...

    // 3. 处理axes
    ...

    // 4. 搜索小分块
    ...

    // 5. 搜索每轮计算的分块数量
    ...

    // 6. 设置块维度
    ...

    // 7. 处理y的初始化
    ...

    // 8. 分配GlobalMemory
    ...

    // 9. 计算tilingKey
    ...

    // 10. 输出tiling data
    ...

    return ge::GRAPH_SUCCESS;
}


// ============================================================================
// Tiling 注册
// ============================================================================

/**
 * @brief Tiling解析函数
 * @param context Tiling解析上下文
 * @return 成功返回GRAPH_SUCCESS
 */
static ge::graphStatus TilingParseForReduceMeanWithCount([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(ReduceMeanWithCount).Tiling(ReduceMeanWithCountTilingFunc).TilingParse<ReduceMeanWithCountCompileInfo>(TilingParseForReduceMeanWithCount);

} // namespace optiling
```

## 5. 重构步骤

1. **添加模块分隔注释** - 在每个功能模块前添加清晰的分隔注释
2. **添加函数注释** - 为每个函数添加简要的功能说明
3. **优化空行布局** - 统一函数间和模块间的空行数量
4. **统一代码格式** - 确保缩进和大括号位置一致

## 6. 预期效果

重构后的代码将具有：
- 清晰的模块划分
- 统一的代码风格
- 更好的可读性
- 更易于维护

**注意**：此重构仅改变代码组织结构，不改变任何功能逻辑、变量名或修复现有Bug。
