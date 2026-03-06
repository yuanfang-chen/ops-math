# PadV2 算子详细设计文档

## 1. 概述

### 1.1 算子功能

PadV2 算子实现对输入张量进行常量填充操作。在输入张量的各个维度前后填充指定的常量值。

**数学公式**：
```
y[..., i, ...] = x[..., i - left_pad[d], ...]  if left_pad[d] <= i < left_pad[d] + in_shape[d]
y[..., i, ...] = constant_values                otherwise
```

其中：
- `d` 表示维度索引
- `left_pad[d]` 表示第 d 维左侧填充数量
- `right_pad[d]` 表示第 d 维右侧填充数量
- `constant_values` 为填充常量值

### 1.2 算子原型

```cpp
REG_OP(PadV2)
    .INPUT(x, TensorType::BasicType())           // 输入张量
    .INPUT(paddings, TensorType::IndexNumberType())  // 填充参数，shape=[N, 2]
    .INPUT(constant_values, TensorType::BasicType())  // 填充值，标量
    .OUTPUT(y, TensorType::BasicType())          // 输出张量
    .OP_END_FACTORY_REG(PadV2)
```

### 1.3 支持的数据类型

| 输入/输出 | 支持的数据类型 |
|----------|---------------|
| x, y, constant_values | DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FLOAT16, DT_BF16, DT_FLOAT, DT_DOUBLE, DT_BOOL, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E8M0, DT_FLOAT8_E4M3FN |
| paddings | DT_INT32, DT_INT64 |

### 1.4 目标平台

- **平台**: Ascend950 (A5)
- **架构**: arch35
- **UB 大小**: 248KB
- **AI Core 数量**: 动态获取

---

## 2. 设计方案：复用 PadV3 实现

### 2.1 设计理念

**核心思想**：PadV2 作为 PadV3 的轻量级封装算子，完全复用 PadV3 的 Tiling 和 Kernel 实现。

**设计依据**：
1. **参考 ops-math 中的 pad 算子实现**
   - pad 算子直接复用了 PadV3 的全部实现
   - Kernel 层：include PadV3 的头文件，调用 PadV3 的 Launch 函数
   - Tiling 层：直接使用 PadACTiling 类（PadV3 的 Tiling 类）

2. **PadV2 与 PadV3 的关系**
   | 特性 | PadV2 | PadV3 |
   |------|-------|-------|
   | 输入 x | ✓ | ✓ |
   | 输入 paddings | ✓ | ✓ |
   | 输入 constant_values | **必需** | **可选** |
   | 属性 mode | ✗ | constant（默认） |
   | 属性 paddings_contiguous | ✗ | true（默认） |
   
   **关键差异**：constant_values 在 PadV2 中是必需输入，在 PadV3 中是可选输入

3. **复用可行性**
   - PadV3 已经完整实现了 constant 模式的填充逻辑
   - PadV3 的 constant_values 参数支持可选（可以为 nullptr）
   - PadV2 只需要将 constant_values 作为必需参数传递给 PadV3 即可

### 2.2 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                      Host 端 (Tiling)                       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  PadV2Tiling::DoTiling()                             │  │
│  │  {                                                    │  │
│  │      // 直接使用 PadV3 的 Tiling 类                   │  │
│  │      PadACTiling tilingObject(context);              │  │
│  │      return tilingObject.DoTiling();                 │  │
│  │  }                                                    │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                             ↓ TilingData
┌─────────────────────────────────────────────────────────────┐
│                    Kernel 端 (AI Core)                       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  padv2(GM_ADDR x, paddings, constant_values, y, ...) │  │
│  │  {                                                    │  │
│  │      // 直接调用 PadV3 的 Kernel 函数                 │  │
│  │      if (TILING_KEY_IS(CONSTANT_CUT_LAST_DIM)) {     │  │
│  │          PadV3::LaunchKernelPadWithHugeWidth<...>(   │  │
│  │              x, paddings, y, tiling, constant_values);│  │
│  │      }                                                │  │
│  │      // ... 其他分支同理                               │  │
│  │  }                                                    │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 参数映射

**输入参数映射**：
```
PadV2                           PadV3
───────────────────────────────────────────
x               ────────────>  x
paddings        ────────────>  paddings
constant_values ────────────>  constant_values
y               ────────────>  y
```

**属性参数**：
- PadV2 无属性
- PadV3 使用默认属性：
  - `mode = "constant"`（常量填充模式）
  - `paddings_contiguous = true`（paddings 连续存储）

---

## 3. 详细实现设计

### 3.1 Tiling 实现

**文件路径**：`op_host/arch35/padv2_tiling_arch35.cpp`

**实现代码**：
```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software...
 */

/*!
 * \file padv2_tiling_arch35.cpp
 * \brief PadV2 tiling - 复用 PadV3 实现
 */
#include "padv2_tiling_arch35.h"
#include "conversion/pad_v3/op_host/arch35/pad_v3_tiling_arch35.h"
#include "log/log.h"

namespace optiling {

static ge::graphStatus Tiling4PadV2(gert::TilingContext* context) {
    // 直接使用 PadV3 的 Tiling 类
    PadACTiling tilingObject(context);
    return tilingObject.DoTiling();
}

static ge::graphStatus TilingPrepare4PadV2(gert::TilingParseContext* context) {
    OP_LOGD(context->GetNodeName(), "TilingPrepare4PadV2 entering.");
    return ge::GRAPH_SUCCESS;  
}

// 注册 PadV2 的 tiling 接口
IMPL_OP_OPTILING(PadV2).Tiling(Tiling4PadV2).TilingParse<PadV3CompileInfo>(TilingPrepare4PadV2);

}  // namespace optiling
```

**说明**：
- 代码仅 25 行
- 完全复用 PadV3 的 Tiling 逻辑
- 无需任何参数转换
- 使用 PadV3CompileInfo（复用 PadV3 的编译信息）

### 3.2 Kernel 实现

**文件路径**：`op_kernel/padv2_apt.cpp`

**实现代码**：
```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software...
 */

/*!
 * \file padv2_apt.cpp
 * \brief PadV2 kernel - 复用 PadV3 实现
 */
#include "../pad_v3/arch35/pad_constant.h"
#include "../pad_v3/arch35/pad_slice.h"

using namespace PadV3;

// 复用 PadV3 的 TilingKey 定义
#define CONSTANT_SLICE_BRANCH 10000
#define CONSTANT_SIMT_BRANCH 20000
#define CONSTANT_SIMT_BIG_SIZE_BRANCH 20001
#define CONSTANT_CUT_LAST_DIM_BRANCH 30010
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM2 30021
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM3 30031
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM4 30041
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2 30022
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3 30032
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4 30042
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM2 30023
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM3 30033
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM4 30043

#define PAD_SLICE_KEY_MOVE_ALIGN 10100
#define PAD_SLICE_KEY_MOVE_ALIGN_LAST_DIM 10101
#define PAD_SLICE_KEY_NDDMA 10102
#define PAD_SLICE_KEY_NDDMA_LAST_DIM 10103
#define PAD_SLICE_KEY_MOVE_ALIGN_TWO_DIM 10150
#define PAD_SLICE_KEY_SIMT 10200
#define PAD_SLICE_KEY_MOVE_ALIGN_GATHER 10300
#define PAD_SLICE_KEY_MOVE_UNALIGN_GATHER 10301
#define PAD_SLICE_KEY_TWO_DIM_SMALL_SHAPE 10400

extern "C" __global__ __aicore__ void padv2(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values, GM_ADDR y, 
    GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(SliceFakeTilingData);
    
    // 直接调用 PadV3 的 Kernel 函数，传递 constant_values 参数
    if (TILING_KEY_IS(CONSTANT_CUT_LAST_DIM_BRANCH)) { // 30010
        PadV3::LaunchKernelPadWithHugeWidth<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM2)) { // 30021
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM2>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM3)) { // 30031
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM3>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM4)) { // 30041
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM4>(
            x, paddings, y, tiling, constant_values);
    } else if (
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4)) {
        PadV3::LaunchKernelPadGather<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else if (
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM2) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM3) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM4)) {
        PadV3::LaunchKernelPadScatter<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_SIMT_BRANCH)) { // 20000
        PadV3::LaunchKernelPadSimt<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_SIMT_BIG_SIZE_BRANCH)) { // 20001
        PadV3::LaunchKernelPadSimtHuge<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else {
        // Slice 场景处理
        TPipe pipe;
        __gm__ uint8_t* offsets = nullptr;
        __gm__ uint8_t* size = nullptr;
        if (TILING_KEY_IS(PAD_SLICE_KEY_MOVE_ALIGN)) {
            GET_TILING_DATA_WITH_STRUCT(SliceMoveAlignTilingData, tilingData, tiling);
            PadSliceMoveAlignProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_NDDMA)) {
            GET_TILING_DATA_WITH_STRUCT(SliceNDDMATilingData, tilingData, tiling);
            PadSliceNDDMAProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_MOVE_ALIGN_LAST_DIM)) {
            GET_TILING_DATA_WITH_STRUCT(SliceMoveAlignLastDimTilingData, tilingData, tiling);
            PadSliceMoveAlignLastDimProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_NDDMA_LAST_DIM)) {
            GET_TILING_DATA_WITH_STRUCT(SliceNDDMALastDimTilingData, tilingData, tiling);
            PadSliceNDDMALastDimProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_MOVE_ALIGN_TWO_DIM)) {
            GET_TILING_DATA_WITH_STRUCT(SliceMoveAlignLast2DimTilingData, tilingData, tiling);
            PadSliceMoveAlignTwoDimProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_SIMT)) {
            // 空 tensor 处理
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_MOVE_ALIGN_GATHER)) {
            GET_TILING_DATA_WITH_STRUCT(SliceMoveAlignGatherTilingData, tilingData, tiling);
            PadSliceMoveAlignGatherProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_MOVE_UNALIGN_GATHER)) {
            GET_TILING_DATA_WITH_STRUCT(SliceMoveAlignGatherTilingData, tilingData, tiling);
            PadSliceMoveAlignDataCopyUnalignProcess(x, offsets, size, y, &tilingData, &pipe);
        } else if (TILING_KEY_IS(PAD_SLICE_KEY_TWO_DIM_SMALL_SHAPE)) {
            GET_TILING_DATA_WITH_STRUCT(SliceTwoDimSmallSapeTilingData, tilingData, tiling);
            PadSliceTwoDimSmallShapeProcess(x, offsets, size, y, &tilingData, &pipe);
        }
    }
}
```

**说明**：
- 代码约 110 行（与 pad 算子相同）
- 直接 include PadV3 的实现头文件
- 所有分支直接调用 PadV3 的 Launch 函数
- 唯一差异：将 constant_values 作为必需参数传递（PadV3 中是可选的）

### 3.3 InferShape 实现

**文件路径**：`op_host/padv2_infershape.cpp`

**实现代码**：
```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software...
 */

/*!
 * \file padv2_infershape.cpp
 * \brief PadV2 InferShape implementation
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "op_api/op_util.h"

using namespace ge;

namespace {
constexpr size_t INDEX_X = 0;
constexpr size_t INDEX_PADDINGS = 1;
constexpr size_t INDEX_Y = 0;
constexpr size_t PAIR = 2;
static constexpr int64_t UNKNOWN_DIM_VALUE_ = -1L;
} // namespace

namespace ops {

template <typename T>
static ge::graphStatus PadV2Infershape(
    const gert::InferShapeContext* context, const gert::Shape* x_shape, const gert::Tensor* paddings_tensor,
    gert::Shape* y_shape)
{
    const T* paddings_value = paddings_tensor->GetData<T>();
    const size_t paddings_num = static_cast<size_t>(paddings_tensor->GetShapeSize());
    
    OP_LOGD(context->GetNodeName(), "Begin to do PadV2Infershape");
    OP_LOGD(context->GetNodeName(), "input x = %s", Ops::Base::ToString(*x_shape).c_str());
    
    // input shape check
    size_t input_dim_size = x_shape->GetDimNum();
    OP_CHECK_IF(
        input_dim_size == 0, 
        OP_LOGE(context->GetNodeName(), "input shape cannot empty"), 
        return ge::GRAPH_FAILED);
    
    // pad size check
    if (input_dim_size * PAIR != paddings_num) {
        OP_LOGE(
            context->GetNodeName(),
            "the paddings num must be twice of the input x rank. but paddings num is %zu, input x rank is %zu",
            paddings_num, input_dim_size);
        return ge::GRAPH_FAILED;
    }
    
    // infer output shape (paddings_contiguous is always true for PadV2)
    y_shape->SetDimNum(input_dim_size);
    for (size_t i = 0; i < input_dim_size; ++i) {
        auto pad_front = paddings_value[PAIR * i];      // paddings_contiguous=true
        auto pad_end = paddings_value[PAIR * i + 1];
        
        int64_t dim_value =
            x_shape->GetDim(i) == UNKNOWN_DIM_VALUE_ ? UNKNOWN_DIM_VALUE_ : (x_shape->GetDim(i) + pad_front + pad_end);
        
        if (x_shape->GetDim(i) != UNKNOWN_DIM_VALUE_ && dim_value < 0) {
            OP_LOGE(
                context->GetNodeName(),
                "The output shape at index %zu is %ld, but output shape CANNOT contain negative values. x_shape at "
                "index %zu: %ld, corresponding pad_front: %ld, corresponding pad_end: %ld.",
                i, dim_value, i, x_shape->GetDim(i), static_cast<int64_t>(pad_front), static_cast<int64_t>(pad_end));
            return ge::GRAPH_FAILED;
        }
        y_shape->SetDim(i, dim_value);
    }
    
    OP_LOGD(context->GetNodeName(), "output y = %s", Ops::Base::ToString(*y_shape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do PadV2Infershape");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetAllUnknownDim(const int64_t rank, gert::Shape* output_shape)
{
    output_shape->SetDimNum(rank);
    for (int64_t i = 0; i < rank; ++i) {
        output_shape->SetDim(i, UNKNOWN_DIM_VALUE_);
    }
    OP_LOGD("SetAllUnknownDim", "set all dim = -1, output = %s", Ops::Base::ToString(*output_shape).c_str());
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4PadV2(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape* y_shape = context->GetOutputShape(INDEX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    
    // if x_shape is unknown rank [-2] that means cannot know how many ranks,
    // which make output unknown rank.
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        Ops::Base::SetUnknownRank(*y_shape);
        return GRAPH_SUCCESS;
    }
    
    const gert::Tensor* paddings_tensor = context->GetInputTensor(INDEX_PADDINGS);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddings_tensor);
    
    if (!IsConstTensor(paddings_tensor)) {
        return SetAllUnknownDim(x_shape->GetDimNum(), y_shape);
    }
    
    ge::DataType paddings_dtype = paddings_tensor->GetDataType();
    switch (paddings_dtype) {
        case ge::DT_INT32: {
            return PadV2Infershape<int32_t>(context, x_shape, paddings_tensor, y_shape);
        }
        case ge::DT_INT64: {
            return PadV2Infershape<int64_t>(context, x_shape, paddings_tensor, y_shape);
        }
        default:
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(
                context->GetNodeName(), "paddings", "[int32, int64]", Ops::Base::ToString(paddings_dtype).c_str());
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_FAILED;
}

IMPL_OP_INFERSHAPE(PadV2)
    .InferShape(InferShape4PadV2)
    .InputsDataDependency({INDEX_PADDINGS});
} // namespace ops
```

**说明**：
- 参考 PadV3 的 InferShape 实现，简化处理（无属性）
- paddings_contiguous 默认为 true（PadV2 不支持该属性）
- paddings 必须为 tensor（不支持从属性读取）
- 支持 INT32 和 INT64 两种 paddings 数据类型
- 支持动态 shape（未知维度 -1）
- 代码约 100 行

**InferShape 逻辑**：
1. 获取输入 x 的 shape
2. 检查 paddings tensor 是否为常量
3. 如果 paddings 非常量，输出 shape 设为全未知维度（-1）
4. 如果 paddings 为常量，计算输出 shape：
   - `output_shape[i] = input_shape[i] + paddings[i][0] + paddings[i][1]`
5. 校验输出 shape 非负
6. 处理未知 rank 场景

---

### 3.4 算子定义

**文件路径**：`op_host/padv2_def.cpp`

**实现代码**：
```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software...
 */

/*!
 * \file padv2_def.cpp
 * \brief PadV2 ophost definition
 */
#include "register/op_def_registry.h"

namespace ops {

static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

static const std::vector<ge::DataType> valueDataType = {
    ge::DT_INT8,     ge::DT_UINT8,       ge::DT_INT16,       ge::DT_UINT16,       ge::DT_INT32,         ge::DT_UINT32,
    ge::DT_INT64,    ge::DT_UINT64,      ge::DT_BF16,        ge::DT_FLOAT16,      ge::DT_FLOAT,         ge::DT_DOUBLE,
    ge::DT_BOOL,     ge::DT_HIFLOAT8,    ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E8M0,  ge::DT_FLOAT8_E4M3FN, ge::DT_INT8,
    ge::DT_UINT8,    ge::DT_INT16,       ge::DT_UINT16,      ge::DT_INT32,        ge::DT_UINT32,        ge::DT_INT64,
    ge::DT_UINT64,   ge::DT_BF16,        ge::DT_FLOAT16,     ge::DT_FLOAT,        ge::DT_DOUBLE,        ge::DT_BOOL,
    ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E4M3FN};

static const std::vector<ge::DataType> padDataType = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};

class PadV2 : public OpDef {
public:
    explicit PadV2(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(valueDataType).Format(format);
        this->Input("paddings").ParamType(REQUIRED).ValueDepend(OPTIONAL).DataType(padDataType).Format(format);
        this->Input("constant_values").ParamType(REQUIRED).ValueDepend(REQUIRED).DataType(valueDataType).Format(format);
        this->Output("y").ParamType(REQUIRED).DataType(valueDataType).Format(format);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "padv2_apt");
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(PadV2);
} // namespace ops
```

**说明**：
- 与 PadV3 的主要差异：constant_values 设置为 REQUIRED
- 复用 PadV3 的数据类型和格式配置
- opFile 指向 padv2_apt

---

## 4. 需求追溯

| 需求项 | 需求描述 | 设计章节 | 实现方案 |
|-------|---------|---------|---------|
| 常量填充 | 支持常量值填充 | 3.1-3.3 | 复用 PadV3 的 constant 模式 |
| 多维度支持 | 支持 1-8 维张量 | 3.1-3.3 | 复用 PadV3 的多维度处理 |
| 多数据类型 | 支持 BasicType 全系列 | 3.3 | 复用 PadV3 的数据类型支持 |
| 非对齐处理 | 处理非 32 字节对齐场景 | 3.2 | 复用 PadV3 的 DataCopyPad + Gather |
| 大 Shape 性能 | 大规模数据处理 | 3.2 | 复用 PadV3 的多核并行 + UB 切分 |
| 动态 Shape | 支持动态维度 | 3.1 | 复用 PadV3 的动态 Tiling |

---

## 5. PadV3 实现参考

### 5.1 PadV3 的 Tiling 策略

PadV3 使用以下 Tiling 策略（PadV2 完全复用）：

| TilingKey | 模板名称 | 适用场景 |
|-----------|---------|---------|
| 10000 | CONSTANT_SLICE_BRANCH | 仅负填充（slice 场景） |
| 20000 | CONSTANT_SIMT_BRANCH | 小 shape (<=4K) 或 dim>5 |
| 20001 | CONSTANT_SIMT_BIG_SIZE_BRANCH | 小 shape 且 size>INT32_MAX |
| 30010 | CONSTANT_CUT_LAST_DIM_BRANCH | 大尾轴，切尾轴 |
| 30021-30041 | CONSTANT_BIG_LAST_DIM_BRANCH | 中等尾轴，切其他轴 |
| 30022-30042 | CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH | 小尾轴，Gather |
| 30023-30043 | CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH | 小尾轴，Scatter |

### 5.2 PadV3 的 Kernel 实现

PadV3 提供以下 Launch 函数（PadV2 直接调用）：

```cpp
namespace PadV3 {
// 大尾轴模板
template <typename T>
__aicore__ inline void LaunchKernelPadWithHugeWidth(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);

// 中等尾轴模板
template <typename T, int32_t KEY>
__aicore__ inline void LaunchKernelPadWithNormalWidth(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);

// 小尾轴 Gather 模板
template <typename T>
__aicore__ inline void LaunchKernelPadGather(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);

// 小尾轴 Scatter 模板
template <typename T>
__aicore__ inline void LaunchKernelPadScatter(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);

// SIMT 模板
template <typename T>
__aicore__ inline void LaunchKernelPadSimt(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);

// SIMT 大 shape 模板
template <typename T>
__aicore__ inline void LaunchKernelPadSimtHuge(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling, GM_ADDR constValue = nullptr);
}
```

**关键特性**：
- constValue 参数支持可选（可以为 nullptr）
- PadV2 传递 constant_values 作为必需参数
- 完全兼容，无需修改

---

## 6. 代码组织结构

```
cannbot_generated/padv2/
├── op_kernel/
│   └── padv2_apt.cpp              # Kernel 入口（~110 行）
├── op_host/
│   ├── padv2_def.cpp              # 算子定义（~65 行）
│   ├── padv2_infershape.cpp       # InferShape 实现（~100 行）
│   └── arch35/
│       └── padv2_tiling_arch35.cpp  # Tiling 实现（~25 行）
├── tests/
│   ├── ut/
│   │   ├── op_kernel/
│   │   │   └── test_padv2.cpp      # Kernel UT
│   │   └── op_host/
│   │       ├── test_padv2_tiling.cpp     # Tiling UT
│   │       └── test_padv2_infershape.cpp # InferShape UT
│   └── st/
│       └── test_padv2.py           # ST 测试脚本
└── docs/
    ├── DESIGN_DOC.md               # 本文档
    └── REQUIREMENT_ANALYSIS.md     # 需求分析文档
```

**代码量统计**：
- Kernel 实现：~110 行
- Tiling 实现：~25 行
- InferShape 实现：~100 行
- 算子定义：~65 行
- **总计核心代码**：~300 行（相比独立实现节省 90%+）

---

## 7. 测试策略

### 7.1 单元测试（UT）

**Kernel UT**:
- 数据类型: FP16, FP32, BF16, INT32, INT8
- Shape: 1D-8D
- Padding: 正填充、负填充、零填充、混合
- 对齐: 对齐、非对齐
- 边界: 空 tensor、单元素、大 shape
- **重点验证**：constant_values 参数正确传递

**Tiling UT**:
- Tiling 策略选择正确性
- 参数计算准确性
- 核利用率达标
- **重点验证**：复用 PadV3 Tiling 的正确性

**InferShape UT**:
- Shape 计算正确性：验证 `output_shape[i] = input_shape[i] + paddings[i][0] + paddings[i][1]`
- 数据类型支持：验证 INT32 和 INT64 paddings
- 边界条件：
  - 空 tensor（0D）
  - 单维度（1D）
  - 最大维度（8D）
  - 动态 shape（-1）
  - 未知 rank（-2）
- 异常场景：
  - paddings 维度不匹配
  - paddings 格式错误
  - 输出 shape 为负数
  - paddings 类型不支持
- **重点验证**：InferShape 逻辑与 PadV3 一致

### 7.2 系统测试（ST）

**功能测试**:
- 各数据类型精度验证
- 多维度组合测试
- 特殊值测试（INF, NAN）
- constant_values 各种取值测试

**性能测试**:
- 典型 shape 性能
- 大 shape 性能
- 核利用率
- **验证目标**：性能与 PadV3 一致

**兼容性测试**:
- PyTorch PadV2 对比
- TensorFlow pad 对比

---

## 8. 构建命令

```bash
# 1. 编译算子
cd cannbot_generated/padv2
bash build.sh

# 2. 运行 UT
cd tests/ut
./run_ut.sh

# 3. 运行 ST
cd tests/st
python test_padv2.py

# 4. 性能测试
python test_padv2_perf.py
```

---

## 9. 风险评估

| 风险项 | 影响 | 概率 | 缓解措施 |
|-------|------|------|---------|
| PadV3 接口变更 | 高 | 低 | 使用稳定的 PadV3 API，定期同步更新 |
| constant_values 传递错误 | 中 | 低 | UT 重点验证，对比测试 |
| 性能差异 | 低 | 低 | 性能测试验证，确保与 PadV3 一致 |
| Tiling 策略不匹配 | 低 | 极低 | 直接复用 PadV3 Tiling，无风险 |

**总体风险评估**：**低风险**
- 完全复用成熟的 PadV3 实现
- 代码量极少，维护成本低
- 参考 pad 算子的成功实践

---

## 10. 开发计划

| 阶段 | 任务 | 预计工时 | 交付物 |
|-----|------|---------|--------|
| Phase 1 | 算子定义 + InferShape 实现 | 0.5 天 | padv2_def.cpp + padv2_infershape.cpp |
| Phase 2 | Tiling 实现 | 0.5 天 | padv2_tiling_arch35.cpp |
| Phase 3 | Kernel 实现 | 0.5 天 | padv2_apt.cpp |
| Phase 4 | UT 开发（Kernel + Tiling + InferShape） | 1 天 | UT 测试用例 |
| Phase 5 | ST 开发 | 1 天 | ST 测试用例 |
| Phase 6 | 测试与调试 | 1 天 | UT + ST 通过 |
| Phase 7 | 性能验证 | 0.5 天 | 性能达标 |
| **总计** | - | **5 天** | 完整可交付算子 |

**对比独立实现**：节省 9 天（14 天 → 5 天）

---

## 11. 参考资料

1. **PadV3 实现**: `ops-math/conversion/pad_v3/`
   - `op_kernel/pad_v3_apt.cpp` - Kernel 入口
   - `op_kernel/arch35/pad_constant.h` - Constant 模式实现
   - `op_host/arch35/pad_v3_tiling_arch35.cpp` - Tiling 实现

2. **pad 算子实现**（参考封装模式）: `ops-math/conversion/pad/`
   - `op_kernel/pad_apt.cpp` - Kernel 封装示例
   - `op_host/arch35/pad_tiling_arch35.cpp` - Tiling 封装示例

3. **Ascend C API 文档**: Ascend C 开发指南

4. **NPU 架构**: A5/950 架构手册

---

## 12. 附录：与原方案的对比

### 12.1 原方案（独立实现）

**设计思路**：
- 5 种 Kernel 模板独立实现
- 完整的 Tiling 策略独立实现
- 大量重复代码

**代码量**：
- Kernel 实现：~2000 行
- Tiling 实现：~1500 行
- **总计**：~3500 行

**开发周期**：14 天

### 12.2 新方案（复用 PadV3）

**设计思路**：
- 封装 PadV3 的实现
- 直接调用 PadV3 的 Launch 函数
- 复用 PadV3 的 Tiling 类
- InferShape 参考实现（简化版）

**代码量**：
- Kernel 实现：~110 行
- Tiling 实现：~25 行
- InferShape 实现：~100 行
- 算子定义：~65 行
- **总计**：~300 行

**开发周期**：5 天

### 12.3 优势总结

| 维度 | 原方案 | 新方案 | 提升 |
|-----|-------|-------|------|
| 代码量 | ~3500 行 | ~300 行 | **减少 91%** |
| 开发周期 | 14 天 | 5 天 | **节省 64%** |
| 维护成本 | 高（独立维护） | 低（复用维护） | **大幅降低** |
| 稳定性 | 需要充分测试 | 继承 PadV3 稳定性 | **更高** |
| 性能 | 需要优化 | 继承 PadV3 性能 | **有保障** |

---

## 13. 总结

本设计方案通过复用 PadV3 的实现，将 PadV2 设计为 PadV3 的轻量级封装算子：

**核心特点**：
1. **极简实现**：核心代码仅 ~300 行（包含 InferShape）
2. **高复用性**：完全复用 PadV3 的 Tiling 和 Kernel
3. **低风险**：继承 PadV3 的稳定性和性能
4. **易维护**：代码量少，逻辑清晰
5. **快速交付**：开发周期从 14 天缩短至 5 天
6. **完整支持**：包含 InferShape 实现，支持动态 shape

**实施建议**：
1. 严格按照本方案实施
2. 重点测试 constant_values 参数传递
3. 重点测试 InferShape 的正确性（包括边界条件）
4. 性能验证确保与 PadV3 一致
5. 定期同步 PadV3 的更新

---

**文档版本**: v2.1  
**更新日期**: 2026-03-06  
**变更说明**: 
- v2.0: 从独立实现改为复用 PadV3 实现的封装方案
- v2.1: 添加 InferShape 实现设计和 InferShape UT 设计
