# DeepNorm 算子开发设计文档

## 1. 代码风格参考

### 1.1 参考算子
- **参考算子**: `ops-math/conversion/im2col`
- **架构标识**: arch32（而非 arch35）
- **芯片支持**: Ascend910B

### 1.2 代码风格要点

#### 1.2.1 文件头注释
所有源文件必须包含以下版权声明：
```
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 */
```

#### 1.2.2 命名规范
- **类名**: PascalCase（如 `DeepnormTiling`）
- **函数名**: PascalCase（如 `InferShape4Deepnorm`）
- **变量名**: camelCase（如 `totalElements`）
- **常量**: UPPER_SNAKE_CASE（如 `MAX_UB_SIZE`）
- **文件名**: snake_case（如 `deepnorm_tiling_arch32.cpp`）

#### 1.2.3 代码格式
- 缩进：4 空格
- 花括号：K&R 风格
- 行宽：不超过 120 字符

## 2. 目录结构

```
deepnorm/
├── CMakeLists.txt                          # 构建配置
├── README.md                               # 算子说明
├── op_host/                               # Host侧实现
│   ├── deepnorm_def.cpp                    # 算子信息库
│   ├── deepnorm_infershape.cpp             # Shape推导
│   ├── arch32/                            # Ascend910B架构Tiling
│   │   ├── deepnorm_tiling_arch32.cpp
│   │   └── deepnorm_tiling_arch32.h
│   └── config/                            # 配置文件
│       └── ascend910b/
│           ├── deepnorm_binary.json
│           └── deepnorm_simplified_key.ini
├── op_kernel/                             # Kernel侧实现
│   ├── deepnorm.cpp                       # Kernel入口（注意：无 _apt 后缀）
│   └── arch32/                            # Ascend910B实现
│       ├── deepnorm_tilingdata.h
│       ├── deepnorm_tilingkey.h
│       └── deepnorm_kernel.h
├── op_graph/                              # 图模式适配
│   └── deepnorm_proto.h                   # 算子原型
├── op_api/                                # ACLNN接口
│   ├── aclnn_deepnorm.h
│   ├── aclnn_deepnorm.cpp
│   ├── deepnorm.h
│   └── deepnorm.cpp
├── docs/                                  # 文档
│   ├── aclnnDeepnorm.md
│   ├── REQUIREMENTS.md
│   ├── DESIGN.md
│   ├── TEST_DESIGN.md
│   ├── DEVELOPMENT_LOG.md
│   └── IMPLEMENTATION.md                  # 本文档
├── examples/                              # 调用示例
│   ├── test_aclnn_deepnorm.cpp
│   └── test_geir_deepnorm.cpp
└── tests/                                 # 测试代码
    ├── ut/                                 # 单元测试
    │   ├── op_api/
    │   │   └── test_aclnn_deepnorm.cpp
    │   └── op_host/
    │       ├── test_deepnorm_infershape.cpp
    │       └── arch32/
    │           └── test_deepnorm_tiling.cpp
    └── st/                                 # 集成测试
        └── aclnnDeepnorm/
            ├── executor_aclnnDeepnorm.py
            └── all_aclnnDeepnorm.json
```

## 3. 文件实现细节

### 3.1 op_host/deepnorm_def.cpp

**功能**: 定义算子信息库，注册算子输入输出、属性和配置

**参考**: `ops-math/conversion/im2col/op_host/im2col_def.cpp`

**核心代码**:
```cpp
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> VALUE_DATA_TYPE_LIST{
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT
};
static const std::vector<ge::DataType> OUTPUT_DATA_TYPE_LIST{
    ge::DT_FLOAT
};

class Deepnorm : public OpDef {
public:
    explicit Deepnorm(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Input("gx").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Input("gamma").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Input("beta").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Output("mean").ParamType(REQUIRED).DataType(OUTPUT_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Output("rstd").ParamType(REQUIRED).DataType(OUTPUT_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Output("y").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(ge::FORMAT_ND);
        this->Attr("alpha").AttrType(OPTIONAL).Float(0.3f);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "deepnorm");

        this->AICore().AddConfig("ascend910B", aicore_config);
    }
};

OP_ADD(Deepnorm);
}
```

### 3.2 op_host/deepnorm_infershape.cpp

**功能**: 推导输出张量的形状

**参考**: `ops-math/conversion/im2col/op_host/im2col_infershape.cpp`

**核心逻辑**:
1. 获取输入张量形状（x, gx, gamma, beta）
2. 验证输入形状约束
3. 根据 gamma/beta 形状确定归约维度
4. 计算 mean/rstd 输出形状（归约维度置为1）
5. y 输出形状与 x 相同

**重要说明**:
- mean 和 rstd 的数据类型固定为 FLOAT（float32），与输入数据类型无关
- y 的数据类型与输入数据类型相同

**核心代码**:
```cpp
static graphStatus InferShape4Deepnorm(gert::InferShapeContext* context)
{
    // 获取输入形状
    const gert::Shape* shapeX = context->GetInputShape(0);
    const gert::Shape* shapeGx = context->GetInputShape(1);
    const gert::Shape* shapeGamma = context->GetInputShape(2);
    const gert::Shape* shapeBeta = context->GetInputShape(3);

    // 验证 x 和 gx 形状相同
    if (*shapeX != *shapeGx) {
        OP_LOGE(context, "x and gx must have the same shape");
        return ge::GRAPH_FAILED;
    }

    // 验证 gamma 和 beta 形状相同
    if (*shapeGamma != *shapeBeta) {
        OP_LOGE(context, "gamma and beta must have the same shape");
        return ge::GRAPH_FAILED;
    }

    // 验证 rank 相同
    if (shapeX->GetDimNum() != shapeGamma->GetDimNum()) {
        OP_LOGE(context, "x and gamma must have the same rank");
        return ge::GRAPH_FAILED;
    }

    // 计算 mean/rstd 输出形状
    auto shapeMean = context->GetOutputShape(0);
    auto shapeRstd = context->GetOutputShape(1);
    auto shapeY = context->GetOutputShape(2);

    // y 输出形状与 x 相同
    *shapeY = *shapeX;

    // mean/rstd 输出形状：归约维度置为1
    size_t dimNum = shapeX->GetDimNum();
    shapeMean->SetDimNum(dimNum);
    shapeRstd->SetDimNum(dimNum);

    for (size_t i = 0; i < dimNum; i++) {
        int64_t dimX = shapeX->GetDim(i);
        int64_t dimGamma = shapeGamma->GetDim(i);

        // 验证 gamma 维度是 x 维度的约数
        if (dimX % dimGamma != 0) {
            OP_LOGE(context, "gamma dim %ld must divide x dim %ld", dimGamma, dimX);
            return ge::GRAPH_FAILED;
        }

        // 归约维度（gamma dim > 1）置为1
        shapeMean->SetDim(i, dimGamma > 1 ? 1 : dimX);
        shapeRstd->SetDim(i, dimGamma > 1 ? 1 : dimX);
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Deepnorm).InferShape(InferShape4Deepnorm);
```

### 3.3 op_host/arch32/deepnorm_tiling_arch32.cpp

**功能**: Host 侧 Tiling 切分逻辑

**参考**: `ops-math/conversion/im2col/op_host/arch35/im2col_tiling_arch35.cpp`

**核心逻辑**:
1. 获取输入形状和数据类型
2. 计算归约维度和不归约维度
3. 判断是否需要 R-Split（归约维度 > 256）
4. 设置 TilingKey
5. 计算 TilingData 参数
6. 设置多核并行策略

**核心代码**:
```cpp
#include "register/op_impl_registry.h"
#include "conversion/deepnorm/op_kernel/arch32/deepnorm_tilingdata.h"
#include "conversion/deepnorm/op_kernel/arch32/deepnorm_tilingkey.h"
#include "platform/platform_ascendc.h"
#include "util/platform_util.h"

namespace optiling {
static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t INPUT_GX_IDX = 1;
static constexpr size_t INPUT_GAMMA_IDX = 2;
static constexpr size_t INPUT_BETA_IDX = 3;
static constexpr size_t ATTR_ALPHA_IDX = 0;
static constexpr size_t ATTR_EPSILON_IDX = 1;

static ge::graphStatus Tiling4Deepnorm(gert::TilingContext* context)
{
    // 获取输入信息
    auto tensorDescX = context->GetInputDesc(INPUT_X_IDX);
    auto shapeX = context->GetInputShape(INPUT_X_IDX)->GetStorageShape();
    auto shapeGamma = context->GetInputShape(INPUT_GAMMA_IDX)->GetStorageShape();

    ge::DataType dtype = tensorDescX->GetDataType();
    uint32_t dSize = GetSizeByDataType(dtype);

    // 计算总元素数、归约维度数、不归约维度数
    int64_t totalElements = shapeX.GetShapeSize();
    int64_t reduceElements = 1;
    int64_t a1Elements = 1;

    for (size_t i = 0; i < shapeX.GetDimNum(); i++) {
        reduceElements *= shapeGamma.GetDim(i);
        a1Elements *= (shapeX.GetDim(i) / shapeGamma.GetDim(i));
    }

    // 判断是否需要 R-Split
    uint32_t rSplit = (reduceElements > 256) ? 1 : 0;

    // 设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, rSplit);

    // 获取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    float alpha = 0.3f;
    float epsilon = 1e-6f;

    if (attrs != nullptr) {
        if (attrs->GetAttrPointer<float>(ATTR_ALPHA_IDX) != nullptr) {
            alpha = *attrs->GetAttrPointer<float>(ATTR_ALPHA_IDX);
        }
        if (attrs->GetAttrPointer<float>(ATTR_EPSILON_IDX) != nullptr) {
            epsilon = *attrs->GetAttrPointer<float>(ATTR_EPSILON_IDX);
        }
    }

    // 设置 TilingData
    auto tiling = context->GetTilingData<DeepnormTilingData>();
    tiling->totalElements = totalElements;
    tiling->a1Elements = a1Elements;
    tiling->reduceElements = reduceElements;
    tiling->dSize = dSize;
    tiling->alpha = alpha;
    tiling->epsilon = epsilon;

    // 设置多核并行
    uint32_t coreNum = aicore::GetCoreNum();
    uint32_t usedCoreNum = std::min(coreNum, static_cast<uint32_t>(a1Elements));
    context->SetBlockDim(usedCoreNum);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Tiling4Deepnorm).Tiling(Tiling4Deepnorm);
}
```

### 3.4 op_host/arch32/deepnorm_tiling_arch32.h

**功能**: Tiling 头文件声明

**核心代码**:
```cpp
#ifndef _DEEPNORM_TILING_ARCH32_H_
#define _DEEPNORM_TILING_ARCH32_H_

#include "register/op_impl_registry.h"

namespace optiling {
ge::graphStatus Tiling4Deepnorm(gert::TilingContext* context);
}

#endif
```

### 3.5 op_kernel/arch32/deepnorm_tilingdata.h

**功能**: 定义 TilingData 结构体

**参考**: `ops-math/conversion/im2col/op_kernel/arch35/im2col_tilingdata.h`

**核心代码**:
```cpp
#ifndef _DEEPNORM_TILINGDATA_H_
#define _DEEPNORM_TILINGDATA_H_

#include <cstdint>

struct DeepnormTilingData {
    int64_t totalElements;      // 总元素数
    int64_t a1Elements;        // 不归约维度元素数
    int64_t reduceElements;     // 归约维度元素数
    uint32_t dSize;            // 数据类型大小
    float alpha;               // 融合系数
    float epsilon;             // 数值稳定性参数
};

#endif
```

### 3.6 op_kernel/arch32/deepnorm_tilingkey.h

**功能**: 定义 TilingKey 模板参数

**参考**: `ops-math/conversion/im2col/op_kernel/arch35/im2col_tilingkey.h`

**核心代码**:
```cpp
#ifndef _DEEPNORM_TILINGKEY_H_
#define _DEEPNORM_TILINGKEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Deepnorm,
    ASCENDC_TPL_UINT_DECL(RSplit, 1, ASCENDC_TPL_UI_LIST, 0, 1)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(RSplit, ASCENDC_TPL_UI_LIST, 0, 1)
    )
);

#endif
```

### 3.7 op_kernel/arch32/deepnorm_kernel.h

**功能**: Kernel 类实现

**核心逻辑**:
1. 初始化：分配 UB 缓冲区
2. Process：执行计算流程
   - 数据搬运（GM → UB）
   - 融合计算：x' = alpha * x + gx
   - 均值计算：mean = reduce_mean(x')
   - 方差计算：var = reduce_mean((x' - mean)^2)
   - 逆标准差：rstd = sqrt(var + epsilon)
   - 归一化：y = ((x' - mean) / rstd) * gamma + beta
   - 数据搬出（UB → GM）

**核心代码**:
```cpp
#ifndef _DEEPNORM_KERNEL_H_
#define _DEEPNORM_KERNEL_H_

#include "deepnorm_tilingdata.h"
#include "ascendceb.h"

template <int RSplit>
class DeepnormKernel {
public:
    __aicore__ inline DeepnormKernel() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
        DeepnormTilingData* tilingData)
    {
        x_ = x;
        gx_ = gx;
        gamma_ = gamma;
        beta_ = beta;
        mean_ = mean;
        rstd_ = rstd;
        y_ = y;
        tilingData_ = tilingData;

        // 分配 UB 缓冲区
        uint32_t ubSize = AscendC::GetUbSize();
        // 根据需要分配缓冲区...
    }

    __aicore__ inline void Process()
    {
        if constexpr (RSplit == 0) {
            ProcessNoSplit();
        } else {
            ProcessWithSplit();
        }
    }

private:
    __aicore__ inline void ProcessNoSplit()
    {
        // AR-全载实现
        // 1. 数据搬运
        // 2. 融合计算
        // 3. 归约计算
        // 4. 归一化
        // 5. 数据搬出
    }

    __aicore__ inline void ProcessWithSplit()
    {
        // AR-Col-Split 实现
        // 分块处理大归约维度
    }

    GM_ADDR x_{nullptr};
    GM_ADDR gx_{nullptr};
    GM_ADDR gamma_{nullptr};
    GM_ADDR beta_{nullptr};
    GM_ADDR mean_{nullptr};
    GM_ADDR rstd_{nullptr};
    GM_ADDR y_{nullptr};
    DeepnormTilingData* tilingData_{nullptr};
};

#endif
```

### 3.8 op_kernel/deepnorm.cpp

**功能**: Kernel 入口函数

**注意**: 文件名无 `_apt` 后缀（与 im2col 不同）

**参考**: `ops-math/conversion/im2col/op_kernel/im2col_apt.cpp`

**核心代码**:
```cpp
#include "deepnorm_tilingkey.h"
#include "deepnorm_kernel.h"

template <int RSplit>
__global__ __aicore__ void deepnorm(GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
                                     GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    DeepnormKernel<RSplit> kernel;
    kernel.Init(x, gx, gamma, beta, mean, rstd, y, &tilingData);
    kernel.Process();
}

extern "C" __global__ void deepnorm(GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
                                     GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (GetTilingKey() == 0) {
        deepnorm<0>(x, gx, gamma, beta, mean, rstd, y, workspace, tiling);
    } else {
        deepnorm<1>(x, gx, gamma, beta, mean, rstd, y, workspace, tiling);
    }
}
```

### 3.9 op_graph/deepnorm_proto.h

**功能**: 定义算子 IR 原型

**核心代码**:
```cpp
#ifndef _DEEPNORM_PROTO_H_
#define _DEEPNORM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
REG_OP(Deepnorm)
    .INPUT(x, "x")
    .INPUT(gx, "gx")
    .INPUT(gamma, "gamma")
    .INPUT(beta, "beta")
    .OUTPUT(mean, "mean")
    .OUTPUT(rstd, "rstd")
    .OUTPUT(y, "y")
    .ATTR(alpha, Float, 0.3f)
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END();
}

#endif
```

### 3.10 op_api/aclnn_deepnorm.h

**功能**: ACLNN 接口声明

**核心代码**:
```cpp
#ifndef _ACLNN_DEEPNORM_H_
#define _ACLNN_DEEPNORM_H_

#include "aclnn_op.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnDeepnormGetWorkspaceSize(const aclTensor* x, const aclTensor* gx,
                                         const aclTensor* gamma, const aclTensor* beta,
                                         float alpha, float epsilon,
                                         aclTensor* mean, aclTensor* rstd, aclTensor* y,
                                         size_t* workspaceSize);

aclnnStatus aclnnDeepnorm(void* workspace, size_t workspaceSize,
                          const aclTensor* x, const aclTensor* gx,
                          const aclTensor* gamma, const aclTensor* beta,
                          float alpha, float epsilon,
                          aclTensor* mean, aclTensor* rstd, aclTensor* y,
                          aclOpExecutor* executor);

#ifdef __cplusplus
}
#endif

#endif
```

### 3.11 op_api/aclnn_deepnorm.cpp

**功能**: ACLNN 接口实现

**参考**: `ops-math/conversion/im2col/op_api/aclnn_im2col.cpp`

**核心代码**:
```cpp
#include "aclnn_deepnorm.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"

namespace l0op {
OP_TYPE_REGISTER(Deepnorm);

aclnnStatus aclnnDeepnormGetWorkspaceSize(const aclTensor* x, const aclTensor* gx,
                                         const aclTensor* gamma, const aclTensor* beta,
                                         float alpha, float epsilon,
                                         aclTensor* mean, aclTensor* rstd, aclTensor* y,
                                         size_t* workspaceSize)
{
    // 参数校验
    ACLNN_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(gx, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(gamma, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(beta, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(mean, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(rstd, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    ACLNN_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);

    // 形状推导
    // ...

    *workspaceSize = 0;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDeepnorm(void* workspace, size_t workspaceSize,
                          const aclTensor* x, const aclTensor* gx,
                          const aclTensor* gamma, const aclTensor* beta,
                          float alpha, float epsilon,
                          aclTensor* mean, aclTensor* rstd, aclTensor* y,
                          aclOpExecutor* executor)
{
    L0_DFX(Deepnorm, x, gx, gamma, beta, alpha, epsilon, mean, rstd, y);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        Deepnorm,
        OP_INPUT(x, gx, gamma, beta),
        OP_OUTPUT(mean, rstd, y),
        OP_ATTR(alpha, epsilon)
    );

    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        ret != ACLNN_SUCCESS, return ACLNN_ERR_INTERNAL, "Deepnorm ADD_TO_LAUNCHER_LIST_AICORE failed.");

    return ACLNN_SUCCESS;
}
}
```

### 3.12 op_api/deepnorm.h 和 op_api/deepnorm.cpp

**功能**: Level0 接口定义和实现

**参考**: `ops-math/conversion/im2col/op_api/im2col.h` 和 `im2col.cpp`

## 4. 配置文件

### 4.1 op_host/config/ascend910b/deepnorm_binary.json

**参考**: `ops-math/conversion/im2col/op_host/config/ascend950/im2col_binary.json`

**核心内容**:
```json
{
    "opFile": {
        "value": "deepnorm"
    },
    "opInfo": {
        "value": "deepnorm"
    },
    "coreType": {
        "value": "AiCore"
    },
    "opKernelList": {
        "value": [
            {
                "kernelName": "deepnorm",
                "binFileName": "deepnorm",
                "binFileSuffix": ".o",
                "magicNum": "0x12345678"
            }
        ]
    }
}
```

### 4.2 op_host/config/ascend910b/deepnorm_simplified_key.ini

**参考**: `ops-math/conversion/im2col/op_host/config/ascend950/im2col_simplified_key.ini`

**核心内容**:
```ini
[0]
tiling_key=0
kernel_name=deepnorm

[1]
tiling_key=1
kernel_name=deepnorm
```

## 5. CMakeLists.txt

**参考**: `ops-math/conversion/im2col/CMakeLists.txt`

**核心内容**:
```cmake
set(COMPUTE_UNIT ascend910B)
set(TILING_DIR arch32)
set(OP_NAME deepnorm)

# Host 库
add_subdirectory(op_host)

# Kernel 库
add_subdirectory(op_kernel)

# ${OP_NAME} 库
add_subdirectory(op_api)
```

## 6. 编译和测试

### 6.1 编译算子

```bash
# 进入算子仓根目录
cd ops-math

# 编译 DeepNorm 算子，目标芯片 Ascend910B
bash build.sh --ops=deepnorm --soc=Ascend910B -j8
```

### 6.2 编译 Host 库

```bash
# 仅编译 op_host 库
bash build.sh --ophost --soc=Ascend910B

# 仅编译 opapi 库
bash build.sh --opapi --soc=Ascend910B
```

### 6.3 编译并运行 UT

```bash
# 编译并执行 UT
bash build.sh -u --ops=deepnorm

# 仅编译 UT，不执行
bash build.sh -u --ops=deepnorm --noexec
```

### 6.4 运行 ST 测试

```bash
# 进入 ST 测试目录
cd ops-math/conversion/deepnorm/tests/st/aclnnDeepnorm

# 运行 ST 测试
python executor_aclnnDeepnorm.py
```

## 7. 开发注意事项

### 7.1 与 im2col 的主要区别

| 项目 | im2col | deepnorm |
|------|--------|----------|
| 架构 | arch35 | arch32 |
| Kernel 文件名 | im2col_apt.cpp | deepnorm.cpp（无 _apt 后缀） |
| 输入数量 | 1 | 4 |
| 输出数量 | 1 | 3 |
| 计算类型 | 元素操作 | 归约操作 |
| 归约维度 | 无 | 动态（由 gamma/beta 形状决定） |

### 7.2 关键实现要点

1. **归约维度计算**：
   - 归约维度由 gamma/beta 的形状决定
   - gamma/beta 的维度值 > 1 的维度为归约维度
   - 不归约维度用于多核并行

2. **精度保护**：
   - 所有归约计算使用 FP32
   - 仅最终输出转换为 FP16/BF16

3. **数值稳定性**：
   - 计算 rstd 时添加 epsilon
   - 避免除零错误

4. **多核并行**：
   - 按照 A1 维度（不归约维度）进行任务划分
   - 使用 `GetBlockDim()` 动态获取可用核数

5. **内存管理**：
   - 根据归约维度大小选择模板（AR-全载或 AR-Col-Split）
   - 合理分配 UB 缓冲区大小

### 7.3 常见问题

1. **Q: 为什么使用 arch32 而不是 arch35？**
   A: DeepNorm 仅支持 Ascend910B 芯片，对应 arch32 架构。

2. **Q: 为什么 Kernel 文件名无 _apt 后缀？**
   A: 这是 DeepNorm 的特殊要求，与 im2col 不同。

3. **Q: 如何处理大归约维度？**
   A: 使用 R-Split 模板（AR-Col-Split），分块处理归约维度。

4. **Q: 如何保证计算精度？**
   A: 所有归约计算使用 FP32，仅最终输出转换为 FP16/BF16。

## 8. 验收标准

### 8.1 编译通过
- 所有目标芯片编译通过
- 无编译警告

### 8.2 测试通过
- 所有单元测试通过
- 所有集成测试通过
- 精度测试通过（FP16 双千分之一，FP32 双万分之一）

### 8.3 文档完整
- 所有文档齐全
- 文档内容准确

### 8.4 代码规范
- 代码风格符合规范
- 代码注释充分
- 无安全漏洞
