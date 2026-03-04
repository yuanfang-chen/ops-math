# DeepNorm 算子设计文档

## 1. 概述

### 1.1 算子功能

DeepNorm 是一种深度归一化算子，结合了残差连接和归一化操作。该算子首先对输入 x 和残差 gx 进行加权融合，然后在指定的归约维度上进行归一化，最后应用缩放和平移参数。

**核心特性**：
- 支持残差连接：x' = alpha * x + gx
- 动态归约维度：由 beta/gamma 的形状决定
- 多输出：同时输出归一化结果、均值和逆标准差
- 仅支持 ascend910B 芯片（arch32 架构）

### 1.2 数学公式

```
步骤1: 计算融合输入
    x'_i = alpha * x_i + gx_i

步骤2: 计算均值（在归约维度上）
    mean = (1/n) * sum(x'_i)

步骤3: 计算方差和逆标准差
    var = (1/n) * sum((x'_i - mean)^2)
    rstd = sqrt(var + epsilon)

步骤4: 计算归一化输出
    y = ((x' - mean) / rstd) * gamma + beta
```

**参数说明**：
- `x`: 输入张量
- `gx`: 残差张量（与 x 同 shape）
- `gamma`: 缩放参数（形状对应归约维度）
- `beta`: 平移参数（与 gamma 同 shape）
- `alpha`: 融合系数（可选，默认 0.3f）
- `epsilon`: 数值稳定性参数（可选，默认 1e-6）

**归约维度规则**：
- 归约维度由 beta/g/gamma 的形状决定
- beta/gamma 的维度就是归约维度
- 例如：x=[N,C,H,W], beta=[H,W] → 归约维度为 H,W，不归约维度为 N,C

**输出形状说明**：
- `mean`: 与 x 同 rank，归约维度置为1，不归约维度与 x 相同，数据类型固定为 FLOAT
  - 例如：x=[N,C,H,W], dtype=FP16, beta=[H,W] → mean=[N,C,1,1], dtype=FP32
- `rstd`: 与 mean 同 shape 和数据类型（FLOAT）
- `y`: 与与 x 同 shape 和数据类型

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                   DeepNorm 算子系统架构                  │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_graph   │    │   op_host   │    │  op_kernel  │     │
│  │ (图模式适配) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • proto.h   │    │ • _def.cpp  │    │ • .cpp/.h   │     │
│  │             │    │ • _infershape│    │ • _tiling_  │     │
│  │             │    │ • arch32/   │    │   key.h    │     │
│  │             │    │   tiling    │    │ • _tiling_  │     │
│  │             │    │             │    │   data.h   │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│         │                  │                  │             │
│         └──────────────────┼──────────────────┘             │
│                            ▼                                │
│                   ┌─────────────┐                          │
│                   │   Tiling    │                          │
│                   │    Data     │                          │
│                   └─────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

**模块职责说明**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_graph** | 图模式适配，定义算子 IR 原型 | `_proto.h` |
| **op_host** | Host 侧逻辑：算子定义、Shape 推导、Tiling 切分 | `_def.cpp`, `_infershape.cpp`, `arch32/tiling_arch32.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `.cpp`, `.h`, `arch32/tilingdata.h`, `arch32/tilingkey.h` |

**模块依赖关系**：

```
op_graph (IR定义)
    │
    ▼
op_host (_def.cpp: 算子信息库)
    │
    ├──▶ _infershape.cpp (Shape 推导)
    │
    └──▶ arch32/tiling_arch32.cpp ──▶ TilingData ──▶ op_kernel
                                              │
                                              ▼
                                     Kernel 计算 (NPU)
```

### 2.2 开发视图（Development View）

```
deepnorm/
├── CMakeLists.txt              # 构建配置
├── README.md                   # 算子说明
├── op_api/                    # ACLNN 接口
│   ├── aclnn_deepnorm.h
│   ├── aclnn_deepnorm.cpp
│   ├── deepnorm.h
│   └── deepnorm.cpp
├── op_host/                   # Host侧实现
│   ├── deepnorm_def.cpp        # 算子信息库
│   ├── deepnorm_infershape.cpp  # Shape推导
│   ├── arch32/                # Ascend910B架构Tiling
│   │   ├── deepnorm_tiling_arch32.cpp
│   │   └── deepnorm_tiling_arch32.h
│   └── config/                # 配置文件
│       └── ascend910b/
│           ├── deepnorm_binary.json
│           └── deepnorm_simplified_key.ini
├── op_kernel/                 # Kernel侧实现
│   ├── deepnorm.cpp           # Kernel入口
│   └── arch32/               # Ascend910B实现
│       ├── deepnorm_tilingdata.h
│       ├── deepnorm_tilingkey.h
│       └── deepnorm_kernel.h
├── op_graph/                  # 图模式适配
│   └── deepnorm_proto.h       # 算子原型
├── docs/                      # 文档
│   └── aclnnDeepnorm.md
├── examples/                  # 调用示例
│   ├── test_aclnn_deepnorm.cpp
│   └── test_geir_deepnorm.cpp
└── tests/                     # 测试代码
    ├── ut/                     # 单元测试
    │   ├── op_api/
    │   └── op_host/
    └── st/                     # 集成测试
        └── aclnnDeepnorm/
```

### 2.3 运行视图（Process View）

**运行时数据流**：

```
┌─────────────────────────────────────────────────────────────┐
│                    ACLNN 调用流程                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  用户代码                                                    │
│     │                                                       │
│     ▼                                                       │
│  aclaDeepnormGetWorkspaceSize()                              │
│     │                                                       │
│     ├──▶ op_host/deepnorm_def.cpp: 获取算子定义             │
│     ├──▶ op_host/deepnorm_infershape.cpp: 推导输出形状        │
│     ├──▶ arch32/deepnorm_tiling_arch32.cpp: 计算 Tiling 参数 │
│     │        │                                              │
│     │        └──▶ 生成 TilingData                           │
│     │                                                       │
│     ▼                                                       │. │
│  aclnnDeepnorm()                                             │
│     │                                                       │
│     ├──▶ 加载 Kernel 二进制                                  │
│     ├──▶ 传递 TilingData 到 Device                          │
│     │                                                       │
│     ▼                                                       │
│  ┌─────────────────────────────────────┐                   │
│  │         NPU Device 执行              │                   │
│  │                                     │                   │
│  │  op_kernel/deepnorm.cpp           │                   │
│  │     │                               │                   │
│  │     ├──▶ 读取 TilingData            │                   │
│  │     ├──▶ GM → UB 数据搬运           │                   │
│  │     ├──▶ 执行计算逻辑               │                   │
│  │     │   • x' = alpha * x + gx    │                   │
│  │     │   • mean = reduce_mean(x')   │                   │
│  │     │   • rstd = sqrt(var + eps)   │                   │
│  │     │   • y = norm * gamma + beta │                   │
│  │     └──▶ UB → GM 结果写回           │                   │
│  │                                     │                   │
│  └─────────────────────────────────────┘                   │
│     │                                                       │
│     ▼                                                       │
│  返回计算结果（mean, rstd, y）                               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Kernel 内部执行流程**：

```
GM (Global Memory)
   │
   │ DataCopy (GM → UB)
   ▼
UB (Unified Buffer)
   │
   │ 步骤1: x' = alpha * x + gx
   │ 步骤2: mean = reduce_mean(x')
   │ 步骤3: var = reduce_mean((x' - mean)^2)
   │ 步骤4: rstd = sqrt(var + epsilon)
   │ 步骤5: y = ((x' - mean) / rstd) * gamma + beta
   ▼
UB (Unified Buffer)
   │
   │ DataCopy (UB → GM)
   ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**部署架构**：

```
┌─────────────────────────────────────────────────────────────┐
│                      服务器部署                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Host CPU (x86/ARM)                      │   │
│  │                                                      │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │   │
│  │  │  应用程序    │  │  CANN ACL   │  │ op_host 库  │ │   │
│  │  │             │──│  Runtime    │──│ (libophost) │ │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘ │   │
│  │                           │                         │   │
│  └───────────────────────────┼─────────────────────────┘   │
│                              │ PCIe/NVLink                  │
│                              ▼                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                  NPU (Ascend910B)                   │   │
│  │                                                      │   │
│  │  ┌─────────────────────────────────────────────┐    │   │
│  │  │              AI Core 阵列                     │    │   │
│  │  │  ┌─────┐ ┌─────┐ ┌─────┐       ┌─────┐     │    │   │
│  │  │  │Core0│ │Core1│ │Core2│ ...   │CoreN│     │    │   │
│  │  │  │     │ │     │ │     │       │     │     │    │   │
│  │  │  │Kernel│ │Kernel│ │Kernel│     │Kernel│     │    │   │
│  │  │  │代码 │ │代码 │ │代码 │       │代码 │     │    │   │
│  │  │  └─────┘ └─────┘ └─────┘       └─────┘     │    │   │
│  │  └─────────────────────────────────────────────┘    │   │
│  │                         │                            │   │
│  │                         ▼                            │   │
│  │  ┌─────────────────────────────────────────────┐    │   │
│  │  │           Global Memory (HBM/DDR)            │    │   │
│  │  │         输入数据 | 输出数据 | Workspace       │    │   │
│  │  └─────────────────────────────────────────────┘    │   │
│  │                                                      │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**支持的芯片型号**：

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910B | DAV_2201 | arch32/ | Atlas A2 训练/推理（本算子仅支持此芯片） |

### 2.5 用户视图（Use Case View）

**调用方式**：

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、在线推理 |

**典型使用流程**：

```
1. ACLNN 调用流程:
   aclnnDeepnormGetWorkspaceSize() → 分配 workspace → aclnnDeepnorm()

2. 图模式调用流程:
   定义 IR 图 → 编译优化 → 执行计算图
```

## 3. 实现方案

### 3.0 模板划分总览

DeepNorm 是一个复杂的归约类算子，涉及元素级运算和归约运算的组合。根据归约类算子开发指南，本算子采用以下模板策略：

**3D 抽象**：
- 输入 Tensor shape: (d0, d1, ..., d_{axis}, ..., d_{n-1})
- 抽象为 3D: (A1, R, A0)
  - A1 = d0 × ... × d_{axis-1}     (Reduce 前的维度乘积)
  - R  = d_{axis}                   (Reduce 维度)
  - A0 = d_{axis+1} × ... × d_{n-1} (Reduce 后的维度乘积)

**模板分类**：

| 模板编号 | TilingKey 值 | 触发条件 | 数据类型 | Shape | 载入模式 | 适用场景 |
|---------|-------------|---------|---------|-------|---------|---------|
| **模板一** | `{自动生成}` | 任意 dtype | FLOAT16, BFLOAT16, FLOAT | (A1, R) | 全载 | AR-全载 (A0=1, R ≤ R_max) |
| **模板二** | `{自动生成}` | 任意 dtype | FLOAT16, BFLOAT16, FLOAT | (A1, R) | 分载 | AR-Col-Split (A0=1, R > R_max) |
| **模板三** | `{自动生成}` | 任意 dtype | FLOAT16, BFLOAT16, FLOAT | (A1, R, A0) | 全载 | ARA-全载 (A0>1, R ≤ R_max) |
| **模板四** | `{自动生成}` | 任意 dtype | FLOAT16, BFLOAT16, FLOAT | (A1, R, A0) | 分载 | ARA-Row-Split (A0>1, R > R_max) |

**TilingKey 定义**：

```cpp
ASCENDC_TPL_ARGS_DECL(
    deepnorm,
    ASCENDC_TPL_DATATYPE_DECL(DT_FLOAT, 1, (half, float)),  // 计算数据类型（FP32用于精度）
    ASCENDC_TPL_UINT_DECL(TEMPLATE_TYPE, 4, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),  // 模板类型：0=AR-全载, 1=AR-Col-Split, 2=ARA-全载, 3=ARA-Row-Split
    ASCENDC_TPL_UINT_DECL(R_SPLIT, 1, ASCENDC_TPL_UI_LIST, 0, 1),  // 是否需要 R-Split
    ASCENDC_TPL_UINT_DECL(A0_SPLIT, 1, ASCENDC_TPL_UI_LIST, 0, 1)  // 是否需要 A0-Split
);
```

### 3.1 模板一：AR-全载（小归约维度）

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | `{由 ASCENDC_TPL_SEL_PARAM 自动生成}` |
| **触发条件** | `归约维度 R ≤ 256 且 UB 能容纳完整数据块` |
| **适用场景** | 小数据量、小归约维度的场景 |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/arch32/deepnorm_tilinging_arch32.cpp`

```cpp
#include "conversion/deepnorm/op_kernel/arch32/deepnorm_tilingkey.h"

static ge::graphStatus Tiling4Deepnorm(gert::TilingContext* context)
{
    // 获取输入信息
    auto inputDescX = context->GetInputDesc(0);
    auto inputDescGx = context->GetInputDesc(1);
    auto inputDescGamma = context->GetInputDesc(2);
    auto inputDescBeta = context->GetInputDesc(3);
    
    ge::DataType dtype = inputDescX->GetDataType();
    auto shapeX = context->GetInputShape(0)->GetStorageShape();
    auto shapeGamma = context->GetInputShape(2)->GetStorageShape();
    
    // ========== 3D 抽象 ==========
    // beta/gamma 的维度就是归约维度
    int64_t totalElements = shapeX.GetShapeSize();
    int64_t reduceElements = 1;  // R
    int64_t a1Elements = 1;      // A1
    int64_t a0Elements = 1;      // A0
    for (size_t i = 0; i < shapeX.GetDimNum(); i++) {
        if (shapeGamma.GetDim(i) > 1) {
            // 归约维度
            reduceElements *= shapeGamma.GetDim(i);
        } else {
            // 不归约维度
            a1Elements *= shapeX.GetDim(i);
        }
    }
    // A0 = totalElements / (A1 * R)
    a0Elements = totalElements / (a1Elements * reduceElements);
    
    // ========== 模板选择 ==========
    uint32_t TEMPLATE_TYPE;
    uint32_t R_SPLIT = 0;
    uint32_t A0_SPLIT = 0;
    
    // 计算 R_max（基于 UB 容量）
    constexpr uint32_t UB_SIZE = 192 * 1024;  // 192KB for Ascend910B
    constexpr uint32_t VECTOR_REG_WIDTH = 256;
    constexpr uint32_t a0TileBase = VECTOR_REG_WIDTH / sizeof(float);  // 64 for FP32
    
    // 计算 tmpBufSize
    uint32_t perRepeat = VECTOR_REG_WIDTH / sizeof(float);
    uint32_t perBlock = 32 / sizeof(float);
    uint32_t repeats = (reduceElements * a0TileBase + perRepeat - 1) / perRepeat;
    uint32_t tmpBufSize = ((repeats + perBlock - 1) / perBlock) * perBlock * sizeof(float);
    tmpBufSize = std::max(tmpBufSize, 4096u);
    
    // 计算 R_max（ARA-全载条件）
    uint32_t overhead = a0TileBase * sizeof(float) + tmpBufSize;
    uint32_t R_max = (UB_SIZE - overhead) / (4 * a0TileBase * sizeof(float));
    R_max = std::min(R_max, 255u);  // Reduce API 限制
    R_max = std::max(R_max, 1u);
    
    // 模板选择逻辑
    if (a0Elements == 1) {
        // AR 模板
        if (reduceElements <= R_max) {
            TEMPLATE_TYPE = 0;  // AR-全载
            R_SPLIT = 0;
        } else {
            TEMPLATE_TYPE = 1;  // AR-Col-Split
            R_SPLIT = 1;
        }
    } else {
        // ARA 模板
        if (reduceElements <= R_max) {
            TEMPLATE_TYPE = 2;  // ARA-全载
            R_SPLIT = 0;
        } else {
            TEMPLATE_TYPE = 3;  // ARA-Row-Split
            R_SPLIT = 1;
        }
        // A0-Split 判断（基于 A0 维度和 UB 容量）
        // TODO: 根据实际 UB 使用情况判断是否需要 A0-Split
        A0_SPLIT = (a0Elements > a0TileBase) ? 1 : 0;
    }
    
    // 计算数据类型（统一使用 float 进行计算以保证精度）
    uint32_t DT_FLOAT = static_cast<int>(ge::DT_FLOAT);
    
    // 设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, DT_FLOAT, TEMPLATE_TYPE, R_SPLIT, A0_SPLIT);
    
    // 设置 TilingData
    auto tiling = context->GetTilingData<DeepnormTilingData>();
    tiling->totalElements = totalElements;
    tiling->a1Elements = a1Elements;
    tiling->reduceElements = reduceElements;
    tiling->a0Elements = a0Elements;
    tiling->alpha = context->GetAttrs()->GetAttrPointer<float>(0) != nullptr ?
                   *context->GetAttrs()->GetAttrPointer<float>(0) : 0.3f;
    tiling->epsilon = context->GetAttrs()->GetAttrPointer<float>(1) != nullptr ?
                     *context->GetAttrs()->GetAttrPointer<float>(1) : 1e-6f;
    
    return ge::GRAPH_SUCCESS;
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/deepnorm.cpp`

```cpp
#include "arch32/deepnorm_tilingkey.h"
#include "arch32/deepnorm_kernel.h"

template<typename DT_FLOAT, int TEMPLATE_TYPE, int R_SPLIT, int A0_SPLIT>
__global__ __aicore__ void deepnorm_template(
    GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    
    DeepnormKernel<DT_FLOAT, TEMPLATE_TYPE, R_SPLIT, A0_SPLIT> kernel;
    kernel.Init(x, gx, gamma, beta, mean, rstd, y, &tiling_data);
   ktkernel.Process();
}
```

#### 3.1.4 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | `DataCopy` | 将 x, gx, gamma, beta 从 GM 搬运到 UB |
| 融合计算 | `Mul`, `Add` | 计算 x' = alpha * x + gx |
| 均值计算 | `ReduceSum` | 计算均值 mean = sum(x') / n |
| 方差计算 | `Sub`, `Mul`, `ReduceSum` | 计算 var = sum((x' - mean)^2) / n |
| 逆标准差 | `Add`, `Sqrt` | 计算 rstd = sqrt(var + epsilon) |
| 归一化 | `Sub`, `Div`, `Mul`, `Add` | 计算 y = ((x' - mean) / rstd) * gamma + beta |
| 数据搬出 | `DataCopy` | 将 mean, rstd, y 从 UB 搬运到 GM |

#### 3.1.5 数据流设计

```
GM → UB → 计算 → UB → GM

具体流程：
1. DataCopy: GM(x, gx, gamma, beta) → UB
2. Compute: 
   - x' = alpha * x + gx
   - mean = reduce_mean(x')
   - var = reduce_mean((x' - mean)^2)
   - rstd = sqrt(var + epsilon)
   - y = ((x' - mean) / rstd) * gamma + beta
3. DataCopy: UB(mean, rstd, y) → GM
```

#### 3.1.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB (x, gx)** | `tileSize * sizeof(T)` | 单次搬入数据块大小 |
| **参数 UB (gamma, beta)** | `paramSize * sizeof(T)` | 参数数据块大小 |
| **中间 UB (x')** | `tileSize * sizeof(float)` | 融合后的数据 |
| **中间 UB (mean, rstd)** | `a1Elements * sizeof(float)` | 均值和逆标准差 |
| **输出 UB (y)** | `tileSize * sizeof(T)` | 归一化结果 |
| **Workspace** | `0` | 不需要额外 workspace |

### 3.2 模板二：AR-Col-Split（大归约维度）

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | `{TEMPLATE_TYPE=1, R_SPLIT=1, A0_SPLIT=0}` |
| **触发条件** | `A0=1, R > R_max` |
| **适用场景** | AR 模板，大归约维度，需要列方向分块处理 |

#### 3.2.2 Host 侧 Tiling 模板参数设定

```cpp
// AR-Col-Split 模式
TEMPLATE_TYPE = 1;
R_SPLIT = 1;
A0_SPLIT = 0;

// 计算 chunkCols（基于 UB 容量）
constexpr float FACTOR_CHUNK_FP32 = 12.0f;
constexpr float FACTOR_CHUNK_FP16 = 10.5f;

uint32_t chunkCols;
if constexpr (std::is_same_v<T, float>) {
    chunkCols = static_cast<uint32_t>((UB_SIZE * 0.9) / FACTOR_CHUNK_FP32);
} else {
    chunkCols = static_cast<uint32_t>((UB_SIZE * 0.9) / FACTOR_CHUNK_FP16);
}
chunkCols = std::min(chunkCols, R);

uint32_t numChunks = (R + chunkCols - 1) / chunkCols;
```

#### 3.2.3 Kernel 侧模板实例化

使用 `if constexpr (TEMPLATE_TYPE == 1)` 分支，实现 AR-Col-Split 处理逻辑。

#### 3.2.4 API 映射

与模板一相同，但需要分块循环处理。

#### 3.2.5 数据流设计

```
GM → UB → 计算（分块）→ UB → GM

具体流程：
1. for each chunk in R:
2.     DataCopy: GM(x_chunk, gx_chunk) → UB
3.     Compute: 计算当前 chunk 的 mean 和 var
4.     Merge: 合并各 chunk 的 mean 和 var
5.     Compute: 计算最终的 rstd 和 y
6. DataCopy: UB(mean, rstd, y) → GM
```

#### 3.2.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `chunkCols * sizeof(T)` | 单次搬入 chunk 大小 |
| **中间 UB** | `chunkCols * sizeof(float)` | 中间计算结果 |
| **归约缓冲** | `a1Elements * sizeof(float)` | 存储归约结果 |

### 3.3 模板三：ARA-全载（小归约维度）

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | `{TEMPLATE_TYPE=2, R_SPLIT=0, A0_SPLIT=0/1}` |
| **触发条件** | `A0>1, R ≤ R_max` |
| **适用场景** | ARA 模板，小归约维度，全载模式 |

#### 3.3.2 Host 侧 Tiling 模板参数设定

```cpp
// ARA-全载模式
TEMPLATE_TYPE = 2;
R_SPLIT = 0;

// 计算 A0Inner（三约束取最小）
uint64_t ubPerTileBase = 4 * R * a0TileBase * sizeof(float) + tmpBufSize;
uint64_t fixedOverhead = a0TileBase * sizeof(float) + tmpBufSize;

// 约束1: UB 容量限制
int64_t factorMax = (UB_SIZE - fixedOverhead) / ubPerTileBase;
if (factorMax < 1) factorMax = 1;

// 约束2: A0 维度限制
int64_t a0FactorMax = (A0 + a0TileBase - 1) / a0TileBase;

// 约束3: 多核负载均衡限制
int64_t totalTilesMax = A1 * a0FactorMax;
int64_t a0InnerMax = (totalTilesMax + blockDim - 1) / blockDim;

// 取最小值
int64_t a0Inner = std::min({a0InnerMax, factorMax, a0FactorMax});
a0Inner = std::max(a0Inner, 1L);

uint32_t tileA0Len = a0Inner * a0TileBase;
uint32_t a0Outer = (A0 + tileA0Len - 1) / tileA0Len;
uint32_t totalTiles = A1 * a0Outer;
uint32_t tilesPerCore = (totalTiles + blockDim - 1) / blockDim;

// A0-Split判断
A0_SPLIT = (a0Outer > 1) ? 1 : 0;
```

#### 3.3.3 Kernel 侧模板实例化

使用 `if constexpr (TEMPLATE_TYPE == 2)` 分支，实现 ARA-全载处理逻辑。

#### 3.3.4 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | `DataCopyPad` | 处理非 32 字节对齐 |
| 融合计算 | `Mul`, `Add` | 计算 x' = alpha * x + gx |
| 均值计算 | `ReduceSum<T, Pattern::Reduce::RA>` | 沿行方向归约，使用 alignedCols |
| 方差计算 | `Sub`, `Mul`, `ReduceSum<T, Pattern::Reduce::RA>` | 沿行方向归约 |
| 逆标准差 | `Add`, `Sqrt` | 计算 rstd = sqrt(var + epsilon) |
| 归一化 | `Sub`, `Div`, `Mul`, `Add` | 计算 y = ((x' - mean) / rstd) * gamma + beta |
| 数据搬出 | `DataCopyPad` | 处理非 32 字节对齐 |

#### 3.3.5 数据流设计

```
GM → UB → 计算 → UB → GM

具体流程：
1. DataCopyPad: GM(x, gx, gamma, beta) → UB（处理非对齐）
2. Compute: 
   - x' = alpha * x + gx
   - mean = reduce_sum(x') / R（沿行方向，输出 A0 个值）
   - var = reduce_sum((x' - mean)^2) / R（沿行方向，输出 A0 个值）
   - rstd = sqrt(var + epsilon)
   - y = ((x' - mean) / rstd) * gamma + beta
3. DataCopyPad: UB(mean, rstd, y) → GM（处理非对齐）
```

#### 3.3.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB (x, gx)** | `R * tileA0Len * sizeof(T)` | 单次搬入数据块大小 |
| **参数 UB (gamma, beta)** | `tileA0Len * sizeof(T)` | 参数数据块大小 |
| **中间 UB (x')** | `R * tileA0Len * sizeof(float)` | 融合后的数据 |
| **中间 UB (mean, rstd)** | `tileA0Len * sizeof(float)` | 均值和逆标准差（A0 个值） |
| **输出 UB (y)** | `R * tileA0Len * sizeof(T)` | 归一化结果 |
| **Workspace** | `0` | 不需要额外 workspace |

### 3.4 模板四：ARA-Row-Split（大归约维度）

#### 3.4.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | `{TEMPLATE_TYPE=3, R_SPLIT=1, A0_SPLIT=0/1}` |
| **触发条件** | `A0>1, R > R_max` |
| **适用场景** | ARA 模板，大归约维度，需要行方向分块处理 |

#### 3.4.2 Host 侧 Tiling 模板参数设定

```cpp
// ARA-Row-Split 模式
TEMPLATE_TYPE = 3;
R_SPLIT = 1;

// Step 1: R 分 chunk
uint32_t R_chunks = (R + R_max - 1) / R_max;
uint32_t R_chunk_size = R_max;
uint32_t R_last_chunk_size = R - (R_chunks - 1) * R_chunk_size;

// Step 2: 计算 A0Inner（基于 R_chunk_size）
uint64_t ubPerTileBase = 2 * R_chunk_size * a0TileBase * sizeof(float) 
                       + 4 * a0TileBase * sizeof(float) + tmpBufSize;
uint64_t fixedOverhead = 4 * a0TileBase * sizeof(float) + tmpBufSize;

int64_t factorMax = (UB_SIZE - fixedOverhead) / ubPerTileBase;
if (factorMax < 1) factorMax = 1;

int64_t a0FactorMax = (A0 + a0TileBase - 1) / a0TileBase;
int64_t totalTilesMax = A1 * a0FactorMax;
int64_t a0InnerMax = (totalTilesMax + blockDim - 1) / blockDim;

int64_t a0Inner = std::min({a0InnerMax, factorMax, a0FactorMax});
a0Inner = std::max(a0Inner, 1L);

// Step 3: 重新计算 tmpBufSize
uint32_t tileA0Len = a0Inner * a0TileBase;
uint32_t alignedCols = ((tileA0Len * sizeof(float) + 31) / 32) * 32 / sizeof(float);

uint32_t repeats = (R_chunk_size * alignedCols + perRepeat - 1) / perRepeat;
uint32_t tmpBufSize = Chunk((repeats + perBlock - 1) / perBlock) * perBlock * sizeof(float);
tmpBufSize = std::max(tmpBufSize, 4096u);

// A0-Split判断
A0_SPLIT = (a0Outer > 1) ? 1 : 0;
```

#### 3.4.3 Kernel 侧模板实例化

使用 `if constexpr (TEMPLATE_TYPE == 3)` 分支，实现 ARA-Row-Split 处理逻辑。

#### 3.4.4 API 映射

与模板三相同，但需要分块循环处理。

#### 3.4.5 数据流设计

```
GM → UB → 计算（分块）→ UB → GM

具体流程：
1. for each chunk in R:
2.     DataCopyPad: GM(x_chunk, gx_chunk) → UB
3.     Compute: 计算当前 chunk 的 mean 和 var
4.     Merge: 合并各 chunk 的 mean 和 var
5.     Compute: 计算最终的 rstd 和 y
6. DataCopyPad: UB(mean, rstd, y) → GM
```

#### 3.4.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `R_chunk_size * tileA0Len * sizeof(T)` | 单次搬入 chunk 大小 |
| **中间 UB** | `R_chunk_size * tileA0Len * sizeof(float)` | 中间计算结果 |
| **归约缓冲** | `tileA0Len * sizeof(float)` | 存储归约结果（A0 个值） |

## 4. Kernel 模板选择

### 4.1 模板级别判定

根据算子特征判定所属模板级别：

| 算子特征 | 推荐模板级别 | 说明 |
|---------|------------|------|
| 单输入单输出，逐元素 | Level 1 | 最简单，单 TilingKey |
| 多输入逐元素 | Level 2 | 需考虑广播 |
| 归约类 | Level 2 | 需考虑归约轴 |
| 多输出/动态 Shape | Level 3 | 多 TilingKey |
| Softmax/Normalization | Level 4 | 复杂计算流水线 |

### 4.2 推荐模板及理由

**推荐模板**: **Level 4（复杂归约类算子）**

**理由**:
1. DeepNorm 涉及多个计算步骤（元素级运算 + 归约运算）
2. 需要处理动态归约维度（由 beta/gamma 形状决定）
3. 需要多个输出（mean, rstd, y）
4. 计算逻辑复杂，需要分块处理大归约维度
5. 类似 LayerNorm 的复杂度，需要精心设计流水线和内存管理
6. **必须同时支持 AR 和 ARA 两种模板**，因为归约维度不确定，可能 A0=1 也可能 A0>1
7. **必须处理非 32 字节对齐**，ARA 模板需要使用 DataCopyPad

## 5. 性能优化

### 5.1 并行策略

**多核并行**：
- 使用 `GetBlockDim()` 动态获取可用核数
- **AR 模板**：按照 A1 维度进行任务划分，每个核处理独立的 A1 切片
- **ARA 模板**：按照 A1 × A0Outer 进行任务划分，每个核处理独立的 (A1, A0Outer) 切片

**负载均衡**：
- **AR 模板**：平均分配 A1 维度到各核，`rowsPerCore = ceil(A1 / blockDim)`
- **ARA 模板**：平均分配 A1 × A0Outer 到各核，`tilesPerCore = ceil(A1 × A0Outer / blockDim)`
- 避免核间负载不均

### 5.2 流水线设计

**双缓冲优化**：
- 使用 `TPipe` 创建双缓冲队列
- 数据搬运和计算并行执行

**流水线阶段**：
```
AR 模板：
Stage 1: GM → UB (数据搬入)
Stage 2: UB 计算（融合、归约、归一化）
Stage 3: UB → GM (数据搬出)

ARA 模板：
Stage 1: GM → UB (数据搬入，使用 DataCopyPad 处理非对齐)
Stage 2: UB 计算（融合、归约、归一化，使用 alignedCols）
Stage 3: UB → GM (数据搬出，使用 DataCopyPad 处理非对齐)
```

**关键优化点**：
- **ARA 模板**：必须使用 `DataCopyPad` 处理非 32 字节对齐的 A0 维度
- **Reduce API**：ARA 模板必须使用带 Pattern 的 Reduce API（RA 模式），且 srcShape[1] 使用 alignedCols
- **对齐处理**：所有向量化操作基于 alignedCols，写回 GM 时使用原始 a0Count

## 6. 构建命令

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

### 6.4 常用参数说明

| 参数 | 说明 |
|------|------|
| `--ops=deepnorm` | 指定编译的算子名称 |
| `--soc=Ascend910B` | 指定目标芯片型号 |
| `-j8` | 编译线程数，默认 8 |
| `--ophost` | 仅编译 op_host 库 |
| `--opkernel` | 编译 Kernel 二进制 |
| `-u` | 编译并执行 UT |
| `--noexec` | 仅编译 UT，不执行 |
| `--debug` | 调试模式 |
| `--make_clean` | 清理编译产物 |

## 7. 风险评估

### 7.1 API 风险

| 风险 | 影响 | 应对措施 |
|------|------|---------|
| Reduce API 限制 | repeatTimes ≤ 255 | 分块处理，每块不超过 255 |
| 数据对齐要求 | 32字节对齐 | 使用 DataCopyPad 自动填充 |
| FP16 精度损失 | 计算精度不足 | 使用 FP32 进行中间计算 |

### 7.2 精度风险

| 风险 | 影响 | 应对措施 |
|------|------|---------|
| FP16 累积误差 | 均值和方差计算误差大 | 使用 FP32 进行归约计算 |
| 数值稳定性 | sqrt(var + eps) 可能不稳定 | 添加 epsilon 保证数值稳定 |
| 边界值处理 | 极小值可能导致除零 | 添加 epsilon 保护 |

### 7.3 应对措施

1. **精度保护**：所有归约计算使用 FP32，仅最终输出转换为 FP16/BF16
2. **数值稳定性**：在计算 rstd 时添加 epsilon
3. **边界值测试**：覆盖极小值、极大值、零值等场景
4. **性能测试**：对比不同数据类型和 shape 的性能

## 8. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/deepnorm_def.cpp` | ✅ | 算子信息库 |
| **Shape推导** | `op_host/deepnorm_infershape.cpp` | ✅ | 输出形状推导 |
| **Tiling** | `op_host/arch32/deepnorm_tiling_arch32.cpp` | ✅ | Tiling切分逻辑 |
| **Tiling** | `op_host/arch32/deepnorm_tiling_arch32.h` | ✅ | Tiling头文件 |
| **Tiling** | `op_kernel/arch32/deepnorm_tilingkey.h` | ✅ | TilingKey定义 |
| **Tiling** | `op_kernel/arch32/deepnorm_tilingdata.h` | ✅ | TilingData结构体 |
| **Kernel** | `op_kernel/deepnorm.cpp` | ✅ | Kernel入口函数 |
| **Kernel** | `op_kernel/arch32/deepnorm_kernel.h` | ✅ | Kernel类实现 |
| **图模式** | `op_graph/deepnorm_proto.h` | ✅ | IR定义 |
| **ACLNN** | `op_api/aclnn_deepnorm.h` | ✅ | ACLNN接口定义 |
| **ACLNN** | `op_api/aclnn_deepnorm.cpp` | ✅ | ACLNN接口实现 |
| **ACLNN** | `op_api/deepnorm.h` | ✅ | Level0接口定义 |
| **ACLNN** | `op_api/deepnorm.cpp` | ✅ | Level0接口实现 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
| **文档** | `README.md` | ✅ | 算子说明 |
| **文档** | `docs/aclnnDeepnorm.md` | ✅ | 接口文档 |
| **示例** | `examples/test_aclnn_deepnorm.cpp` | ✅ | ACLNN调用示例 |
| **示例** | `examples/test_geir_deepnorm.cpp` | ✅ | 图模式调用示例 |
| **配置** | `op_host/config/ascend910b/deepnorm_binary.json` | ✅ | 二进制配置 |
| **配置** | `op_host/config/ascend910b/deepnorm_simplified_key.ini` | ✅ | 简化Key配置 |
| **测试** | `tests/ut/op_api/test_aclnn_deepnorm.cpp` | ✅ | ACLNN UT |
| **测试** | `tests/ut/op_host/test_deepnorm_infershape.cpp` | ✅ | Infershape UT |
| **测试** | `tests/ut/op_host/arch32/test_deepnorm_tiling.cpp` | ✅ | Tiling UT |
| **测试** | `tests/st/aclnnDeepnorm/executor_aclnnDeepnorm.py` | ✅ | ST测试 |
| **文档** | `docs/REQUIREMENTS.md` | ✅ | 需求分析文档 |
| **文档** | `docs/DESIGN.md` | ✅ | 详细设计文档 |
| **文档** | `docs/TEST_DESIGN.md` | ✅ | 测试设计文档 |
| **文档** | `docs/DEVELOPMENT_LOG.md` | ✅ | 开发日志 |
