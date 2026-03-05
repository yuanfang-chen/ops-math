# MyRmsNorm 算子详细设计文档

## 1. 概述

### 1.1 算子功能

MyRmsNorm（Root Mean Square Layer Normalization）是一种归一化算子，是LayerNorm的简化变体。相比LayerNorm，MyRmsNorm去掉了均值中心化步骤，仅通过均方根进行归一化，计算效率更高，广泛应用于LLaMA、Gopher等大型语言模型。

### 1.2 数学公式

**核心公式**：
```
y = x * rsqrt(mean(x^2, axis=-1, keepdims=True) + epsilon) * weight
```

**展开计算步骤**：
```
1. x_squared = x * x                           # 元素平方
2. mean_sq = reduce_sum(x_squared, axis=-1) / H  # 沿H维度求均值
3. inv_rms = rsqrt(mean_sq + epsilon)          # 平方根倒数
4. y = x * inv_rms * weight                    # 归一化并缩放
```

**参数说明**：
| 参数 | 类型 | Shape | 说明 |
|------|------|-------|------|
| x | Tensor | [*, H] | 输入张量，H为归一化维度 |
| weight | Tensor | [H] | 缩放权重 |
| epsilon | float | scalar | 防止除零，默认1e-6 |
| y | Tensor | [*, H] | 输出张量 |

---

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                    MyRmsNorm 算子架构                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_api     │    │   op_host   │    │  op_kernel  │     │
│  │ (ACLNN接口) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • .h/.cpp   │    │ • _def.cpp  │    │ • .cpp/.h   │     │
│  │             │    │ • _tiling   │    │ • _tiling_  │     │
│  │             │    │ • _infershape│    │   key.h    │     │
│  │             │    │             │    │ • _tiling_  │     │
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

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN接口封装，对外暴露调用接口 | `aclnn_my_rms_norm.h`, `aclnn_my_rms_norm.cpp` |
| **op_host** | 算子定义、Tiling切分、Shape推导 | `my_rms_norm_def.cpp`, `my_rms_norm_tiling.cpp` |
| **op_kernel** | NPU Kernel实现，核心计算逻辑 | `my_rms_norm.cpp`, `my_rms_norm.h` |

### 2.2 开发视图（Development View）

```
norm/MyRmsNorm/
├── CMakeLists.txt                    # 构建配置
├── README.md                         # 算子说明
├── examples/
│   └── test_aclnn_my_rms_norm.cpp       # ACLNN调用示例
├── op_api/
│   ├── aclnn_my_rms_norm.h              # ACLNN头文件
│   └── aclnn_my_rms_norm.cpp            # ACLNN实现
├── op_graph/
│   └── my_rms_norm_proto.h              # 图模式算子原型
├── op_host/
│   ├── my_rms_norm_def.cpp              # 算子信息库
│   ├── my_rms_norm_tiling.cpp           # Tiling实现
│   ├── my_rms_norm_tiling.h             # Tiling头文件
│   └── my_rms_norm_infershape.cpp       # Shape推导
└── op_kernel/
    ├── my_rms_norm.cpp                  # Kernel入口
    ├── my_rms_norm.h                    # Kernel实现
    ├── my_rms_norm_tiling_key.h         # TilingKey定义
    └── my_rms_norm_tiling_data.h        # TilingData结构体
```

### 2.3 运行视图（Process View）

**ACLNN调用流程**：
```
用户代码
   │
   ▼
aclnnMyRmsNormGetWorkspaceSize()
   │
   ├──▶ op_host/my_rms_norm_def.cpp: 获取算子定义
   ├──▶ op_host/my_rms_norm_tiling.cpp: 计算Tiling参数
   │        │
   │        └──▶ 生成TilingData
   │
   ▼
aclnnMyRmsNorm()
   │
   ├──▶ 加载Kernel二进制
   ├──▶ 传递TilingData到Device
   │
   ▼
┌─────────────────────────────────────┐
│         NPU Device 执行             │
│                                     │
│  op_kernel/my_rms_norm.cpp             │
│     │                               │
│     ├──▶ 读取TilingData             │
│     ├──▶ GM → UB 数据搬运           │
│     ├──▶ 计算流程:                  │
│     │    1. x² (Mul)                │
│     │    2. reduce_sum(x²)          │
│     │    3. mean = sum / H          │
│     │    4. inv_rms = rsqrt         │
│     │    5. y = x * inv_rms * γ     │
│     └──▶ UB → GM 结果写回           │
│                                     │
└─────────────────────────────────────┘
```

**Kernel内部数据流**：
```
GM (Global Memory)
   │
   │ DataCopy (GM → UB): 加载x、weight
   ▼
UB (Unified Buffer)
   │
   │ ┌────────────────────────────────────┐
   │ │  计算流水线:                        │
   │ │  1. x_local → x_sq (Mul)           │
   │ │  2. x_sq → mean_sq (ReduceSum+Div) │
   │ │  3. mean_sq → inv_rms (Rsqrt+Adds) │
   │ │  4. y = x * inv_rms * weight (Mul) │
   │ └────────────────────────────────────┘
   │
   │ DataCopy (UB → GM): 存储y
   ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**目标芯片**：Ascend910（Atlas 训练系列）

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910 | DAV_2201 | arch32/ | Atlas 训练系列产品 |

**内存层次**：
- **GM (Global Memory)**: HBM，大容量，低带宽
- **UB (Unified Buffer)**: AI Core内部存储，约1.5MB，高带宽
- **L1 Buffer**: 用于临时存储

### 2.5 用户视图（Use Case View）

**调用方式**：
```cpp
// ACLNN调用示例
aclnnTensor x = {...};      // [B, S, H]
aclnnTensor weight = {...}; // [H]
aclnnScalar epsilon = 1e-6;
aclnnTensor y = {...};      // [B, S, H]

// 两段式接口
uint64_t workspaceSize = 0;
aclnnMyRmsNormGetWorkspaceSize(x, weight, epsilon, y, &workspaceSize);
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMyRmsNorm(workspace, workspaceSize, executor, stream);
```

---

## 3. 实现方案

### 3.0 模板划分总览

**核心设计理念**：
- MyRmsNorm是归约类算子，需要沿H维度reduce
- 使用FP32中间精度保证计算精度
- 支持FP16/FP32输入输出

**TilingKey模板参数**：
| 参数 | 类型 | 说明 |
|------|------|------|
| DTYPE_X | DataType | 输入x数据类型 |
| DTYPE_WEIGHT | DataType | 权重数据类型 |
| DTYPE_Y | DataType | 输出y数据类型 |
| schMode | int | 调度模式（基础/优化） |
| isSplitAxis | bool | 是否切分H轴 |

### 3.1 模板一：基础计算路径（Phase 1）

#### 3.1.1 TilingKey与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 自动生成 |
| **触发条件** | H <= UB_THRESHOLD（约64KB可容纳） |
| **适用场景** | 小shape场景，单次可加载完整H维度 |

#### 3.1.2 计算流程

```
每个Batch (前N-1维) 独立处理:
  1. 加载 x[0:H], weight[0:H] 到UB
  2. 计算 x_sq = x * x
  3. 计算 sum_sq = reduce_sum(x_sq) // FP32累加
  4. 计算 mean_sq = sum_sq / H
  5. 计算 inv_rms = rsqrt(mean_sq + epsilon)
  6. 计算 y = x * inv_rms * weight
  7. 存储 y[0:H] 到GM
```

#### 3.1.3 API映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | `DataCopy` | GM → UB |
| 平方 | `Mul` | x * x |
| 精度转换 | `Cast` | FP16 → FP32 |
| 归约求和 | `ReduceSum` | 沿H维度累加 |
| 均值 | `Muls` | sum / H |
| 平方根倒数 | `Rsqrt`, `Adds` | rsqrt(mean + eps) |
| 缩放 | `Mul` | x * inv_rms * weight |
| 精度转换 | `Cast` | FP32 → FP16（如需） |
| 数据搬出 | `DataCopy` | UB → GM |

#### 3.1.4 内存管理（UB空间分配）

**ascend910 UB大小**：约1.5MB

**UB空间规划**：
| 缓冲区 | 大小 | 用途 |
|--------|------|------|
| x_local | H * sizeof(T) | 输入x |
| weight_local | H * sizeof(T) | 权重 |
| x_sq_local | H * sizeof(float) | x平方（FP32） |
| mean_local | sizeof(float) | 均值结果 |
| inv_rms_local | sizeof(float) | inv_rms结果 |
| y_local | H * sizeof(T) | 输出y |
| tmp_buffer | H * sizeof(float) | 临时计算缓冲 |

**约束条件**：
```
3 * H * sizeof(T) + 2 * H * sizeof(float) + sizeof(float) * 2 <= UB_SIZE
对于FP16: 3 * H * 2 + 2 * H * 4 + 8 <= 1.5MB
=> H <= ~180K（考虑对齐和对半切分）
```

#### 3.1.5 数据流设计

```
┌─────────────────────────────────────────────────────────────┐
│                    基础路径数据流                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  GM: x[B*S, H]     weight[H]                                │
│         │              │                                    │
│         ▼              ▼                                    │
│  UB: ┌─────────────────────────────────────────┐           │
│      │ x_local        weight_local             │           │
│      │    │               │                     │           │
│      │    ▼               │                     │           │
│      │ Cast(FP32)         │                     │           │
│      │    │               │                     │           │
│      │    ▼               │                     │           │
│      │ x_sq = Mul(x,x)    │                     │           │
│      │    │               │                     │           │
│      │    ▼               │                     │           │
│      │ sum = ReduceSum    │                     │           │
│      │    │               │                     │           │
│      │    ▼               │                     │           │
│      │ mean = Muls(1/H)   │                     │           │
│      │    │               │                     │           │
│      │    ▼               │                     │           │
│      │ inv_rms = Rsqrt    │                     │           │
│      │          + Adds(ε) │                     │           │
│      │    │               │                     │           │
│      │    ▼               ▼                     │           │
│      │ y = Mul(x, inv_rms, weight)             │           │
│      │    │                                    │           │
│      └────┼────────────────────────────────────┘           │
│           ▼                                                 │
│  GM: y[B*S, H]                                              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

### 3.2 模板二：H轴切分路径（Phase 2）

#### 3.2.1 TilingKey与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 自动生成 |
| **触发条件** | H > UB_THRESHOLD |
| **适用场景** | 大shape场景，需要切分H维度 |

#### 3.2.2 切分策略

当H维度过大无法一次性加载时，采用分块归约策略：

```
切分方案:
1. 将H切分为 H = H1 + H2 + ... + Hn (每块约32K元素)
2. 分块计算 reduce_sum:
   sum_total = sum(H1) + sum(H2) + ... + sum(Hn)
3. 计算 mean_sq = sum_total / H
4. 再次遍历计算 y = x * inv_rms * weight
```

**需要两轮遍历**：
- **第一轮**：计算reduce_sum，得到mean_sq和inv_rms
- **第二轮**：使用inv_rms计算最终输出y

#### 3.2.3 内存管理

| 缓冲区 | 大小 | 用途 |
|--------|------|------|
| x_tile_local | TILE_H * sizeof(T) | 输入x分块 |
| weight_tile_local | TILE_H * sizeof(T) | 权重分块 |
| x_sq_local | TILE_H * sizeof(float) | x平方 |
| sum_local | sizeof(float) | 累加和 |
| inv_rms_local | sizeof(float) | inv_rms（存储供第二轮使用） |
| y_tile_local | TILE_H * sizeof(T) | 输出分块 |

#### 3.2.4 数据流设计

```
┌─────────────────────────────────────────────────────────────┐
│                  H轴切分路径数据流                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  第一轮：计算 inv_rms                                       │
│  ────────────────────                                       │
│  for tile_i in range(0, H, TILE_H):                        │
│      GM: x[tile_i:tile_i+TILE_H] → UB: x_tile              │
│      UB: x_sq = x_tile * x_tile                            │
│      UB: sum_partial = ReduceSum(x_sq)                     │
│      UB: sum_total += sum_partial                          │
│  mean_sq = sum_total / H                                   │
│  inv_rms = rsqrt(mean_sq + epsilon)  // 存储供第二轮使用    │
│                                                             │
│  第二轮：计算输出                                           │
│  ────────────────────                                       │
│  for tile_i in range(0, H, TILE_H):                        │
│      GM: x[tile_i:tile_i+TILE_H] → UB: x_tile              │
│      GM: weight[tile_i:tile_i+TILE_H] → UB: w_tile         │
│      UB: y_tile = x_tile * inv_rms * w_tile                │
│      UB: y_tile → GM: y[tile_i:tile_i+TILE_H]              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

### 3.3 模板三：多核并行路径（Phase 3）

#### 3.3.1 TilingKey与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 自动生成 |
| **触发条件** | B*S（batch维度）较大，可多核并行 |
| **适用场景** | 大批量场景 |

#### 3.3.2 多核切分策略

```
输入Shape: [B, S, H]
展开为: [N, H]，其中 N = B * S

多核切分:
- 将N维度分配到多个AI Core
- 每个Core处理 [n_start, n_end) 范围的行
- 各行独立计算，无需同步

Core 0: 处理 [0, N/num_cores)
Core 1: 处理 [N/num_cores, 2*N/num_cores)
...
Core K: 处理 [K*N/num_cores, (K+1)*N/num_cores)
```

#### 3.3.3 TilingData结构

```cpp
struct MyRmsNormTilingData {
    int64_t totalLength;      // 总元素数 N * H
    int64_t N;                // batch维度 (B*S)
    int64_t H;                // 归一化维度
    int64_t tileSize;         // 每块大小（H轴切分时使用）
    int64_t tileNum;          // H轴切分块数
    float epsilon;            // 防除零参数
    float invH;               // 1.0 / H，预计算加速
    uint32_t coreNum;         // 使用的核数
    uint32_t rowsPerCore;     // 每个核处理的行数
};
```

---

## 4. Kernel模板选择

### 4.1 模板级别判定

| 算子特征 | 本算子情况 | 推荐模板级别 |
|---------|-----------|-------------|
| 归约类 | 是 | Level 2-3 |
| 多输入 | 是（x, weight） | Level 2-3 |
| 需要精度转换 | 是（FP16→FP32） | Level 2-3 |
| 需要Tiling | 是 | Level 2-3 |
| 复杂计算流水线 | 是 | Level 3-4 |

### 4.2 推荐模板及理由

**推荐模板**: Level 3（复杂归一化算子）

**理由**:
1. MyRmsNorm需要沿H维度reduce，属于归约类算子
2. 需要FP32中间精度保证精度，涉及Cast操作
3. 需要多次遍历数据（reduce + 计算）
4. 大shape场景需要H轴切分，增加复杂度
5. 多核并行可提升性能

### 4.3 Phase规划

| Phase | 目标 | 模板 | 功能范围 |
|-------|------|------|----------|
| **Phase 1** | 基础功能 | 模板一 | FP16/FP32，小shape（H<=32K） |
| **Phase 2** | 完善功能 | 模板一+二 | 支持大shape H轴切分 |
| **Phase 3** | 性能优化 | 模板三 | 多核并行、双缓冲、流水线优化 |

---

## 5. TilingKey详细规划

### 5.1 TilingKey定义（my_rms_norm_tiling_key.h）

```cpp
#ifndef MY_RMS_NORM_TILING_KEY_H
#define MY_RMS_NORM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    MyRmsNorm,
    ASCENDC_TPL_DATATYPE_DECL(DTYPE_X, 1, (half, float)),       // 输入x数据类型
    ASCENDC_TPL_DATATYPE_DECL(DTYPE_WEIGHT, 1, (half, float)),  // 权重数据类型
    ASCENDC_TPL_DATATYPE_DECL(DTYPE_Y, 1, (half, float)),       // 输出y数据类型
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, 0, 1, 2)  // 调度模式
);

// schMode: 0=基础路径, 1=H轴切分, 2=多核并行

ASCENDC_TPL_SEL(
    // 模板组合1: half + 基础路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, half),
        ASCENDC_TPL_UINT_SEL(schMode, 0)
    ),
    // 模板组合2: float + 基础路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, float),
        ASCENDC_TPL_UINT_SEL(schMode, 0)
    ),
    // 模板组合3: half + H轴切分
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, half),
        ASCENDC_TPL_UINT_SEL(schMode, 1)
    ),
    // 模板组合4: float + H轴切分
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, float),
        ASCENDC_TPL_UINT_SEL(schMode, 1)
    ),
    // 模板组合5: half + 多核并行
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, half),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, half),
        ASCENDC_TPL_UINT_SEL(schMode, 2)
    ),
    // 模板组合6: float + 多核并行
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_WEIGHT, float),
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_Y, float),
        ASCENDC_TPL_UINT_SEL(schMode, 2)
    )
);

#endif
```

### 5.2 TilingData结构（my_rms_norm_tiling_data.h）

```cpp
#ifndef MY_RMS_NORM_TILING_DATA_H
#define MY_RMS_NORM_TILING_DATA_H

struct MyRmsNormTilingData {
    int64_t totalLength;      // 总元素数
    int64_t batchSize;        // batch维度 = B * S
    int64_t hiddenSize;       // 归一化维度 H
    int64_t tileSize;         // H轴切分每块大小
    int64_t tileNum;          // H轴切分块数
    float epsilon;            // 防除零参数
    float invHiddenSize;      // 1.0 / H
    uint32_t usedCoreNum;     // 使用的核数
    uint32_t rowsPerCore;     // 每个核处理的行数
    uint32_t rowsTailCore;    // 最后一个核多处理的行数
};

#endif
```

---

## 6. Host侧Tiling实现

### 6.1 Tiling主流程（my_rms_norm_tiling.cpp）

```cpp
#include "my_rms_norm_tiling.h"
#include "op_kernel/my_rms_norm_tiling_key.h"

constexpr int64_t UB_SIZE = 1 << 20;  // 1MB for ascend910
constexpr int64_t TILE_SIZE = 32 * 1024;  // 32K elements per tile

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    // 2. 获取输入信息
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto weightShape = context->GetInputShape(1)->GetStorageShape();
    auto xDesc = context->GetInputDesc(0);
    ge::DataType dtypeX = xDesc->GetDataType();

    int64_t totalLength = xShape.GetShapeSize();
    int64_t hiddenSize = weightShape.GetDim(0);  // H维度
    int64_t batchSize = totalLength / hiddenSize;  // B*S

    // 3. 计算Tiling参数
    uint32_t schMode = 0;
    int64_t tileSize = hiddenSize;
    int64_t tileNum = 1;

    // 判断是否需要H轴切分
    int64_t elementSize = (dtypeX == ge::DT_FLOAT) ? 4 : 2;
    int64_t requiredUB = hiddenSize * elementSize * 3 + hiddenSize * 4 * 2;  // 估算UB需求
    
    if (requiredUB > ubSize / 2) {
        // 需要H轴切分
        schMode = 1;
        tileSize = TILE_SIZE;
        tileNum = (hiddenSize + tileSize - 1) / tileSize;
    }

    // 判断是否可以使用多核
    if (batchSize >= coreNum * 2) {
        schMode = 2;  // 多核并行模式
    }

    // 4. 计算核分配
    uint32_t usedCoreNum = std::min((int64_t)coreNum, batchSize);
    uint32_t rowsPerCore = batchSize / usedCoreNum;
    uint32_t rowsTailCore = batchSize - rowsPerCore * usedCoreNum;

    // 5. 设置TilingKey
    uint32_t dtypeXInt = static_cast<uint32_t>(dtypeX);
    uint32_t dtypeWeightInt = dtypeXInt;
    uint32_t dtypeYInt = dtypeXInt;
    
    ASCENDC_TPL_SEL_PARAM(context, dtypeXInt, dtypeWeightInt, dtypeYInt, schMode);

    // 6. 设置TilingData
    auto tiling = context->GetTilingData<MyRmsNormTilingData>();
    tiling->totalLength = totalLength;
    tiling->batchSize = batchSize;
    tiling->hiddenSize = hiddenSize;
    tiling->tileSize = tileSize;
    tiling->tileNum = tileNum;
    tiling->epsilon = 1e-6;  // 默认值，可从属性获取
    tiling->invHiddenSize = 1.0f / hiddenSize;
    tiling->usedCoreNum = usedCoreNum;
    tiling->rowsPerCore = rowsPerCore;
    tiling->rowsTailCore = rowsTailCore;

    // 7. 设置Workspace
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 16 * 1024 * 1024;  // 16MB

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyRmsNorm).Tiling(TilingFunc);
```

---

## 7. Kernel侧实现

### 7.1 Kernel入口（my_rms_norm.cpp）

```cpp
#include "my_rms_norm.h"
#include "my_rms_norm_tiling_key.h"

template<typename DTYPE_X, typename DTYPE_WEIGHT, typename DTYPE_Y, uint32_t schMode>
__global__ __aicore__ void my_rms_norm(GM_ADDR x, GM_ADDR weight, GM_ADDR y, 
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }

    REGISTER_TILING_DEFAULT(MyRmsNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyRmsNormTilingData, tilingData, tiling);

    using PromoteType = typename std::conditional<std::is_same<DTYPE_X, half>::value, 
                                                   float, float>::type;

    MyRmsNormKernel<DTYPE_X, DTYPE_WEIGHT, DTYPE_Y, PromoteType, schMode> op;
    op.Init(x, weight, y, &tilingData);
    op.Process();
}
```

### 7.2 Kernel类实现（my_rms_norm.h）

```cpp
#ifndef MY_RMS_NORM_KERNEL_H
#define MY_RMS_NORM_KERNEL_H

#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;

template<typename T, typename TW, typename TY, typename PromoteT, uint32_t SCH_MODE>
class MyRmsNormKernel {
public:
    __aicore__ inline MyRmsNormKernel() {}
    
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR y, 
                                 const MyRmsNormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t rowIdx, int64_t tileIdx);
    __aicore__ inline void Compute(int64_t rowIdx);
    __aicore__ inline void CopyOut(int64_t rowIdx);

private:
    TPipe pipe;
    TQue<T, BUFFER_NUM> xQueue;
    TQue<T, BUFFER_NUM> yQueue;
    TQue<TW, 1> weightQueue;
    TBuf<QuePosition::VecIn> sumBuf;
    TBuf<QuePosition::VecIn> invRmsBuf;
    
    GlobalTensor<T> xGlobal;
    GlobalTensor<TW> weightGlobal;
    GlobalTensor<TY> yGlobal;
    
    const MyRmsNormTilingData* tilingData;
    int64_t blockLength;
    int64_t tileLength;
};

template<typename T, typename TW, typename TY, typename PromoteT, uint32_t SCH_MODE>
__aicore__ inline void MyRmsNormKernel<T, TW, TY, PromoteT, SCH_MODE>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, const MyRmsNormTilingData* data)
{
    tilingData = data;
    
    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    weightGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ TW*>(weight));
    yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ TY*>(y));
    
    pipe.InitBuffer(xQueue, BUFFER_NUM, tilingData->hiddenSize * sizeof(T));
    pipe.InitBuffer(yQueue, BUFFER_NUM, tilingData->hiddenSize * sizeof(TY));
    pipe.InitBuffer(weightQueue, 1, tilingData->hiddenSize * sizeof(TW));
    pipe.InitBuffer(sumBuf, sizeof(PromoteT));
    pipe.InitBuffer(invRmsBuf, sizeof(PromoteT));
}

template<typename T, typename TW, typename TY, typename PromoteT, uint32_t SCH_MODE>
__aicore__ inline void MyRmsNormKernel<T, TW, TY, PromoteT, SCH_MODE>::Process()
{
    int64_t startRow = GetBlockIdx() * tilingData->rowsPerCore;
    int64_t endRow = startRow + tilingData->rowsPerCore;
    if (GetBlockIdx() == tilingData->usedCoreNum - 1) {
        endRow += tilingData->rowsTailCore;
    }

    // 加载weight（只加载一次）
    auto weightLocal = weightQueue.AllocTensor();
    DataCopy(weightLocal, weightGlobal, tilingData->hiddenSize);
    weightQueue.EnQue(weightLocal);

    for (int64_t row = startRow; row < endRow; ++row) {
        // 第一轮：计算reduce_sum
        // TODO: 实现reduce_sum计算
        
        // 第二轮：计算输出
        // TODO: 实现输出计算
    }
}

#endif
```

---

## 8. 性能优化

### 8.1 Phase 1 优化点
1. **精度优化**：使用FP32中间计算，避免精度损失
2. **内存对齐**：确保数据32字节对齐，提升访存效率

### 8.2 Phase 2 优化点
1. **H轴切分**：支持大shape场景
2. **预计算**：在Host侧预计算 1/H，减少Kernel计算量

### 8.3 Phase 3 优化点
1. **双缓冲**：使用Ping-Pong Buffer，隐藏数据搬运延迟
2. **多核并行**：沿batch维度并行，充分利用多核
3. **流水线优化**：计算与搬运重叠
4. **Workspace复用**：减少GM内存分配

---

## 9. 构建命令

### 9.1 编译算子

```bash
cd /mnt/workspace/ascendc-agent/examples/operator-develop-agents/ops-math_8504

# 编译MyRmsNorm算子（ascend910）
bash build.sh --ops=norm/MyRmsNorm --soc=Ascend910 -j8

# 编译所有norm类算子
bash build.sh --ops=norm --soc=Ascend910 -j8
```

### 9.2 编译并运行UT

```bash
# 编译并执行UT
bash build.sh -u --ops=norm/MyRmsNorm

# 仅编译UT，不执行
bash build.sh -u --ops=norm/MyRmsNorm --noexec
```

### 9.3 编译Host库

```bash
bash build.sh --ophost --soc=Ascend910
bash build.sh --opapi --soc=Ascend910
```

---

## 10. 风险评估

### 10.1 API风险

| 风险 | 级别 | 说明 | 应对措施 |
|------|------|------|----------|
| ReduceSum精度 | 中 | FP16累加可能溢出 | 使用FP32累加 |
| Rsqrt精度 | 低 | 特定数值可能不准确 | 添加epsilon防除零 |

### 10.2 精度风险

| 风险 | 级别 | 说明 | 应对措施 |
|------|------|------|----------|
| FP16中间精度 | 中 | 直接使用FP16计算精度损失 | 中间计算使用FP32 |
| epsilon选择 | 低 | epsilon过小可能导致数值不稳定 | 默认1e-6，允许用户指定 |

### 10.3 性能风险

| 风险 | 级别 | 说明 | 应对措施 |
|------|------|------|----------|
| 大shape性能 | 中 | H很大时需要多轮遍历 | Phase 3实现流水线优化 |
| 非连续Tensor | 低 | stride访问效率低 | 输入转换为连续Tensor |

---

## 11. 交付件清单

| 模块 | 文件 | 必需 | Phase | 说明 |
|------|------|------|-------|------|
| **算子定义** | `op_host/my_rms_norm_def.cpp` | ✅ | P1 | 算子信息库 |
| **Tiling** | `op_host/my_rms_norm_tiling.cpp` | ✅ | P1 | Tiling切分逻辑 |
| **Tiling** | `op_host/my_rms_norm_tiling.h` | ✅ | P1 | Tiling头文件 |
| **Tiling** | `op_kernel/my_rms_norm_tiling_key.h` | ✅ | P1 | TilingKey定义 |
| **Tiling** | `op_kernel/my_rms_norm_tiling_data.h` | ✅ | P1 | TilingData结构体 |
| **Kernel** | `op_kernel/my_rms_norm.cpp` | ✅ | P1 | Kernel入口函数 |
| **Kernel** | `op_kernel/my_rms_norm.h` | ✅ | P1 | Kernel类实现 |
| **图模式** | `op_graph/my_rms_norm_proto.h` | 推荐 | P1 | IR定义 |
| **图模式** | `op_host/my_rms_norm_infershape.cpp` | 推荐 | P1 | Shape推导 |
| **ACLNN** | `op_api/aclnn_my_rms_norm.h` | ✅ | P1 | ACLNN头文件 |
| **ACLNN** | `op_api/aclnn_my_rms_norm.cpp` | ✅ | P1 | ACLNN实现 |
| **示例** | `examples/test_aclnn_my_rms_norm.cpp` | 推荐 | P1 | 调用示例 |
| **构建** | `CMakeLists.txt` | ✅ | P1 | 构建配置 |
| **文档** | `README.md` | 推荐 | P1 | 算子说明 |

---

## 12. 开发计划

| Phase | 内容 | 预计工时 | 交付标准 |
|-------|------|----------|----------|
| **Phase 1** | 基础功能（FP16/FP32，小shape） | 2-3天 | ST测试通过 |
| **Phase 2** | 大shape支持（H轴切分） | 1-2天 | ST测试通过 |
| **Phase 3** | 性能优化（多核、双缓冲） | 2-3天 | 性能达标 |

---

## 13. 参考资料

1. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
2. [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
3. ops-math_8504/math/reduce_mean - ReduceMean算子实现
4. ops-math_8504/math/rsqrt - Rsqrt算子实现
5. ops-math_8504/docs/zh/develop/aicore_develop_guide.md - AI Core开发指南

---

**文档版本**: v1.0  
**最后更新**: 2026-02-26  
**审核状态**: 待审核
