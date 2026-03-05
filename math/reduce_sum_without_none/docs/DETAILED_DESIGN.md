# ReduceSumWithoutNone 详细设计文档

## 1. 概述

### 1.1 算子功能

ReduceSumWithoutNone 算子实现沿指定轴的张量求和操作，**自动跳过 NaN 值**。对标 PyTorch 的 `torch.nansum` 函数。

**核心特性**：
- **NaN 过滤**：求和时自动跳过 NaN 值，NaN 不参与计算
- **归约维度**：支持沿任意轴或多个轴进行归约
- **维度保持**：支持 keep_dims 参数控制输出形状
- **全 NaN 处理**：如果归约维度上所有值都是 NaN，则返回 0
- **空 axes 支持**：当 axes 为空时，对所有轴做归约

### 1.2 数学公式

```
y = sum(x[i] where x[i] != NaN)

特殊场景：
- 全 NaN：y = 0
- 空 axes：对所有轴归约
- 包含 Inf：Inf 不视为 NaN，正常参与计算
```

### 1.3 算子原型定义（OpDef）

**原型定义**：

```cpp
REG_OP(ReduceSumWithoutNone)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(axes, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(keep_dims, Bool, false)
    .OP_END_FACTORY_REG(ReduceSumWithoutNone)
```

**输入输出说明**：

| 参数 | 类型 | 数据类型 | 形状 | 说明 |
|-----|------|---------|------|------|
| **x** | INPUT | DT_FLOAT16, DT_FLOAT, DT_BF16 | 1D ~ 3D | 输入张量，可能包含 NaN |
| **axes** | INPUT | DT_INT32, DT_INT64 | 1D | 归约轴，支持负索引，空表示全归约 |
| **y** | OUTPUT | 与 x 相同 | 根据 axes 和 keep_dims 计算 | 输出张量，不含 NaN |
| **keep_dims** | ATTR (Bool) | - | - | 是否保持归约后的维度，默认 false |

**Shape 计算规则**：

| x.shape   | axes   | keep_dims | y.shape | 说明　　　　　　|
| -----------| --------| -----------| ---------| -----------------|
| (N,)      | [0]    | false     | ()      | 1D 归约为标量　 |
| (N,)      | [0]    | true      | (1,)    | 1D 归约保持维度 |
| (N,)      | []     | false     | ()      | 空 axes，全归约 |
| (M, N)    | [0]    | false     | (N,)    | 沿第0维归约　　 |
| (M, N)    | [1]    | false     | (M,)    | 沿第1维归约　　 |
| (M, N)    | [0, 1] | false     | ()      | 全归约　　　　　|
| (M, N)    | []     | false     | ()      | 空 axes，全归约 |
| (M, N, K) | [1, 2] | false     | (M,)    | 多轴归约　　　　|
| (M, N, K) | [-1]   | false     | (M, N)  | 负索引　　　　　|
| (M, N, K) | []     | false     | ()      | 空 axes，全归约 |

**与标准 ReduceSum 的区别**：

| 特性　　　　| ReduceSum　　　　　　　| ReduceSumWithoutNone |
| -------------| ------------------------| ----------------------|
| NaN 处理　　| NaN 传播（结果为 NaN） | 跳过 NaN，继续计算　 |
| 全 NaN 情况 | 返回 NaN　　　　　　　 | 返回 0　　　　　　　 |
| 计算逻辑　　| 直接求和　　　　　　　 | 过滤 NaN 后求和　　　|

---

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                ReduceSumWithoutNone 系统架构                  │
├─────────────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────────┐    │
│  │                    op_api                           │    │
│  │                 (ACLNN接口层)                       │    │
│  ├────────────────────────────────────────────────────┤    │
│  │ • aclnn_reduce_sum_without_none.h/cpp              │    │
│  │   - aclnnReduceSumWithoutNoneGetWorkspaceSize()    │    │
│  │   - aclnnReduceSumWithoutNone()                    │    │
│  │ • reduce_sum_without_none.h/cpp (L0算子接口)        │    │
│  │   - namespace l0op::ReduceSumWithoutNone()         │    │
│  └────────────────────────────────────────────────────┘    │
│                           │                                │
│                           ▼                                │
│  ┌──────────────────┐    ┌─────────────┐                   │
│  │     op_host      │    │  op_kernel  │                   │
│  │  (Host侧逻辑)    │    │ (Kernel实现) │                   │
│  ├──────────────────┤    ├─────────────┤                   │
│  │ • _def.cpp       │    │ • .cpp/.h   │                   │
│  │ • _tiling.cpp/h  │    │ • _tiling_  │                   │
│  │ • _infershape.cpp│    │   key.h     │                   │
│  └──────────────────┘    └─────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

**模块职责**：

| 模块　　　　　| 职责　　　　　　　　　　　　　　　　　　　　　 | 核心文件　　　　　　　　　　　　　　　　　　　　|
| ---------------| ------------------------------------------------| -------------------------------------------------|
| **op_api**　　| ACLNN 接口层：输入校验、类型转换、内存管理　　 | `aclnn_reduce_sum_without_none.h/cpp`　　　　　 |
| **op_host**　 | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `_def.cpp`, `_tiling.cpp/h`, `_infershape.cpp`　|
| **op_kernel** | Kernel 侧实现：NaN 检测 + 掩码过滤 + 归约计算　| `.cpp`, `.h`, `_tiling_key.h`, `_tiling_data.h` |

### 2.2 开发视图（Development View）

**算子目录**：`ops-math/math/reduce_sum_without_none/`

```
ops-math/math/reduce_sum_without_none/
├── CMakeLists.txt              
├── README.md                   
├── examples/                   
│   └── test_aclnn_reduce_sum_without_none.cpp
├── op_host/                    
│   ├── reduce_sum_without_none_def.cpp     
│   ├── reduce_sum_without_none_tiling.cpp  
│   ├── reduce_sum_without_none_tiling.h    
│   ├── reduce_sum_without_none_infershape.cpp
│   └── arch32/                 
│       └── reduce_sum_without_none_tiling.cpp
├── op_kernel/                  
│   ├── reduce_sum_without_none.cpp         
│   ├── reduce_sum_without_none.h           
│   ├── reduce_sum_without_none_tiling_key.h    
│   ├── reduce_sum_without_none_tiling_data.h   
│   └── arch32/                 
│       ├── reduce_sum_without_none.cpp
│       ├── reduce_sum_without_none.h
│       └── nan_filter.h
├── op_api/                     
│   ├── aclnn_reduce_sum_without_none.h     
│   ├── aclnn_reduce_sum_without_none.cpp   
│   ├── reduce_sum_without_none.h           
│   └── reduce_sum_without_none.cpp         
└── tests/                      
    ├── ut/                     
    └── st/                     
        └── aclnn/
            └── test_aclnn_reduce_sum_without_none.cpp
```

### 2.3 运行视图（Process View）

**核心计算流程**：

```
输入 Tensor (含 NaN)
    ↓
[1] 检测并过滤 NaN
    Compare(x, x, EQ) → mask
    Select(mask, x, 0) → x_filtered
    ↓
[2] ReduceSum 归约
    沿指定轴求和
    ↓
输出 Tensor (无 NaN)
```

**Kernel 内部执行流程**：

```
GM (Global Memory)
  │
  │ DataCopyPad (GM → UB)
  ▼
UB (Unified Buffer)
  │
  ├─→ Compare (x == x ?) → UB (mask)
  │
  ├─→ Select (mask, x, 0) → UB (x_filtered)
  │
  └─→ ReduceSum (归约) → UB (result)
        │
        │ DataCopyPad (UB → GM)
        ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**支持的芯片型号**：

| 芯片型号　 | 架构宏　 | 目录标识 | AI Core 数量 | UB 容量 |
| ------------| ----------| ----------| --------------| ---------|
| Ascend910B | DAV_2201 | arch32/　| 24 核　　　　| 192KB　 |

**内存层次**：

```
Host CPU
  │
  │ PCIe
  ▼
NPU (Ascend910B)
  ├─ AI Core 阵列 (24 核)
  │    ├─ UB (192KB per core)
  │    └─ Vector Unit
  │
  └─ Global Memory (HBM)
       ├─ 输入数据
       ├─ 输出数据
       └─ Workspace
```

### 2.5 用户视图（Use Case View）

**调用方式**：

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |

**典型使用流程**：

```cpp
// 1. 获取 workspace 大小
uint64_t workspaceSize = 0;
aclnnReduceSumWithoutNoneGetWorkspaceSize(
    x, axes, keep_dims, y, &workspaceSize);

// 2. 分配 workspace
void* workspace = malloc(workspaceSize);

// 3. 执行计算
aclnnReduceSumWithoutNone(
    workspace, workspaceSize, x, axes, keep_dims, y);
```

---

## 3. 实现方案

### 3.0 模板划分总览

**TilingKey 链接机制**：

```
┌─────────────────────────────────────────────────────────────────┐
│                     TilingKey 链接机制                            │
├─────────────────────────────────────────────────────────────────┤
│   Host 侧 Tiling                │   Kernel 侧模板函数            │
│   (op_host/xxx_tiling)          │   (op_kernel/xxx.cpp)         │
├─────────────────────────────────┼─────────────────────────────────┤
│  根据输入计算模板参数：          │  template<                      │
│  • D_T_X (数据类型)              │    typename D_T_X,              │
│  • PATTERN (AR/ARA)             │    int PATTERN,                │
│  • IS_SPLIT (全载/分载)          │    int IS_SPLIT>                │
│                                 │  __global__ __aicore__         │
│  ASCENDC_TPL_SEL_PARAM(         │  void reduce_sum_without_none()│
│    context,                     │                                 │
│    D_T_X, PATTERN, IS_SPLIT)    │  if constexpr (...)            │
└─────────────────────────────────┴─────────────────────────────────┘
```

**模板划分表**：

| 模板编号　 | TilingKey | 触发条件　　　　　　| 模板参数　　　　　　　　　| 适用场景　　 |
| ------------| -----------| ---------------------| ---------------------------| --------------|
| **模板一** | 自动生成　| A0=1, R ≤ threshold | `(D_T_X, AR, FULL_LOAD)`　| AR 全载模式　|
| **模板二** | 自动生成　| A0=1, R > threshold | `(D_T_X, AR, SPLIT)`　　　| AR 分载模式　|
| **模板三** | 自动生成　| A0>1, R ≤ R_max　　 | `(D_T_X, ARA, FULL_LOAD)` | ARA 全载模式 |
| **模板四** | 自动生成　| A0>1, R > R_max　　 | `(D_T_X, ARA, SPLIT)`　　 | ARA 分载模式 |

**模板参数说明**：
- `D_T_X`: 输入数据类型（half/float/bfloat16_t）
- `PATTERN`: 归约模式（AR=0, ARA=1）
- `IS_SPLIT`: 载入模式（FULL_LOAD=0, SPLIT=1）

---

### 3.1 模板一：AR 全载模式

#### 3.1.1 TilingKey 与触发条件

| 项目　　　　　| 值/描述　　　　　　　　　　　　　　　　　　　　　　 |
| ---------------| -----------------------------------------------------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成　　　　　　　　 |
| **触发条件**　| A0=1（最后一维归约）且 R ≤ fullLoadThreshold　　　　|
| **适用场景**　| 小规模数据，UB 可容纳完整一行 + 计算过程所有 buffer |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/arch32/reduce_sum_without_none_tiling.cpp`

```cpp
#include "tiling_key_reduce_sum_without_none.h"

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入信息
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto axesTensor = context->GetInputTensor(0);
    bool keepDims = context->GetAttrValue<bool>("keep_dims");
    
    // 2. 解析 axes
    std::vector<int32_t> axes = ParseAxes(axesTensor, xShape.GetDimNum());
    
    // 3. 特殊场景：空 axes，对所有轴归约
    if (axes.empty()) {
        // 将所有轴加入 axes
        for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
            axes.push_back(i);
        }
    }
    
    // 4. 3D 抽象
    uint64_t A1, R, A0;
    Compute3DAbstraction(xShape, axes, A1, R, A0);
    
    // 5. 计算全载阈值
    uint32_t typeSize = GetDataTypeSize(context->GetInputDesc(0)->GetDataType());
    uint32_t fullLoadThreshold = ComputeFullLoadThreshold(typeSize);
    
    // 6. 判定模板参数
    uint32_t D_T_X = static_cast<uint32_t>(context->GetInputDesc(0)->GetDataType());
    uint32_t PATTERN = (A0 == 1) ? 0 : 1;  // 0=AR, 1=ARA
    uint32_t IS_SPLIT = (R <= fullLoadThreshold) ? 0 : 1;  // 0=全载, 1=分载
    
    // 7. 设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, D_T_X, PATTERN, IS_SPLIT);
    
    // 8. 设置 TilingData
    auto tiling = context->GetTilingData<ReduceSumWithoutNoneTilingData>();
    tiling->A1 = A1;
    tiling->R = R;
    tiling->A0 = A0;
    tiling->totalLength = xShape.GetShapeSize();
    tiling->rLength = R;
    tiling->rLengthAlign = ((R * typeSize + 31) / 32) * 32 / typeSize;
    
    return ge::GRAPH_SUCCESS;
}

uint32_t ComputeFullLoadThreshold(uint32_t typeSize)
{
    // UB 容量 = 192KB
    // 需要的 buffer:
    //   - inQueueX: 2 × R × typeSize (double buffer)
    //   - maskBuf: 2 × R × typeSize
    //   - tmpBuf: ~4KB
    //   - reduceTmp: ~4KB
    // 总计: 4×R×typeSize + 8KB ≤ 192KB
    uint32_t ubSize = 192 * 1024;
    uint32_t reservedSize = 8 * 1024;
    uint32_t threshold = (ubSize - reservedSize) / (4 * typeSize);
    return std::min(threshold, 10000u);  // 实际测试建议值
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/arch32/reduce_sum_without_none.cpp`

```cpp
#include "tiling_key_reduce_sum_without_none.h"

template<typename D_T_X, int PATTERN, int IS_SPLIT>
__global__ __aicore__ void reduce_sum_without_none(
    GM_ADDR x, GM_ADDR axes, GM_ADDR y, 
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    
    // 实例化 Kernel 类
    KernelReduceSumWithoutNone<D_T_X> op;
    op.Init(x, y, tiling_data);
    
    // 编译时分支选择
    if constexpr (PATTERN == 0 && IS_SPLIT == 0) {
        // AR 全载模式
        op.ProcessARFullLoad();
    } else if constexpr (PATTERN == 0 && IS_SPLIT == 1) {
        // AR 分载模式
        op.ProcessARSplit();
    } else if constexpr (PATTERN == 1 && IS_SPLIT == 0) {
        // ARA 全载模式
        op.ProcessARAFullLoad();
    } else if constexpr (PATTERN == 1 && IS_SPLIT == 1) {
        // ARA 分载模式
        op.ProcessARASplit();
    }
}
```

#### 3.1.4 API 映射

| 计算步骤 | Ascend C API | 功能描述 |
|---------|-------------|---------|
| **数据搬入** | `DataCopyPad` | GM → UB，自动对齐处理 |
| **NaN 检测与过滤** | `Compare` + `Select` | 检测 NaN 并替换为 0 |
| **归约求和** | `ReduceSum<T>` | 沿指定轴求和 |
| **数据搬出** | `DataCopyPad` | UB → GM |

**NaN 检测原理（IEEE 754）**：

```
NaN 的判断方法基于 IEEE 754 浮点数特性：
- FP16: 符号位=1bit, 指数位=5bit(全1), 尾数位=10bit(≠0)
- FP32: 符号位=1bit, 指数位=8bit(全1), 尾数位=23bit(≠0)
- BF16: 符号位=1bit, 指数位=8bit(全1), 尾数位=7bit(≠0)

核心特性：NaN 比较任何值（包括自身）返回 false
- 即：NaN != NaN 为 true
- 利用 Compare(src, src, EQ) 判断 NaN：
  - 非 NaN：src == src → mask=1
  - NaN：    src != src → mask=0
```

**关键 API 使用**：

```cpp
// NaN 过滤（使用 Compare + Select 组合）
// 原理：NaN != NaN，通过 Compare(src, src, EQ) 检测 NaN
template <typename T>
__aicore__ inline void NanFilter(
    LocalTensor<T> dst,
    LocalTensor<T> src,
    LocalTensor<uint8_t> maskBuf,
    uint32_t length)
{
    // Step 1: NaN 判断 (Compare 指令)
    // NaN 比较任何值（包括自身）返回 false
    // mask=1 表示非 NaN, mask=0 表示 NaN
    Compare<T, uint8_t>(
        maskBuf,
        src,
        src,
        CMPMODE::EQ,
        length);

    // Step 2: 替换 NaN 为 0 (Select 指令)
    // 使用 Select 模式 VSEL_TENSOR_SCALAR_MODE
    // mask=1 (非 NaN) → 保留原值（从 src 选取）
    // mask=0 (NaN)    → 替换为 0（从标量选取）
    Select<T, uint8_t>(
        dst,
        maskBuf,
        src,
        static_cast<T>(0),
        SELMODE::VSEL_TENSOR_SCALAR_MODE,
        length);
}

// 使用示例
AscendC::LocalTensor<uint8_t> nanMask = maskBuf.Get<uint8_t>();
NanFilter<D_T_X>(xFiltered, xLocal, nanMask, rLength);

// 归约求和（使用 Level 2 接口）
AscendC::LocalTensor<D_T_X> resultLocal = resultBuf.Get<D_T_X>();
AscendC::ReduceSum<D_T_X>(resultLocal, xFiltered, tmpBuf, 
                          static_cast<int32_t>(rLength));
```

#### 3.1.5 数据流设计

```
AR 全载模式数据流：

GM (A1, R)
    │
    │ DataCopyPad (逐行)
    ▼
UB: xLocal (R) ─────────┐
    │                   │
    │ Compare(x, x, EQ) │
    ▼                   │
UB: mask (R)            │
    │                   │
    │ Select ◄──────────┘
    ▼
UB: xFiltered (R)
    │
    │ ReduceSum
    ▼
UB: result (1)
    │
    │ DataCopyPad
    ▼
GM (A1)
```

#### 3.1.6 内存管理

**Buffer 规划（FP32 场景）**：

| Buffer           | 大小计算　　　　　　　　　　　　　　 | 说明　　　　　　　　　　|
| ------------------| --------------------------------------| -------------------------|
| **inQueueX**     | `2 × rLengthAlign × sizeof(float)`　 | Double Buffer，输入数据 |
| **maskBuf**      | `2 × rLengthAlign × sizeof(uint8_t)` | NaN 检测结果（mask）　　|
| **xFilteredBuf** | `2 × rLengthAlign × sizeof(float)`　 | 过滤后的数据　　　　　　|
| **resultBuf**    | `2 × 32`　　　　　　　　　　　　　　 | Reduce 结果（1 个标量） |
| **reduceTmpBuf** | `ComputeReduceBufSize(rLengthAlign)` | Reduce 临时 buffer　　　|

**总 UB 使用量**：

```
UB_total = 2×rLengthAlign×4 + 2×rLengthAlign×1 + 2×rLengthAlign×4 
         + 64 + reduceTmpSize
         = 7×rLengthAlign + 64 + reduceTmpSize

对于 R=1000, FP32:
UB_total ≈ 7×1000 + 64 + 4096 ≈ 11KB < 192KB ✓
```

**UB 容量验证**：

```cpp
// 验证全载条件
uint32_t ubRequired = 10 * rLengthAlign * sizeof(D_T_X) + 64 + 4096;
ASCENDC_ASSERT(ubRequired <= 192 * 1024, 
               "UB capacity exceeded in full-load mode");
```

---

### 3.2 模板二：AR 分载模式（Col-Split）

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | A0=1 且 R > fullLoadThreshold |
| **适用场景** | 大规模数据，需要分 chunk 处理 |

#### 3.2.2 分载策略

**切分方向**：沿列方向（R 维度）切分，每行分多个 chunk 处理

```
原始数据: (A1, R)
    ↓
切分为多个 chunk: (A1, R_chunk)
    ↓
逐 chunk 处理:
  - chunk 0: x[0:R_chunk] → sum_0
  - chunk 1: x[R_chunk:2×R_chunk] → sum_1
  - ...
  - chunk N: x[N×R_chunk:R] → sum_N
    ↓
累加结果: sum = sum_0 + sum_1 + ... + sum_N
```

#### 3.2.3 Kernel 实现要点

```cpp
template<typename D_T_X>
void ProcessARSplit()
{
    // 1. 计算 chunk 大小
    uint32_t rChunkSize = ComputeChunkSize();
    uint32_t numChunks = (rLength + rChunkSize - 1) / rChunkSize;
    
    // 2. 逐行处理
    for (uint32_t row = 0; row < rowsThisCore; row++) {
        D_T_X rowSum = 0;
        
        // 3. 逐 chunk 处理
        for (uint32_t chunk = 0; chunk < numChunks; chunk++) {
            uint32_t chunkStart = chunk * rChunkSize;
            uint32_t chunkLength = min(rChunkSize, rLength - chunkStart);
            
            // 加载 chunk
            DataCopyPad(xLocal, xGm[row * R + chunkStart], ...);
            
            // NaN 检测 + 过滤（使用 Compare + Select）
            NanFilter(xFiltered, xLocal, nanMask, chunkLength);
            
            // chunk 内归约
            ReduceSum(chunkResult, xFiltered, tmpBuf, chunkLength);
            
            // 累加到行总和
            rowSum += chunkResult.GetValue(0);
        }
        
        // 4. 写出结果
        yGm.SetValue(row, rowSum);
    }
}

uint32_t ComputeChunkSize()
{
    // 基于 UB 容量计算 chunk 大小
    // UB 可用 = 192KB - 固定开销
    // 需要的 buffer: 10 × chunkSize × typeSize
    uint32_t ubAvailable = 192 * 1024 - 8 * 1024;
    return ubAvailable / (10 * sizeof(D_T_X));
}
```

#### 3.2.4 Buffer 规划

与全载模式相同，但使用 chunk 大小而非完整 R：

| Buffer | 大小计算 |
|--------|---------|
| **inQueueX** | `2 × rChunkAlign × sizeof(T)` |
| **maskBuf** | `2 × rChunkAlign × sizeof(uint8_t)` |
| **floatMaskBuf** | `2 × rChunkAlign × sizeof(T)` |
| **xFilteredBuf** | `2 × rChunkAlign × sizeof(T)` |
| **resultBuf** | `2 × 32` |
| **reduceTmpBuf** | `ComputeReduceBufSize(rChunkAlign)` |

---

### 3.3 模板三：ARA 全载模式

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | A0>1 且 R ≤ R_max |
| **适用场景** | 多维归约（非最后一维），数据量适中 |

#### 3.3.2 ARA 模式特征

| 特征 | 说明 |
|------|------|
| **Shape 抽象** | (A1, R, A0) |
| **数据连续性** | 每列 R 个元素不连续（间隔 A0） |
| **Reduce 结果** | 向量（A0 个值） |
| **对齐要求** | A0 必须 32 字节对齐 |

#### 3.3.3 Kernel 实现要点

```cpp
template<typename D_T_X>
void ProcessARAFullLoad()
{
    // 1. 计算对齐后的 A0
    uint32_t alignedA0 = ((A0 * sizeof(D_T_X) + 31) / 32) * 32 / sizeof(D_T_X);
    
    // 2. 逐 tile 处理
    for (uint32_t tile = 0; tile < tilesThisCore; tile++) {
        // 3. 加载 tile (R × alignedA0)
        DataCopyPad(xLocal, xGm[tileOffset], 
                   {R, A0 * sizeof(D_T_X), (A0 - A0) * sizeof(D_T_X), 0, 0},
                   {false, 0, 0, 0});
        
        // 4. NaN 检测 + 过滤（使用 Compare + Select）
        NanFilter(xFiltered, xLocal, nanMask, R * alignedA0);
        
        // 5. Reduce（RA Pattern，沿行方向）
        uint32_t srcShape[] = {R, alignedA0};
        ReduceSum<D_T_X, AscendC::Pattern::Reduce::RA>(
            resultLocal, xFiltered, tmpLocal, srcShape, true);
        
        // 6. 写出结果（A0 个值）
        DataCopyPad(yGm[tileOffset], resultLocal, 
                   {1, A0 * sizeof(D_T_X), 0, 0, 0});
    }
}
```

#### 3.3.4 Buffer 规划

| Buffer | 大小计算 | 说明 |
|--------|---------|------|
| **inQueueX** | `2 × R × alignedA0 × sizeof(T)` | Double Buffer，2D tile |
| **maskBuf** | `2 × R × alignedA0 × sizeof(uint8_t)` | NaN 检测结果（Compare 输出） |
| **xFilteredBuf** | `2 × R × alignedA0 × sizeof(T)` | 过滤后数据（Select 输出） |
| **resultBuf** | `2 × alignedA0 × sizeof(T)` | Reduce 结果（A0 个值） |
| **reduceTmpBuf** | `ComputeReduceBufSize(R × alignedA0)` | Reduce 临时 buffer |

**全载判定条件**：

```cpp
// UB 容量检查（优化后：移除 floatMaskBuf）
uint32_t ubRequired = 2 * R * alignedA0 * sizeof(T) * 3   // 3 个 2D buffer (xLocal, xFiltered, result)
                    + 2 * R * alignedA0 * sizeof(uint8_t) // mask buffer
                    + reduceTmpSize;
                    
bool isFullLoad = (ubRequired <= 192 * 1024) && (R <= R_max);
```

---

### 3.4 模板四：ARA 分载模式（Row-Split）

#### 3.4.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | A0>1 且 R > R_max |
| **适用场景** | 多维归约，大规模数据 |

#### 3.4.2 分载策略

**切分方向**：沿行方向（R 维度）切分，每个 tile 处理 (R_chunk × A0) 的数据块

```
原始 tile: (R, A0)
    ↓
切分为多个子 tile: (R_chunk, A0)
    ↓
逐子 tile 处理:
  - sub-tile 0: x[0:R_chunk, :] → sum_0 (A0 个值)
  - sub-tile 1: x[R_chunk:2×R_chunk, :] → sum_1
  - ...
    ↓
累加结果: sum = sum_0 + sum_1 + ... (element-wise)
```

#### 3.4.3 Kernel 实现要点

```cpp
template<typename D_T_X>
void ProcessARASplit()
{
    // 1. 计算子 tile 的 R 大小
    uint32_t rChunkSize = ComputeARAChunkSize();
    uint32_t numChunks = (R + rChunkSize - 1) / rChunkSize;
    
    // 2. 逐 tile 处理
    for (uint32_t tile = 0; tile < tilesThisCore; tile++) {
        // 初始化累加 buffer
        Duplicate(accumResult, (D_T_X)0, alignedA0);
        
        // 3. 逐子 tile 处理
        for (uint32_t chunk = 0; chunk < numChunks; chunk++) {
            uint32_t rStart = chunk * rChunkSize;
            uint32_t rLength = min(rChunkSize, R - rStart);
            
            // 加载子 tile
            DataCopyPad(xLocal, xGm[tileOffset + rStart * A0], ...);
            
            // NaN 检测 + 过滤（使用 Compare + Select）
            NanFilter(xFiltered, xLocal, nanMask, rLength * alignedA0);
            
            // 子 tile 内归约
            uint32_t srcShape[] = {rLength, alignedA0};
            ReduceSum<D_T_X, AscendC::Pattern::Reduce::RA>(
                chunkResult, xFiltered, tmpLocal, srcShape, true);
            
            // 累加
            Add(accumResult, accumResult, chunkResult, alignedA0);
        }
        
        // 4. 写出结果
        DataCopyPad(yGm[tileOffset], accumResult, ...);
    }
}
```

---

## 4. Kernel 模板选择

### 4.1 模板级别判定

根据算子特征，ReduceSumWithoutNone 属于 **Level 2 - 归约类算子**：

| 算子特征 | Level 2 归约类特征 | ReduceSumWithoutNone |
|---------|-------------------|---------------------|
| 归约操作 | ✓ | ✓ |
| 需考虑归约轴 | ✓ | ✓ |
| AR/ARA 模板 | ✓ | ✓ |
| 全载/分载分支 | ✓ | ✓ |
| 额外计算 | - | NaN 检测 + 掩码过滤 |

### 4.2 推荐模板及理由

**推荐模板**: **Level 2 归约类模板（4 分支）**

**理由**:

1. **符合归约类算子特征**：
   - 需要沿指定轴归约
   - 需要支持 AR/ARA 两种模板
   - 需要处理全载/分载两种模式

2. **特殊处理**：
   - 在标准归约流程前增加 NaN 检测和掩码过滤
   - 需要额外的 buffer 用于掩码操作
   - 精度要求使用 FP32 中间计算

3. **复用现有设计**：
   - 参考 ops-math/math/reduce_sum 的 Tiling 策略
   - 参考 ops-math/math/is_nan 的 NaN 检测实现
   - 遵循 Reduce 类算子设计方法论

---

## 5. 性能优化

### 5.1 并行策略

**多核切分**：

| 模式 | 切分维度 | 负载均衡策略 |
|------|---------|------------|
| **AR 模式** | 按 A1（行）切分 | `rowsPerCore = (A1 + blockDim - 1) / blockDim` |
| **ARA 模式** | 按 A1 × A0Outer 切分 | `tilesPerCore = (totalTiles + blockDim - 1) / blockDim` |

**向量化计算**：

- 使用 `Compare` + `Select` 向量化 API 批量检测并过滤 NaN
- 使用 `ReduceSum` 高阶 API 进行归约

### 5.2 流水线设计

**Double Buffer 模式 (depth=2)**：

```
Tile N:   CopyIn → Compute → CopyOut
Tile N+1:          CopyIn → Compute → CopyOut
Tile N+2:                   CopyIn → Compute → CopyOut
```

**流水线阶段**：

1. **CopyIn**: GM → UB (DataCopyPad)
2. **Compute**: 
   - Compare (NaN 检测: x == x ?)
   - Select (NaN 过滤: mask ? x : 0)
   - ReduceSum (归约)
3. **CopyOut**: UB → GM (DataCopyPad)

**Buffer 复用**：

```
生命周期分析：
  - xLocal: CopyIn → Compute
  - mask: Compute (Compare → Select)
  - xFiltered: Compute (Select → ReduceSum)
  - result: Compute (ReduceSum) → CopyOut

优化：使用 Select 直接输出到 xFiltered，无需额外 floatMask buffer
```

### 5.3 混合精度优化

**FP16/BF16 场景优化**：

```cpp
// 使用 FP32 中间计算保证精度
using ComputeType = typename std::conditional<
    std::is_same_v<D_T_X, half> || std::is_same_v<D_T_X, bfloat16_t>,
    float, D_T_X>::type;

// 输入转换: FP16 → FP32
Cast<ComputeType, D_T_X>(xFp32, xLocal, rLength);

// NaN 检测 + 过滤（在 FP32 上进行，使用 Compare + Select）
NanFilter<ComputeType>(xFiltered, xFp32, nanMask, rLength);

// 归约（FP32 计算）
ReduceSum<ComputeType>(resultFp32, xFiltered, tmpBuf, rLength);

// 输出转换: FP32 → FP16
Cast<D_T_X, ComputeType>(resultLocal, resultFp32, 1);
```

**精度保证**：

| 数据类型 | 中间计算类型 | 精度要求 |
|---------|------------|---------|
| FP16 | FP32 | 相对误差 ≤ 1e-3 |
| BF16 | FP32 | 相对误差 ≤ 1e-3 |
| FP32 | FP32 | 相对误差 ≤ 1e-4 |

---

## 6. 构建命令

### 6.1 编译算子

```bash
# 进入算子仓根目录
cd ops-math

# 编译单个算子
bash build.sh --ops=reduce_sum_without_none --soc=Ascend910B -j8

# 编译并运行 UT
bash build.sh -u --ops=reduce_sum_without_none
```

### 6.2 编译选项

| 参数 | 说明 |
|------|------|
| `--ops=reduce_sum_without_none` | 指定算子名称 |
| `--soc=Ascend910B` | 目标芯片型号 |
| `-j8` | 编译线程数 |
| `-u` | 编译并执行 UT |
| `--noexec` | 仅编译 UT，不执行 |

---

## 7. 风险评估

### 7.1 API 风险

| 风险项　　　　　　　　　　　　　　 | 风险等级 | 缓解措施　　　　　　　　　　　　　　　　　　　　　　　　　|
| ------------------------------------| ----------| -----------------------------------------------------------|
| **Compare/Select API 兼容性**　　　 | 低　　　 | 已验证 Ascend910B (arch32) 支持 Compare/Select API　　　　 |
| **ReduceSum Pattern API 对齐要求** | 中　　　 | 使用 DataCopyPad 处理非对齐数据；AR 全载使用 Level 2 接口 |
| **Buffer 溢出**　　　　　　　　　　| 中　　　 | 严格的 UB 容量验证；分载模式动态计算 chunk 大小　　　　　 |

### 7.2 精度风险

| 风险项 | 风险等级 | 缓解措施 |
|-------|---------|---------|
| **FP16 累加精度不足** | 高 | 使用 FP32 中间计算，最后转换回 FP16 |
| **NaN 检测遗漏** | 中 | 使用 Compare(x, x, EQ) 检测，覆盖所有 NaN 类型（IEEE 754 标准） |
| **数值溢出** | 中 | 大量元素累加时使用 FP32；分块累加减少单次累加元素数 |

### 7.3 性能风险

| 风险项 | 风险等级 | 缓解措施 |
|-------|---------|---------|
| **额外 NaN 检测开销** | 低 | 向量化 Compare/Select API；直接过滤无需额外掩码 buffer |
| **多 buffer 占用 UB** | 中 | 生命周期分析 + buffer 复用；动态计算 chunk 大小 |
| **分载模式性能下降** | 低 | Double Buffer 优化；合理的 chunk 大小计算 |

### 7.4 应对措施

1. **充分的单元测试**：
   - 覆盖所有 NaN 场景（qNaN, sNaN, ±NaN, 全 NaN）
   - 边界条件测试（R 边界、非对齐 A0、小 A0）
   - 精度达标测试（FP16 ≤ 1e-3, FP32 ≤ 1e-4）

2. **严格的 UB 容量验证**：
   - 编译期静态断言（constexpr）
   - 运行时动态检查
   - 分载模式自动降级

3. **参考现有实现**：
   - 参考 ops-math/math/reduce_sum 的成熟实现
   - 参考 ops-math/math/is_nan 的 NaN 检测逻辑
   - 遵循 Reduce 类算子设计方法论

---

## 8. 交付件清单

| 模块　　　　　| 文件　　　　　　　　　　　　　　　　　　　　　　　　| 必需 | 说明　　　　　　　　|
| ---------------| -----------------------------------------------------| ------| ---------------------|
| **算子定义**　| `op_host/reduce_sum_without_none_def.cpp`　　　　　 | ✅　　| 算子原型注册　　　　|
| **Tiling**　　| `op_host/arch32/reduce_sum_without_none_tiling.cpp` | ✅　　| Tiling 切分逻辑　　 |
| **Tiling**　　| `op_host/reduce_sum_without_none_tiling.h`　　　　　| ✅　　| Tiling 数据结构定义 |
| **Tiling**　　| `op_kernel/reduce_sum_without_none_tiling_key.h`　　| ✅　　| TilingKey 定义　　　|
| **Tiling**　　| `op_kernel/reduce_sum_without_none_tiling_data.h`　 | ✅　　| TilingData 结构体　 |
| **Kernel**　　| `op_kernel/arch32/reduce_sum_without_none.cpp`　　　| ✅　　| Kernel 入口函数　　 |
| **Kernel**　　| `op_kernel/arch32/reduce_sum_without_none.h`　　　　| ✅　　| Kernel 类实现　　　 |
| **ACLNN接口** | `op_api/aclnn_reduce_sum_without_none.h`　　　　　　| ✅　　| ACLNN 接口声明　　　|
| **ACLNN接口** | `op_api/aclnn_reduce_sum_without_none.cpp`　　　　　| ✅　　| ACLNN 接口实现　　　|
| **L0算子**　　| `op_api/reduce_sum_without_none.h`　　　　　　　　　| ✅　　| L0 算子接口　　　　 |
| **L0算子**　　| `op_api/reduce_sum_without_none.cpp`　　　　　　　　| ✅　　| L0 算子实现　　　　 |
| **Shape推导** | `op_host/reduce_sum_without_none_infershape.cpp`　　| ✅　　| Shape 推导　　　　　|
| **构建**　　　| `CMakeLists.txt`　　　　　　　　　　　　　　　　　　| ✅　　| 构建配置　　　　　　|
| **测试**　　　| `tests/ut/`　　　　　　　　　　　　　　　　　　　　 | ✅　　| 单元测试　　　　　　|
| **测试**　　　| `tests/st/aclnn/`　　　　　　　　　　　　　　　　　 | ✅　　| 集成测试　　　　　　|
| **示例**　　　| `examples/test_aclnn_reduce_sum_without_none.cpp`　 | ✅　　| 调用示例　　　　　　|

---

## 9. 关键设计决策

### 9.1 已确认设计决策

| 决策项　　　　　 | 决策内容　　　　　　　　　　　　　　　| 理由　　　　　　　　　　　　　　　　　|
| ------------------| ---------------------------------------| ---------------------------------------|
| **性能指标**　　 | 无硬性性能指标要求　　　　　　　　　　| 按照常规优化标准执行即可　　　　　　　|
| **空 axes 支持** | 支持空 axes，对所有轴做归约　　　　　 | 参考 torch.nansum 实现　　　　　　　　|
| **累加精度策略** | 不使用 Kahan 累加，采用 FP32 中间计算 | FP32 中间计算足够保证精度，避免复杂度 |
| **输入维度范围** | 仅支持 1D ~ 3D　　　　　　　　　　　　| 简化实现范围，覆盖常见场景　　　　　　|
| **精度要求**　　 | FP16/BF16 ≤ 1e-3，FP32 ≤ 1e-4　　　　 | 参考 ops-math 精度标准　　　　　　　　|

### 9.2 技术选型

| 选型项　　　　　 | 选择　　　　　　　　　　　　　　　　　　　　　　　　　　　　 | 理由　　　　　　　　　　　　　　　|
| ------------------| --------------------------------------------------------------| -----------------------------------|
| **NaN 检测 API** | `Compare(x, x, EQ)` + `Select(mask, x, 0)`　　　　　　　　　　| IEEE 754 标准，NaN != NaN 特性　　 |
| **归约 API**　　 | `AscendC::ReduceSum<T>` (Level 2) 或 `ReduceSum<T, Pattern>` | AR 全载用 Level 2，ARA 用 Pattern |
| **数据搬运 API** | `AscendC::DataCopyPad`　　　　　　　　　　　　　　　　　　　 | 自动处理非对齐场景　　　　　　　　|
| **混合精度策略** | FP16/BF16 → FP32 计算 → FP16/BF16　　　　　　　　　　　　　　| 保证累加精度　　　　　　　　　　　|

---

## 10. 参考资料

### 10.1 设计参考

- [Reduce 类算子快速参考](../../.opencode/skills/ascendc-operator-kernel-design/references/reduction-ops-guide.md)
- [Reduce 类算子开发方法论](../../.opencode/skills/ascendc-operator-kernel-design/references/reduction-ops-methodology.md)
- [AR 全载分支实现](../../.opencode/skills/ascendc-operator-kernel-design/references/reduction-ops-ar-fullload.md)

### 10.2 API 参考

- [Ascend C API 最佳实践 - 归约操作](../../.opencode/skills/ascendc-api-best-practices/references/api-reduce.md)
- [Ascend C API 最佳实践 - 算术运算](../../.opencode/skills/ascendc-api-best-practices/references/api-arithmetic.md)

### 10.3 现有实现

- ops-math/math/reduce_sum/ - 标准 ReduceSum 实现
- ops-math/math/is_nan/ - IsNan 算子实现（使用 Compare + Select DAG）
- /mnt/workspace/gitCode/cann/reduce_sum_without_none/op_kernel/arch32/nan_filter.h - NaN 过滤实现参考

### 10.4 对标文档

- [PyTorch torch.nansum 官方文档](https://pytorch.org/docs/stable/generated/torch.nansum.html)
