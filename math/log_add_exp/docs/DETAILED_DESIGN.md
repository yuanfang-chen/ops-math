# LogAddExp 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-18 | CANNBot |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | LogAddExp |
| 算子类别 | 逐元素二元运算 (Broadcast Elementwise) |
| 支持数据类型 | fp32, fp16, bf16 |
| **目标芯片** | Ascend910B |
| **目标架构** | arch32 |

### 1.2 算子功能

计算两个输入 tensor 的 log-add-exp 值，即 `ln(e^x + e^y)`。支持广播，两个输入 tensor 的 shape 满足 NumPy 广播规则。该算子在统计学和概率计算中用于对以对数形式存储的概率进行加法运算，提供数值稳定的实现。

### 1.3 数学公式

原始定义：

```
logaddexp(x, y) = ln(e^x + e^y)
```

数值稳定等价公式（实际实现采用）：

```
logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
```

推导过程：

```
ln(e^x + e^y)
= ln(e^max(x,y) * (e^(x - max(x,y)) + e^(y - max(x,y))))
= max(x,y) + ln(e^(x - max(x,y)) + e^(y - max(x,y)))
= max(x,y) + ln(1 + e^(-|x - y|))
```

该变换保证指数 `-|x-y|` 始终 <= 0，避免上溢出。

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导（含广播推导） | `log_add_exp_def.cpp`, `arch32/log_add_exp_tiling.cpp`, `log_add_exp_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 上执行 LogAddExp 计算逻辑 | `log_add_exp_arch32.cpp`, `arch32/log_add_exp.h`, `arch32/log_add_exp_tiling_data.h`, `arch32/log_add_exp_tiling_key.h` |

**模块依赖**：

```
op_api (ACLNN接口层, 框架自动生成)
├── aclnnLogAddExpGetWorkspaceSize() ──> op_host (Tiling + InferShape)
└── aclnnLogAddExp() ──> op_kernel (Kernel执行)
```

### 2.2 开发视图

```
log_add_exp/
├── CMakeLists.txt                  # 构建配置
├── README.md                       # 算子说明
├── docs/                           # 文档
│   ├── REQUIREMENT_ANALYSIS.md     # 需求分析文档
│   └── DETAILED_DESIGN.md          # 详细设计文档（本文档）
├── op_host/                        # Host侧实现
│   ├── CMakeLists.txt
│   ├── log_add_exp_def.cpp         # 算子原型注册
│   ├── log_add_exp_infershape.cpp  # Shape推导（含广播shape推导）
│   └── arch32/                     # Ascend910B (DAV_2201)
│       └── log_add_exp_tiling.cpp  # Tiling实现
├── op_kernel/                      # Kernel侧实现
│   ├── CMakeLists.txt
│   ├── log_add_exp_arch32.cpp      # Kernel入口（arch32）
│   └── arch32/                     # Ascend910B 实现
│       ├── log_add_exp.h           # Kernel类定义
│       ├── log_add_exp_tiling_data.h # TilingData结构体
│       └── log_add_exp_tiling_key.h  # TilingKey定义
└── tests/                          # 测试代码
    ├── ut/                         # 单元测试
    │   ├── common/
    │   └── op_host/
    └── st/                         # 系统测试
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  |
  | DataCopyPad (GM -> UB): 搬入广播后的 x, y 数据块
  v
UB (Unified Buffer)
  |
  | [可选] Cast fp16/bf16 -> fp32
  | Sub -> Abs -> Muls(-1) -> Exp -> Adds(1.0) -> Ln -> Max -> Add
  | [可选] Cast fp32 -> fp16/bf16
  |
  v
UB (Unified Buffer)
  |
  | DataCopyPad (UB -> GM): 搬出结果
  v
GM (Global Memory)
```

**执行流程**：

```
aclnnLogAddExpGetWorkspaceSize()
     |
     |-- op_host/log_add_exp_def.cpp: 获取算子定义
     |-- op_host/log_add_exp_infershape.cpp: 广播shape推导
     |-- op_host/arch32/log_add_exp_tiling.cpp: 计算Tiling参数
     |      |-- 广播展开: 计算输出shape, 总元素数
     |      |-- 多核切分: 按输出元素数均分到多个核
     |      |-- UB切分: 根据UB容量确定单次处理的数据量
     |      |-- 设置TilingKey: 根据dtype选择分支
     |
     v
aclnnLogAddExp()
     |
     |-- 加载 Kernel 二进制
     |-- 传递 TilingData 到 Device
     |
     v
NPU Device 执行 (每个 AI Core)
     |-- 读取 TilingData
     |-- 循环处理 tile:
     |     |-- CopyIn: GM -> UB (搬入x, y数据块)
     |     |-- Compute: LogAddExp计算（7步向量运算）
     |     |-- CopyOut: UB -> GM (搬出结果)
     |-- 完成
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 aclnnLogAddExp 接口直接调用 |

**典型使用流程**：

```
ACLNN调用: aclnnLogAddExpGetWorkspaceSize() -> 分配workspace -> aclnnLogAddExp()执行Kernel
```

---

## 3. 实现方案

### 3.1 广播处理策略

LogAddExp 是一个二元运算且支持广播，广播处理是核心设计要点。

**策略选择**：在 Host 侧 Tiling 阶段完成广播分析，将广播信息传递给 Kernel 侧，Kernel 侧根据广播信息计算每个元素对应的 x、y 源地址偏移。

**具体方案**：

1. **Host 侧（Tiling 阶段）**：
   - 根据输入 x、y 的 shape，按 NumPy 广播规则推导输出 shape
   - 计算输出 tensor 的总元素数 `totalLength`
   - 将 x、y 的原始 shape 和 stride 信息写入 TilingData
   - Kernel 按输出元素的线性索引，结合 stride 反算出 x、y 的源索引

2. **Kernel 侧**：
   - 对于非广播场景（x、y shape 完全相同）：直接逐元素处理，无需额外索引计算
   - 对于广播场景：每个输出元素根据 TilingData 中的 stride 信息，计算对应的 x、y 源地址偏移

**简化处理**：当 x 和 y 的 shape 相同时（无广播），走简化路径，避免额外的索引计算开销。

### 3.2 模板划分总览

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| schMode | UINT | {0, 1, 2} | 调度模式：0=fp32, 1=fp16, 2=bf16 |

**模板划分表**：

| 模板 | TilingKey | 触发条件 | 模板参数 | 适用场景 |
|-----|-----------|---------|---------|---------|
| 模板零 | TILING_KEY_FP32 (0) | dtype == float32 | `schMode=0` | fp32 原生精度计算 |
| 模板一 | TILING_KEY_FP16 (1) | dtype == float16 | `schMode=1` | fp16 输入，内部提升到 fp32 计算 |
| 模板二 | TILING_KEY_BF16 (2) | dtype == bfloat16 | `schMode=2` | bf16 输入，内部提升到 fp32 计算 |

**说明**：三种模板的核心计算逻辑一致（均在 fp32 精度下执行），差异仅在于输入输出的数据搬运和类型转换。

### 3.3 TilingData 结构体

**文件位置**：`op_kernel/arch32/log_add_exp_tiling_data.h`

```cpp
struct LogAddExpTilingData {
    int64_t totalLength = 0;    // 输出tensor总元素数（广播后）
    int64_t blockFactor = 0;    // 每个核处理的元素数量
    int64_t ubFactor = 0;       // 每次UB循环处理的元素数量
    int64_t needBroadcast = 0;  // 是否需要广播（0=不需要, 1=需要）
    int64_t dimNum = 0;         // 维度数量（广播时使用）
    int64_t xShape[8] = {0};    // x的shape（右对齐，广播维度补1）
    int64_t yShape[8] = {0};    // y的shape（右对齐，广播维度补1）
    int64_t outShape[8] = {0};  // 输出shape（广播后）
    int64_t xStrides[8] = {0};  // x的stride（广播维度stride=0）
    int64_t yStrides[8] = {0};  // y的stride（广播维度stride=0）
    int64_t outStrides[8] = {0}; // 输出的stride
};
```

**字段说明**：

| 字段 | 用途 | 非广播场景 | 广播场景 |
|-----|------|-----------|---------|
| totalLength | 输出总元素数 | x.size() | broadcast(x,y).size() |
| blockFactor | 每核处理元素数 | CeilDiv(total, coreNum) | CeilDiv(total, coreNum) |
| ubFactor | 单次UB处理量 | 按UB容量计算 | 按UB容量计算 |
| needBroadcast | 广播标志 | 0 | 1 |
| xStrides | x的stride | 正常stride | 广播维度stride=0 |
| yStrides | y的stride | 正常stride | 广播维度stride=0 |

### 3.4 TilingKey 定义

**文件位置**：`op_kernel/arch32/log_add_exp_tiling_key.h`

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

#define LOG_ADD_EXP_TPL_SCH_MODE_FP32 0
#define LOG_ADD_EXP_TPL_SCH_MODE_FP16 1
#define LOG_ADD_EXP_TPL_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(
    LogAddExp,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                          LOG_ADD_EXP_TPL_SCH_MODE_FP32,
                          LOG_ADD_EXP_TPL_SCH_MODE_FP16,
                          LOG_ADD_EXP_TPL_SCH_MODE_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         LOG_ADD_EXP_TPL_SCH_MODE_FP32,
                         LOG_ADD_EXP_TPL_SCH_MODE_FP16,
                         LOG_ADD_EXP_TPL_SCH_MODE_BF16)));
```

---

### 3.5 模板零：fp32 原生精度计算

#### 3.5.1 触发条件

```
input.dtype == ge::DT_FLOAT
```

#### 3.5.2 Host 侧 Tiling

**文件**: `op_host/arch32/log_add_exp_tiling.cpp`

```cpp
// 主要逻辑伪代码
static ge::graphStatus LogAddExpTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);

    // 2. 获取输入shape, dtype
    auto shapeX = context->GetInputShape(0)->GetStorageShape();
    auto shapeY = context->GetInputShape(1)->GetStorageShape();
    ge::DataType dataType = context->GetInputDesc(0)->GetDataType();

    // 3. 计算广播后的输出shape和总元素数
    // 按NumPy广播规则：右对齐，每维度要么相等要么其中一个为1
    int64_t totalLength = computeBroadcastShape(shapeX, shapeY, outShape);

    // 4. 判断是否需要广播
    bool needBroadcast = (shapeX != shapeY);

    // 5. 多核切分
    int64_t blockFactor = CeilDiv(totalLength, coreNum);
    int64_t usedCoreNum = CeilDiv(totalLength, blockFactor);

    // 6. UB切分
    // fp32场景：需要 2个输入buffer + 1个输出buffer + 4个临时buffer = 7个buffer
    // 双缓冲：输入2x2 + 输出1x2 + 临时4x1 = 10个buffer占用
    constexpr int64_t BUFFER_NUM_FP32 = 10;
    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t ubFactor = FloorAlign(FloorDiv((ubSize / sizeof(float)), BUFFER_NUM_FP32), ubBlockSize);

    // 7. 填充TilingData
    tiling->totalLength = totalLength;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->needBroadcast = needBroadcast ? 1 : 0;
    // ... 填充shape和stride信息

    // 8. 设置TilingKey和BlockDim
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(LOG_ADD_EXP_TPL_SCH_MODE_FP32));
}
```

#### 3.5.3 Kernel 侧模板实例化

**文件**: `op_kernel/log_add_exp_arch32.cpp`

```cpp
#include "arch32/log_add_exp.h"

enum class LogAddExpTilingKey : uint32_t
{
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void log_add_exp(
    GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogAddExpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogAddExpTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_FP32)) {
        NsLogAddExp::LogAddExp<float, float> op;
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_FP16)) {
        NsLogAddExp::LogAddExp<half, float> op;  // T_IN=half, T_COMPUTE=float
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_BF16)) {
        NsLogAddExp::LogAddExp<bfloat16_t, float> op;  // T_IN=bf16, T_COMPUTE=float
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
}
```

#### 3.5.4 API 映射

LogAddExp 计算 `max(x, y) + ln(1 + e^(-|x - y|))` 分解为以下 Ascend C API 调用：

| 步骤 | 计算 | Ascend C API | 输入 | 输出 | 说明 |
|-----|------|-------------|------|------|------|
| 1 | diff = x - y | `Sub(diff, xLocal, yLocal, count)` | xLocal, yLocal | diffLocal | 计算差值 |
| 2 | abs_diff = \|diff\| | `Abs(absDiff, diff, count)` | diffLocal | absDiffLocal | 取绝对值 |
| 3 | neg_abs = -abs_diff | `Muls(negAbs, absDiff, -1.0f, count)` | absDiffLocal | negAbsLocal | 取负 |
| 4 | exp_val = e^neg_abs | `Exp(expVal, negAbs, count)` | negAbsLocal | expValLocal | 指数运算 |
| 5 | one_plus = 1 + exp_val | `Adds(onePlus, expVal, 1.0f, count)` | expValLocal | onePlusLocal | 加1 |
| 6 | log_val = ln(one_plus) | `Ln(logVal, onePlus, count)` | onePlusLocal | logValLocal | 自然对数 |
| 7 | max_val = max(x, y) | `Max(maxVal, xLocal, yLocal, count)` | xLocal, yLocal | maxValLocal | 取最大值 |
| 8 | result = max_val + log_val | `Add(result, maxVal, logVal, count)` | maxValLocal, logValLocal | resultLocal | 最终结果 |

**注意**：步骤 7 (Max) 与步骤 1-6 无数据依赖，可与步骤 1 并行计算。但由于 Vector 单元为顺序执行，此处按顺序编排。通过 buffer 复用优化，步骤 2-6 可原地计算以减少 buffer 占用。

**buffer 复用优化**：

| 步骤 | 操作 | 可原地计算 | 实际使用 buffer |
|-----|------|-----------|----------------|
| 1 | diff = Sub(x, y) | - | tmpBuf1 |
| 2 | abs = Abs(diff) | 是，覆盖 diff | tmpBuf1 (原地) |
| 3 | neg = Muls(abs, -1) | 是，覆盖 abs | tmpBuf1 (原地) |
| 4 | exp = Exp(neg) | 是，覆盖 neg | tmpBuf1 (原地) |
| 5 | one_plus = Adds(exp, 1.0) | 是，覆盖 exp | tmpBuf1 (原地) |
| 6 | log = Ln(one_plus) | 是，覆盖 one_plus | tmpBuf1 (原地) |
| 7 | max = Max(x, y) | - | tmpBuf2 |
| 8 | result = Add(max, log) | - | outLocal |

经过优化，仅需 2 个临时 buffer（tmpBuf1, tmpBuf2）。

#### 3.5.5 数据流设计

**非广播场景**：

```
CopyIn:
  1. DataCopyPad: GM(x[offset]) -> UB(xLocal)
  2. DataCopyPad: GM(y[offset]) -> UB(yLocal)

Compute (fp32):
  1. Sub:  tmpBuf1 = xLocal - yLocal              // diff
  2. Abs:  tmpBuf1 = |tmpBuf1|                     // |diff|
  3. Muls: tmpBuf1 = tmpBuf1 * (-1.0f)             // -|diff|
  4. Exp:  tmpBuf1 = exp(tmpBuf1)                   // e^(-|diff|)
  5. Adds: tmpBuf1 = tmpBuf1 + 1.0f                 // 1 + e^(-|diff|)
  6. Ln:   tmpBuf1 = ln(tmpBuf1)                    // ln(1 + e^(-|diff|))
  7. Max:  tmpBuf2 = max(xLocal, yLocal)            // max(x, y)
  8. Add:  outLocal = tmpBuf2 + tmpBuf1             // max(x,y) + ln(1+e^(-|x-y|))

CopyOut:
  1. DataCopyPad: UB(outLocal) -> GM(out[offset])
```

**广播场景**：

```
CopyIn (逐元素索引计算):
  对于当前tile中的每个输出元素i (globalIdx = blockOffset + tileOffset + i):
    1. 将globalIdx按outStrides分解为多维索引 (d0, d1, ..., dn)
    2. 用xStrides计算x的偏移: xIdx = sum(di * xStrides[i])
    3. 用yStrides计算y的偏移: yIdx = sum(di * yStrides[i])
    4. 从GM读取x[xIdx], y[yIdx]到UB

Compute: (同非广播场景)

CopyOut: (同非广播场景)
```

**广播场景的简化实现**：对于广播场景，由于每个元素的源索引可能不连续，可采用以下策略：
- 在 Tiling 阶段将广播后的数据展开到 workspace 中，Kernel 按非广播路径处理
- 或在 Kernel 侧逐元素计算索引（适用于广播维度较少的场景）

**推荐方案**：先将 x、y 在 Kernel 侧按广播规则展开到 UB 的临时 buffer 中（利用 stride=0 的维度重复读取），然后按非广播路径执行计算。

#### 3.5.6 内存管理

**fp32 场景（非广播）**：

| 内存区域 | 大小计算 | 用途 | 双缓冲 |
|---------|---------|------|--------|
| **inputQueueX** | `ubFactor * sizeof(float)` | 输入 x 数据 | depth=2 |
| **inputQueueY** | `ubFactor * sizeof(float)` | 输入 y 数据 | depth=2 |
| **outputQueue** | `ubFactor * sizeof(float)` | 输出结果 | depth=2 |
| **tmpBuf1** | `ubFactor * sizeof(float)` | 中间计算 (diff->abs->neg->exp->adds->ln) | depth=1 |
| **tmpBuf2** | `ubFactor * sizeof(float)` | 中间计算 (max) | depth=1 |
| **Workspace** | 0 (非广播) | 无需额外 GM 工作区 | - |

**UB 总使用量**：

```
UB_total = (2 + 2 + 2) * ubFactor * sizeof(float)   // 双缓冲: 输入x*2 + 输入y*2 + 输出*2
         + 2 * ubFactor * sizeof(float)               // 临时buffer: tmpBuf1 + tmpBuf2
         = 8 * ubFactor * sizeof(float)

ubFactor = FloorAlign(ubSize / (8 * sizeof(float)), ubBlockSize)
         = FloorAlign(192KB / 32, ubBlockSize)
         = FloorAlign(6144, ubBlockSize)
```

---

### 3.6 模板一：fp16 内部提升至 fp32 计算

#### 3.6.1 触发条件

```
input.dtype == ge::DT_FLOAT16
```

#### 3.6.2 Host 侧 Tiling

与模板零的 Tiling 逻辑基本相同，差异在于：

```cpp
// fp16场景：需要额外的Cast buffer
// 双缓冲输入(fp16)*2*2 + Cast后fp32 buffer*2 + 计算临时buffer*2 + 双缓冲输出(fp16)*2 = 12个buffer
// 输入fp16占半个fp32大小，所以实际等效：
// 2*2*0.5 + 2 + 2 + 2*0.5 = 2+2+2+1 = 7 个fp32等效buffer
constexpr int64_t BUFFER_NUM_FP16 = 10;  // 保守估计
int64_t ubFactor = FloorAlign(FloorDiv((ubSize / sizeof(float)), BUFFER_NUM_FP16), ubBlockSize);

context->SetTilingKey(GET_TPL_TILING_KEY(LOG_ADD_EXP_TPL_SCH_MODE_FP16));
```

#### 3.6.3 Kernel 侧计算流程

```cpp
// Kernel类模板: LogAddExp<half, float>
// T_IN = half (输入输出类型)
// T_COMPUTE = float (计算类型)

CopyIn:
  DataCopyPad: GM(x_fp16) -> UB(xLocalHalf)
  DataCopyPad: GM(y_fp16) -> UB(yLocalHalf)

Compute:
  Cast<float, half>(xLocalFloat, xLocalHalf, CAST_NONE, count)   // fp16 -> fp32
  Cast<float, half>(yLocalFloat, yLocalHalf, CAST_NONE, count)   // fp16 -> fp32
  // ... 7步fp32计算（同模板零）...
  Cast<half, float>(outLocalHalf, resultFloat, CAST_ROUND, count) // fp32 -> fp16

CopyOut:
  DataCopyPad: UB(outLocalHalf) -> GM(out_fp16)
```

#### 3.6.4 API 映射

| 步骤 | 计算 | Ascend C API | 说明 |
|-----|------|-------------|------|
| 0a | x_fp32 = Cast(x_fp16) | `Cast<float, half>(..., CAST_NONE, count)` | fp16 -> fp32 |
| 0b | y_fp32 = Cast(y_fp16) | `Cast<float, half>(..., CAST_NONE, count)` | fp16 -> fp32 |
| 1-8 | 同模板零 | 同模板零 | fp32 精度计算 |
| 9 | out_fp16 = Cast(result) | `Cast<half, float>(..., CAST_ROUND, count)` | fp32 -> fp16 |

#### 3.6.5 内存管理

| 内存区域 | 大小计算 | 用途 |
|---------|---------|------|
| **inputQueueX** | `ubFactor * sizeof(half)` | 输入 x (fp16) |
| **inputQueueY** | `ubFactor * sizeof(half)` | 输入 y (fp16) |
| **outputQueue** | `ubFactor * sizeof(half)` | 输出 (fp16) |
| **castBufX** | `ubFactor * sizeof(float)` | x Cast 后的 fp32 数据 |
| **castBufY** | `ubFactor * sizeof(float)` | y Cast 后的 fp32 数据 |
| **tmpBuf1** | `ubFactor * sizeof(float)` | 中间计算 |
| **tmpBuf2** | `ubFactor * sizeof(float)` | 中间计算 |

---

### 3.7 模板二：bf16 内部提升至 fp32 计算

#### 3.7.1 触发条件

```
input.dtype == ge::DT_BF16
```

#### 3.7.2 计算流程

与模板一（fp16）完全一致，仅将 `half` 替换为 `bfloat16_t`：

```cpp
Cast<float, bfloat16_t>(xFloat, xBf16, CAST_NONE, count)    // bf16 -> fp32
// ... fp32 计算 ...
Cast<bfloat16_t, float>(outBf16, result, CAST_ROUND, count)  // fp32 -> bf16
```

#### 3.7.3 内存管理

与模板一相同，`sizeof(bfloat16_t) == sizeof(half) == 2`，buffer 大小计算一致。

---

## 4. 性能优化

### 4.1 并行策略

**多核切分**：

```
输出tensor总元素数 = totalLength
每核处理元素数 = CeilDiv(totalLength, coreNum)
实际使用核数 = CeilDiv(totalLength, blockFactor)
```

- 使用 `GetCoreNumAiv()` 动态获取可用核数，不写死核数
- 每个核处理连续的输出元素段，减少跨核通信
- 最后一个核处理剩余元素（可能小于 blockFactor）

**负载均衡**：

- 按输出元素总数均分到各核
- 尾核处理 `totalLength % blockFactor` 个元素
- 当 `totalLength < coreNum` 时，实际使用核数 = totalLength

### 4.2 流水线设计

**双缓冲（Double Buffer）**：

- 输入队列（inputQueueX, inputQueueY）和输出队列（outputQueue）使用 depth=2 双缓冲
- 当 Compute 处理第 i 个 tile 时，CopyIn 可预取第 i+1 个 tile 的数据
- 当 CopyOut 写回第 i 个 tile 时，Compute 可处理第 i+1 个 tile

**执行时序**：

```
核函数入口 -> Init -> Process (循环)
                        |
                        +-- Tile 0: CopyIn -> Compute -> CopyOut
                        +-- Tile 1: CopyIn -> Compute -> CopyOut
                        +-- ...
                        +-- Tile N: CopyIn -> Compute -> CopyOut
```

### 4.3 计算优化

**原地计算（In-place）**：

步骤 2-6 使用原地计算，减少 buffer 占用：
```
tmpBuf1 = Sub(x, y)
tmpBuf1 = Abs(tmpBuf1)       // 原地
tmpBuf1 = Muls(tmpBuf1, -1)  // 原地
tmpBuf1 = Exp(tmpBuf1)       // 原地
tmpBuf1 = Adds(tmpBuf1, 1.0) // 原地
tmpBuf1 = Ln(tmpBuf1)        // 原地
```

**标量操作优化**：

- 使用 `Muls(src, -1.0f, count)` 替代 `Neg`（若 Neg 不可用）
- 使用 `Adds(src, 1.0f, count)` 实现加 1 操作，避免分配广播 buffer

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| Ln API 对 0 或负数输入 | 低 | `1 + e^(-|x-y|)` 始终 > 1，ln 输入安全 |
| Exp API 溢出 | 低 | 指数 `-|x-y|` 始终 <= 0，Exp 结果在 (0, 1]，不会溢出 |
| Cast bf16 支持 | 低 | Ascend910B (DAV_2201) 支持 bf16 的 Cast 操作 |

### 5.2 精度风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| fp16 中间计算精度 | 中 | 已通过提升至 fp32 中间计算规避 |
| bf16 中间计算精度 | 中 | 已通过提升至 fp32 中间计算规避 |
| 特殊值处理 (inf/nan) | 低 | 数值稳定公式天然处理大部分特殊值场景 |
| Ln 精度 | 低 | ln(1+x) 在 x 接近 0 时可能有精度损失，但对于 LogAddExp 场景影响有限 |

### 5.3 应对措施

| 风险 | 应对措施 |
|-----|---------|
| fp16/bf16 精度 | 内部提升至 fp32 计算，输出时使用 CAST_ROUND 模式 |
| 特殊值 inf | `max(inf, y) + ln(1+e^(-|inf-y|))` = `inf + ln(1+0)` = `inf`，正确 |
| 特殊值 -inf | `max(-inf, -inf) + ln(1+e^0)` = `-inf + ln(2)`，需验证 Ascend C 对 -inf+有限值 的处理 |
| 特殊值 nan | Ascend C 的 Max/Sub/Exp/Ln/Add 对 nan 的传播行为需验证 |
| 广播性能 | 广播场景下逐元素索引计算增加开销，可通过预展开到 workspace 优化 |

---

## 6. 交付件清单

**必需**：

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| 算子定义 | `op_host/log_add_exp_def.cpp` | 算子原型注册（输入x、y，输出out，支持fp32/fp16/bf16） |
| InferShape | `op_host/log_add_exp_infershape.cpp` | 广播 shape 推导 |
| Tiling (arch32) | `op_host/arch32/log_add_exp_tiling.cpp` | Tiling 实现（含广播分析） |
| TilingData | `op_kernel/arch32/log_add_exp_tiling_data.h` | TilingData 结构体定义 |
| TilingKey | `op_kernel/arch32/log_add_exp_tiling_key.h` | TilingKey 模板参数定义 |
| Kernel 入口 | `op_kernel/log_add_exp_arch32.cpp` | Kernel 入口函数 |
| Kernel 实现 | `op_kernel/arch32/log_add_exp.h` | Kernel 类定义和实现 |
| CMakeLists | `CMakeLists.txt` | 构建配置 |
| Host CMake | `op_host/CMakeLists.txt` | Host 侧构建配置 |
| Kernel CMake | `op_kernel/CMakeLists.txt` | Kernel 侧构建配置 |
| UT 测试 | `tests/ut/op_host/test_log_add_exp_tiling.cpp` | Tiling UT |
| UT 测试 | `tests/ut/op_host/test_log_add_exp_infershape.cpp` | InferShape UT |
| ST 测试 | `tests/st/test_aclnn_log_add_exp.cpp` | 系统测试 |
| ST CMake | `tests/st/CMakeLists.txt` | ST 构建配置 |
| ST 脚本 | `tests/st/run.sh` | ST 运行脚本 |

**可选**：

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| op_api | 框架自动生成 | ACLNN 接口层 |
| op_graph | 暂不支持 | 图模式适配（本版本不支持） |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| **迭代一** | 骨架搭建 | 单TilingKey(fp32) + 非广播路径 + 预埋fp16/bf16和广播骨架 | 核心路径用例：fp32非广播Tiling/InferShape | L0标准用例：基础shape(如[2,3], [4,5,6]) + fp32 |
| **迭代二** | 策略完善 | 多TilingKey(fp32+fp16+bf16) + 非广播路径完整实现 | Tiling分支覆盖：3种dtype的TilingKey选择 | 多shape用例：不同维度shape + fp32 |
| **迭代三** | 规格完整 | 全dtype(fp32+fp16+bf16) + 广播路径 + 边界处理(空tensor, 特殊值) | 全覆盖用例：广播/非广播 + 全dtype + 边界 | 全dtype + 边界shape + 广播用例(如[3,1]+[1,4]) |

**迭代一详细说明**：
- 算子定义：完整定义 x, y, out 参数，配置 ascend910b
- Tiling：仅实现 fp32 + 非广播路径（x, y shape 相同）
- Kernel：实现完整的 fp32 计算流程（8步向量运算）
- 预埋：fp16/bf16 的 TilingKey 定义和 Kernel 分支框架，广播相关的 TilingData 字段

**迭代二详细说明**：
- Tiling：新增 fp16、bf16 的 TilingKey 选择和 UB 切分计算
- Kernel：新增 fp16/bf16 的 Cast + fp32 计算路径
- 仍为非广播路径

**迭代三详细说明**：
- Tiling：新增广播分析逻辑（shape 推导、stride 计算）
- Kernel：新增广播路径的索引计算和数据搬运
- InferShape：完善广播 shape 推导
- 边界处理：空 tensor 返回空、特殊值(inf/nan)验证

---

## 8. 需求追溯

| 需求项 | 需求文档章节 | 设计文档章节 | 实现方式 |
|-------|-------------|------------|---------|
| 数值稳定公式 | 1. 需求背景 | 1.3 数学公式, 3.5.4 API映射 | 使用 max(x,y)+ln(1+e^(-\|x-y\|)) 分解为8步向量运算 |
| fp32/fp16/bf16 支持 | 4.3 数据类型支持 | 3.2 模板划分, 3.5-3.7 | 3个TilingKey分支, fp16/bf16内部提升到fp32 |
| 广播支持 | 4.2 输入输出规格, 5.3 约束 | 3.1 广播处理策略, 3.3 TilingData | TilingData传递stride信息, Kernel侧索引计算 |
| 精度要求 | 4.4 精度要求 | 3.6 fp16模板, 3.7 bf16模板 | 内部提升至fp32计算, Cast使用CAST_ROUND |
| Ascend910B arch32 | 2. 运行环境 | 1.1 基本信息, 2.2 开发视图 | arch32目录隔离, ascend910b配置 |
| ACLNN 调用 | 3. 调用方式, 5. API定义 | 2.1 逻辑视图, 2.4 用户视图 | 框架自动生成 aclnn 接口 |
| 32字节对齐 | 8.2 资源约束 | 3.5.2 Host侧Tiling | FloorAlign对齐ubFactor |
| 动态核数 | 8.2 资源约束 | 4.1 并行策略 | GetCoreNumAiv() 动态获取 |
| 特殊值处理 | 5.3 约束与限制 | 5.2 精度风险, 5.3 应对措施 | 数值稳定公式天然处理, 需验证nan传播 |
| 不使用ATVOSS | 8.4 特殊约束 | 全文 | 使用Ascend C原生实现 |
