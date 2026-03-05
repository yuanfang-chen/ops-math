# ApplyAdamWV2 算子详细设计文档

## 文档信息
- **算子名称**: apply_adam_w_v2
- **算子类型**: 优化器算子（逐元素类）
- **目标仓库**: ops-math
- **创建日期**: 2026-03-04
- **文档版本**: v1.0

---

## 1. 概述

### 1.1 算子功能

ApplyAdamWV2 实现了 AdamW 优化器的参数更新功能。AdamW 是 Adam 优化器的改进版本，通过解耦权重衰减来提升模型泛化能力。与标准 Adam 不同，AdamW 将权重衰减直接应用到参数更新公式中，而不是作为 L2 正则化项加到梯度上。

**核心功能**：
- 更新一阶动量 m_t = β1 * m_{t-1} + (1 - β1) * g_t
- 更新二阶动量 v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
- 计算偏差修正 m̂_t = m_t / (1 - β1^t), v̂_t = v_t / (1 - β2^t)
- 更新参数 θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t

### 1.2 数学公式

```
输入：
- θ (var): 模型参数，形状 [N]
- m (m): 一阶动量，形状 [N]
- v (v): 二阶动量，形状 [N]
- g (grad): 梯度，形状 [N]
- η (lr): 学习率，标量
- β1 (beta1): 一阶动量衰减系数，标量
- β2 (beta2): 二阶动量衰减系数，标量
- ε (eps): 数值稳定性项，标量
- λ (weight_decay): 权重衰减系数，标量
- β1^t (beta1_power): β1 的 t 次方，标量
- β2^t (beta2_power): β2 的 t 次方，标量

计算步骤：
1. m_t = β1 * m_{t-1} + (1 - β1) * g_t
2. v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
3. m̂_t = m_t / (1 - β1^t)
4. v̂_t = v_t / (1 - β2^t)
5. θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t

输出：
- var (原地更新): 更新后的模型参数
- m (原地更新): 更新后的一阶动量
- v (原地更新): 更新后的二阶动量
```

---

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                      ApplyAdamWV2 系统架构                    │
├─────────────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────────┐    │
│  │                    op_api                           │    │
│  │                 (ACLNN接口层)                       │    │
│  ├────────────────────────────────────────────────────┤    │
│  │ • aclnnApplyAdamWV2.h/cpp    (两段式ACLNN接口)     │    │
│  │   - aclnnApplyAdamWV2GetWorkspaceSize()            │    │
│  │   - aclnnApplyAdamWV2()                            │    │
│  │ • apply_adam_w_v2.h/cpp      (L0算子接口)          │    │
│  │   - namespace l0op::ApplyAdamWV2()                 │    │
│  └────────────────────────────────────────────────────┘    │
│                           │                                │
│                           ▼                                │
│  ┌──────────────────┐    ┌─────────────┐                   │
│  │     op_host      │    │  op_kernel  │                   │
│  │  (Host侧逻辑)    │    │ (Kernel实现) │                   │
│  ├──────────────────┤    ├─────────────┤                   │
│  │ • _def.cpp       │    │ • .cpp/.h   │                   │
│  │   (原型注册)     │    │ • _tiling_  │                   │
│  │ • _tiling.cpp/h  │    │   key.h    │                   │
│  │   (Tiling实现)   │    │ • _tiling_  │                   │
│  │ • _infershape.cpp│    │   data.h   │                   │
│  │   (Shape推导)    │    │             │                   │
│  └──────────────────┘    └─────────────┘                   │
│           │                      │                         │
│           └──────────────────────┘                         │
│                      ▼                                     │
│             ┌─────────────┐                                │
│             │   Tiling    │                                │
│             │    Data     │                                │
│             └─────────────┘                                │
└─────────────────────────────────────────────────────────────┘
```

**模块职责说明**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露算子调用接口，处理输入校验、类型转换、内存管理 | `aclnn_apply_adam_w_v2.h`, `aclnn_apply_adam_w_v2.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `apply_adam_w_v2_def.cpp`, `apply_adam_w_v2_tiling.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `apply_adam_w_v2.cpp`, `apply_adam_w_v2.h` |

### 2.2 开发视图（Development View）

```
apply_adam_w_v2/
├── CMakeLists.txt                          # 构建配置
├── README.md                               # 算子说明
├── op_host/                                # Host侧实现
│   ├── apply_adam_w_v2_def.cpp            # 算子原型注册
│   ├── apply_adam_w_v2_tiling.cpp         # Tiling实现
│   ├── apply_adam_w_v2_tiling.h           # Tiling数据结构定义
│   └── apply_adam_w_v2_infershape.cpp     # Shape推导
├── op_kernel/                              # Kernel侧实现
│   ├── apply_adam_w_v2.cpp                # Kernel入口函数
│   ├── apply_adam_w_v2.h                  # Kernel类实现
│   ├── apply_adam_w_v2_tiling_key.h       # TilingKey定义
│   └── apply_adam_w_v2_tiling_data.h      # TilingData结构体
├── op_api/                                 # ACLNN接口
│   ├── aclnn_apply_adam_w_v2.h            # ACLNN接口声明
│   ├── aclnn_apply_adam_w_v2.cpp          # ACLNN接口实现
│   ├── apply_adam_w_v2.h                  # L0算子接口
│   └── apply_adam_w_v2.cpp                # L0算子实现
└── tests/                                  # 测试代码
    ├── ut/                                 # 单元测试
    └── st/                                 # 集成测试
```

### 2.3 运行视图（Process View）

**ACLNN 调用流程**：

```
用户代码
   │
   ▼
aclnnApplyAdamWV2GetWorkspaceSize()
   │
   ├──▶ op_host/apply_adam_w_v2_def.cpp: 获取算子定义
   ├──▶ op_host/apply_adam_w_v2_tiling.cpp: 计算 Tiling 参数
   │        │
   │        └──▶ 生成 TilingData (totalLength, tileNum, scalarParams)
   │
   ▼
aclnnApplyAdamWV2()
   │
   ├──▶ 加载 Kernel 二进制
   ├──▶ 传递 TilingData 到 Device
   │
   ▼
┌─────────────────────────────────────┐
│         NPU Device 执行              │
│                                     │
│  op_kernel/apply_adam_w_v2.cpp      │
│     │                               │
│     ├──▶ 读取 TilingData            │
│     ├──▶ GM → UB 数据搬运           │
│     │   (var, m, v, grad)           │
│     ├──▶ 执行计算逻辑               │
│     │   1. 更新 m                   │
│     │   2. 更新 v                   │
│     │   3. 计算修正项               │
│     │   4. 更新 var                 │
│     └──▶ UB → GM 结果写回           │
│         (var_out, m_out, v_out)     │
│                                     │
└─────────────────────────────────────┘
```

**Kernel 内部执行流程**：

```
GM (Global Memory)
  │
  │ DataCopy (GM → UB)
  │  - var, m, v, grad
  ▼
UB (Unified Buffer)
  │
  │ 计算步骤：
  │  1. Muls + Adds (更新 m)
  │  2. Muls + Square + Adds (更新 v)
  │  3. Divs (偏差修正)
  │  4. Sqrt + Divs + Muls + Adds (更新 var)
  ▼
UB (Unified Buffer)
  │
  │ DataCopy (UB → GM)
  │  - var_out, m_out, v_out
  ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**支持的芯片型号**：

| 芯片型号 | 架构宏 | 目录标识 | AI Core 数量 | 说明 |
|---------|--------|---------|-------------|------|
| Ascend910B | DAV_2201 | arch32/ | 24 | Atlas A2 训练系列 |
| Ascend910_93 | DAV_2201 | arch32/ | 24 | Atlas A3 推理系列 |
| Ascend910B1/B2/B3/B4 | DAV_2201 | arch32/ | 24 | 910B 系列芯片 |

**部署架构**：

```
┌─────────────────────────────────────────────────────┐
│            Host CPU (x86/ARM)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐│
│  │  应用程序    │  │  CANN ACL   │  │ op_host 库  ││
│  │             │──│  Runtime    │──│ (libophost) ││
│  └─────────────┘  └─────────────┘  └─────────────┘│
│                          │                          │
└──────────────────────────┼──────────────────────────┘
                           │ PCIe
                           ▼
┌─────────────────────────────────────────────────────┐
│              NPU (Ascend 芯片)                       │
│  ┌─────────────────────────────────────────────┐   │
│  │          AI Core 阵列 (最多 24 核)           │   │
│  │  ┌─────┐ ┌─────┐ ┌─────┐       ┌─────┐    │   │
│  │  │Core0│ │Core1│ │Core2│ ...   │Core23│   │   │
│  │  │     │ │     │ │     │       │      │   │   │
│  │  │Kernel│ │Kernel│ │Kernel│     │Kernel │   │   │
│  │  └─────┘ └─────┘ └─────┘       └─────┘    │   │
│  └─────────────────────────────────────────────┘   │
│                      │                              │
│                      ▼                              │
│  ┌─────────────────────────────────────────────┐   │
│  │       Global Memory (HBM/DDR)                │   │
│  │   var | m | v | grad | scalar_params          │   │
│  └─────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### 2.5 用户视图（Use Case View）

**调用方式**：

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、自定义训练循环 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、自动微分 |

**典型使用流程**：

```
1. ACLNN 调用流程:
   aclnnApplyAdamWV2GetWorkspaceSize() 
   → 分配 workspace 
   → aclnnApplyAdamWV2()

2. 训练循环中的使用:
   for epoch in range(epochs):
       for batch in dataloader:
           # 前向传播
           loss = forward(batch)
           # 反向传播
           grad = backward(loss)
           # 参数更新（调用 ApplyAdamWV2）
           apply_adam_w_v2(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, ...)
```

---

## 3. 实现方案

### 3.0 模板划分总览

**算子分类**：逐元素类算子（Elementwise），但具有特殊性：
- 多输入多输出（4 个输入张量，3 个输出张量）
- 原地更新（var、m、v 既是输入也是输出）
- 标量参数（6 个标量参数需要广播）

**模板设计策略**：

根据数据类型和形状大小，设计 3 个主要模板：

| 模板编号 | TilingKey | 触发条件 | 适用场景 |
|---------|----------|---------|---------|
| **模板一** | 自动生成 | dtype == FP32 | FP32 标准精度训练 |
| **模板二** | 自动生成 | dtype == FP16 | FP16 混合精度训练 |
| **模板三** | 自动生成 | dtype == BF16 | BF16 大模型训练 |

### 3.1 模板一：FP32 标准精度路径

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | `input.dtype == DT_FLOAT` |
| **适用场景** | 标准精度训练，精度要求高的场景 |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/apply_adam_w_v2_tiling.cpp`

```cpp
#include "tiling_key_apply_adam_w_v2.h"

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);
    
    // 2. 获取输入信息
    auto varShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = varShape.GetShapeSize();
    
    auto varDesc = context->GetInputDesc(0);
    ge::DataType dtype = varDesc->GetDataType();
    
    // 3. 计算切分参数
    uint32_t blockDim = CalculateBlockDim(totalLength, coreNum);
    uint32_t tileNum = CalculateTileNum(totalLength, blockDim, ubSize, sizeof(float));
    
    // 4. 获取标量参数（从标量张量中提取值）
    auto lrTensor = context->GetInputTensor(4);  // lr 是第 5 个输入
    float lr = *reinterpret_cast<const float*>(lrTensor->GetData());
    
    auto beta1Tensor = context->GetInputTensor(5);
    float beta1 = *reinterpret_cast<const float*>(beta1Tensor->GetData());
    
    // ... 获取其他标量参数
    
    // 5. 设置模板参数（数据类型）
    uint32_t D_T = static_cast<uint32_t>(dtype);
    
    // 6. 自动生成并设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, D_T);
    
    // 7. 设置 TilingData
    auto tiling = context->GetTilingData<ApplyAdamWV2TilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;
    tiling->lr = lr;
    tiling->beta1 = beta1;
    tiling->beta2 = beta2;
    tiling->eps = eps;
    tiling->weight_decay = weight_decay;
    tiling->beta1_power = beta1_power;
    tiling->beta2_power = beta2_power;
    
    // 8. 设置核数
    context->SetBlockDim(blockDim);
    
    return ge::GRAPH_SUCCESS;
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/apply_adam_w_v2.cpp`

```cpp
#include "tiling_key_apply_adam_w_v2.h"

template<typename T>
__global__ __aicore__ void apply_adam_w_v2_template(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2, 
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 TilingData
    GET_TILING_DATA(tiling_data, tiling);
    
    // 实例化 Kernel 类
    KernelApplyAdamWV2<T> op;
    op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, 
            beta1_power, beta2_power, &tiling_data);
    
    // 执行计算
    op.Process();
}

// 模板实例化（由 TilingKey 自动选择）
```

#### 3.1.4 API 映射

**计算步骤与 API 对应表**：

| 计算步骤 | Ascend C API | 输入 | 输出 | 说明 |
|---------|-------------|------|------|------|
| **1. 数据搬入** | `DataCopy` | GM(var, m, v, grad) | UB | 从 GM 搬运到 UB |
| **2. 更新 m** | `Muls` + `Adds` | UB(m, grad) | UB(m_new) | m_t = β1*m + (1-β1)*grad |
| **3. 更新 v** | `Muls` + `Square` + `Adds` | UB(v, grad) | UB(v_new) | v_t = β2*v + (1-β2)*grad^2 |
| **4. 偏差修正 m** | `Divs` | UB(m_new) | UB(m_hat) | m̂_t = m_t / (1-β1^t) |
| **5. 偏差修正 v** | `Divs` | UB(v_new) | UB(v_hat) | v̂_t = v_t / (1-β2^t) |
| **6. 计算更新量** | `Sqrt` + `Adds` + `Divs` + `Muls` | UB(v_hat, m_hat) | UB(update) | η/(√v̂+ε)*m̂ |
| **7. 权重衰减** | `Muls` + `Adds` | UB(var, update) | UB(var_new) | θ - update - η*λ*θ |
| **8. 数据搬出** | `DataCopy` | UB | GM(var, m, v) | 写回 GM |

#### 3.1.5 数据流设计

```
┌─────────────────────────────────────────────────────────────┐
│                      GM → UB 数据流                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  GM: var[0..N-1]     ──DataCopy──▶  UB: var_local           │
│  GM: m[0..N-1]       ──DataCopy──▶  UB: m_local             │
│  GM: v[0..N-1]       ──DataCopy──▶  UB: v_local             │
│  GM: grad[0..N-1]    ──DataCopy──▶  UB: grad_local          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    UB 计算流程                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  步骤1: 更新一阶动量 m                                       │
│  ┌──────────────────────────────────────────────┐          │
│  │ m_new = β1 * m + (1 - β1) * grad             │          │
│  │                                               │          │
│  │ Muls(m_local, β1, m_temp)                    │          │
│  │ Muls(grad_local, (1-β1), grad_temp)          │          │
│  │ Adds(m_temp, grad_temp, m_new)               │          │
│  └──────────────────────────────────────────────┘          │
│                                                             │
│  步骤2: 更新二阶动量 v                                       │
│  ┌──────────────────────────────────────────────┐          │
│  │ v_new = β2 * v + (1 - β2) * grad^2           │          │
│  │                                               │          │
│  │ Muls(v_local, β2, v_temp)                    │          │
│  │ Square(grad_local, grad_sq)                  │          │
│  │ Muls(grad_sq, (1-β2), grad_sq_temp)          │          │
│  │ Adds(v_temp, grad_sq_temp, v_new)            │          │
│  └──────────────────────────────────────────────┘          │
│                                                             │
│  步骤3: 偏差修正                                             │
│  ┌──────────────────────────────────────────────┐          │
│  │ m_hat = m_new / (1 - β1^t)                   │          │
│  │ v_hat = v_new / (1 - β2^t)                   │          │
│  │                                               │          │
│  │ Divs(m_new, (1-β1_power), m_hat)             │          │
│  │ Divs(v_new, (1-β2_power), v_hat)             │          │
│  └──────────────────────────────────────────────┘          │
│                                                             │
│  步骤4: 计算参数更新                                         │
│  ┌──────────────────────────────────────────────┐          │
│  │ update = η / (√v_hat + ε) * m_hat            │          │
│  │                                               │          │
│  │ Sqrt(v_hat, v_hat_sqrt)                      │          │
│  │ Adds(v_hat_sqrt, ε, v_hat_sqrt_eps)          │          │
│  │ Divs(m_hat, v_hat_sqrt_eps, m_hat_div)       │          │
│  │ Muls(m_hat_div, η, update)                   │          │
│  └──────────────────────────────────────────────┘          │
│                                                             │
│  步骤5: 应用权重衰减                                         │
│  ┌──────────────────────────────────────────────┐          │
│  │ var_new = var - update - η * λ * var         │          │
│  │                                               │          │
│  │ Muls(var_local, η*λ, var_decay)              │          │
│  │ Subs(var_local, update, var_temp)            │          │
│  │ Subs(var_temp, var_decay, var_new)           │          │
│  └──────────────────────────────────────────────┘          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                      UB → GM 数据流                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  UB: var_new  ──DataCopy──▶  GM: var[0..N-1]               │
│  UB: m_new    ──DataCopy──▶  GM: m[0..N-1]                 │
│  UB: v_new    ──DataCopy──▶  GM: v[0..N-1]                 │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### 3.1.6 内存管理

**UB 空间分配策略**：

| 缓冲区类型 | 大小计算 | 数量 | 说明 |
|-----------|---------|------|------|
| **输入队列** | `tileLength * sizeof(T)` | 4 | var, m, v, grad |
| **输出队列** | `tileLength * sizeof(T)` | 3 | var_out, m_out, v_out |
| **临时缓冲区** | `tileLength * sizeof(T)` | 8 | 中间计算结果 |

**总 UB 使用量估算**：

```
总 UB = (4输入 + 3输出 + 8临时) * tileLength * sizeof(T) * BUFFER_NUM(2)
      = 15 * tileLength * sizeof(T) * 2
      = 30 * tileLength * sizeof(T)

对于 FP32:
  - 假设 UB 总大小 = 1.5 MB = 1,572,864 字节
  - tileLength = 1,572,864 / (30 * 4) = 13,107 元素
  - 单次处理约 52 KB 数据

对于 FP16:
  - tileLength = 1,572,864 / (30 * 2) = 26,214 元素
  - 单次处理约 52 KB 数据
```

**UB 分配代码示例**：

```cpp
template<typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::Init(...)
{
    // 初始化输入队列（Double Buffer）
    pipe.InitBuffer(queueVar, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueM, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueV, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueGrad, BUFFER_NUM, tileLength * sizeof(T));
    
    // 初始化输出队列（Double Buffer）
    pipe.InitBuffer(queueVarOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueMOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVOut, BUFFER_NUM, tileLength * sizeof(T));
    
    // 初始化临时缓冲区（单缓冲，纯 Vector 计算）
    pipe.InitBuffer(bufTemp1, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp2, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp3, 1, tileLength * sizeof(T));
    // ... 更多临时缓冲区
}
```

### 3.2 模板二：FP16 混合精度路径

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | `input.dtype == DT_FLOAT16` |
| **适用场景** | 混合精度训练，显存受限场景 |

#### 3.2.2 FP16 特殊处理

**混合精度策略**：
- 输入/输出：FP16
- 中间计算：FP32（避免数值下溢）
- 关键步骤：Sqrt, Divs 在 FP32 下计算

```cpp
template<>
__aicore__ inline void KernelApplyAdamWV2<half>::Compute(...)
{
    // 1. 将 FP16 输入转换为 FP32
    LocalTensor<float> varFp32 = bufTemp1.Get<float>();
    LocalTensor<float> mFp32 = bufTemp2.Get<float>();
    Cast(varFp32, varLocal, RoundMode::CAST_NONE, tileLength);
    Cast(mFp32, mLocal, RoundMode::CAST_NONE, tileLength);
    
    // 2. 在 FP32 下执行计算
    // ... （同 FP32 模板）
    
    // 3. 将 FP32 结果转换回 FP16
    Cast(varOutLocal, varFp32Out, RoundMode::CAST_ROUND, tileLength);
}
```

#### 3.2.3 API 映射差异

| 计算步骤 | FP16 特殊处理 |
|---------|--------------|
| 数据搬入 | DataCopy (FP16) → Cast (FP32) |
| 中间计算 | 全部在 FP32 下进行 |
| 数据搬出 | Cast (FP32 → FP16) → DataCopy |

### 3.3 模板三：BF16 路径

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | `input.dtype == DT_BFLOAT16` |
| **适用场景** | 大模型训练，数值范围更大 |

#### 3.3.2 BF16 特殊处理

BF16 的特点：
- 数值范围与 FP32 相同（8 位指数）
- 精度较低（7 位尾数）
- 适合大模型训练，不易出现数值下溢

```cpp
template<>
__aicore__ inline void KernelApplyAdamWV2<bfloat16_t>::Compute(...)
{
    // BF16 可以选择：
    // 1. 直接在 BF16 下计算（速度快，精度稍低）
    // 2. 转换为 FP32 计算（精度高，速度慢）
    
    // 推荐策略：对于除法和平方根，转换为 FP32
    LocalTensor<float> vHatFp32 = bufTemp1.Get<float>();
    Cast(vHatFp32, vHatLocal, RoundMode::CAST_NONE, tileLength);
    
    // 在 FP32 下计算 Sqrt 和 Divs
    Sqrt(vHatFp32, vHatFp32, tileLength);
    
    // 转换回 BF16
    Cast(vHatLocal, vHatFp32, RoundMode::CAST_ROUND, tileLength);
}
```

---

## 4. Tiling 策略详细设计

### 4.1 多核切分策略

**目标**：充分利用多核并行计算能力

**切分原则**：
1. **核间切分**：将总数据量按核数平均分配
2. **核内切分**：将每个核处理的数据再切分为多个 tile，实现流水线并行

**切分算法**：

```cpp
// 1. 计算使用的核数
uint32_t CalculateBlockDim(uint64_t totalLength, int64_t coreNum)
{
    // 最小数据量阈值：每个核至少处理 1024 个元素
    constexpr uint64_t MIN_ELEMENTS_PER_CORE = 1024;
    
    uint64_t neededCores = (totalLength + MIN_ELEMENTS_PER_CORE - 1) / MIN_ELEMENTS_PER_CORE;
    return std::min(neededCores, static_cast<uint64_t>(coreNum));
}

// 2. 计算每个核处理的数据量
uint64_t blockLength = totalLength / blockDim;

// 3. 计算核内 tile 数量
uint32_t CalculateTileNum(uint64_t blockLength, uint32_t blockDim, 
                          uint64_t ubSize, uint32_t elementSize)
{
    // 可用于单个 tile 的 UB 空间
    // 总 UB 需要分配给：4输入 + 3输出 + 8临时 = 15 个缓冲区
    // Double Buffer 需要乘以 2
    constexpr uint32_t BUFFER_COUNT = 15;
    constexpr uint32_t DOUBLE_BUFFER = 2;
    
    uint64_t availableUbPerTile = ubSize / (BUFFER_COUNT * DOUBLE_BUFFER);
    uint32_t maxElementsPerTile = availableUbPerTile / elementSize;
    
    // 确保 tile 数量合理（建议 4-16 个）
    uint32_t tileNum = (blockLength + maxElementsPerTile - 1) / maxElementsPerTile;
    tileNum = std::max(1U, std::min(tileNum, 16U));
    
    return tileNum;
}
```

**切分示例**：

```
假设：
- 总数据量：1,048,576 个元素（1M）
- 核数：8
- UB 大小：1.5 MB
- 数据类型：FP32（4 字节）

计算：
1. blockDim = 8（数据量足够，使用全部核）
2. blockLength = 1,048,576 / 8 = 131,072 元素/核
3. 每个 tile 大小：
   - 可用 UB = 1.5 MB / (15 * 2) = 50 KB
   - 最大元素数 = 50 KB / 4 = 12,800 元素
   - tileNum = 131,072 / 12,800 ≈ 10 tiles/核
   - 实际 tileLength = 131,072 / 10 = 13,107 元素
```

### 4.2 UB 切分策略

**Double Buffer 机制**：

```
┌─────────────────────────────────────────────────────────┐
│              Double Buffer 流水线                        │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  时间步 1:                                               │
│    CopyIn[0]  ──▶  Compute[0]  ──▶  CopyOut[0]          │
│                                                         │
│  时间步 2:                                               │
│    CopyIn[1]  ──▶  Compute[1]  ──▶  CopyOut[1]          │
│    ↑           ↑              ↑                         │
│    │           │              └─ Buffer 0 可用           │
│    │           └─ Buffer 1 计算                          │
│    └─ Buffer 1 搬入                                      │
│                                                         │
│  优势：                                                  │
│  - CopyIn 和 Compute 可以流水执行                        │
│  - 提高 UB 利用率                                        │
│  - 减少 AI Core 空闲时间                                 │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 4.3 形状维度分析

**支持的形状**：
- 维度：1-8 维
- 每维大小：1 到 INT_MAX

**切分维度选择**：

对于多维张量，采用**展平后切分**策略：

```cpp
// 将多维张量视为 1D 数组
uint64_t totalLength = shape.GetShapeSize();  // 所有维度的乘积

// 按 1D 切分
uint64_t blockLength = totalLength / blockDim;
uint64_t tileLength = blockLength / tileNum;

// 计算偏移量
uint64_t blockIdx = GetBlockIdx();
uint64_t offset = blockIdx * blockLength;
```

**优势**：
- 实现简单
- 适用于任意形状
- 负载均衡

---

## 5. Kernel 模板选择

### 5.1 模板级别判定

根据算子特征，ApplyAdamWV2 归类为 **Level 2**（多输入逐元素类）：

| 算子特征 | 判定结果 | 说明 |
|---------|---------|------|
| 多输入多输出 | ✓ Level 2 | 4 输入 3 输出 |
| 逐元素计算 | ✓ Level 1-2 | 所有元素独立计算 |
| 需要广播 | ✗ | 标量参数需广播，但已预处理 |
| 归约操作 | ✗ | 无归约 |
| 动态 Shape | ✗ | Shape 已知 |

### 5.2 推荐模板及理由

**推荐模板**：**Elementwise 多输入模板**

**理由**：
1. **逐元素计算**：var、m、v、grad 形状相同，逐元素独立计算
2. **多输入组合**：需要同时处理 4 个输入张量
3. **标量广播**：标量参数（lr、beta1 等）需要广播到每个元素
4. **原地更新**：var、m、v 既是输入也是输出，需要特别处理

**参考模板**：ops-math 中的 add_example（逐元素加法）

---

## 6. 性能优化策略

### 6.1 并行策略

**1. 多核并行**：
```cpp
// 使用 GetBlockDim() 动态获取核数，不写死
uint32_t blockDim = context->GetBlockDim();
context->SetBlockDim(blockDim);
```

**2. 核内流水线**：
```cpp
// Double Buffer 实现 MTE2 和 Vector 并行
for (int32_t i = 0; i < loopCount; i++) {
    CopyIn(i);      // MTE2: 数据搬入
    Compute(i);     // Vector: 计算
    CopyOut(i);     // MTE3: 数据搬出
}
```

**3. 向量化计算**：
```cpp
// 使用 Ascend C Vector API 进行批量计算
Add(output, input1, input2, tileLength);  // 一次计算 tileLength 个元素
```

### 6.2 内存优化

**1. UB 复用**：
```cpp
// 临时缓冲区复用
LocalTensor<T> temp1 = bufTemp1.Get<T>();
LocalTensor<T> temp2 = bufTemp2.Get<T>();

// 计算步骤1使用 temp1, temp2
Muls(temp1, input, scalar1, length);
Adds(temp2, temp1, input2, length);

// 计算步骤2复用 temp1（步骤1已不需要）
Muls(temp1, temp2, scalar2, length);
```

**2. 减少数据搬运**：
```cpp
// 避免不必要的 GM ↔ UB 搬运
// 所有中间计算都在 UB 中进行
// 只在开始和结束时搬运数据
```

### 6.3 数值稳定性优化

**1. FP16 混合精度**：
```cpp
// 关键计算（除法、平方根）在 FP32 下进行
if constexpr (std::is_same_v<T, half>) {
    Cast(fp32Buf, input, RoundMode::CAST_NONE, length);
    Divs(fp32Buf, fp32Buf, scalar, length);  // FP32 除法
    Cast(output, fp32Buf, RoundMode::CAST_ROUND, length);
}
```

**2. 避免除零**：
```cpp
// 在 Tiling 时确保 eps > 0
OP_CHECK_IF(eps <= 0, OP_LOGE(context, "eps must be positive"), 
            return ge::GRAPH_FAILED);
```

---

## 7. 构建命令

### 7.1 编译算子

```bash
# 进入算子仓根目录
cd ops-math

# 编译 apply_adam_w_v2 算子（Ascend910B）
bash build.sh --ops=apply_adam_w_v2 --soc=Ascend910B -j8

# 编译所有算子（生成自定义包）
bash build.sh --pkg --soc=Ascend910B --vendor_name=cannbot
```

### 7.2 编译并运行 UT

```bash
# 编译并执行 UT
bash build.sh -u --ops=apply_adam_w_v2

# 仅编译 UT，不执行
bash build.sh -u --ops=apply_adam_w_v2 --noexec
```

### 7.3 安装自定义算子包

```bash
# 安装编译好的算子包
./cann-ops-math-cannbot_linux-x86_64.run
```

---

## 8. 风险评估

### 8.1 API 风险

| 风险项 | 风险等级 | 应对措施 |
|--------|---------|----------|
| **DataCopy 非对齐** | 中 | 使用 DataCopyPad 替代 DataCopy |
| **Cast 精度损失** | 中 | 选择正确的 RoundMode |
| **Vector API repeatTime 溢出** | 低 | 限制 repeatTime ≤ 255 |

### 8.2 精度风险

| 风险项 | 风险等级 | 应对措施 |
|--------|---------|----------|
| **FP16 数值下溢** | 高 | 使用 FP32 中间计算 |
| **除零错误** | 中 | 确保 eps > 0 |
| **累积误差** | 中 | 定期重新归一化 |

### 8.3 性能风险

| 风险项 | 风险等级 | 应对措施 |
|--------|---------|----------|
| **UB 空间不足** | 中 | 优化 tileNum，减少临时缓冲区 |
| **负载不均衡** | 低 | 动态计算 blockDim |
| **内存带宽瓶颈** | 中 | 使用 Double Buffer 流水线 |

### 8.4 应对措施总结

**精度保障**：
1. FP16/BF16 场景下，关键计算在 FP32 下进行
2. 使用合适的 RoundMode（CAST_NONE / CAST_ROUND）
3. 充分的精度测试（FP16: 1e-3, BF16: 1e-2, FP32: 1e-4）

**性能保障**：
1. 使用 Double Buffer 实现 MTE 和 Vector 流水线
2. 动态计算核数和 tile 数量
3. 优化 UB 使用，减少临时缓冲区

**稳定性保障**：
1. 参数合法性校验（eps > 0, shape 一致性）
2. 边界情况测试（空张量、极大/极小值）
3. NaN/Inf 处理

---

## 9. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/apply_adam_w_v2_def.cpp` | ✅ | 算子原型注册 |
| **Tiling** | `op_host/apply_adam_w_v2_tiling.cpp` | ✅ | Tiling 切分逻辑 |
| **Tiling** | `op_host/apply_adam_w_v2_tiling.h` | ✅ | Tiling 数据结构定义 |
| **Tiling** | `op_kernel/apply_adam_w_v2_tiling_key.h` | ✅ | TilingKey 定义 |
| **Tiling** | `op_kernel/apply_adam_w_v2_tiling_data.h` | ✅ | TilingData 结构体 |
| **Kernel** | `op_kernel/apply_adam_w_v2.cpp` | ✅ | Kernel 入口函数 |
| **Kernel** | `op_kernel/apply_adam_w_v2.h` | ✅ | Kernel 类实现 |
| **ACLNN 接口** | `op_api/aclnn_apply_adam_w_v2.h` | ✅ | ACLNN 接口声明 |
| **ACLNN 接口** | `op_api/aclnn_apply_adam_w_v2.cpp` | ✅ | ACLNN 接口实现 |
| **L0 算子** | `op_api/apply_adam_w_v2.h` | ✅ | L0 算子接口 |
| **L0 算子** | `op_api/apply_adam_w_v2.cpp` | ✅ | L0 算子实现 |
| **Shape 推导** | `op_host/apply_adam_w_v2_infershape.cpp` | ✅ | Shape 推导 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
| **文档** | `README.md` | ✅ | 算子说明 |
| **测试** | `tests/ut/test_apply_adam_w_v2.cpp` | ✅ | 单元测试 |
| **测试** | `tests/st/test_aclnn_apply_adam_w_v2.cpp` | ✅ | 集成测试 |

---

## 10. 附录

### 10.1 TilingKey 定义示例

**文件**: `op_kernel/apply_adam_w_v2_tiling_key.h`

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    apply_adam_w_v2,
    ASCENDC_TPL_DATATYPE_DECL(D_T, 1, (half, bfloat16_t, float))  // 数据类型
);

ASCENDC_TPL_SEL(
    // 模板1: FP32
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, float)
    ),
    // 模板2: FP16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, half)
    ),
    // 模板3: BF16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, bfloat16_t)
    )
);
```

### 10.2 TilingData 结构体定义

**文件**: `op_kernel/apply_adam_w_v2_tiling_data.h`

```cpp
struct ApplyAdamWV2TilingData {
    int64_t totalLength;      // 总元素个数
    int64_t tileNum;          // 每个 Core 内部的 tile 数量
    float lr;                 // 学习率
    float beta1;              // 一阶动量衰减系数
    float beta2;              // 二阶动量衰减系数
    float eps;                // 数值稳定性项
    float weight_decay;       // 权重衰减系数
    float beta1_power;        // β1^t
    float beta2_power;        // β2^t
};
```

### 10.3 参考文档

- [Ascend C API 文档](https://www.hiascend.com/document/detail/zh/canncommercial/850/apiref/aolapi/context/aoldevg_0001.html)
- [AdamW 原始论文](https://arxiv.org/abs/1711.05101)
- [PyTorch AdamW 文档](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [ops-math 开发指南](../../ops-math/docs/context/aicore_develop_guide.md)

---

## 文档变更记录

| 版本 | 日期 | 作者 | 变更说明 |
|-----|------|------|---------|
| v1.0 | 2026-03-04 | CANNBot | 初始版本，完成详细设计 |
