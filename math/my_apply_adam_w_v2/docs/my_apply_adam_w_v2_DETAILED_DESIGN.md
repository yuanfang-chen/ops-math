# my_apply_adam_w_v2 算子详细设计文档

**文档版本**: v1.1  
**创建日期**: 2026-03-09  
**更新日期**: 2026-03-09  
**作者**: CANNBot  
**目标架构**: Ascend910B（仅支持）
**更新说明**: v1.1 - 添加 PyTorch 框架对标说明和参数映射关系  

---

## 目录

1. [算子概述](#1-算子概述)
2. [接口设计](#2-接口设计)
3. [Kernel 实现设计](#3-kernel-实现设计)
4. [Host 实现设计](#4-host-实现设计)
5. [数据流设计](#5-数据流设计)
6. [边界情况处理](#6-边界情况处理)
7. [性能优化策略](#7-性能优化策略)
8. [构建命令](#8-构建命令)
9. [风险评估](#9-风险评估)
10. [交付件清单](#10-交付件清单)

---

## 1. 算子概述

### 1.1 基本信息

| 属性 | 值 |
|------|-----|
| **算子名称** | my_apply_adam_w_v2 |
| **算子类型** | Math（优化器算子） |
| **目标架构** | Ascend 910B（仅支持） |
| **对标框架算子** | PyTorch `torch.optim.AdamW` 优化器 |
| **框架参考实现** | PyTorch 的 `single_tensor_adamw` 方法（位于 `torch/optim/adamw.py`） |
| **CANN 参考实现** | `aclnnApplyAdamWV2` (CANN 8.5.0，位于 `ops-nn/optim/apply_adam_w_v2`) |
| **开发模式** | 标准 ops-math 算子仓模式 |

### 1.2 功能描述

`my_apply_adam_w_v2` 实现 AdamW 优化器的参数更新功能，用于深度学习模型训练。AdamW 是 Adam 优化器的改进版本，通过**解耦权重衰减（decoupled weight decay）**机制，提供更好的泛化性能。

**核心特性**：
- 支持标准 AdamW 更新
- 支持 AMSGrad 变体
- 支持 maximize 模式（梯度取反）
- 支持多维度张量（1-8 维）

### 1.3 数学公式

#### 1.3.1 梯度预处理
```
g_t = { -g_t     if maximize = true
      { g_t      if maximize = false
```

#### 1.3.2 动量更新
```
m_t = β₁ · m_{t-1} + (1 - β₁) · g_t
v_t = β₂ · v_{t-1} + (1 - β₂) · g_t²
```

#### 1.3.3 Beta Power 更新
```
β₁^t = β₁^{t-1} × β₁
β₂^t = β₂^{t-1} × β₂
```

#### 1.3.4 AMSGrad（可选）
```
v_t = max(v_t, max_grad_norm)  if amsgrad = true
max_grad_norm = v_t
```

#### 1.3.5 偏差校正
```
m̂_t = m_t / (1 - β₁^t)
v̂_t = v_t / (1 - β₂^t)
```

#### 1.3.6 参数更新（AdamW 核心）
```
θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t - η · λ · θ_t
```

### 1.4 与 PyTorch 实现的对应关系

#### 1.4.1 参数映射表

本算子严格对标 PyTorch 的 `torch.optim.AdamW` 优化器，具体参考 `torch/optim/adamw.py` 中的 `single_tensor_adamw` 方法。

| 本算子参数 | PyTorch 参数 | 说明 |
|-----------|-------------|------|
| `var` (输入/输出) | `param` | 待优化的参数（权重） |
| `m` (输入/输出) | `exp_avg` | 一阶动量估计（梯度指数移动平均） |
| `v` (输入/输出) | `exp_avg_sq` | 二阶动量估计（梯度平方指数移动平均） |
| `max_grad_norm` (输入/输出) | `max_exp_avg_sq` | AMSGrad 模式下保存的最大二阶动量 |
| `grad` (输入) | `grad` | 梯度 |
| `step` (输入) | `step_t` | 当前迭代步数 |
| `lr` (属性) | `lr` | 学习率 η |
| `beta1` (属性) | `beta1` (默认 0.9) | 一阶动量衰减率 β₁ |
| `beta2` (属性) | `beta2` (默认 0.999) | 二阶动量衰减率 β₂ |
| `weight_decay` (属性) | `weight_decay` (默认 0.01) | 权重衰减系数 λ |
| `epsilon` (属性) | `eps` (默认 1e-8) | 数值稳定性参数 ε |
| `amsgrad` (属性) | `amsgrad` (默认 False) | 是否使用 AMSGrad 变体 |
| `maximize` (属性) | `maximize` (默认 False) | 是否最大化目标函数 |

#### 1.4.2 核心实现对应

**PyTorch 参考实现**（`single_tensor_adamw` 方法）：
```python
# PyTorch 核心代码（简化版）
if maximize:
    grad = -grad

# 解耦权重衰减（AdamW 特性）
param.mul_(1 - lr * weight_decay)

# 动量更新
exp_avg.lerp_(grad, 1 - beta1)  # m = beta1 * m + (1 - beta1) * grad
exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # v = beta2 * v + (1 - beta2) * g²

# 偏差校正
bias_correction1 = 1 - beta1 ** step_t
bias_correction2 = 1 - beta2 ** step_t
step_size = lr / bias_correction1
bias_correction2_sqrt = math.sqrt(bias_correction2)

# AMSGrad（可选）
if amsgrad:
    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
    denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt) + eps
else:
    denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt) + eps

# 参数更新
param.addcdiv_(exp_avg, denom, value=-step_size)
```

**本算子实现要点**：
1. **解耦权重衰减**：先执行 `var *= (1 - lr * weight_decay)`
2. **动量更新**：使用 Ascend C 的 `Muls` 和 `Add` API 实现
3. **AMSGrad**：使用 `Max` API 实现 `torch.maximum`
4. **偏差校正**：在 Host 端计算 `bias_correction` 参数，传入 Kernel
5. **参数更新**：使用 `Div`、`Sqrt`、`Add`、`Mul` 等 API 组合实现

#### 1.4.3 实现差异

| 差异项 | PyTorch | 本算子 | 说明 |
|--------|---------|--------|------|
| **参数传入方式** | 标量参数直接传入 | 标量参数通过 `step` Tensor 传入 | Ascend C 接口规范 |
| **step 更新** | PyTorch 内部自动 +1 | 需要在调用前手动更新 | 用户负责维护 step |
| **beta power 计算** | PyTorch 内部维护 | 作为输入参数传入 | 优化性能，避免重复计算 |
| **内存布局** | 支持 non-contiguous | 支持 non-contiguous | 兼容性保证 |
| **数据类型混合** | 支持不同 dtype 的 grad | 支持不同 dtype 的 grad | 通过模板参数实现 |

### 1.5 计算流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    AdamW 参数更新流程                          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 1. 梯度预处理 (可选)    │
                │   if maximize:         │
                │     grad = -grad       │
                └───────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 2. 动量更新             │
                │   m = β₁*m + (1-β₁)*g │
                │   v = β₂*v + (1-β₂)*g²│
                └───────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 3. Beta Power 更新     │
                │   β₁^t *= β₁           │
                │   β₂^t *= β₂           │
                └───────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 4. AMSGrad (可选)       │
                │   if amsgrad:          │
                │     v = max(v, max_v)  │
                │     max_v = v          │
                └───────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 5. 偏差校正             │
                │   m̂ = m / (1-β₁^t)     │
                │   v̂ = v / (1-β₂^t)     │
                └───────────────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ 6. 参数更新             │
                │   θ = θ - η/(√v̂+ε)·m̂  │
                │       - η·λ·θ          │
                └───────────────────────┘
                            │
                            ▼
                        [完成]
```

---

## 2. 接口设计

### 2.1 API 接口定义

#### 2.1.1 ACLNN 接口

```cpp
aclnnStatus aclnnMyApplyAdamWV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

#### 2.1.2 完整接口（Host 调用）

```cpp
aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    const aclTensor* var,               // [输入/输出] 待更新的权重参数
    const aclTensor* m,                 // [输入/输出] 一阶动量
    const aclTensor* v,                 // [输入/输出] 二阶动量
    const aclTensor* grad,              // [输入] 梯度数据
    const aclTensor* beta1_power,       // [输入/输出] β₁^{t-1}
    const aclTensor* beta2_power,       // [输入/输出] β₂^{t-1}
    const aclTensor* lr,                // [输入] 学习率
    const aclTensor* weight_decay,      // [输入] 权重衰减系数
    const aclTensor* beta1,             // [输入] 一阶动量衰减系数
    const aclTensor* beta2,             // [输入] 二阶动量衰减系数
    const aclTensor* epsilon,           // [输入] 数值稳定性常数
    const aclTensor* max_grad_norm,     // [输入/输出，可选] AMSGrad 使用
    bool amsgrad,                       // [属性] 是否使用 AMSGrad
    bool maximize,                      // [属性] 是否最大化目标函数
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

### 2.2 输入/输出参数说明

#### 2.2.1 输入张量（Tensor）

| 参数名 | 数据类型 | 形状约束 | 内存格式 | 说明 |
|--------|----------|----------|----------|------|
| **var** | float16/float32/bfloat16 | [N1, ..., N8] | ND | 待更新的权重参数（θ），同时作为输出 |
| **m** | 同 var | 同 var | ND | 一阶动量（梯度的指数移动平均），同时作为输出 |
| **v** | 同 var | 同 var | ND | 二阶动量（梯度平方的指数移动平均），同时作为输出 |
| **grad** | 同 var | 同 var | ND | 梯度数据（g_t） |

#### 2.2.2 标量参数（以 Tensor 形式传入）

| 参数名 | 数据类型 | 形状 | 说明 |
|--------|----------|------|------|
| **beta1_power** | 同 var | [1] | β₁^{t-1}，更新后返回 β₁^t |
| **beta2_power** | 同 var | [1] | β₂^{t-1}，更新后返回 β₂^t |
| **lr** | 同 var | [1] | 学习率（η） |
| **weight_decay** | 同 var | [1] | 权重衰减系数（λ） |
| **beta1** | 同 var | [1] | 一阶动量衰减系数（通常 0.9） |
| **beta2** | 同 var | [1] | 二阶动量衰减系数（通常 0.999） |
| **epsilon** | 同 var | [1] | 数值稳定性常数（通常 1e-8） |

#### 2.2.3 可选参数

| 参数名 | 数据类型 | 形状 | 说明 |
|--------|----------|------|------|
| **max_grad_norm** | 同 var | 同 var | AMSGrad 使用，保存 v 的历史最大值 |

#### 2.2.4 布尔属性

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| **amsgrad** | bool | false | 是否使用 AMSGrad 变体 |
| **maximize** | bool | false | 是否最大化目标函数（梯度取反） |

#### 2.2.5 输出张量

| 参数名 | 数据类型 | 形状 | 说明 |
|--------|----------|------|------|
| **var** | 同输入 | 同输入 | 更新后的权重 |
| **m** | 同输入 | 同输入 | 更新后的一阶动量 |
| **v** | 同输入 | 同输入 | 更新后的二阶动量 |
| **beta1_power** | 同输入 | [1] | 更新后的 β₁^t |
| **beta2_power** | 同输入 | [1] | 更新后的 β₂^t |
| **max_grad_norm** | 同输入（可选） | 同输入 | 更新后的 v 最大值（amsgrad=true 时） |

### 2.3 数据类型支持

| 数据类型 | 支持状态 | 精度要求 |
|----------|----------|----------|
| **float32** | ✓ | 相对误差 < 1e-5 |
| **float16** | ✓ | 相对误差 < 1e-3 |
| **bfloat16** | ✓ | 相对误差 < 1e-3 |

**约束**：
- 所有输入张量的数据类型必须一致
- 标量参数（以 Tensor 形式传入）必须与张量数据类型一致

### 2.4 形状约束

1. var、m、v、grad 的形状必须完全相同
2. 支持 1-8 维张量
3. 标量参数的 shape 必须为 [1]
4. 支持 ND（N-dimensional）格式

---

## 3. Kernel 实现设计

### 3.1 计算逻辑分解

将 AdamW 计算分解为以下阶段，每个阶段在 UB 中完成：

```
阶段1: 梯度预处理（可选）
    ├─ if (maximize)
    │   └─ grad = Neg(grad)
    └─ else
        └─ grad = grad

阶段2: 动量更新
    ├─ m_new = beta1 * m + (1 - beta1) * grad
    └─ v_new = beta2 * v + (1 - beta2) * grad * grad

阶段3: Beta Power 更新（仅标量计算）
    ├─ beta1_power = beta1_power * beta1
    └─ beta2_power = beta2_power * beta2

阶段4: AMSGrad（可选）
    ├─ if (amsgrad)
    │   ├─ v_new = Max(v_new, max_grad_norm)
    │   └─ max_grad_norm = v_new
    └─ else
        └─ 跳过

阶段5: 偏差校正
    ├─ m_hat = m_new / (1 - beta1_power)
    └─ v_hat = v_new / (1 - beta2_power)

阶段6: 参数更新
    ├─ sqrt_v = Sqrt(v_hat)
    ├─ denom = sqrt_v + epsilon
    ├─ update = lr / denom * m_hat
    ├─ decay = lr * weight_decay * var
    └─ var_new = var - update - decay
```

### 3.2 Tiling 策略（针对 Ascend910B）

#### 3.2.1 硬件约束

| 特性项 | 规格 | 影响 |
|--------|------|------|
| **AI Core 数量** | ~40 核（Ascend910B） | 支持多核并行计算 |
| **Unified Buffer (UB)** | ~1MB/Core | 限制单次处理的数据块大小 |
| **内存对齐** | 32 字节 | 数据地址必须 32 字节对齐 |
| **矢量计算单元** | 支持 | 适合向量化计算 |

#### 3.2.2 多核切分策略

**策略**：按数据量均匀分配到多个核

```cpp
// 伪代码
total_elements = var.shape.Size();           // 总元素数量
core_num = GetBlockDim();                    // 可用核数（动态获取）
block_factor = CeilDiv(total_elements, core_num);  // 每个核处理的元素数

// 每个核的数据范围
core_id = GetBlockIdx();
start_idx = core_id * block_factor;
end_idx = min((core_id + 1) * block_factor, total_elements);
current_length = end_idx - start_idx;
```

**关键点**：
- **禁止写死核数**：使用 `GetBlockDim()` 动态获取
- **支持非对齐尾部**：最后一个核可能处理较少数据
- **负载均衡**：尽量均匀分配数据

#### 3.2.3 UB 切分策略

**UB Buffer 规划**：

```
总 UB 容量: ~1MB (1,048,576 字节)

Buffer 分配（考虑双缓冲）：
├─ 输入 Buffer（共 4 个）
│   ├─ var_buf[2]      : 2 * block_size
│   ├─ m_buf[2]        : 2 * block_size
│   ├─ v_buf[2]        : 2 * block_size
│   └─ grad_buf[2]     : 2 * block_size
├─ 输出 Buffer（共 3 个，与输入复用）
│   ├─ var_out (复用 var_buf)
│   ├─ m_out (复用 m_buf)
│   └─ v_out (复用 v_buf)
└─ 中间计算 Buffer（共 4 个）
    ├─ temp1_buf[2]    : 2 * block_size (存储 grad²)
    ├─ temp2_buf[2]    : 2 * block_size (存储 m_hat)
    ├─ temp3_buf[2]    : 2 * block_size (存储 v_hat)
    └─ temp4_buf[2]    : 2 * block_size (存储 sqrt(v_hat))

总计: (4 + 4) * 2 * block_size = 16 * block_size

预留空间（对齐、元数据等）: ~10%
可用空间: 1,048,576 * 0.9 = 943,718 字节

单次处理数据量:
block_size = 943,718 / 16 ≈ 58,982 elements

转换为字节数:
- float32:  58,982 * 4 = 235,928 字节 ≈ 230 KB
- float16:  58,982 * 2 = 117,964 字节 ≈ 115 KB
- bfloat16: 58,982 * 2 = 117,964 字节 ≈ 115 KB

保守取值（考虑对齐和额外开销）:
- float32:  16,384 elements (64 KB)
- float16:  32,768 elements (64 KB)
- bfloat16: 32,768 elements (64 KB)
```

**UB 切分计算公式**：

```cpp
// 获取 UB 大小
uint64_t ub_size;
PlatformAscendC(platformInfo).GetCoreMemSize(CoreMemType::UB, ub_size);

// 计算可用空间
int64_t ub_available = ub_size * 0.9;  // 预留 10%

// 计算单次处理的数据量
int64_t dtype_size = sizeof(T);  // T 为模板参数
int64_t buffer_count = 16;       // 总 Buffer 数量（考虑双缓冲）
int64_t ub_block_size = FloorDiv(ub_available / dtype_size, buffer_count);

// 对齐到 32 字节
int64_t align_size = 32 / dtype_size;
ub_block_size = FloorAlign(ub_block_size, align_size);
```

#### 3.2.4 Buffer 规划

**Phase 1（基础实现，单缓冲）**：

```cpp
TQue<QuePosition::VECIN, 1> que_var_in;
TQue<QuePosition::VECIN, 1> que_m_in;
TQue<QuePosition::VECIN, 1> que_v_in;
TQue<QuePosition::VECIN, 1> que_grad_in;

TQue<QuePosition::VECOUT, 1> que_var_out;
TQue<QuePosition::VECOUT, 1> que_m_out;
TQue<QuePosition::VECOUT, 1> que_v_out;

// 中间计算 Buffer（通过 TBuf 分配）
TBuf<QuePosition::VECIN> temp_buf1;  // grad²
TBuf<QuePosition::VECIN> temp_buf2;  // m_hat
TBuf<QuePosition::VECIN> temp_buf3;  // v_hat
TBuf<QuePosition::VECIN> temp_buf4;  // sqrt(v_hat)
```

**Phase 3（优化实现，双缓冲）**：

```cpp
TQue<QuePosition::VECIN, 2> que_var_in;    // 双缓冲
TQue<QuePosition::VECIN, 2> que_m_in;
TQue<QuePosition::VECIN, 2> que_v_in;
TQue<QuePosition::VECIN, 2> que_grad_in;

TQue<QuePosition::VECOUT, 2> que_var_out;  // 双缓冲
TQue<QuePosition::VECOUT, 2> que_m_out;
TQue<QuePosition::VECOUT, 2> que_v_out;

// 中间计算 Buffer（双缓冲）
TBuf<QuePosition::VECIN> temp_buf1_ping;
TBuf<QuePosition::VECIN> temp_buf1_pong;
// ... 其他 temp buffer
```

### 3.3 伪代码实现

#### 3.3.1 Kernel 入口函数

```cpp
// my_apply_adam_w_v2.cpp

template <typename T, bool hasAmsgrad, bool hasMaximize>
__global__ __aicore__ void my_apply_adam_w_v2(
    GM_ADDR var,
    GM_ADDR m,
    GM_ADDR v,
    GM_ADDR grad,
    GM_ADDR beta1_power,
    GM_ADDR beta2_power,
    GM_ADDR lr,
    GM_ADDR weight_decay,
    GM_ADDR beta1,
    GM_ADDR beta2,
    GM_ADDR epsilon,
    GM_ADDR max_grad_norm,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MyApplyAdamWV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWV2TilingData, tilingData, tiling);
    
    // 实例化 Kernel 对象
    NsMyApplyAdamWV2::MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize> op;
    
    // 初始化
    op.Init(var, m, v, grad, beta1_power, beta2_power, 
            lr, weight_decay, beta1, beta2, epsilon, 
            max_grad_norm, &tilingData);
    
    // 执行计算
    op.Process();
}
```

#### 3.3.2 Kernel 类定义

```cpp
// my_apply_adam_w_v2.h

namespace NsMyApplyAdamWV2 {

using namespace AscendC;

template <typename T, bool hasAmsgrad, bool hasMaximize>
class MyApplyAdamWV2Op {
public:
    __aicore__ inline MyApplyAdamWV2Op() {}
    
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
        GM_ADDR beta1_power, GM_ADDR beta2_power,
        GM_ADDR lr, GM_ADDR weight_decay,
        GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
        GM_ADDR max_grad_norm,
        const MyApplyAdamWV2TilingData* tilingData);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    
    // 标量参数广播
    __aicore__ inline void BroadcastScalarParams();

private:
    // 管道对象
    TPipe pipe;
    
    // 输入队列（双缓冲）
    TQue<QuePosition::VECIN, 2> que_var_in;
    TQue<QuePosition::VECIN, 2> que_m_in;
    TQue<QuePosition::VECIN, 2> que_v_in;
    TQue<QuePosition::VECIN, 2> que_grad_in;
    
    // 输出队列（双缓冲）
    TQue<QuePosition::VECOUT, 2> que_var_out;
    TQue<QuePosition::VECOUT, 2> que_m_out;
    TQue<QuePosition::VECOUT, 2> que_v_out;
    
    // 中间计算 Buffer
    TBuf<QuePosition::VECIN> temp_buf_grad_sq;   // grad²
    TBuf<QuePosition::VECIN> temp_buf_m_hat;     // m̂
    TBuf<QuePosition::VECIN> temp_buf_v_hat;     // v̂
    TBuf<QuePosition::VECIN> temp_buf_sqrt_v;    // √v̂
    TBuf<QuePosition::VECIN> temp_buf_denom;     // √v̂ + ε
    TBuf<QuePosition::VECIN> temp_buf_update;    // η/(√v̂+ε)·m̂
    TBuf<QuePosition::VECIN> temp_buf_decay;     // η·λ·θ
    
    // 全局内存地址
    GlobalTensor<T> gm_var;
    GlobalTensor<T> gm_m;
    GlobalTensor<T> gm_v;
    GlobalTensor<T> gm_grad;
    GlobalTensor<T> gm_max_grad_norm;
    
    // 标量参数（广播后的 UB Tensor）
    LocalTensor<T> ub_lr;
    LocalTensor<T> ub_weight_decay;
    LocalTensor<T> ub_beta1;
    LocalTensor<T> ub_beta2;
    LocalTensor<T> ub_epsilon;
    
    // Tiling 参数
    int64_t block_length_ = 0;   // 当前核处理的数据长度
    int64_t ub_length_ = 0;      // 单次 UB 处理的数据长度
};

} // namespace NsMyApplyAdamWV2
```

#### 3.3.3 初始化函数

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR lr, GM_ADDR weight_decay,
    GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
    GM_ADDR max_grad_norm,
    const MyApplyAdamWV2TilingData* tilingData)
{
    // 1. 计算当前核处理的数据范围
    int64_t core_id = GetBlockIdx();
    int64_t core_num = GetBlockNum();
    int64_t total_length = tilingData->totalNum;
    int64_t block_factor = tilingData->blockFactor;
    
    int64_t start_idx = core_id * block_factor;
    int64_t end_idx = min((core_id + 1) * block_factor, total_length);
    block_length_ = end_idx - start_idx;
    ub_length_ = tilingData->ubFactor;
    
    // 2. 初始化全局内存地址（设置偏移量）
    gm_var.SetGlobalBuffer((__gm__ T*)var + start_idx, block_length_);
    gm_m.SetGlobalBuffer((__gm__ T*)m + start_idx, block_length_);
    gm_v.SetGlobalBuffer((__gm__ T*)v + start_idx, block_length_);
    gm_grad.SetGlobalBuffer((__gm__ T*)grad + start_idx, block_length_);
    
    if constexpr (hasAmsgrad) {
        gm_max_grad_norm.SetGlobalBuffer((__gm__ T*)max_grad_norm + start_idx, block_length_);
    }
    
    // 3. 初始化输入队列
    pipe.InitBuffer(que_var_in, 2, ub_length_ * sizeof(T));
    pipe.InitBuffer(que_m_in, 2, ub_length_ * sizeof(T));
    pipe.InitBuffer(que_v_in, 2, ub_length_ * sizeof(T));
    pipe.InitBuffer(que_grad_in, 2, ub_length_ * sizeof(T));
    
    // 4. 初始化输出队列
    pipe.InitBuffer(que_var_out, 2, ub_length_ * sizeof(T));
    pipe.InitBuffer(que_m_out, 2, ub_length_ * sizeof(T));
    pipe.InitBuffer(que_v_out, 2, ub_length_ * sizeof(T));
    
    // 5. 初始化中间计算 Buffer
    pipe.InitBuffer(temp_buf_grad_sq, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_m_hat, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_v_hat, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_sqrt_v, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_denom, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_update, ub_length_ * sizeof(T));
    pipe.InitBuffer(temp_buf_decay, ub_length_ * sizeof(T));
    
    // 6. 广播标量参数（从 GM 加载到 UB）
    BroadcastScalarParams();
}
```

#### 3.3.4 主处理函数

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::Process()
{
    // 计算循环次数
    int64_t loop_count = (block_length_ + ub_length_ - 1) / ub_length_;
    
    // 双缓冲流水线
    for (int64_t i = 0; i < loop_count; i++) {
        int64_t current_num = (i == loop_count - 1) 
            ? (block_length_ - ub_length_ * i) 
            : ub_length_;
        
        CopyIn(i, current_num);
        Compute(current_num);
        CopyOut(i, current_num);
    }
}
```

#### 3.3.5 数据搬入函数

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    // 分配本地 Tensor
    LocalTensor<T> var_local = que_var_in.AllocTensor<T>();
    LocalTensor<T> m_local = que_m_in.AllocTensor<T>();
    LocalTensor<T> v_local = que_v_in.AllocTensor<T>();
    LocalTensor<T> grad_local = que_grad_in.AllocTensor<T>();
    
    // 设置数据拷贝参数
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    // 从 GM 拷贝数据到 UB
    DataCopyPad(var_local, gm_var[progress * ub_length_], copyParams, {false, 0, 0, 0});
    DataCopyPad(m_local, gm_m[progress * ub_length_], copyParams, {false, 0, 0, 0});
    DataCopyPad(v_local, gm_v[progress * ub_length_], copyParams, {false, 0, 0, 0});
    DataCopyPad(grad_local, gm_grad[progress * ub_length_], copyParams, {false, 0, 0, 0});
    
    // 入队
    que_var_in.EnQue(var_local);
    que_m_in.EnQue(m_local);
    que_v_in.EnQue(v_local);
    que_grad_in.EnQue(grad_local);
}
```

#### 3.3.6 计算函数

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::Compute(
    int64_t currentNum)
{
    // 1. 从队列中取出输入数据
    LocalTensor<T> var_local = que_var_in.DeQue<T>();
    LocalTensor<T> m_local = que_m_in.DeQue<T>();
    LocalTensor<T> v_local = que_v_in.DeQue<T>();
    LocalTensor<T> grad_local = que_grad_in.DeQue<T>();
    
    // 2. 分配输出 Tensor
    LocalTensor<T> var_out = que_var_out.AllocTensor<T>();
    LocalTensor<T> m_out = que_m_out.AllocTensor<T>();
    LocalTensor<T> v_out = que_v_out.AllocTensor<T>();
    
    // 3. 获取中间计算 Buffer
    LocalTensor<T> grad_sq = temp_buf_grad_sq.Get<T>();
    LocalTensor<T> m_hat = temp_buf_m_hat.Get<T>();
    LocalTensor<T> v_hat = temp_buf_v_hat.Get<T>();
    LocalTensor<T> sqrt_v = temp_buf_sqrt_v.Get<T>();
    LocalTensor<T> denom = temp_buf_denom.Get<T>();
    LocalTensor<T> update = temp_buf_update.Get<T>();
    LocalTensor<T> decay = temp_buf_decay.Get<T>();
    
    // 4. 梯度预处理（可选）
    if constexpr (hasMaximize) {
        Neg(grad_local, grad_local, currentNum);
    }
    
    // 5. 动量更新
    // m_out = beta1 * m + (1 - beta1) * grad
    Muls(m_out, m_local, ub_beta1, currentNum);              // m_out = beta1 * m
    Muls(grad_sq, grad_local, (T)(1.0) - ub_beta1, currentNum); // grad_sq = (1-beta1)*grad
    Add(m_out, m_out, grad_sq, currentNum);                  // m_out = beta1*m + (1-beta1)*grad
    
    // v_out = beta2 * v + (1 - beta2) * grad * grad
    Mul(grad_sq, grad_local, grad_local, currentNum);         // grad_sq = grad²
    Muls(v_out, v_local, ub_beta2, currentNum);              // v_out = beta2 * v
    Muls(grad_sq, grad_sq, (T)(1.0) - ub_beta2, currentNum);  // grad_sq = (1-beta2)*grad²
    Add(v_out, v_out, grad_sq, currentNum);                  // v_out = beta2*v + (1-beta2)*grad²
    
    // 6. AMSGrad（可选）
    if constexpr (hasAmsgrad) {
        // v_out = max(v_out, max_grad_norm)
        // 需要从 GM 加载 max_grad_norm
        // 简化实现：暂时跳过，在 Phase 2 实现
    }
    
    // 7. 偏差校正
    // m_hat = m_out / (1 - beta1_power)
    // 注意：beta1_power 是标量，需要从 GM 读取并广播
    // 简化实现：假设已经在 Init 中计算好了 1 / (1 - beta1_power)
    Div(m_hat, m_out, ub_beta1, currentNum);  // 临时使用 ub_beta1 存储校正因子
    
    // v_hat = v_out / (1 - beta2_power)
    Div(v_hat, v_out, ub_beta2, currentNum);  // 临时使用 ub_beta2 存储校正因子
    
    // 8. 参数更新
    // sqrt_v = sqrt(v_hat)
    Sqrt(sqrt_v, v_hat, currentNum);
    
    // denom = sqrt_v + epsilon
    Adds(denom, sqrt_v, ub_epsilon, currentNum);
    
    // update = lr / denom * m_hat
    Div(update, ub_lr, denom, currentNum);  // update = lr / denom
    Mul(update, update, m_hat, currentNum); // update = (lr / denom) * m_hat
    
    // decay = lr * weight_decay * var
    Muls(decay, var_local, ub_weight_decay, currentNum); // decay = weight_decay * var
    Mul(decay, ub_lr, decay, currentNum);                // decay = lr * weight_decay * var
    
    // var_out = var - update - decay
    Sub(var_out, var_local, update, currentNum);   // var_out = var - update
    Sub(var_out, var_out, decay, currentNum);      // var_out = var - update - decay
    
    // 9. 入队输出
    que_var_out.EnQue<T>(var_out);
    que_m_out.EnQue<T>(m_out);
    que_v_out.EnQue<T>(v_out);
    
    // 10. 释放输入 Tensor
    que_var_in.FreeTensor(var_local);
    que_m_in.FreeTensor(m_local);
    que_v_in.FreeTensor(v_local);
    que_grad_in.FreeTensor(grad_local);
}
```

#### 3.3.7 数据搬出函数

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    // 从队列中取出输出数据
    LocalTensor<T> var_out = que_var_out.DeQue<T>();
    LocalTensor<T> m_out = que_m_out.DeQue<T>();
    LocalTensor<T> v_out = que_v_out.DeQue<T>();
    
    // 设置数据拷贝参数
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    // 从 UB 拷贝数据到 GM
    DataCopyPad(gm_var[progress * ub_length_], var_out, copyParams);
    DataCopyPad(gm_m[progress * ub_length_], m_out, copyParams);
    DataCopyPad(gm_v[progress * ub_length_], v_out, copyParams);
    
    // 释放输出 Tensor
    que_var_out.FreeTensor(var_out);
    que_m_out.FreeTensor(m_out);
    que_v_out.FreeTensor(v_out);
}
```

#### 3.3.8 标量参数广播

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::BroadcastScalarParams()
{
    // 注意：此函数需要在 Init 中调用
    // 标量参数已经以 Tensor[1] 形式存储在 GM 中
    
    // 分配 UB 空间（使用临时 Buffer）
    TBuf<QuePosition::VECIN> temp_scalar;
    pipe.InitBuffer(temp_scalar, sizeof(T));
    
    // 从 GM 加载标量值
    GlobalTensor<T> gm_lr_scalar;
    gm_lr_scalar.SetGlobalBuffer((__gm__ T*)lr, 1);
    T lr_value = gm_lr_scalar.GetValue(0);
    
    // 广播到整个 UB Tensor
    Duplicate(ub_lr, lr_value, ub_length_);
    
    // 对其他标量参数重复上述过程...
    // ub_weight_decay, ub_beta1, ub_beta2, ub_epsilon
}
```

### 3.4 使用的 Ascend C API 列表

| API 名称 | 功能 | 使用场景 |
|----------|------|----------|
| **DataCopyPad** | 数据拷贝（带填充） | GM ↔ UB 数据搬运 |
| **Add / Adds** | 加法（逐元素 / 标量） | 动量更新、参数更新 |
| **Sub** | 减法（逐元素） | 参数更新 |
| **Mul / Muls** | 乘法（逐元素 / 标量） | 动量更新、权重衰减 |
| **Div** | 除法（逐元素） | 偏差校正、参数更新 |
| **Neg** | 取反 | 梯度预处理（maximize 模式） |
| **Sqrt** | 平方根 | 计算 √v̂ |
| **Max** | 逐元素最大值 | AMSGrad（v 和 max_grad_norm 比较） |
| **Duplicate** | 标量广播 | 将标量参数广播到 UB |
| **AllocTensor** | 分配本地 Tensor | 队列管理 |
| **EnQue / DeQue** | 入队 / 出队 | 双缓冲流水线 |
| **FreeTensor** | 释放 Tensor | 资源管理 |

**API 使用注意事项**：
- 所有 API 调用前需确认支持的数据类型
- `DataCopyPad` 需要设置正确的拷贝参数
- 标量操作优先使用 `Muls`/`Adds` 而非 `Mul`/`Add` + `Duplicate`
- 开方和除法操作计算开销较大，需注意性能

---

## 4. Host 实现设计

### 4.1 Tiling 参数计算逻辑

#### 4.1.1 TilingData 结构体

```cpp
// op_kernel/my_apply_adam_w_v2_tiling_data.h

struct MyApplyAdamWV2TilingData {
    int64_t totalNum = 0;        // 总元素数量
    int64_t blockFactor = 0;     // 每个核处理的元素数量
    int64_t ubFactor = 0;        // 单次 UB 处理的元素数量
    int64_t usedCoreNum = 0;     // 实际使用的核数
    uint64_t tilingKey = 0;      // TilingKey（区分不同配置）
};
```

#### 4.1.2 Tiling 计算函数

```cpp
// op_host/my_apply_adam_w_v2_tiling.cpp

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t BUFFER_NUM = 16;  // 总 Buffer 数量（输入+输出+中间）

// 获取平台信息
static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, 
    uint64_t& ubSize, 
    int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

// 获取输入信息并校验
static ge::graphStatus GetInputInfo(
    gert::TilingContext* context,
    int64_t& totalNum,
    ge::DataType& dataType)
{
    // 获取输入 shape
    auto var_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);
    auto storage_shape = EnsureNotScalar(var_shape->GetStorageShape());
    
    // 校验 shape
    int64_t dim_num = storage_shape.GetDimNum();
    OP_CHECK_IF(
        dim_num < 1 || dim_num > 8,
        OP_LOGE(context, "shape dim = %ld, should be in [1, 8]", dim_num),
        return ge::GRAPH_FAILED);
    
    // 获取总元素数量
    totalNum = storage_shape.GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum = %ld <= 0", totalNum), return ge::GRAPH_FAILED);
    
    // 获取数据类型
    auto var_desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_desc);
    dataType = var_desc->GetDataType();
    
    // 校验数据类型
    const std::set<ge::DataType> supportedDtype = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16
    };
    OP_CHECK_IF(
        supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "unsupported dtype: %d", dataType),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

// 计算 Tiling 参数
static ge::graphStatus CalcTilingParams(
    gert::TilingContext* context,
    int64_t totalNum,
    uint64_t ubSize,
    int64_t coreNum,
    ge::DataType dataType,
    MyApplyAdamWV2TilingData& tiling)
{
    // 1. 核切分：尽量使用更多核并行
    tiling.totalNum = totalNum;
    tiling.blockFactor = Ops::Base::CeilDiv(totalNum, coreNum);
    tiling.usedCoreNum = Ops::Base::CeilDiv(totalNum, tiling.blockFactor);
    
    // 2. UB 切分：根据数据类型计算单次处理的数据量
    int64_t dtype_size = 0;
    switch (dataType) {
        case ge::DT_FLOAT:   dtype_size = 4; break;
        case ge::DT_FLOAT16: dtype_size = 2; break;
        case ge::DT_BF16:    dtype_size = 2; break;
        default: return ge::GRAPH_FAILED;
    }
    
    // 计算可用 UB 空间（预留 10%）
    int64_t ub_available = static_cast<int64_t>(ubSize * 0.9);
    
    // 计算 UB 因子
    int64_t ub_block_size = Ops::Base::FloorDiv(ub_available / dtype_size, BUFFER_NUM);
    int64_t align_size = 32 / dtype_size;
    tiling.ubFactor = Ops::Base::FloorAlign(ub_block_size, align_size);
    
    // 3. 设置 TilingKey（根据数据类型）
    switch (dataType) {
        case ge::DT_FLOAT:
            tiling.tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT16:
            tiling.tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
            break;
        case ge::DT_BF16:
            tiling.tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_2);
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

// Tiling 主函数
static ge::graphStatus MyApplyAdamWV2TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);
    
    // 2. 获取输入信息
    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetInputInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetInputInfo failed"),
        return ge::GRAPH_FAILED);
    
    // 3. 计算 Tiling 参数
    MyApplyAdamWV2TilingData tiling;
    OP_CHECK_IF(
        CalcTilingParams(context, totalNum, ubSize, coreNum, dataType, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalcTilingParams failed"),
        return ge::GRAPH_FAILED);
    
    // 4. 设置 TilingData
    MyApplyAdamWV2TilingData* tilingData = context->GetTilingData<MyApplyAdamWV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    OP_CHECK_IF(
        memset_s(tilingData, sizeof(MyApplyAdamWV2TilingData), 0, sizeof(MyApplyAdamWV2TilingData)) != EOK,
        OP_LOGE(context, "memset_s failed"),
        return ge::GRAPH_FAILED);
    
    *tilingData = tiling;
    
    // 5. 设置 BlockDim 和 TilingKey
    context->SetBlockDim(tiling.usedCoreNum);
    context->SetTilingKey(tiling.tilingKey);
    
    // 6. 设置 Workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    
    return ge::GRAPH_SUCCESS;
}

// Tiling 注册
IMPL_OP_OPTILING(MyApplyAdamWV2).Tiling(MyApplyAdamWV2TilingFunc);

} // namespace optiling
```

### 4.2 参数校验逻辑

```cpp
// op_api/my_apply_adam_w_v2.cpp

static aclnnStatus CheckParams(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* beta1_power,
    const aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    const aclTensor* max_grad_norm,
    bool amsgrad,
    bool maximize)
{
    // 1. 检查空指针
    CHECK_NULL_PTR(var);
    CHECK_NULL_PTR(m);
    CHECK_NULL_PTR(v);
    CHECK_NULL_PTR(grad);
    // ... 检查其他参数
    
    // 2. 检查数据类型一致性
    auto var_dtype = var->GetDataType();
    CHECK_DTYPE_SAME(var_dtype, m->GetDataType());
    CHECK_DTYPE_SAME(var_dtype, v->GetDataType());
    CHECK_DTYPE_SAME(var_dtype, grad->GetDataType());
    CHECK_DTYPE_SAME(var_dtype, beta1_power->GetDataType());
    // ... 检查其他标量参数的数据类型
    
    // 3. 检查数据类型支持
    CHECK_DTYPE_IN_SET(var_dtype, {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16});
    
    // 4. 检查形状一致性
    auto var_shape = var->GetViewShape();
    CHECK_SHAPE_SAME(var_shape, m->GetViewShape());
    CHECK_SHAPE_SAME(var_shape, v->GetViewShape());
    CHECK_SHAPE_SAME(var_shape, grad->GetViewShape());
    
    // 5. 检查形状维度范围
    int64_t dim_num = var_shape.GetDimNum();
    CHECK_DIM_RANGE(dim_num, 1, 8);
    
    // 6. 检查标量参数形状
    CHECK_SHAPE_IS_SCALAR(beta1_power->GetViewShape());  // shape = [1]
    CHECK_SHAPE_IS_SCALAR(beta2_power->GetViewShape());
    // ... 检查其他标量参数
    
    // 7. 检查 AMSGrad 约束
    if (amsgrad && max_grad_norm == nullptr) {
        LOG_ERROR("max_grad_norm must not be null when amsgrad is true");
        return ACLNN_STATUS_PARAM_INVALID;
    }
    
    // 8. 检查 epsilon 非零
    // 注意：epsilon 为 0 时可能导致除零，需要在 Kernel 中处理
    
    return ACLNN_SUCCESS;
}
```

### 4.3 调用 Kernel 的方式

```cpp
// op_api/my_apply_adam_w_v2.cpp

aclnnStatus aclnnMyApplyAdamWV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    // 1. 获取 TilingData
    auto tilingData = executor->GetTilingData<MyApplyAdamWV2TilingData>();
    
    // 2. 根据 TilingKey 选择对应的 Kernel 模板
    uint64_t tilingKey = tilingData->tilingKey;
    
    // 3. 获取属性
    bool amsgrad = executor->GetAttr<bool>("amsgrad");
    bool maximize = executor->GetAttr<bool>("maximize");
    
    // 4. 获取输入输出地址
    auto var_addr = executor->GetInputTensor(0)->GetData();
    auto m_addr = executor->GetInputTensor(1)->GetData();
    // ... 获取其他地址
    
    // 5. 调用 Kernel
    if (amsgrad && maximize) {
        my_apply_adam_w_v2<float, true, true><<<tilingData->usedCoreNum, nullptr, stream>>>(
            var_addr, m_addr, v_addr, grad_addr,
            beta1_power_addr, beta2_power_addr,
            lr_addr, weight_decay_addr,
            beta1_addr, beta2_addr, epsilon_addr,
            max_grad_norm_addr,
            workspace, tilingData);
    } else if (amsgrad && !maximize) {
        my_apply_adam_w_v2<float, true, false><<<tilingData->usedCoreNum, nullptr, stream>>>(
            // ... 参数同上
        );
    } else if (!amsgrad && maximize) {
        my_apply_adam_w_v2<float, false, true><<<tilingData->usedCoreNum, nullptr, stream>>>(
            // ... 参数同上
        );
    } else {
        my_apply_adam_w_v2<float, false, false><<<tilingData->usedCoreNum, nullptr, stream>>>(
            // ... 参数同上
        );
    }
    
    return ACLNN_SUCCESS;
}
```

---

## 5. 数据流设计

### 5.1 数据流概览

```
┌─────────────────────────────────────────────────────────────────┐
│                    数据流：GM ↔ UB ↔ 计算单元                      │
└─────────────────────────────────────────────────────────────────┘

全局内存 (GM)
    │
    │ [数据加载] DataCopyPad
    │
    ▼
统一缓冲区 (UB)
    │
    ├─ 输入 Buffer
    │   ├─ var_in[2]      (双缓冲)
    │   ├─ m_in[2]
    │   ├─ v_in[2]
    │   └─ grad_in[2]
    │
    ├─ 中间计算 Buffer
    │   ├─ grad_sq        (grad²)
    │   ├─ m_hat          (偏差校正后的 m)
    │   ├─ v_hat          (偏差校正后的 v)
    │   ├─ sqrt_v         (√v̂)
    │   ├─ denom          (√v̂ + ε)
    │   ├─ update         (η/(√v̂+ε)·m̂)
    │   └─ decay          (η·λ·θ)
    │
    ├─ 输出 Buffer（与输入复用）
    │   ├─ var_out[2]     (双缓冲)
    │   ├─ m_out[2]
    │   └─ v_out[2]
    │
    │ [数据写回] DataCopyPad
    │
    ▼
全局内存 (GM)
```

### 5.2 输入数据流：GM → UB

#### 5.2.1 张量数据流

```cpp
// 伪代码
for (int64_t i = 0; i < loop_count; i++) {
    // 1. 从 GM 加载数据到 UB
    DataCopyPad(ub_var[i % 2], gm_var[i * ub_length], current_num);
    DataCopyPad(ub_m[i % 2], gm_m[i * ub_length], current_num);
    DataCopyPad(ub_v[i % 2], gm_v[i * ub_length], current_num);
    DataCopyPad(ub_grad[i % 2], gm_grad[i * ub_length], current_num);
    
    // 2. 等待数据加载完成
    WaitDataLoad();
    
    // 3. 开始计算（使用双缓冲，可以同时加载下一块数据）
    Compute(current_num);
}
```

#### 5.2.2 标量参数数据流

```cpp
// 标量参数以 Tensor[1] 形式存储在 GM 中
// 在 Init 阶段从 GM 加载到 UB 并广播

// 1. 从 GM 加载标量值
GlobalTensor<float> gm_lr_scalar;
gm_lr_scalar.SetGlobalBuffer((__gm__ float*)lr, 1);
float lr_value = gm_lr_scalar.GetValue(0);

// 2. 广播到 UB
LocalTensor<float> ub_lr;
Duplicate(ub_lr, lr_value, ub_length_);
```

### 5.3 计算流程

#### 5.3.1 阶段1：梯度预处理（可选）

```cpp
if (maximize) {
    // grad = -grad
    Neg(ub_grad, ub_grad, current_num);
}
```

#### 5.3.2 阶段2：动量更新

```cpp
// m_new = beta1 * m + (1 - beta1) * grad
Muls(ub_m_new, ub_m, beta1_value, current_num);           // ub_m_new = beta1 * m
Muls(ub_temp1, ub_grad, 1.0f - beta1_value, current_num); // ub_temp1 = (1 - beta1) * grad
Add(ub_m_new, ub_m_new, ub_temp1, current_num);           // ub_m_new = beta1*m + (1-beta1)*grad

// v_new = beta2 * v + (1 - beta2) * grad * grad
Mul(ub_temp2, ub_grad, ub_grad, current_num);             // ub_temp2 = grad²
Muls(ub_v_new, ub_v, beta2_value, current_num);           // ub_v_new = beta2 * v
Muls(ub_temp2, ub_temp2, 1.0f - beta2_value, current_num); // ub_temp2 = (1 - beta2) * grad²
Add(ub_v_new, ub_v_new, ub_temp2, current_num);           // ub_v_new = beta2*v + (1-beta2)*grad²
```

#### 5.3.3 阶段3：AMSGrad（可选）

```cpp
if (amsgrad) {
    // 从 GM 加载 max_grad_norm
    DataCopyPad(ub_max_grad_norm, gm_max_grad_norm[i * ub_length], current_num);
    
    // v_new = max(v_new, max_grad_norm)
    Max(ub_v_new, ub_v_new, ub_max_grad_norm, current_num);
    
    // 写回 max_grad_norm
    DataCopyPad(gm_max_grad_norm[i * ub_length], ub_v_new, current_num);
}
```

#### 5.3.4 阶段4：偏差校正

```cpp
// 注意：beta_power 是标量，需要从 GM 读取
GlobalTensor<float> gm_beta1_power;
gm_beta1_power.SetGlobalBuffer((__gm__ float*)beta1_power, 1);
float beta1_power_value = gm_beta1_power.GetValue(0);
float m_hat_factor = 1.0f / (1.0f - beta1_power_value);

// m_hat = m_new / (1 - beta1_power)
Muls(ub_m_hat, ub_m_new, m_hat_factor, current_num);

// 同理计算 v_hat
float beta2_power_value = gm_beta2_power.GetValue(0);
float v_hat_factor = 1.0f / (1.0f - beta2_power_value);
Muls(ub_v_hat, ub_v_new, v_hat_factor, current_num);
```

#### 5.3.5 阶段5：参数更新

```cpp
// sqrt_v = sqrt(v_hat)
Sqrt(ub_sqrt_v, ub_v_hat, current_num);

// denom = sqrt_v + epsilon
Adds(ub_denom, ub_sqrt_v, epsilon_value, current_num);

// update = lr / denom * m_hat
Div(ub_update, ub_lr, ub_denom, current_num);       // ub_update = lr / denom
Mul(ub_update, ub_update, ub_m_hat, current_num);   // ub_update = (lr / denom) * m_hat

// decay = lr * weight_decay * var
Muls(ub_decay, ub_var, weight_decay_value, current_num); // ub_decay = weight_decay * var
Mul(ub_decay, ub_lr, ub_decay, current_num);             // ub_decay = lr * weight_decay * var

// var_new = var - update - decay
Sub(ub_var_new, ub_var, ub_update, current_num);    // ub_var_new = var - update
Sub(ub_var_new, ub_var_new, ub_decay, current_num); // ub_var_new = var - update - decay
```

### 5.4 输出数据流：UB → GM

```cpp
// 伪代码
for (int64_t i = 0; i < loop_count; i++) {
    // 1. 等待计算完成
    WaitCompute();
    
    // 2. 将结果从 UB 写回 GM
    DataCopyPad(gm_var[i * ub_length], ub_var_new[i % 2], current_num);
    DataCopyPad(gm_m[i * ub_length], ub_m_new[i % 2], current_num);
    DataCopyPad(gm_v[i * ub_length], ub_v_new[i % 2], current_num);
    
    // 3. 释放 UB Buffer（双缓冲）
    FreeUBBuffer(i % 2);
}

// 4. 更新 beta_power（标量）
gm_beta1_power.SetValue(0, beta1_power_value * beta1_value);
gm_beta2_power.SetValue(0, beta2_power_value * beta2_value);
```

### 5.5 双缓冲流水线（Phase 3）

```
时间轴 →
┌─────────────────────────────────────────────────────────────┐
│ Buffer 0: CopyIn → Compute → CopyOut                        │
└─────────────────────────────────────────────────────────────┘
         ┌─────────────────────────────────────────────────────┐
         │ Buffer 1: CopyIn → Compute → CopyOut                │
         └─────────────────────────────────────────────────────┘
                  ┌─────────────────────────────────────────────┐
                  │ Buffer 0: CopyIn → Compute → CopyOut        │
                  └─────────────────────────────────────────────┘

优势：
- 数据加载和计算并行
- 计算和数据写回并行
- 充分利用内存带宽和计算资源
```

---

## 6. 边界情况处理

### 6.1 不同 Shape 的处理

#### 6.1.1 标量输入（Shape = [1]）

```cpp
// Host 侧 Tiling
if (totalNum == 1) {
    // 标量情况，只使用 1 个核
    tiling.usedCoreNum = 1;
    tiling.blockFactor = 1;
    tiling.ubFactor = 1;
}

// Kernel 侧处理
if (block_length_ == 1) {
    // 简化计算，无需循环
    CopyIn(0, 1);
    Compute(1);
    CopyOut(0, 1);
}
```

#### 6.1.2 大 Shape（超过单个核处理能力）

```cpp
// Host 侧 Tiling
if (totalNum > coreNum * max_block_factor) {
    // 数据量过大，每个核需要多次 UB 迭代
    tiling.blockFactor = max_block_factor;  // 设置单次 UB 最大处理量
}

// Kernel 侧处理
int64_t loop_count = (block_length_ + ub_length_ - 1) / ub_length_;
for (int64_t i = 0; i < loop_count; i++) {
    int64_t current_num = (i == loop_count - 1) 
        ? (block_length_ - ub_length_ * i) 
        : ub_length_;
    // 处理当前块
}
```

#### 6.1.3 非对齐 Shape（不能被核数整除）

```cpp
// Host 侧 Tiling
tiling.blockFactor = CeilDiv(totalNum, coreNum);
int64_t usedCoreNum = CeilDiv(totalNum, tiling.blockFactor);

// Kernel 侧处理
int64_t core_id = GetBlockIdx();
int64_t start_idx = core_id * tiling.blockFactor;
int64_t end_idx = min((core_id + 1) * tiling.blockFactor, totalNum);
int64_t block_length_ = end_idx - start_idx;

if (block_length_ <= 0) {
    // 当前核无数据需要处理，直接返回
    return;
}
```

#### 6.1.4 多维 Shape（1-8 维）

```cpp
// Host 侧 Tiling
// 将多维 shape 展平为 1 维
int64_t totalNum = 1;
for (int64_t i = 0; i < dim_num; i++) {
    totalNum *= shape[i];
}

// Kernel 侧处理
// 所有操作按 1 维处理，无需考虑原始维度
```

### 6.2 不同数据类型的处理

#### 6.2.1 数据类型分发

```cpp
// Kernel 入口（使用模板参数区分数据类型）
template <typename T, bool hasAmsgrad, bool hasMaximize>
__global__ __aicore__ void my_apply_adam_w_v2(...);

// Host 侧根据 TilingKey 选择模板实例
switch (dataType) {
    case ge::DT_FLOAT:
        my_apply_adam_w_v2<float, hasAmsgrad, hasMaximize><<<...>>>(...);
        break;
    case ge::DT_FLOAT16:
        my_apply_adam_w_v2<half, hasAmsgrad, hasMaximize><<<...>>>(...);
        break;
    case ge::DT_BF16:
        my_apply_adam_w_v2<bfloat16, hasAmsgrad, hasMaximize><<<...>>>(...);
        break;
}
```

#### 6.2.2 数据类型特定优化

```cpp
// float32：高精度，计算开销大
if constexpr (std::is_same<T, float>::value) {
    // 使用标准 API
    Sqrt(ub_sqrt_v, ub_v_hat, current_num);
    Div(ub_update, ub_lr, ub_denom, current_num);
}

// float16：低精度，需要注意数值稳定性
if constexpr (std::is_same<T, half>::value) {
    // 可能需要混合精度计算（在 float32 下计算，再转回 float16）
    // 或使用 LossScaling 避免下溢
}

// bfloat16：介于 float16 和 float32 之间
if constexpr (std::is_same<T, bfloat16>::value) {
    // 类似 float16，但数值范围更大
}
```

#### 6.2.3 数据类型大小适配

```cpp
// Host 侧 Tiling
int64_t dtype_size = 0;
switch (dataType) {
    case ge::DT_FLOAT:   dtype_size = 4; break;
    case ge::DT_FLOAT16: dtype_size = 2; break;
    case ge::DT_BF16:    dtype_size = 2; break;
}

// 计算 UB 因子时考虑数据类型大小
int64_t ub_block_size_bytes = ub_available / BUFFER_NUM;
tiling.ubFactor = ub_block_size_bytes / dtype_size;
```

### 6.3 特殊数值处理

#### 6.3.1 Epsilon 为 0（除零风险）

```cpp
// Host 侧校验
if (epsilon_value < 1e-10) {
    LOG_WARNING("epsilon is too small (%e), may cause division by zero", epsilon_value);
}

// Kernel 侧处理
// 方案1：强制设置最小值
epsilon_value = max(epsilon_value, 1e-8f);

// 方案2：使用条件分支
if (epsilon_value == 0) {
    denom = sqrt_v;  // 不加 epsilon
} else {
    Adds(denom, sqrt_v, epsilon_value, current_num);
}
```

#### 6.3.2 Beta Power 下溢

```cpp
// Beta power 累积乘可能导致下溢（长期训练）
if (beta1_power_value < 1e-30) {
    // 重置 beta1_power
    beta1_power_value = beta1_value;
    LOG_WARNING("beta1_power underflow, reset to beta1");
}

// 同理处理 beta2_power
if (beta2_power_value < 1e-30) {
    beta2_power_value = beta2_value;
    LOG_WARNING("beta2_power underflow, reset to beta2");
}
```

#### 6.3.3 梯度为 NaN/Inf

```cpp
// Kernel 侧检测（可选）
// 如果检测到 NaN/Inf，可以跳过当前更新或报警
bool has_nan = false;
// ... 检测逻辑（使用 Ascend C API）
if (has_nan) {
    LOG_WARNING("NaN detected in gradient, skip this update");
    return;
}
```

#### 6.3.4 权重衰减为 0

```cpp
// 权重衰减为 0 时，可以跳过相关计算
if (weight_decay_value == 0) {
    // var_new = var - update
    Sub(ub_var_new, ub_var, ub_update, current_num);
} else {
    // var_new = var - update - decay
    // ... 完整计算
}
```

#### 6.3.5 学习率为 0

```cpp
// 学习率为 0 时，参数不更新
if (lr_value == 0) {
    // 直接返回，不执行任何更新
    return;
}
```

### 6.4 AMSGrad 特殊处理

#### 6.4.1 max_grad_norm 初始化

```cpp
// Host 侧检查
if (amsgrad && max_grad_norm == nullptr) {
    LOG_ERROR("max_grad_norm must not be null when amsgrad is true");
    return ACLNN_STATUS_PARAM_INVALID;
}

// Kernel 侧处理
if constexpr (hasAmsgrad) {
    // 首次调用时，max_grad_norm 应初始化为 0 或 v 的初始值
    // 从 GM 加载 max_grad_norm
    DataCopyPad(ub_max_grad_norm, gm_max_grad_norm[offset], current_num);
    
    // v_new = max(v_new, max_grad_norm)
    Max(ub_v_new, ub_v_new, ub_max_grad_norm, current_num);
    
    // 更新 max_grad_norm
    DataCopyPad(gm_max_grad_norm[offset], ub_v_new, current_num);
}
```

#### 6.4.2 AMSGrad 性能优化

```cpp
// AMSGrad 需要额外的 GM 读写，可能影响性能
// 优化方案：将 max_grad_norm 常驻 UB（如果空间允许）

if constexpr (hasAmsgrad) {
    // 如果 UB 空间足够，可以在 Init 时加载 max_grad_norm 到 UB 并常驻
    // Process 中直接使用，无需重复加载
}
```

---

## 7. 性能优化策略

### 7.1 Phase 1: 基础实现（无优化）

**目标**：功能验证，正确性优先

**实现特点**：
- 单缓冲模式
- 基本数据流：CopyIn → Compute → CopyOut
- 无流水线优化
- 无向量化融合

**性能预期**：
- AI Core 利用率：~30%
- 内存带宽利用率：~40%

**适用场景**：
- 初次开发验证
- 小规模数据测试
- 功能正确性验证

### 7.2 Phase 2: 双缓冲优化

**目标**：隐藏内存访问延迟

**实现要点**：

#### 7.2.1 双缓冲数据结构

```cpp
// 输入队列（双缓冲）
TQue<QuePosition::VECIN, 2> que_var_in;
TQue<QuePosition::VECIN, 2> que_m_in;
TQue<QuePosition::VECIN, 2> que_v_in;
TQue<QuePosition::VECIN, 2> que_grad_in;

// 输出队列（双缓冲）
TQue<QuePosition::VECOUT, 2> que_var_out;
TQue<QuePosition::VECOUT, 2> que_m_out;
TQue<QuePosition::VECOUT, 2> que_v_out;
```

#### 7.2.2 双缓冲流水线

```cpp
// Process 函数（双缓冲版本）
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::Process()
{
    int64_t loop_count = (block_length_ + ub_length_ - 1) / ub_length_;
    
    // 预取第一块数据
    CopyIn(0, min(ub_length_, block_length_));
    
    for (int64_t i = 0; i < loop_count; i++) {
        int64_t current_num = (i == loop_count - 1) 
            ? (block_length_ - ub_length_ * i) 
            : ub_length_;
        
        // 计算当前块
        Compute(current_num);
        
        // 如果还有下一块，预取
        if (i + 1 < loop_count) {
            int64_t next_num = (i + 1 == loop_count - 1) 
                ? (block_length_ - ub_length_ * (i + 1)) 
                : ub_length_;
            CopyIn(i + 1, next_num);
        }
        
        // 写回当前块
        CopyOut(i, current_num);
    }
}
```

#### 7.2.3 事件同步

```cpp
// 使用事件同步确保数据加载完成
event_t event_load;
pipe.InitBuffer(event_load);

// CopyIn 中设置事件
DataCopyPad(...);
SetFlag<HardEvent::MTE2_S>(event_load);

// Compute 中等待事件
WaitFlag<HardEvent::MTE2_S>(event_load);
// 开始计算
```

**性能预期**：
- AI Core 利用率：~50%
- 内存带宽利用率：~60%

### 7.3 Phase 3: 流水线优化

**目标**：最大化并行度

**实现要点**：

#### 7.3.1 三级流水线

```
Stage 1 (MTE2): 数据加载 GM → UB
Stage 2 (VEC):  向量计算
Stage 3 (MTE3): 数据写回 UB → GM
```

#### 7.3.2 流水线实现

```cpp
template <typename T, bool hasAmsgrad, bool hasMaximize>
__aicore__ inline void MyApplyAdamWV2Op<T, hasAmsgrad, hasMaximize>::Process()
{
    int64_t loop_count = (block_length_ + ub_length_ - 1) / ub_length_;
    
    // 使用 TQue 管理 3 级流水线
    for (int64_t i = 0; i < loop_count + 2; i++) {
        // Stage 1: CopyIn（预取 i+2）
        if (i + 2 < loop_count) {
            int64_t next_num = ...;
            CopyInAsync(i + 2, next_num);
        }
        
        // Stage 2: Compute（处理 i+1）
        if (i + 1 < loop_count && i >= 0) {
            int64_t current_num = ...;
            Compute(current_num);
        }
        
        // Stage 3: CopyOut（写回 i）
        if (i < loop_count && i >= 2) {
            int64_t prev_num = ...;
            CopyOutAsync(i - 2, prev_num);
        }
    }
    
    // 等待所有异步操作完成
    pipe.Commit();
    pipe.Wait();
}
```

#### 7.3.3 API 融合

```cpp
// 融合多个操作为一个 API 调用

// 原始实现（多个 API 调用）
Mul(grad_sq, grad, grad, current_num);        // grad²
Muls(v_out, v, beta2, current_num);           // beta2 * v
Muls(grad_sq, grad_sq, 1-beta2, current_num); // (1-beta2) * grad²
Add(v_out, v_out, grad_sq, current_num);      // v_out = beta2*v + (1-beta2)*grad²

// 融合实现（单个 API 调用）
// 使用 Axpy 或其他融合 API（如果 Ascend C 支持）
Axpy(v_out, beta2, v, 1-beta2, grad_sq, current_num);
```

**性能预期**：
- AI Core 利用率：~70%
- 内存带宽利用率：~80%

### 7.4 其他优化策略

#### 7.4.1 向量化计算

```cpp
// 确保所有逐元素操作都使用向量化 API
// 避免逐元素循环

// 错误示例（低效）
for (int i = 0; i < current_num; i++) {
    var_out[i] = var[i] - update[i] - decay[i];
}

// 正确示例（高效）
Sub(var_out, var, update, current_num);
Sub(var_out, var_out, decay, current_num);
```

#### 7.4.2 标量广播优化

```cpp
// 标量参数广播到 UB 后复用

// 错误示例（重复广播）
for (int i = 0; i < loop_count; i++) {
    Duplicate(ub_lr, lr_value, current_num);  // 重复广播
    Mul(update, ub_lr, denom, current_num);
}

// 正确示例（广播一次复用）
Duplicate(ub_lr, lr_value, ub_length_);  // Init 时广播
for (int i = 0; i < loop_count; i++) {
    Mul(update, ub_lr, denom, current_num);  // 复用
}
```

#### 7.4.3 内存对齐优化

```cpp
// 确保所有 GM 地址 32 字节对齐
int64_t align_size = 32 / sizeof(T);
ubFactor = FloorAlign(ubFactor, align_size);
```

#### 7.4.4 减少分支

```cpp
// 使用模板参数代替运行时分支

// 错误示例（运行时分支）
if (amsgrad) {
    // AMSGrad 逻辑
}

// 正确示例（编译时分支）
if constexpr (hasAmsgrad) {
    // AMSGrad 逻辑
}
```

### 7.5 性能对比预期

| 优化阶段 | AI Core 利用率 | 内存带宽利用率 | 相对性能 |
|----------|----------------|----------------|----------|
| Phase 1（基础） | ~30% | ~40% | 1.0x |
| Phase 2（双缓冲） | ~50% | ~60% | 1.5x |
| Phase 3（流水线） | ~70% | ~80% | 2.0x |

---

## 8. 构建命令

### 8.1 编译命令

```bash
# 进入项目根目录
cd /path/to/ops-math

# 编译单个算子
bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=my_apply_adam_w_v2 -j16

# 或编译所有算子
bash build.sh --pkg --soc=ascend910b --vendor_name=custom -j16
```

### 8.2 编译输出

编译成功后，将在 `build_out/` 目录生成自定义算子安装包：

```
build_out/
└── cann-ops-math-custom_linux-<arch>.run
```

### 8.3 安装命令

```bash
# 安装自定义算子包
./build_out/cann-ops-math-custom_linux-<arch>.run

# 默认安装路径：${ASCEND_HOME_PATH}/opp/vendors/custom_math
```

### 8.4 验证命令

#### 8.4.1 UT 验证

```bash
# 运行 UT 测试
cd build_out/tests/ut
ctest -R my_apply_adam_w_v2
```

#### 8.4.2 ST 验证（需要 NPU 环境）

```bash
# 设置环境变量
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_math/op_api/lib:${LD_LIBRARY_PATH}

# 运行 ST 测试
cd /path/to/tests/st
python test_my_apply_adam_w_v2.py
```

---

## 9. 风险评估

### 9.1 技术风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **数值稳定性** | 中 | float16/bfloat16 可能溢出/下溢 | 建议优先使用 float32；必要时使用 LossScaling |
| **UB 容量不足** | 低 | 大 shape 需要多次 Tiling | 合理设计 Tiling 策略；优化 Buffer 复用 |
| **除零风险** | 低 | epsilon 参数为 0 时可能除零 | 强制 epsilon >= 1e-8；Kernel 中做保护 |
| **Beta power 下溢** | 低 | 长期训练后 beta^t 可能下溢 | 定期重置或使用更高精度 |
| **AMSGrad 性能** | 低 | 额外的 GM 读写影响性能 | 优化 max_grad_norm 的加载/写回策略 |

### 9.2 实现风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **多输入同步** | 中 | 4 个输入张量需要正确对齐 | 严格检查 shape 一致性；Kernel 中做边界检查 |
| **标量广播** | 低 | 标量参数需要正确广播 | 使用 Duplicate API；确保广播长度正确 |
| **内存对齐** | 低 | 地址未对齐导致性能下降或错误 | 确保所有 Tensor 32 字节对齐；Tiling 参数对齐 |
| **模板参数组合** | 中 | 多个模板参数导致编译时间增长 | 合理规划模板参数；必要时减少组合 |

### 9.3 测试风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **精度对比** | 中 | 需要与参考实现对齐 | 使用 numpy/torch 参考实现；完整的精度测试用例 |
| **边界条件** | 中 | 空 shape、shape=1 等特殊情况 | 设计完整的边界测试用例；覆盖所有边界场景 |
| **数据类型** | 低 | float16/bfloat16 精度损失 | 验证所有支持的数据类型；设置合理的精度阈值 |

### 9.4 性能风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **计算密集** | 中 | 大量逐元素运算 | 充分向量化；API 融合优化 |
| **内存密集** | 中 | 4 输入 + 3 输出 | 双缓冲优化；流水线优化 |
| **同步开销** | 低 | 多 Block 同步 | 使用流水线减少同步；合理设置 Tiling 参数 |

---

## 10. 交付件清单

### 10.1 核心交付件

| 文件类型 | 文件名 | 路径 | 说明 |
|----------|--------|------|------|
| **Kernel 入口** | my_apply_adam_w_v2.cpp | op_kernel/ | 核函数定义和注册 |
| **Kernel 实现** | my_apply_adam_w_v2.h | op_kernel/ | Kernel 类定义和实现 |
| **Tiling 数据** | my_apply_adam_w_v2_tiling_data.h | op_kernel/ | TilingData 结构体定义 |
| **Tiling Key** | my_apply_adam_w_v2_tiling_key.h | op_kernel/ | TilingKey 定义（模板参数） |
| **Tiling 实现** | my_apply_adam_w_v2_tiling.cpp | op_host/ | Tiling 策略实现 |
| **算子定义** | my_apply_adam_w_v2_def.cpp | op_host/ | 算子信息库 |
| **形状推导** | my_apply_adam_w_v2_infershape.cpp | op_host/ | InferShape 实现 |
| **ACLNN 接口** | aclnn_my_apply_adam_w_v2.h | op_api/ | ACLNN 接口头文件 |
| **ACLNN 实现** | aclnn_my_apply_adam_w_v2.cpp | op_api/ | ACLNN 接口实现 |
| **主接口** | my_apply_adam_w_v2.h | op_api/ | 主接口头文件 |
| **主接口实现** | my_apply_adam_w_v2.cpp | op_api/ | 主接口实现 |

### 10.2 文档交付件

| 文件名 | 路径 | 说明 |
|--------|------|------|
| README.md | ./ | 算子说明文档 |
| aclnnMyApplyAdamWV2.md | docs/ | ACLNN API 文档 |
| my_apply_adam_w_v2_DETAILED_DESIGN.md | docs/ | 详细设计文档（本文档） |
| requirement_analysis.md | docs/ | 需求分析文档 |
| dev_log.md | docs/ | 开发日志 |

### 10.3 测试交付件

| 文件类型 | 文件名 | 路径 | 说明 |
|----------|--------|------|------|
| **Kernel UT** | test_my_apply_adam_w_v2.cpp | tests/ut/op_kernel/ | Kernel 单元测试 |
| **Tiling UT** | test_my_apply_adam_w_v2_tiling.cpp | tests/ut/op_host/ | Tiling 单元测试 |
| **Infershape UT** | test_my_apply_adam_w_v2_infershape.cpp | tests/ut/op_host/ | Infershape 单元测试 |
| **ST 测试** | test_my_apply_adam_w_v2.py | tests/st/ | 系统测试脚本 |

### 10.4 示例交付件

| 文件名 | 路径 | 说明 |
|--------|------|------|
| test_aclnn_my_apply_adam_w_v2.cpp | examples/ | ACLNN 调用示例 |

### 10.5 构建配置

| 文件名 | 说明 |
|--------|------|
| CMakeLists.txt | 算子构建配置 |
| ascendc_config.json | 二进制编译配置（需在 scripts/kernel/binary_config/ 中注册） |

### 10.6 交付件验收标准

- [ ] 所有代码文件编译通过
- [ ] 所有 UT 测试通过（覆盖率 > 80%）
- [ ] 所有 ST 测试通过（真实 NPU 环境）
- [ ] 精度验证通过（相对误差 < 1e-5 float32, < 1e-3 float16/bfloat16）
- [ ] 性能达标（Phase 3 优化后）
- [ ] 文档完整且准确
- [ ] 代码符合 ops-math 编码规范

---

## 附录

### A. 参考文档

1. **Ascend C API 文档**: https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi
2. **AI Core 算子开发指南**: ops-math/docs/zh/develop/aicore_develop_guide.md
3. **aclnnApplyAdamW 官方文档**: https://www.hiascend.com/document/detail/zh/canncommercial/850/API/aolapi/context/ops-nn/aclnnApplyAdamW.md
4. **AdamW 论文**: Decoupled Weight Decay Regularization (Loshchilov & Hutter, ICLR 2019)
5. **AMSGrad 论文**: On the Convergence of Adam and Beyond (Reddi et al., ICLR 2018)

### B. 术语表

| 术语 | 说明 |
|------|------|
| **AdamW** | Adam with Decoupled Weight Decay，改进版 Adam 优化器 |
| **AMSGrad** | Adam 变体，维护历史最大二阶动量 |
| **Tiling** | 数据切分策略，将大张量分块处理 |
| **UB (Unified Buffer)** | AI Core 内部统一缓冲区，约 1MB |
| **GM (Global Memory)** | 全局内存，DDR/HBM |
| **双缓冲** | 使用两个缓冲区交替工作，隐藏内存延迟 |
| **流水线** | 多级并行执行，提高资源利用率 |

### C. 变更记录

| 版本 | 日期 | 作者 | 变更说明 |
|------|------|------|----------|
| v1.0 | 2026-03-09 | CANNBot | 初始版本 |

---

**文档结束**
