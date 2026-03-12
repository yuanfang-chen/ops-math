# my_apply_adam_w_v2

## 产品支持情况

| 产品 | 是否支持 |
|------|----------|
| Atlas 200I/500 A2 推理产品 | ✅ |
| Atlas 推理系列产品 | ❌ |
| Atlas 训练系列产品 | ❌ |
| Atlas A2 训练系列产品 | ❌ |

## 功能说明

`my_apply_adam_w_v2` 实现 AdamW 优化器的参数更新功能，用于深度学习模型训练。AdamW 是 Adam 优化器的改进版本，通过解耦权重衰减（decoupled weight decay）机制提供更好的泛化性能。

### 数学公式

对标 PyTorch 的 `torch.optim.AdamW` 优化器（参考：`torch/optim/adamw.py` 的 `single_tensor_adamw` 方法）

#### 1. 梯度预处理（可选）
```
g_t = { -g_t     if maximize = true
      { g_t      if maximize = false
```

#### 2. 解耦权重衰减（AdamW 核心特性）
```
θ_t = θ_t * (1 - lr * weight_decay)
```

#### 3. 动量更新
```
m_t = β₁ · m_{t-1} + (1 - β₁) · g_t
v_t = β₂ · v_{t-1} + (1 - β₂) · g_t²
```

#### 4. AMSGrad（可选）
```
v_t = max(v_t, max_grad_norm)  if amsgrad = true
max_grad_norm = v_t
```

#### 5. 偏差校正
```
m̂_t = m_t / (1 - β₁^t)
v̂_t = v_t / (1 - β₂^t)
```

#### 6. 参数更新
```
θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|-----------|------|----------|----------|
| var | 输入/输出 | 待更新的权重参数（θ） | float32 | ND |
| m | 输入/输出 | 一阶动量（梯度的指数移动平均） | float32 | ND |
| v | 输入/输出 | 二阶动量（梯度平方的指数移动平均） | float32 | ND |
| max_grad_norm_optional | 输入/输出 | AMSGrad 模式下保存的最大二阶动量（可选） | float32 | ND |
| grad | 输入 | 梯度数据 | float32 | ND |
| step | 输入 | 当前迭代步数 | int64 | ND |
| beta1_power | 输入/输出 | β₁^{t-1}，更新后返回 β₁^t | float32 | ND |
| beta2_power | 输入/输出 | β₂^{t-1}，更新后返回 β₂^t | float32 | ND |
| lr | 输入 | 学习率（标量张量） | float32 | ND |
| weight_decay | 输入 | 权重衰减系数（标量张量） | float32 | ND |
| beta1 | 输入 | 一阶动量衰减率（标量张量） | float32 | ND |
| beta2 | 输入 | 二阶动量衰减率（标量张量） | float32 | ND |
| epsilon | 输入 | 数值稳定性常数（标量张量） | float32 | ND |

### 属性参数

| 参数名 | 类型 | 默认值 | 描述 |
|--------|------|--------|------|
| lr | float | - | 学习率 |
| beta1 | float | 0.9 | 一阶动量衰减率 |
| beta2 | float | 0.999 | 二阶动量衰减率 |
| weight_decay | float | 0.01 | 权重衰减系数 |
| epsilon | float | 1e-8 | 数值稳定性常数 |
| amsgrad | bool | false | 是否使用 AMSGrad 变体 |
| maximize | bool | false | 是否最大化目标函数 |

## 约束说明

1. **数据类型约束**：
   - Phase 1（当前版本）：仅支持 float32
   - Phase 2（计划中）：将支持 float16、bfloat16

2. **形状约束**：
   - var、m、v、grad 的形状必须完全相同
   - 支持 1-8 维张量
   - 支持 ND（N-dimensional）格式

3. **参数约束**：
   - 所有标量参数（lr、beta1、beta2 等）的 shape 必须为 [1]
   - amsgrad=true 时，max_grad_norm_optional 不能为空
   - step 必须为 int64 类型

4. **数值约束**：
   - epsilon 建议设置为较小值（如 1e-8）以避免除零
   - weight_decay 通常设置为 0.01 或更小
   - beta1、beta2 通常在 [0, 1) 范围内

## 调用说明

### ACLNN 接口

```cpp
// 第一步：获取 workspace 大小
aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    const aclTensor *var_ref,
    const aclTensor *m_ref,
    const aclTensor *v_ref,
    const aclTensor *max_grad_norm_optional_ref,
    const aclTensor *grad,
    const aclTensor *step,
    const aclTensor *beta1_power,
    const aclTensor *beta2_power,
    const aclTensor *lr,
    const aclTensor *weight_decay,
    const aclTensor *beta1,
    const aclTensor *beta2,
    const aclTensor *epsilon,
    bool amsgrad,
    bool maximize,
    uint64_t *workspace_size,
    aclOpExecutor **executor);

// 第二步：执行计算
aclnnStatus aclnnMyApplyAdamWV2(
    void *workspace,
    uint64_t workspace_size,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 示例代码

参见 `examples/` 目录下的示例代码。

## 开发阶段

- **Phase 1（当前）**：基础功能，仅支持 float32
- **Phase 2（计划中）**：支持 float16、bfloat16，完整参数校验
- **Phase 3（计划中）**：性能优化，双缓冲机制

## 性能指标

Phase 1 性能指标（待测试）：
- AI Core 利用率：目标 ~70%
- 内存带宽利用率：目标 >60%

## 更新日志

- 2026-03-09：Phase 1 完成，支持 float32 基础功能
