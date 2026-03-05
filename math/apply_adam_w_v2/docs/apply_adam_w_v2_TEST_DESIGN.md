# ApplyAdamWV2 算子测试设计文档

## 文档信息
- **算子名称**: apply_adam_w_v2
- **算子类型**: 优化器算子（逐元素类）
- **目标仓库**: ops-math
- **创建日期**: 2026-03-04
- **文档版本**: v1.0

---

## 1. 测试概述

### 1.1 测试目标

ApplyAdamWV2 是 AdamW 优化器的核心算子，用于更新模型参数、一阶动量和二阶动量。测试设计需要覆盖：

1. **功能正确性**：验证 AdamW 算法的正确实现
2. **精度验证**：确保不同数据类型（FP16/BF16/FP32）下的精度达标
3. **性能验证**：确保 NPU 实现的性能竞争力
4. **鲁棒性验证**：测试边界条件和异常场景

### 1.2 测试策略

本算子采用**分层测试策略**：

```
┌─────────────────────────────────────────────────────────┐
│                    测试金字塔                            │
├─────────────────────────────────────────────────────────┤
│                                                         │
│                      L2 异常测试                        │
│                    （UT，≤50个用例）                    │
│                  - 参数校验                             │
│                  - 错误处理                             │
│                                                         │
│                    ────────────────                     │
│                                                         │
│                    L1 功能/精度测试                     │
│                 （ST，500-700个用例）                   │
│              - BC组合测试                               │
│              - 边界条件                                 │
│              - DFX测试                                  │
│                                                         │
│                    ────────────────                     │
│                                                         │
│                      L0 门槛测试                        │
│                   （ST，≤50个用例）                     │
│              - 核心功能                                 │
│              - 最小支持范围                             │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 1.3 测试环境

| 环境项 | 规格 |
|--------|------|
| **芯片类型** | Ascend910B / Ascend910_93 |
| **CANN 版本** | 8.5.0 |
| **测试框架** | ops-math 测试框架 |
| **参考实现** | PyTorch torch.optim.AdamW |
| **精度工具** | np.allclose, 自定义误差计算 |

---

## 2. 测试场景规划

### 2.1 正常场景（ST测试）

#### 2.1.1 功能测试

**测试目标**：验证 AdamW 算法的正确性

**测试维度**：
- **数据类型**：FP16、BF16、FP32
- **张量形状**：1D-8D，覆盖典型和边界形状
- **参数组合**：lr、beta1、beta2、eps、weight_decay 的典型值和边界值

**关键验证点**：
1. **一阶动量更新**：m_t = β1 * m_{t-1} + (1 - β1) * g_t
2. **二阶动量更新**：v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
3. **偏差修正**：m̂_t = m_t / (1 - β1^t), v̂_t = v_t / (1 - β2^t)
4. **参数更新**：θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t

#### 2.1.2 精度测试

**测试目标**：验证不同数据类型的精度达标

**精度标准**：

| 数据类型 | 相对误差阈值 | 绝对误差阈值 | 说明 |
|----------|-------------|-------------|------|
| **FLOAT16** | 1e-3 | 1e-5 | 双千分之一标准 |
| **BFLOAT16** | 1e-2 | 1e-4 | 百分之一标准 |
| **FLOAT32** | 1e-4 | 1e-6 | 双万分之一标准 |

**精度验证方法**：
```python
# 对标 PyTorch CPU 实现
import torch

def golden_adam_w_v2(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power):
    """PyTorch CPU 参考实现"""
    # 一阶动量更新
    m_new = beta1 * m + (1 - beta1) * grad
    
    # 二阶动量更新
    v_new = beta2 * v + (1 - beta2) * grad * grad
    
    # 偏差修正
    m_hat = m_new / (1 - beta1_power)
    v_hat = v_new / (1 - beta2_power)
    
    # 参数更新（含解耦权重衰减）
    var_new = var - lr / (torch.sqrt(v_hat) + eps) * m_hat - lr * weight_decay * var
    
    return var_new, m_new, v_new

# 精度比对
def check_precision(npu_result, golden_result, dtype):
    if dtype == torch.float16:
        rtol, atol = 1e-3, 1e-5
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-4
    else:  # float32
        rtol, atol = 1e-4, 1e-6
    
    return torch.allclose(npu_result, golden_result, rtol=rtol, atol=atol)
```

#### 2.1.3 边界测试

**测试目标**：测试边界条件下的正确性和稳定性

**边界场景**：
1. **极小 shape**：[1], [2], [16]（测试最小粒度）
2. **极大 shape**：[1000000], [1024, 1024], [64, 64, 64]（测试大张量）
3. **非对齐 shape**：[17], [33], [65], [129]（测试非 2 的幂次形状）
4. **高维张量**：[2, 3, 4, 5, 6, 7, 8]（测试 8 维张量）
5. **特殊值**：梯度为 0、var 为 0、极大值、极小值
6. **参数边界**：lr 接近 0 或 1、eps 接近 0、weight_decay 接近 0

#### 2.1.4 性能测试

**测试目标**：验证 NPU 实现的性能竞争力

**性能指标**：
- **吞吐量**：参数更新速度（元素数/秒）
- **延迟**：单次更新耗时
- **资源利用率**：AI Core 利用率

**性能测试场景**：
1. **小 shape**：[1024] - 测试启动开销
2. **中 shape**：[1024, 1024] - 测试计算效率
3. **大 shape**：[4096, 4096] - 测试内存带宽利用率

---

### 2.2 异常场景（UT测试）

#### 2.2.1 参数校验异常

**测试目标**：验证输入参数的合法性校验

**异常场景**：
1. **数据类型不匹配**：var、m、v、grad 数据类型不一致
2. **形状不匹配**：var、m、v、grad 形状不一致
3. **标量参数形状错误**：lr、beta1 等形状不为 [1]
4. **不支持的数据类型**：int32、int64 等不支持的类型
5. **空张量**：shape 为 [0] 的张量
6. **维度超限**：超过 8 维的张量

#### 2.2.2 数值异常

**测试目标**：验证数值异常的处理

**异常场景**：
1. **eps 为 0**：可能导致除零错误
2. **beta1_power 为 1**：偏差修正除零
3. **beta2_power 为 1**：偏差修正除零
4. **梯度包含 NaN/Inf**：测试异常值传播
5. **var 包含 NaN/Inf**：测试异常值传播

#### 2.2.3 内存异常

**测试目标**：验证内存相关的错误处理

**异常场景**：
1. **workspace 不足**：测试内存分配失败处理
2. **GM 地址非法**：测试地址校验

---

## 3. 测试点分析

### 3.1 数据类型组合分析

#### 3.1.1 支持的数据类型

| 数据类型 | 支持状态 | 适用场景 | 精度要求 |
|----------|---------|---------|---------|
| **FLOAT16** | ✓ | 混合精度训练，显存受限 | rtol=1e-3, atol=1e-5 |
| **BFLOAT16** | ✓ | 大模型训练，数值范围大 | rtol=1e-2, atol=1e-4 |
| **FLOAT32** | ✓ | 标准精度训练 | rtol=1e-4, atol=1e-6 |

#### 3.1.2 数据类型约束

**约束规则**：
1. var、m、v、grad 必须具有**相同的数据类型**
2. lr、beta1、beta2、eps、weight_decay 的数据类型必须与 var 一致
3. 输出 var、m、v 的数据类型与输入一致

**推导关系**：
```
var.dtype  →  m.dtype  →  v.dtype  →  grad.dtype  →  lr.dtype  →  ...
     ↓
output_var.dtype = input_var.dtype
output_m.dtype = input_m.dtype
output_v.dtype = input_v.dtype
```

### 3.2 形状组合分析

#### 3.2.1 形状约束

**约束规则**：
1. var、m、v、grad 必须具有**相同的形状**
2. lr、beta1、beta2、eps、weight_decay 的形状必须为 [1]
3. 支持的维度范围：1D - 8D
4. 每维大小：1 到 INT_MAX（受内存限制）

#### 3.2.2 典型形状示例

| 场景 | 形状 | 数据类型 | 说明 |
|-----|------|----------|------|
| **全连接层权重** | [out_features, in_features] | FP32/BF16 | 矩阵形状 |
| **卷积层权重** | [out_channels, in_channels, kH, kW] | FP32/BF16 | 4D 张量 |
| **Embedding 层** | [vocab_size, hidden_size] | FP32/BF16 | 词嵌入矩阵 |
| **大模型权重** | [num_layers, hidden_size, intermediate_size] | BF16 | Transformer 权重 |
| **测试用形状** | [1], [17], [1024], [4096, 4096] | FP16/BF16/FP32 | 覆盖小/中/大/非对齐 |

### 3.3 参数边界分析

#### 3.3.1 标量参数范围

| 参数 | 典型值 | 范围 | 边界值 | 说明 |
|-----|-------|------|-------|------|
| **lr** | 1e-3 | [1e-5, 1e-1] | 1e-10, 0.1 | 学习率 |
| **beta1** | 0.9 | [0.8, 0.999] | 0.0, 1.0 | 一阶动量衰减 |
| **beta2** | 0.999 | [0.9, 0.9999] | 0.0, 1.0 | 二阶动量衰减 |
| **eps** | 1e-8 | [1e-10, 1e-6] | 1e-15, 1e-5 | 数值稳定性 |
| **weight_decay** | 0.01 | [0.0, 0.1] | 0.0, 0.5 | 权重衰减 |

#### 3.3.2 参数边界测试点

**边界场景**：
1. **lr 接近 0**：lr=1e-10，测试极小学习率
2. **lr 接近上限**：lr=0.1，测试大学习率
3. **eps 接近 0**：eps=1e-15，测试数值稳定性边界
4. **weight_decay=0**：测试无权重衰减场景
5. **beta1=0.999**：测试大动量场景
6. **beta2=0.9999**：测试大二阶动量场景

### 3.4 特殊场景分析

#### 3.4.1 数值特殊场景

| 场景 | 输入特征 | 预期行为 |
|-----|---------|---------|
| **零梯度** | grad=0 | 正常更新 m、v，仅应用权重衰减 |
| **零参数** | var=0 | 正常计算，无权重衰减项 |
| **极大值** | var=1e10 | 正常计算，可能溢出 |
| **极小值** | var=1e-10 | 正常计算，可能下溢 |
| **梯度含 NaN** | grad=nan | NaN 传播到输出 |
| **梯度含 Inf** | grad=inf | Inf 传播到输出 |

#### 3.4.2 内存特殊场景

| 场景 | 形状 | 测试目的 |
|-----|------|---------|
| **最小 shape** | [1] | 测试最小粒度 |
| **非对齐 shape** | [17], [33] | 测试非 2 的幂次形状 |
| **大 shape** | [1000000] | 测试大张量处理 |
| **高维张量** | [2,3,4,5,6,7,8] | 测试 8 维张量 |

---

## 4. 测试用例分级

### 4.1 L0 级别（门槛用例）

**目标**：验证核心功能，覆盖所有参数，用例数 ≤ 50

**覆盖范围**：
1. **数据类型**：FP16、BF16、FP32（各 1 个典型用例）
2. **典型形状**：[1024], [64, 64], [16, 16, 16]
3. **典型参数**：lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01
4. **核心功能**：验证 AdamW 更新公式的正确性

**用例数量**：约 30-40 个

**用例示例**：
- `OP-ApplyAdamWV2-L0-function-001`: FP32, shape=[1024], 典型参数
- `OP-ApplyAdamWV2-L0-function-002`: FP16, shape=[1024], 典型参数
- `OP-ApplyAdamWV2-L0-function-003`: BF16, shape=[1024], 典型参数
- `OP-ApplyAdamWV2-L0-function-004`: FP32, shape=[64, 64], 典型参数
- `OP-ApplyAdamWV2-L0-function-005`: FP32, shape=[16, 16, 16], 典型参数

### 4.2 L1 级别（功能/精度/边界）

**目标**：BC 组合测试，正常+典型边界+DFX，用例数 500-700

**覆盖范围**：

#### 4.2.1 BC 组合（约 300 个用例）

**数据类型组合**：
- FP32 × 所有形状组合
- FP16 × 所有形状组合
- BF16 × 所有形状组合

**形状组合**：
- 1D: [1], [17], [1024], [1000000]
- 2D: [2, 3], [17, 31], [64, 64], [1024, 1024]
- 3D: [2, 3, 4], [16, 16, 16]
- 4D: [2, 3, 4, 5]
- 5D-8D: 各 1 个典型用例

**参数组合**：
- lr: [1e-10, 1e-5, 1e-3, 1e-1]
- beta1: [0.8, 0.9, 0.99, 0.999]
- beta2: [0.9, 0.99, 0.999, 0.9999]
- eps: [1e-15, 1e-10, 1e-8, 1e-6]
- weight_decay: [0.0, 0.01, 0.1, 0.5]

#### 4.2.2 边界条件（约 200 个用例）

**形状边界**：
- 最小 shape: [1], [2], [16]
- 非 2 的幂次: [17], [33], [65], [129]
- 大 shape: [1000000], [1024, 1024], [4096, 4096]
- 高维: [2,3,4,5,6,7,8] (8D)

**参数边界**：
- lr: 1e-10, 0.1
- eps: 1e-15, 1e-5
- beta1: 0.8, 0.999
- beta2: 0.9, 0.9999
- weight_decay: 0.0, 0.5

#### 4.2.3 DFX 测试（约 100 个用例）

**数值特殊值**：
- 梯度为 0
- var 为 0
- 极大值（1e10）
- 极小值（1e-10）
- 梯度含 NaN
- 梯度含 Inf

**精度临界点**：
- FP16 接近最大值（65504）
- FP16 接近最小值（-65504）
- BF16 大数值
- FP32 精度极限

#### 4.2.4 性能测试（约 50 个用例）

**测试场景**：
- 小 shape: [1024]
- 中 shape: [1024, 1024]
- 大 shape: [4096, 4096]
- 各数据类型

### 4.3 L2 级别（异常用例）

**目标**：参数校验、错误处理，用例数 ≤ 50

**覆盖范围**：

#### 4.3.1 数据类型异常（约 15 个用例）

- var、m、v 数据类型不一致
- grad 数据类型不一致
- lr 数据类型与 var 不一致
- 不支持的数据类型（int32、int64、uint8 等）

#### 4.3.2 形状异常（约 15 个用例）

- var、m、v 形状不一致
- grad 形状不一致
- lr 形状不为 [1]
- 空张量 shape=[0]
- 维度超过 8D

#### 4.3.3 数值异常（约 10 个用例）

- eps=0（可能导致除零）
- beta1_power=1（偏差修正除零）
- beta2_power=1（偏差修正除零）

#### 4.3.4 内存异常（约 5 个用例）

- workspace 不足
- GM 地址非法

---

## 5. 精度标准定义

### 5.1 精度阈值

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) | 比对函数 |
|----------|----------------|----------------|---------|
| **FLOAT16** | 1e-3 | 1e-5 | `torch.allclose(rtol=1e-3, atol=1e-5)` |
| **BFLOAT16** | 1e-2 | 1e-4 | `torch.allclose(rtol=1e-2, atol=1e-4)` |
| **FLOAT32** | 1e-4 | 1e-6 | `torch.allclose(rtol=1e-4, atol=1e-6)` |

### 5.2 对标实现

**参考实现**：PyTorch CPU `torch.optim.AdamW`

**对标方法**：
```python
import torch
import torch.nn as nn

def golden_adam_w_v2(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power):
    """
    PyTorch CPU 参考实现
    
    参数：
        var: 模型参数张量 [N]
        m: 一阶动量张量 [N]
        v: 二阶动量张量 [N]
        grad: 梯度张量 [N]
        lr: 学习率（标量）
        beta1: 一阶动量衰减系数（标量）
        beta2: 二阶动量衰减系数（标量）
        eps: 数值稳定性项（标量）
        weight_decay: 权重衰减系数（标量）
        beta1_power: beta1^t（标量）
        beta2_power: beta2^t（标量）
    
    返回：
        var_new: 更新后的参数
        m_new: 更新后的一阶动量
        v_new: 更新后的二阶动量
    """
    # 确保输入为 CPU 张量
    var_cpu = var.cpu().float() if var.is_cuda else var.float()
    m_cpu = m.cpu().float() if m.is_cuda else m.float()
    v_cpu = v.cpu().float() if v.is_cuda else v.float()
    grad_cpu = grad.cpu().float() if grad.is_cuda else grad.float()
    
    # 一阶动量更新
    m_new = beta1 * m_cpu + (1 - beta1) * grad_cpu
    
    # 二阶动量更新
    v_new = beta2 * v_cpu + (1 - beta2) * grad_cpu * grad_cpu
    
    # 偏差修正
    m_hat = m_new / (1 - beta1_power)
    v_hat = v_new / (1 - beta2_power)
    
    # 参数更新（含解耦权重衰减）
    var_new = var_cpu - lr / (torch.sqrt(v_hat) + eps) * m_hat - lr * weight_decay * var_cpu
    
    return var_new, m_new, v_new
```

### 5.3 误差计算方法

```python
def calculate_error(npu_result, golden_result):
    """
    计算误差指标
    
    返回：
        max_abs_error: 最大绝对误差
        max_rel_error: 最大相对误差
        mean_abs_error: 平均绝对误差
        mean_rel_error: 平均相对误差
    """
    # 绝对误差
    abs_error = torch.abs(npu_result - golden_result)
    max_abs_error = torch.max(abs_error).item()
    mean_abs_error = torch.mean(abs_error).item()
    
    # 相对误差（避免除零）
    rel_error = abs_error / (torch.abs(golden_result) + 1e-10)
    max_rel_error = torch.max(rel_error).item()
    mean_rel_error = torch.mean(rel_error).item()
    
    return max_abs_error, max_rel_error, mean_abs_error, mean_rel_error

def check_precision(npu_result, golden_result, dtype):
    """
    精度检查
    
    返回：
        is_pass: 是否通过
        error_info: 错误信息
    """
    if dtype == torch.float16:
        rtol, atol = 1e-3, 1e-5
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-4
    else:  # float32
        rtol, atol = 1e-4, 1e-6
    
    # 使用 torch.allclose 进行比对
    is_pass = torch.allclose(npu_result, golden_result, rtol=rtol, atol=atol)
    
    if not is_pass:
        max_abs, max_rel, mean_abs, mean_rel = calculate_error(npu_result, golden_result)
        error_info = f"Precision check failed! max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, mean_abs={mean_abs:.2e}, mean_rel={mean_rel:.2e}"
    else:
        error_info = "Precision check passed!"
    
    return is_pass, error_info
```

### 5.4 Golden 数据生成方案

```python
import torch
import numpy as np

def generate_golden_data(shape, dtype, seed=42):
    """
    生成 Golden 数据
    
    参数：
        shape: 张量形状
        dtype: 数据类型（torch.float16, torch.bfloat16, torch.float32）
        seed: 随机种子
    
    返回：
        var: 模型参数
        m: 一阶动量
        v: 二阶动量
        grad: 梯度
        lr: 学习率
        beta1: 一阶动量衰减系数
        beta2: 二阶动量衰减系数
        eps: 数值稳定性项
        weight_decay: 权重衰减系数
        beta1_power: beta1^t
        beta2_power: beta2^t
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 生成张量数据（均匀分布）
    var = torch.randn(shape, dtype=torch.float32).to(dtype)
    m = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    v = torch.randn(shape, dtype=torch.float32).to(dtype).abs() * 0.01
    grad = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    
    # 生成标量参数（典型值）
    lr = torch.tensor([1e-3], dtype=dtype)
    beta1 = torch.tensor([0.9], dtype=dtype)
    beta2 = torch.tensor([0.999], dtype=dtype)
    eps = torch.tensor([1e-8], dtype=dtype)
    weight_decay = torch.tensor([0.01], dtype=dtype)
    
    # 生成 beta_power（假设 t=1）
    beta1_power = torch.tensor([beta1.item()], dtype=dtype)
    beta2_power = torch.tensor([beta2.item()], dtype=dtype)
    
    return var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power

def generate_golden_data_with_special_values(shape, dtype, scenario='normal', seed=42):
    """
    生成包含特殊值的 Golden 数据
    
    scenario:
        - 'normal': 正常值
        - 'zero_grad': 零梯度
        - 'zero_var': 零参数
        - 'large_value': 极大值
        - 'small_value': 极小值
        - 'nan_grad': 梯度含 NaN
        - 'inf_grad': 梯度含 Inf
    """
    var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power = \
        generate_golden_data(shape, dtype, seed)
    
    if scenario == 'zero_grad':
        grad = torch.zeros_like(grad)
    elif scenario == 'zero_var':
        var = torch.zeros_like(var)
    elif scenario == 'large_value':
        var = torch.full_like(var, 1e10)
    elif scenario == 'small_value':
        var = torch.full_like(var, 1e-10)
    elif scenario == 'nan_grad':
        grad[0] = float('nan')
    elif scenario == 'inf_grad':
        grad[0] = float('inf')
    
    return var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
```

---

## 6. 测试用例表结构

### 6.1 CSV 表头

```csv
aclnn_name,case_name,
input_tensor_shape,input_tensor_range,input_tensor_dtype,input_tensor_format,input_tensor_type,input_tensor_index,
output_tensor_shape,output_tensor_dtype,output_tensor_format,output_tensor_type,
attr_name,attr_type,attr_dtype,attr_value,
attr_name.1,attr_type.1,attr_dtype.1,attr_value.1,
attr_name.2,attr_type.2,attr_dtype.2,attr_value.2,
attr_name.3,attr_type.3,attr_dtype.3,attr_value.3,
attr_name.4,attr_type.4,attr_dtype.4,attr_value.4,
attr_name.5,attr_type.5,attr_dtype.5,attr_value.5,
attr_name.6,attr_type.6,attr_dtype.6,attr_value.6,
attr_name.7,attr_type.7,attr_dtype.7,attr_value.7,
expected_result
```

### 6.2 字段说明

#### 6.2.1 输入张量字段

**input_tensor_index**: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
- 0: var (模型参数)
- 1: m (一阶动量)
- 2: v (二阶动量)
- 3: grad (梯度)
- 4: lr (学习率，标量张量)
- 5: beta1 (一阶动量衰减系数，标量张量)
- 6: beta2 (二阶动量衰减系数，标量张量)
- 7: eps (数值稳定性项，标量张量)
- 8: weight_decay (权重衰减系数，标量张量)
- 9: beta1_power (beta1^t，标量张量)
- 10: beta2_power (beta2^t，标量张量)

**input_tensor_shape**: 示例 `"[[1024],[1024],[1024],[1024],[1],[1],[1],[1],[1],[1],[1]]"`
- var, m, v, grad 形状相同
- lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power 形状均为 [1]

**input_tensor_dtype**: 示例 `"['float32','float32','float32','float32','float32','float32','float32','float32','float32','float32','float32']"`
- 所有输入张量数据类型相同

**input_tensor_format**: `"['ND','ND','ND','ND','ND','ND','ND','ND','ND','ND','ND']"`

**input_tensor_type**: `"['tensor','tensor','tensor','tensor','tensor','tensor','tensor','tensor','tensor','tensor','tensor']"`

**input_tensor_range**: 示例 `"[[0,1],[0,0.1],[0,0.01],[-0.1,0.1],[1e-3,1e-3],[0.9,0.9],[0.999,0.999],[1e-8,1e-8],[0.01,0.01],[0.9,0.9],[0.999,0.999]]"`

#### 6.2.2 输出张量字段

**output_tensor_shape**: `"[[1024],[1024],[1024]]"`
- var_out, m_out, v_out 形状与输入相同

**output_tensor_dtype**: `"['float32','float32','float32']"`

**output_tensor_format**: `"['ND','ND','ND']"`

**output_tensor_type**: `"['tensor','tensor','tensor']"`

#### 6.2.3 属性字段

本算子**没有属性参数**，所有参数都是张量形式输入。

---

## 7. 测试执行计划

### 7.1 测试阶段划分

```
┌─────────────────────────────────────────────────────────┐
│                   测试执行流程                           │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Phase 1: L0 门槛测试                                   │
│  - 用例数：30-40                                        │
│  - 目标：核心功能通过                                   │
│  - 时间：1-2 天                                         │
│          ↓                                              │
│  Phase 2: L1 BC组合测试                                 │
│  - 用例数：300                                          │
│  - 目标：BC 组合覆盖                                    │
│  - 时间：3-5 天                                         │
│          ↓                                              │
│  Phase 3: L1 边界条件测试                               │
│  - 用例数：200                                          │
│  - 目标：边界条件覆盖                                   │
│  - 时间：2-3 天                                         │
│          ↓                                              │
│  Phase 4: L1 DFX测试                                    │
│  - 用例数：100                                          │
│  - 目标：DFX 场景覆盖                                   │
│  - 时间：1-2 天                                         │
│          ↓                                              │
│  Phase 5: L1 性能测试                                   │
│  - 用例数：50                                           │
│  - 目标：性能验证                                       │
│  - 时间：1-2 天                                         │
│          ↓                                              │
│  Phase 6: L2 异常测试                                   │
│  - 用例数：45                                           │
│  - 目标：异常场景覆盖                                   │
│  - 时间：1-2 天                                         │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 7.2 验收标准

#### 7.2.1 功能验收

- [ ] 所有 L0 用例通过
- [ ] 所有 L1 用例通过（精度达标）
- [ ] 所有 L2 用例按预期失败

#### 7.2.2 精度验收

- [ ] FP16 精度达标（rtol=1e-3, atol=1e-5）
- [ ] BF16 精度达标（rtol=1e-2, atol=1e-4）
- [ ] FP32 精度达标（rtol=1e-4, atol=1e-6）

#### 7.2.3 测试覆盖率

- [ ] ST 测试覆盖率：所有数据类型、所有典型形状
- [ ] UT 测试覆盖率 ≥ 80%
- [ ] 边界条件覆盖：极小 shape、极大 shape、非对齐 shape、高维张量

---

## 8. 风险评估

### 8.1 精度风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|---------|------|---------|
| **FP16 数值下溢** | 高 | 可能导致精度不达标 | 使用 FP32 中间计算 |
| **除零错误** | 中 | eps=0 导致崩溃 | 参数校验，确保 eps>0 |
| **累积误差** | 中 | 多次更新后误差累积 | 定期重新归一化 |

### 8.2 性能风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|---------|------|---------|
| **UB 空间不足** | 中 | tileNum 过小，性能下降 | 优化 UB 分配策略 |
| **负载不均衡** | 低 | 部分核空闲 | 动态计算 blockDim |
| **内存带宽瓶颈** | 中 | 性能不达标 | Double Buffer 流水线 |

### 8.3 测试风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|---------|------|---------|
| **Golden 数据不准确** | 高 | 误报精度问题 | 使用 PyTorch 官方实现 |
| **特殊值处理不当** | 中 | 漏测边界场景 | 充分的特殊值测试 |
| **随机数据不可复现** | 低 | 问题难以定位 | 固定随机种子 |

---

## 9. 参考资料

### 9.1 算子文档

- [ApplyAdamWV2 需求分析](apply_adam_w_v2_REQUIREMENT_ANALYSIS.md)
- [ApplyAdamWV2 详细设计](apply_adam_w_v2_DETAILED_DESIGN.md)

### 9.2 外部参考

- [PyTorch AdamW 文档](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [AdamW 原始论文](https://arxiv.org/abs/1711.05101)
- [CANN aclnnApplyAdamWV2 文档](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/aolapi/context/ops-nn/aclnnApplyAdamWV2.md)

### 9.3 测试规范

- [ops-math 测试框架](../../ops-math/tests/README.md)
- [Ascend C API 最佳实践](../../.opencode/skills/ascendc-api-best-practices/SKILL.md)

---

## 附录 A: 用例命名规范

### A.1 用例名格式

```
OP-{算子名}-{用例级别}-{测试类别}-{序号:03d}
```

### A.2 测试类别（英文）

| 测试类别 | 英文名 | 说明 |
|---------|--------|------|
| 功能测试 | function | 验证核心功能 |
| 精度测试 | precision | 验证精度达标 |
| 边界测试 | boundary | 验证边界条件 |
| 性能测试 | performance | 验证性能指标 |
| 异常测试 | exception | 验证异常处理 |
| DFX 测试 | dfx | 验证可调试性/可观测性 |

### A.3 示例

- `OP-ApplyAdamWV2-L0-function-001`: L0 级别功能测试第 1 个用例
- `OP-ApplyAdamWV2-L1-precision-023`: L1 级别精度测试第 23 个用例
- `OP-ApplyAdamWV2-L1-boundary-045`: L1 级别边界测试第 45 个用例
- `OP-ApplyAdamWV2-L2-exception-012`: L2 级别异常测试第 12 个用例

---

## 文档变更记录

| 版本 | 日期 | 作者 | 变更说明 |
|-----|------|------|---------|
| v1.0 | 2026-03-04 | CANNBot | 初始版本，完成测试设计 |
