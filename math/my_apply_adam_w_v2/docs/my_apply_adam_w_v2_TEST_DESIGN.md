# my_apply_adam_w_v2 算子测试设计文档

**文档版本**: v1.1  
**创建日期**: 2026-03-09  
**更新日期**: 2026-03-09  
**作者**: CANNBot  
**目标架构**: Ascend910B（仅支持）
**更新说明**: v1.1 - 添加 PyTorch 框架对标说明，更新精度对比方法  

---

## 目录

1. [测试策略](#1-测试策略)
2. [UT 测试设计](#2-ut-测试设计)
3. [ST 测试设计](#3-st-测试设计)
4. [精度标准](#4-精度标准)
5. [测试用例表](#5-测试用例表)
6. [测试数据生成策略](#6-测试数据生成策略)
7. [分阶段测试规划](#7-分阶段测试规划)
8. [测试代码目录结构](#8-测试代码目录结构)

---

## 1. 测试策略

### 1.1 测试范围

| 测试类型 | 覆盖内容 | 优先级 |
|---------|---------|--------|
| **功能测试** | 标准 AdamW 更新、AMSGrad 变体、maximize 模式 | P0 |
| **数据类型测试** | float32, float16, bfloat16 | P0 |
| **Shape 测试** | 1D, 2D, 3D, 4D, 大 Shape, 非对齐 Shape, 多维 Shape（8D） | P0/P1 |
| **参数组合测试** | 标准参数、极端参数、边界参数 | P1 |
| **精度测试** | 与 CPU 参考实现对比、数值稳定性 | P0 |
| **性能测试** | 大 Shape 性能、多核并行、内存带宽 | P1 |
| **异常测试** | 参数校验、边界条件、错误处理 | P2 |

### 1.2 测试分层

| 测试层级 | 测试工具 | 测试环境 | 用例数量 |
|---------|---------|---------|---------|
| **UT（单元测试）** | gtest | Host（无需 NPU） | ~50 |
| **ST（系统测试）** | pytest + numpy + torch | NPU/仿真 | ~500 |

#### 1.2.1 UT 测试范围

- **op_api 测试**：Host 端 API 接口测试
  - 参数校验测试（形状、数据类型、边界值）
  - 异常场景测试（空指针、非法参数、不支持的数据类型）
  
- **op_host 测试**：Host 端实现测试
  - Tiling 参数计算测试（不同 shape、数据类型）
  - 核数分配测试（单核、多核、非对齐）
  - UB 切分测试
  
- **op_kernel 测试**：Kernel 端实现测试
  - 核心计算逻辑测试（AdamW 更新公式）
  - 不同数据类型测试（float32/float16/bfloat16）
  - 边界情况测试（标量、大 shape、非对齐）

#### 1.2.2 ST 测试范围

- **正常场景**：端到端验证
  - 基础功能测试（标准 AdamW）
  - 数据类型测试（所有支持的数据类型）
  - Shape 测试（多种维度组合）
  - 参数组合测试（标准、极端、边界参数）
  - 精度对比测试（与 CPU 参考实现对比）

- **边界条件测试**：特殊场景验证
  - 极小/极大 shape
  - 特殊数值（epsilon=0, weight_decay=0, lr=0）
  - 非对齐 shape
  - 多维 shape（8D）

- **性能测试**：性能指标验证
  - 大 shape 性能测试
  - 多核并行性能测试
  - 内存带宽测试

### 1.3 测试工具

| 测试类型 | 工具 | 用途 |
|---------|------|------|
| **UT** | gtest | 单元测试框架 |
| **UT** | gmock | Mock 对象（可选） |
| **ST** | pytest | 系统测试框架 |
| **ST** | numpy | CPU 参考实现 |
| **ST** | torch | PyTorch 参考实现（可选） |
| **ST** | aclruntime | ACL 运行时接口 |

### 1.4 测试重点

#### 核心功能测试重点

1. **标准 AdamW 更新公式验证**
   - 验证动量更新公式：`m = β₁·m + (1-β₁)·grad`
   - 验证二阶动量更新：`v = β₂·v + (1-β₂)·grad²`
   - 验证偏差校正：`m̂ = m / (1-β₁^t)`, `v̂ = v / (1-β₂^t)`
   - 验证参数更新：`θ = θ - η/(√v̂+ε)·m̂ - η·λ·θ`

2. **AMSGrad 变体验证**
   - 验证 `v = max(v, max_grad_norm)` 逻辑
   - 验证 `max_grad_norm` 更新逻辑

3. **maximize 模式验证**
   - 验证 `grad = -grad` 预处理逻辑

#### 数据类型测试重点

1. **float32（基准精度）**
   - 相对误差 < 1e-5
   - 绝对误差 < 1e-8
   - 数值稳定性良好

2. **float16（精度损失容忍）**
   - 相对误差 < 1e-3
   - 绝对误差 < 1e-5
   - 注意数值溢出/下溢风险

3. **bfloat16（910B 特性）**
   - 相对误差 < 1e-2
   - 绝对误差 < 1e-4
   - 数值范围大于 float16

#### Shape 测试重点

| Shape 类型 | 示例 | 测试目的 |
|-----------|------|---------|
| 1D | (1024,) | 基础功能验证 |
| 2D | (128, 1024) | 多维支持验证 |
| 3D | (32, 128, 1024) | 多维支持验证 |
| 4D | (8, 32, 128, 1024) | 多维支持验证 |
| 大 Shape | (1024, 1024, 1024) | 性能测试 |
| 非对齐 | (1023, 513) | Tiling 边界测试 |
| 多维 | (2, 3, 4, 5, 6, 7, 8, 9) | 8D 支持验证 |

#### 参数组合测试重点

| 参数类型 | 参数值 | 测试目的 |
|---------|--------|---------|
| **标准参数** | lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01 | 基准功能验证 |
| **极端参数** | lr=1.0, beta1=0.999, beta2=0.9999 | 数值稳定性 |
| **边界参数** | epsilon=1e-10, weight_decay=0.0, lr=0.0 | 边界条件处理 |

---

## 2. UT 测试设计

### 2.1 op_api 测试

#### 2.1.1 参数校验测试

| 用例编号 | 测试场景 | 输入 | 预期结果 | 优先级 |
|---------|---------|------|---------|--------|
| UT-API-001 | 空指针测试 | var=nullptr | ACLNN_STATUS_PARAM_NULLPTR | P0 |
| UT-API-002 | 数据类型不一致 | var=float32, m=float16 | ACLNN_STATUS_PARAM_INVALID | P0 |
| UT-API-003 | 不支持的数据类型 | var=int32 | ACLNN_STATUS_PARAM_INVALID | P0 |
| UT-API-004 | 形状不一致 | var=(1024,), m=(512,) | ACLNN_STATUS_PARAM_INVALID | P0 |
| UT-API-005 | 维度超限 | var=(1D~9D) | 维度 > 8 时返回错误 | P1 |
| UT-API-006 | 标量参数形状错误 | lr=(2,3) | ACLNN_STATUS_PARAM_INVALID | P1 |
| UT-API-007 | AMSGrad 约束 | amsgrad=true, max_grad_norm=nullptr | ACLNN_STATUS_PARAM_INVALID | P0 |
| UT-API-008 | epsilon 为 0 | epsilon=0 | 警告日志（不报错） | P2 |
| UT-API-009 | lr 为 0 | lr=0 | 正常执行（不更新参数） | P1 |
| UT-API-010 | weight_decay 为 0 | weight_decay=0 | 正常执行（跳过权重衰减） | P1 |

#### 2.1.2 异常场景测试

| 用例编号 | 测试场景 | 输入 | 预期结果 | 优先级 |
|---------|---------|------|---------|--------|
| UT-API-011 | workspace 不足 | workspaceSize < 需求大小 | ACLNN_STATUS_INTERNAL_ERROR | P1 |
| UT-API-012 | executor 为空 | executor=nullptr | ACLNN_STATUS_PARAM_NULLPTR | P0 |
| UT-API-013 | stream 为空 | stream=nullptr | ACLNN_STATUS_PARAM_NULLPTR | P0 |
| UT-API-014 | 内存未对齐 | 地址未 32 字节对齐 | 性能下降或错误 | P2 |

### 2.2 op_host 测试

#### 2.2.1 Tiling 参数计算测试

| 用例编号 | 测试场景 | 输入 | 预期 Tiling | 优先级 |
|---------|---------|------|------------|--------|
| UT-HOST-001 | 单核处理 | totalNum=1024, coreNum=1 | usedCoreNum=1, blockFactor=1024 | P0 |
| UT-HOST-002 | 多核均匀分配 | totalNum=4096, coreNum=4 | usedCoreNum=4, blockFactor=1024 | P0 |
| UT-HOST-003 | 非对齐分配 | totalNum=5000, coreNum=4 | usedCoreNum=4, blockFactor=1250 | P0 |
| UT-HOST-004 | 数据量小于核数 | totalNum=100, coreNum=40 | usedCoreNum=100, blockFactor=1 | P1 |
| UT-HOST-005 | 大数据量 | totalNum=10^9, coreNum=40 | 多次 UB 迭代 | P1 |
| UT-HOST-006 | float32 UB 切分 | dtype=float32, ubSize=1MB | ubFactor~16384 | P0 |
| UT-HOST-007 | float16 UB 切分 | dtype=float16, ubSize=1MB | ubFactor~32768 | P0 |
| UT-HOST-008 | bfloat16 UB 切分 | dtype=bfloat16, ubSize=1MB | ubFactor~32768 | P0 |

#### 2.2.2 不同 Shape 的切分测试

| 用例编号 | 测试场景 | Shape | 预期 totalNum | 优先级 |
|---------|---------|-------|--------------|--------|
| UT-HOST-009 | 1D Shape | (1024,) | 1024 | P0 |
| UT-HOST-010 | 2D Shape | (128, 1024) | 131072 | P0 |
| UT-HOST-011 | 3D Shape | (32, 128, 1024) | 4194304 | P1 |
| UT-HOST-012 | 4D Shape | (8, 32, 128, 1024) | 33554432 | P1 |
| UT-HOST-013 | 8D Shape | (2,3,4,5,6,7,8,9) | 362880 | P2 |
| UT-HOST-014 | 非对齐 Shape | (1023, 513) | 524799 | P1 |
| UT-HOST-015 | 标量 Shape | (1,) | 1 | P1 |

### 2.3 op_kernel 测试

#### 2.3.1 核心计算逻辑测试

| 用例编号 | 测试场景 | 输入 | 预期输出 | 优先级 |
|---------|---------|------|---------|--------|
| UT-KERNEL-001 | 标准 AdamW 更新 | 标准参数 | 更新后的 var/m/v/beta_power | P0 |
| UT-KERNEL-002 | maximize 模式 | maximize=true | grad 取反后再更新 | P0 |
| UT-KERNEL-003 | AMSGrad 模式 | amsgrad=true | v = max(v, max_grad_norm) | P0 |
| UT-KERNEL-004 | beta1=0 | beta1=0 | m = grad（无动量） | P1 |
| UT-KERNEL-005 | beta2=0 | beta2=0 | v = grad²（无动量） | P1 |
| UT-KERNEL-006 | lr=0 | lr=0 | var 不更新 | P1 |
| UT-KERNEL-007 | weight_decay=0 | weight_decay=0 | 无权重衰减项 | P1 |
| UT-KERNEL-008 | epsilon 极小 | epsilon=1e-10 | 数值稳定性测试 | P2 |

#### 2.3.2 不同数据类型测试

| 用例编号 | 测试场景 | 数据类型 | 精度要求 | 优先级 |
|---------|---------|---------|---------|--------|
| UT-KERNEL-009 | float32 计算 | float32 | rtol<1e-5, atol<1e-8 | P0 |
| UT-KERNEL-010 | float16 计算 | float16 | rtol<1e-3, atol<1e-5 | P0 |
| UT-KERNEL-011 | bfloat16 计算 | bfloat16 | rtol<1e-2, atol<1e-4 | P0 |
| UT-KERNEL-012 | float16 溢出测试 | float16 | 检测 NaN/Inf | P2 |

#### 2.3.3 边界情况测试

| 用例编号 | 测试场景 | Shape | 预期结果 | 优先级 |
|---------|---------|-------|---------|--------|
| UT-KERNEL-013 | 标量输入 | (1,) | 正确计算 | P1 |
| UT-KERNEL-014 | 大 Shape | (1024, 1024, 1024) | 多次 UB 迭代，无内存溢出 | P1 |
| UT-KERNEL-015 | 非对齐 Shape | (1023, 513) | 正确处理尾部数据 | P1 |
| UT-KERNEL-016 | 单核处理 | 小数据量 | 单核正确处理 | P1 |
| UT-KERNEL-017 | 多核处理 | 大数据量 | 多核并行正确处理 | P0 |

---

## 3. ST 测试设计

### 3.1 正常场景测试

#### 3.1.1 基础功能测试

| 用例编号 | 测试场景 | Shape | 数据类型 | 参数 | 优先级 |
|---------|---------|-------|---------|------|--------|
| ST-FUNC-001 | 标准 AdamW 更新 | (1024,) | float32 | 标准 | P0 |
| ST-FUNC-002 | 标准 AdamW 更新 | (1024,) | float16 | 标准 | P0 |
| ST-FUNC-003 | 标准 AdamW 更新 | (1024,) | bfloat16 | 标准 | P0 |
| ST-FUNC-004 | maximize 模式 | (1024,) | float32 | maximize=true | P0 |
| ST-FUNC-005 | AMSGrad 模式 | (1024,) | float32 | amsgrad=true | P0 |
| ST-FUNC-006 | maximize + AMSGrad | (1024,) | float32 | 两者都 true | P1 |

#### 3.1.2 不同数据类型测试

| 用例编号 | 测试场景 | Shape | 数据类型 | 精度标准 | 优先级 |
|---------|---------|-------|---------|---------|--------|
| ST-DTYPE-001 | float32 精度验证 | (128, 1024) | float32 | rtol<1e-5 | P0 |
| ST-DTYPE-002 | float16 精度验证 | (128, 1024) | float16 | rtol<1e-3 | P0 |
| ST-DTYPE-003 | bfloat16 精度验证 | (128, 1024) | bfloat16 | rtol<1e-2 | P0 |
| ST-DTYPE-004 | float32 数值稳定性 | (1024,) | float32 | 无 NaN/Inf | P1 |
| ST-DTYPE-005 | float16 数值稳定性 | (1024,) | float16 | 检测溢出 | P2 |

#### 3.1.3 不同 Shape 测试

| 用例编号 | 测试场景 | Shape | 数据类型 | 优先级 |
|---------|---------|-------|---------|--------|
| ST-SHAPE-001 | 1D Shape | (1024,) | float32 | P0 |
| ST-SHAPE-002 | 2D Shape | (128, 1024) | float32 | P0 |
| ST-SHAPE-003 | 3D Shape | (32, 128, 1024) | float32 | P1 |
| ST-SHAPE-004 | 4D Shape | (8, 32, 128, 1024) | float32 | P1 |
| ST-SHAPE-005 | 5D Shape | (4, 8, 32, 128, 1024) | float32 | P2 |
| ST-SHAPE-006 | 6D Shape | (2,4,8,32,128,1024) | float32 | P2 |
| ST-SHAPE-007 | 7D Shape | (2,2,4,8,32,128,1024) | float32 | P2 |
| ST-SHAPE-008 | 8D Shape | (2,3,4,5,6,7,8,9) | float32 | P2 |

#### 3.1.4 不同参数组合测试

| 用例编号 | 测试场景 | 参数组合 | 数据类型 | 优先级 |
|---------|---------|---------|---------|--------|
| ST-PARAM-001 | 标准参数 | lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01 | float32 | P0 |
| ST-PARAM-002 | 极端参数 | lr=1.0, beta1=0.999, beta2=0.9999 | float32 | P1 |
| ST-PARAM-003 | 边界参数-epsilon | epsilon=1e-10 | float32 | P1 |
| ST-PARAM-004 | 边界参数-lr | lr=0.0 | float32 | P1 |
| ST-PARAM-005 | 边界参数-weight_decay | weight_decay=0.0 | float32 | P1 |
| ST-PARAM-006 | 边界参数-beta1 | beta1=0.0 | float32 | P2 |
| ST-PARAM-007 | 边界参数-beta2 | beta2=0.0 | float32 | P2 |
| ST-PARAM-008 | 混合边界 | epsilon=1e-10, weight_decay=0.0 | float32 | P2 |

#### 3.1.5 精度对比测试

| 用例编号 | 测试场景 | Shape | 数据类型 | 对比方法 | 优先级 |
|---------|---------|-------|---------|---------|--------|
| ST-PREC-001 | 与 CPU 参考对比 | (1024,) | float32 | numpy 实现 | P0 |
| ST-PREC-002 | 与 CPU 参考对比 | (128, 1024) | float32 | numpy 实现 | P0 |
| ST-PREC-003 | 与 CPU 参考对比 | (1024,) | float16 | numpy 实现 | P0 |
| ST-PREC-004 | 与 CPU 参考对比 | (1024,) | bfloat16 | numpy 实现 | P0 |
| ST-PREC-005 | 与 PyTorch 对比（可选） | (1024,) | float32 | torch.optim.AdamW | P1 |

### 3.2 边界条件测试

| 用例编号 | 测试场景 | 输入规格 | 预期结果 | 优先级 |
|---------|---------|---------|---------|--------|
| ST-BOUND-001 | 极小 Shape | (1,) | 正确处理标量 | P1 |
| ST-BOUND-002 | 极小 Shape | (8,) | 正确处理小数据量 | P1 |
| ST-BOUND-003 | 大 Shape | (1024, 1024, 1024) | 多次 UB 迭代 | P1 |
| ST-BOUND-004 | 特殊数值-epsilon=0 | epsilon=0 | 数值稳定性（可能警告） | P2 |
| ST-BOUND-005 | 特殊数值-lr=0 | lr=0 | var 不更新 | P1 |
| ST-BOUND-006 | 特殊数值-weight_decay=0 | weight_decay=0 | 无权重衰减 | P1 |
| ST-BOUND-007 | 非对齐 Shape | (1023, 513) | 正确处理尾部 | P1 |
| ST-BOUND-008 | 多维 Shape（8D） | (2,3,4,5,6,7,8,9) | 支持 8D | P2 |
| ST-BOUND-009 | 梯度全为 0 | grad=0 | m/v 逐渐衰减，var 逐渐衰减（如果有 weight_decay） | P2 |
| ST-BOUND-010 | 梯度全为 1 | grad=1 | 正确计算 | P2 |

### 3.3 性能测试

| 用例编号 | 测试场景 | Shape | 数据类型 | 性能指标 | 优先级 |
|---------|---------|-------|---------|---------|--------|
| ST-PERF-001 | 大 Shape 性能 | (1024, 1024, 1024) | float32 | 耗时 < X ms | P1 |
| ST-PERF-002 | 大 Shape 性能 | (1024, 1024, 1024) | float16 | 耗时 < X ms | P1 |
| ST-PERF-003 | 多核并行性能 | (4096, 4096) | float32 | 多核加速比 > Yx | P1 |
| ST-PERF-004 | 内存带宽利用率 | (1024, 1024, 1024) | float32 | 带宽利用率 > 60% | P1 |
| ST-PERF-005 | AI Core 利用率 | (1024, 1024, 1024) | float32 | AI Core 利用率 > 70% | P1 |

---

## 4. 精度标准

### 4.1 不同数据类型的误差容忍度

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) | 说明 |
|---------|----------------|----------------|------|
| **float32** | 1e-5 | 1e-8 | 基准精度，高精度要求 |
| **float16** | 1e-3 | 1e-5 | 低精度，注意数值稳定性 |
| **bfloat16** | 1e-2 | 1e-4 | 中等精度，数值范围大 |

### 4.2 精度对比方法

**参考框架**：本算子对标 PyTorch 的 `torch.optim.AdamW` 优化器，精度对比使用 PyTorch 的 `single_tensor_adamw` 方法作为参考实现（位于 `torch/optim/adamw.py`）。

**对比策略**：
- **主要参考**：PyTorch `torch.optim.AdamW`（使用 `torch.Tensor` 实现）
- **辅助参考**：NumPy 手动实现（用于验证和理解算法逻辑）

#### 4.2.1 PyTorch 参考实现（推荐）

```python
import torch
import math

def apply_adam_w_pytorch(
    var, m, v, grad, step,
    lr, beta1, beta2, epsilon, weight_decay,
    amsgrad=False, maximize=False, max_grad_norm=None
):
    """
    PyTorch 参考实现：对标 torch.optim.AdamW 的 single_tensor_adamw 方法
    
    参数映射：
        var -> param (待更新的权重参数)
        m -> exp_avg (一阶动量)
        v -> exp_avg_sq (二阶动量)
        max_grad_norm -> max_exp_avg_sq (AMSGrad 使用)
        grad -> grad (梯度)
        step -> step_t (迭代步数)
        lr -> lr (学习率)
        beta1 -> beta1 (一阶动量衰减率)
        beta2 -> beta2 (二阶动量衰减率)
        weight_decay -> weight_decay (权重衰减系数)
        epsilon -> eps (数值稳定性常数)
        amsgrad -> amsgrad (是否使用 AMSGrad)
        maximize -> maximize (是否最大化)
    """
    param = torch.tensor(var, requires_grad=False)
    exp_avg = torch.tensor(m, requires_grad=False)
    exp_avg_sq = torch.tensor(v, requires_grad=False)
    grad_t = torch.tensor(grad, requires_grad=False)
    
    if max_grad_norm is not None:
        max_exp_avg_sq = torch.tensor(max_grad_norm, requires_grad=False)
    
    step_t = int(step.item()) if isinstance(step, torch.Tensor) else int(step)
    
    # 1. maximize 模式
    if maximize:
        grad_t = -grad_t
    
    step_t += 1
    
    # 2. 解耦权重衰减（AdamW 特性）
    param.mul_(1 - lr * weight_decay)
    
    # 3. 动量更新
    exp_avg.lerp_(grad_t, 1 - beta1)  # m = beta1 * m + (1 - beta1) * grad
    exp_avg_sq.mul_(beta2).addcmul_(grad_t, grad_t, value=1 - beta2)  # v = beta2 * v + (1 - beta2) * g²
    
    # 4. 偏差校正
    bias_correction1 = 1 - beta1 ** step_t
    bias_correction2 = 1 - beta2 ** step_t
    step_size = lr / bias_correction1
    bias_correction2_sqrt = math.sqrt(bias_correction2)
    
    # 5. AMSGrad（可选）
    if amsgrad:
        torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
        denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt) + epsilon
    else:
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt) + epsilon
    
    # 6. 参数更新
    param.addcdiv_(exp_avg, denom, value=-step_size)
    
    result = {
        'var': param.numpy(),
        'm': exp_avg.numpy(),
        'v': exp_avg_sq.numpy(),
    }
    
    if amsgrad:
        result['max_grad_norm'] = max_exp_avg_sq.numpy()
    
    return result
```

#### 4.2.2 NumPy 参考实现（辅助验证）

```python
import numpy as np

def apply_adam_w_cpu(
    var, m, v, grad,
    lr, beta1, beta2, epsilon, weight_decay,
    beta1_power, beta2_power,
    amsgrad=False, maximize=False, max_grad_norm=None
):
    """
    CPU 参考实现：AdamW 参数更新
    
    参数:
        var: 待更新的权重参数（会被原地修改）
        m: 一阶动量（会被原地修改）
        v: 二阶动量（会被原地修改）
        grad: 梯度
        lr: 学习率
        beta1: 一阶动量衰减系数
        beta2: 二阶动量衰减系数
        epsilon: 数值稳定性常数
        weight_decay: 权重衰减系数
        beta1_power: β₁^{t-1}（会被原地修改）
        beta2_power: β₂^{t-1}（会被原地修改）
        amsgrad: 是否使用 AMSGrad
        maximize: 是否最大化目标函数
        max_grad_norm: AMSGrad 使用（会被原地修改）
    
    返回:
        var_new: 更新后的权重
        m_new: 更新后的一阶动量
        v_new: 更新后的二阶动量
        beta1_power_new: 更新后的 β₁^t
        beta2_power_new: 更新后的 β₂^t
        max_grad_norm_new: 更新后的 v 最大值（可选）
    """
    # 1. 梯度预处理
    if maximize:
        grad = -grad
    
    # 2. 动量更新
    m_new = beta1 * m + (1 - beta1) * grad
    v_new = beta2 * v + (1 - beta2) * grad * grad
    
    # 3. Beta Power 更新
    beta1_power_new = beta1_power * beta1
    beta2_power_new = beta2_power * beta2
    
    # 4. AMSGrad（可选）
    if amsgrad:
        v_new = np.maximum(v_new, max_grad_norm)
        max_grad_norm_new = v_new
    else:
        max_grad_norm_new = max_grad_norm
    
    # 5. 偏差校正
    m_hat = m_new / (1 - beta1_power_new)
    v_hat = v_new / (1 - beta2_power_new)
    
    # 6. 参数更新
    var_new = var - lr / (np.sqrt(v_hat) + epsilon) * m_hat - lr * weight_decay * var
    
    return var_new, m_new, v_new, beta1_power_new, beta2_power_new, max_grad_norm_new
```

#### 4.2.3 精度验证代码

```python
import numpy as np

def verify_precision(npu_result, cpu_result, dtype):
    """
    精度验证函数
    
    参数:
        npu_result: NPU 计算结果
        cpu_result: CPU 参考结果
        dtype: 数据类型
    
    返回:
        is_pass: 是否通过精度验证
        max_diff: 最大差异
        diff_ratio: 差异比例
    """
    # 设置精度标准
    if dtype == np.float32:
        rtol, atol = 1e-5, 1e-8
    elif dtype == np.float16:
        rtol, atol = 1e-3, 1e-5
    elif dtype == np.bfloat16:
        rtol, atol = 1e-2, 1e-4
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    # 计算差异
    diff = np.abs(npu_result - cpu_result)
    max_diff = np.max(diff)
    
    # 计算相对误差
    # 避免除零
    ref_abs = np.abs(cpu_result)
    ref_abs[ref_abs < atol] = atol  # 避免除零
    relative_diff = diff / ref_abs
    max_relative_diff = np.max(relative_diff)
    
    # 判断是否通过
    is_close = np.allclose(npu_result, cpu_result, rtol=rtol, atol=atol)
    
    # 计算差异比例（超过阈值的元素比例）
    threshold = atol + rtol * np.abs(cpu_result)
    diff_ratio = np.sum(diff > threshold) / diff.size
    
    return is_close, max_diff, max_relative_diff, diff_ratio
```

### 4.3 精度验收标准

#### 4.3.1 功能验收标准

| 验收项 | 标准 | 验证方法 |
|--------|------|---------|
| **基础功能** | 与 CPU 参考实现结果一致 | 所有 ST 正常用例通过 |
| **数据类型** | 所有支持的数据类型精度达标 | 精度测试用例通过 |
| **数值稳定性** | 无 NaN/Inf 产生 | 特殊数值测试用例通过 |
| **边界条件** | 正确处理边界情况 | 边界测试用例通过 |

#### 4.3.2 精度验收标准

| 数据类型 | 验收标准 | 说明 |
|---------|---------|------|
| **float32** | rtol < 1e-5, atol < 1e-8 | 100% 元素通过 |
| **float16** | rtol < 1e-3, atol < 1e-5 | 100% 元素通过 |
| **bfloat16** | rtol < 1e-2, atol < 1e-4 | 100% 元素通过 |

#### 4.3.3 性能验收标准

| 验收项 | 标准 | 说明 |
|--------|------|------|
| **单核性能** | 达标 | 与基准对比 |
| **多核扩展性** | 线性加速比 > 0.8 | 核数增加，性能成比例提升 |
| **内存带宽利用率** | > 60% | 充分利用内存带宽 |
| **AI Core 利用率** | > 70% | 充分利用计算资源 |

---

## 5. 测试用例表

### 5.1 L0 级别测试用例（门槛用例，≤50 个）

#### 5.1.1 功能测试用例（20 个）

| 用例编号 | 用例名称 | 测试类型 | 测试场景 | Shape | 数据类型 | 参数 | 预期结果 | 优先级 |
|---------|---------|---------|---------|-------|---------|------|---------|--------|
| L0-FUNC-001 | 标准 AdamW-fp32-1D | ST | 正常 | (1024,) | float32 | 标准 | PASS, rtol<1e-5 | P0 |
| L0-FUNC-002 | 标准 AdamW-fp32-2D | ST | 正常 | (128, 1024) | float32 | 标准 | PASS, rtol<1e-5 | P0 |
| L0-FUNC-003 | 标准 AdamW-fp16-1D | ST | 正常 | (1024,) | float16 | 标准 | PASS, rtol<1e-3 | P0 |
| L0-FUNC-004 | 标准 AdamW-bf16-1D | ST | 正常 | (1024,) | bfloat16 | 标准 | PASS, rtol<1e-2 | P0 |
| L0-FUNC-005 | maximize-fp32 | ST | 正常 | (1024,) | float32 | maximize=true | PASS | P0 |
| L0-FUNC-006 | AMSGrad-fp32 | ST | 正常 | (1024,) | float32 | amsgrad=true | PASS | P0 |
| L0-FUNC-007 | maximize+AMSGrad-fp32 | ST | 正常 | (1024,) | float32 | 两者 true | PASS | P0 |
| L0-FUNC-008 | 3D Shape-fp32 | ST | 正常 | (32, 128, 1024) | float32 | 标准 | PASS | P0 |
| L0-FUNC-009 | 4D Shape-fp32 | ST | 正常 | (8, 32, 128, 1024) | float32 | 标准 | PASS | P0 |
| L0-FUNC-010 | 非对齐 Shape-fp32 | ST | 边界 | (1023, 513) | float32 | 标准 | PASS | P0 |

#### 5.1.2 精度测试用例（15 个）

| 用例编号 | 用例名称 | 测试类型 | 测试场景 | Shape | 数据类型 | 参数 | 预期结果 | 优先级 |
|---------|---------|---------|---------|-------|---------|------|---------|--------|
| L0-PREC-001 | 精度对比-fp32-1D | ST | 精度 | (1024,) | float32 | 标准 | rtol<1e-5 | P0 |
| L0-PREC-002 | 精度对比-fp32-2D | ST | 精度 | (128, 1024) | float32 | 标准 | rtol<1e-5 | P0 |
| L0-PREC-003 | 精度对比-fp16-1D | ST | 精度 | (1024,) | float16 | 标准 | rtol<1e-3 | P0 |
| L0-PREC-004 | 精度对比-bf16-1D | ST | 精度 | (1024,) | bfloat16 | 标准 | rtol<1e-2 | P0 |
| L0-PREC-005 | 精度对比-fp32-maximize | ST | 精度 | (1024,) | float32 | maximize=true | rtol<1e-5 | P0 |

#### 5.1.3 异常测试用例（10 个）

| 用例编号 | 用例名称 | 测试类型 | 测试场景 | 输入 | 预期结果 | 优先级 |
|---------|---------|---------|---------|------|---------|--------|
| L0-EXCP-001 | 空指针测试 | UT | 异常 | var=nullptr | ACLNN_STATUS_PARAM_NULLPTR | P0 |
| L0-EXCP-002 | 数据类型不一致 | UT | 异常 | var=float32, m=float16 | ACLNN_STATUS_PARAM_INVALID | P0 |
| L0-EXCP-003 | 不支持的数据类型 | UT | 异常 | var=int32 | ACLNN_STATUS_PARAM_INVALID | P0 |
| L0-EXCP-004 | 形状不一致 | UT | 异常 | var=(1024,), m=(512,) | ACLNN_STATUS_PARAM_INVALID | P0 |
| L0-EXCP-005 | 维度超限 | UT | 异常 | var=(9D) | ACLNN_STATUS_PARAM_INVALID | P0 |

### 5.2 L1 级别测试用例（功能/精度/性能，500~700 个）

#### 5.2.1 数据类型组合测试（300 个）

**BC 组合测试策略**：
- 覆盖所有数据类型（float32, float16, bfloat16）
- 每种数据类型测试多种 shape
- 每种数据类型测试多种参数组合

**用例分布**：
- float32: 100 个用例
- float16: 100 个用例
- bfloat16: 100 个用例

#### 5.2.2 Shape 组合测试（200 个）

**Shape 测试策略**：
- 1D: 20 个用例（不同大小）
- 2D: 40 个用例（不同维度组合）
- 3D: 40 个用例
- 4D: 40 个用例
- 5D~8D: 40 个用例
- 非对齐: 20 个用例

#### 5.2.3 参数组合测试（100 个）

**参数测试策略**：
- 标准参数: 20 个用例
- 极端参数: 20 个用例
- 边界参数: 40 个用例（epsilon/lr/weight_decay/beta1/beta2 各 8 个）
- 混合边界: 20 个用例

### 5.3 L2 级别测试用例（异常用例，≤50 个）

#### 5.3.1 参数校验异常（20 个）

| 用例编号 | 用例名称 | 测试场景 | 输入 | 预期结果 |
|---------|---------|---------|------|---------|
| L2-EXCP-001 | 空指针-var | 空指针 | var=nullptr | ACLNN_STATUS_PARAM_NULLPTR |
| L2-EXCP-002 | 空指针-m | 空指针 | m=nullptr | ACLNN_STATUS_PARAM_NULLPTR |
| L2-EXCP-003 | 空指针-v | 空指针 | v=nullptr | ACLNN_STATUS_PARAM_NULLPTR |
| L2-EXCP-004 | 空指针-grad | 空指针 | grad=nullptr | ACLNN_STATUS_PARAM_NULLPTR |
| L2-EXCP-005 | 空指针-lr | 空指针 | lr=nullptr | ACLNN_STATUS_PARAM_NULLPTR |
| L2-EXCP-006 | 数据类型不一致-1 | 类型错误 | var=float32, m=float16 | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-007 | 数据类型不一致-2 | 类型错误 | var=float16, v=float32 | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-008 | 不支持的数据类型-int32 | 类型错误 | var=int32 | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-009 | 不支持的数据类型-int64 | 类型错误 | var=int64 | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-010 | 形状不一致-1 | 形状错误 | var=(1024,), m=(512,) | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-011 | 形状不一致-2 | 形状错误 | var=(128,1024), v=(64,512) | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-012 | 维度超限-1 | 维度错误 | var=(9D) | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-013 | 维度超限-2 | 维度错误 | var=(10D) | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-014 | 标量参数形状错误-lr | 形状错误 | lr=(2,3) | ACLNN_STATUS_PARAM_INVALID |
| L2-EXCP-015 | AMSGrad 约束 | 参数依赖 | amsgrad=true, max_grad_norm=nullptr | ACLNN_STATUS_PARAM_INVALID |

#### 5.3.2 边界条件异常（15 个）

| 用例编号 | 用例名称 | 测试场景 | 输入 | 预期结果 |
|---------|---------|---------|------|---------|
| L2-BOUND-001 | epsilon 为 0 | 特殊数值 | epsilon=0 | 警告（不报错） |
| L2-BOUND-002 | lr 为负数 | 数值范围 | lr=-0.001 | 可能报错或警告 |
| L2-BOUND-003 | beta1 超出范围 | 数值范围 | beta1=1.5 | 可能报错或警告 |
| L2-BOUND-004 | beta2 超出范围 | 数值范围 | beta2=-0.5 | 可能报错或警告 |
| L2-BOUND-005 | workspace 不足 | 内存错误 | workspaceSize < 需求 | ACLNN_STATUS_INTERNAL_ERROR |

#### 5.3.3 Host 实现异常（15 个）

| 用例编号 | 用例名称 | 测试场景 | 输入 | 预期结果 |
|---------|---------|---------|------|---------|
| L2-HOST-001 | Tiling 失败-核数为 0 | Tiling 错误 | coreNum=0 | Tiling 失败 |
| L2-HOST-002 | Tiling 失败-UB 大小为 0 | Tiling 错误 | ubSize=0 | Tiling 失败 |
| L2-HOST-003 | Tiling 失败-总元素为 0 | Tiling 错误 | totalNum=0 | Tiling 失败 |
| L2-HOST-004 | Tiling 失败-不支持的数据类型 | Tiling 错误 | dtype=int32 | Tiling 失败 |

---

## 6. 测试数据生成策略

### 6.1 随机数据生成规则

#### 6.1.1 张量数据生成

```python
import numpy as np

def generate_random_tensor(shape, dtype, seed=None):
    """
    生成随机张量数据
    
    参数:
        shape: 张量形状
        dtype: 数据类型
        seed: 随机种子（保证可重复性）
    
    返回:
        tensor: 随机生成的张量
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 根据数据类型选择生成范围
    if dtype == np.float32:
        # float32: 使用标准正态分布
        tensor = np.random.randn(*shape).astype(np.float32)
    elif dtype == np.float16:
        # float16: 避免数值溢出，使用较小的范围
        tensor = np.random.randn(*shape).astype(np.float16) * 0.1
    elif dtype == np.bfloat16:
        # bfloat16: 数值范围较大，可以使用标准正态分布
        tensor = np.random.randn(*shape).astype(np.bfloat16)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    return tensor
```

#### 6.1.2 标量参数生成

```python
def generate_scalar_params(dtype):
    """
    生成标量参数
    
    参数:
        dtype: 数据类型
    
    返回:
        params: 标量参数字典
    """
    if dtype == np.float32:
        dtype_np = np.float32
    elif dtype == np.float16:
        dtype_np = np.float16
    elif dtype == np.bfloat16:
        dtype_np = np.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    params = {
        'lr': np.array([0.001], dtype=dtype_np),
        'beta1': np.array([0.9], dtype=dtype_np),
        'beta2': np.array([0.999], dtype=dtype_np),
        'epsilon': np.array([1e-8], dtype=dtype_np),
        'weight_decay': np.array([0.01], dtype=dtype_np),
        'beta1_power': np.array([0.9], dtype=dtype_np),  # 初始值
        'beta2_power': np.array([0.999], dtype=dtype_np),  # 初始值
    }
    
    return params
```

### 6.2 特殊数值生成

#### 6.2.1 边界值生成

```python
def generate_boundary_params(dtype):
    """
    生成边界参数值
    
    参数:
        dtype: 数据类型
    
    返回:
        boundary_params: 边界参数列表
    """
    if dtype == np.float32:
        dtype_np = np.float32
    elif dtype == np.float16:
        dtype_np = np.float16
    elif dtype == np.bfloat16:
        dtype_np = np.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    boundary_params = [
        # epsilon 边界
        {'epsilon': np.array([0.0], dtype=dtype_np)},
        {'epsilon': np.array([1e-10], dtype=dtype_np)},
        
        # lr 边界
        {'lr': np.array([0.0], dtype=dtype_np)},
        {'lr': np.array([1.0], dtype=dtype_np)},
        
        # weight_decay 边界
        {'weight_decay': np.array([0.0], dtype=dtype_np)},
        {'weight_decay': np.array([0.1], dtype=dtype_np)},
        
        # beta1 边界
        {'beta1': np.array([0.0], dtype=dtype_np)},
        {'beta1': np.array([0.999], dtype=dtype_np)},
        
        # beta2 边界
        {'beta2': np.array([0.0], dtype=dtype_np)},
        {'beta2': np.array([0.9999], dtype=dtype_np)},
    ]
    
    return boundary_params
```

#### 6.2.2 极值生成

```python
def generate_extreme_params(dtype):
    """
    生成极值参数
    
    参数:
        dtype: 数据类型
    
    返回:
        extreme_params: 极值参数列表
    """
    if dtype == np.float32:
        dtype_np = np.float32
        max_val = np.finfo(np.float32).max
        min_val = np.finfo(np.float32).min
    elif dtype == np.float16:
        dtype_np = np.float16
        max_val = np.finfo(np.float16).max
        min_val = np.finfo(np.float16).min
    elif dtype == np.bfloat16:
        dtype_np = np.bfloat16
        max_val = np.finfo(np.bfloat16).max
        min_val = np.finfo(np.bfloat16).min
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    extreme_params = [
        # 极端学习率
        {'lr': np.array([1.0], dtype=dtype_np)},
        {'lr': np.array([0.0001], dtype=dtype_np)},
        
        # 极端 beta 值
        {'beta1': np.array([0.999], dtype=dtype_np)},
        {'beta2': np.array([0.9999], dtype=dtype_np)},
    ]
    
    return extreme_params
```

### 6.3 固定种子保证可重复性

```python
class TestDataGenerator:
    """测试数据生成器"""
    
    def __init__(self, seed=42):
        """
        初始化数据生成器
        
        参数:
            seed: 随机种子（默认 42）
        """
        self.seed = seed
        np.random.seed(seed)
    
    def generate_test_case(self, shape, dtype, case_id):
        """
        生成测试用例数据
        
        参数:
            shape: 张量形状
            dtype: 数据类型
            case_id: 用例 ID（用于生成不同的随机种子）
        
        返回:
            test_data: 测试数据字典
        """
        # 为每个用例设置不同的随机种子
        np.random.seed(self.seed + case_id)
        
        # 生成张量数据
        var = self.generate_random_tensor(shape, dtype)
        m = self.generate_random_tensor(shape, dtype)
        v = self.generate_random_tensor(shape, dtype)
        grad = self.generate_random_tensor(shape, dtype)
        
        # 生成标量参数
        scalar_params = self.generate_scalar_params(dtype)
        
        # 组装测试数据
        test_data = {
            'var': var,
            'm': m,
            'v': v,
            'grad': grad,
            **scalar_params,
            'amsgrad': False,
            'maximize': False,
        }
        
        return test_data
```

---

## 7. 分阶段测试规划

### 7.1 Phase 1 测试（基础功能）

**目标**: 验证算子基础功能正确性

**UT 测试范围**:
- op_kernel 核心计算测试（float32）
- 基础 Tiling 测试（标准 shape）

**ST 测试范围**:
- 基础 shape (1024,) + float32
- 标准 AdamW 参数组合
- 基础精度对比（与 CPU 参考对比）

**验收标准**:
- UT: 所有 op_kernel 测试通过
- ST: 基础功能用例通过，精度达标（rtol<1e-5）

**用例数量**: ~50 个

### 7.2 Phase 2 测试（功能完善）

**目标**: 验证算子完整功能覆盖

**UT 测试范围**:
- op_host Tiling 测试（多种 shape）
- op_kernel 多数据类型测试
- op_api 参数校验测试

**ST 测试范围**:
- 所有支持的数据类型（float16, bfloat16）
- 边界条件测试（特殊参数值）
- 多维 shape 测试（2D, 3D, 4D）
- 非对齐 shape 测试
- maximize 模式测试
- AMSGrad 模式测试

**验收标准**:
- UT: 覆盖率达标（>80%）
- ST: 所有功能用例通过，精度达标

**用例数量**: ~400 个

### 7.3 Phase 3 测试（性能优化）

**目标**: 验证算子性能指标

**UT 测试范围**:
- 保持 Phase 2 的测试通过

**ST 测试范围**:
- 大 shape 性能测试（(1024, 1024, 1024)）
- 性能对比（优化前后）
- 精度回归测试（确保优化不影响精度）
- 多核并行性能测试
- 内存带宽利用率测试

**验收标准**:
- UT: 保持通过
- ST: 性能达标，精度无回归

**用例数量**: ~150 个

---

## 8. 测试代码目录结构

```
my_apply_adam_w_v2/
├── tests/
│   ├── CMakeLists.txt              # 测试构建配置
│   ├── ut/                         # 单元测试
│   │   ├── CMakeLists.txt
│   │   ├── op_api/                 # op_api 测试
│   │   │   ├── CMakeLists.txt
│   │   │   ├── test_my_apply_adam_w_v2_api.cpp
│   │   │   └── test_my_apply_adam_w_v2_check_params.cpp
│   │   ├── op_host/                # op_host 测试
│   │   │   ├── CMakeLists.txt
│   │   │   ├── test_my_apply_adam_w_v2_tiling.cpp
│   │   │   └── test_my_apply_adam_w_v2_infershape.cpp
│   │   └── op_kernel/              # op_kernel 测试
│   │       ├── CMakeLists.txt
│   │       ├── test_my_apply_adam_w_v2_kernel_fp32.cpp
│   │       ├── test_my_apply_adam_w_v2_kernel_fp16.cpp
│   │       └── test_my_apply_adam_w_v2_kernel_bf16.cpp
│   └── st/                         # 系统测试
│       ├── CMakeLists.txt
│       ├── conftest.py             # pytest 配置
│       ├── test_my_apply_adam_w_v2_st.py
│       ├── golden_generator.py     # CPU 参考实现
│       ├── test_cases/
│       │   ├── test_function.py    # 功能测试
│       │   ├── test_precision.py   # 精度测试
│       │   ├── test_boundary.py    # 边界测试
│       │   └── test_performance.py # 性能测试
│       └── test_data/              # 测试数据
│           ├── test_cases_l0.csv
│           ├── test_cases_l1.csv
│           └── test_cases_l2.csv
```

### 8.1 UT 测试代码模板

#### 8.1.1 op_api 测试模板

```cpp
// tests/ut/op_api/test_my_apply_adam_w_v2_api.cpp

#include <gtest/gtest.h>
#include "aclnn_my_apply_adam_w_v2.h"

class MyApplyAdamWV2ApiTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化测试环境
    }
    
    void TearDown() override {
        // 清理测试环境
    }
};

TEST_F(MyApplyAdamWV2ApiTest, TestNullPtr) {
    // 测试空指针
    aclTensor* var = nullptr;
    // ... 其他参数
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus status = aclnnMyApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, /* ... */,
        &workspaceSize, &executor);
    
    EXPECT_EQ(status, ACLNN_STATUS_PARAM_NULLPTR);
}

// 更多测试用例...
```

#### 8.1.2 op_host 测试模板

```cpp
// tests/ut/op_host/test_my_apply_adam_w_v2_tiling.cpp

#include <gtest/gtest.h>
#include "my_apply_adam_w_v2_tiling.h"

class MyApplyAdamWV2TilingTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化测试环境
    }
};

TEST_F(MyApplyAdamWV2TilingTest, TestSingleCore) {
    // 测试单核 Tiling
    int64_t totalNum = 1024;
    int64_t coreNum = 1;
    uint64_t ubSize = 1024 * 1024;  // 1MB
    ge::DataType dataType = ge::DT_FLOAT;
    
    MyApplyAdamWV2TilingData tiling;
    // 调用 Tiling 计算
    // ...
    
    EXPECT_EQ(tiling.usedCoreNum, 1);
    EXPECT_EQ(tiling.blockFactor, 1024);
}

// 更多测试用例...
```

#### 8.1.3 op_kernel 测试模板

```cpp
// tests/ut/op_kernel/test_my_apply_adam_w_v2_kernel_fp32.cpp

#include <gtest/gtest.h>
#include "my_apply_adam_w_v2.h"

class MyApplyAdamWV2KernelTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化测试环境
    }
};

TEST_F(MyApplyAdamWV2KernelTest, TestStandardAdamW) {
    // 测试标准 AdamW 更新
    // 准备输入数据
    std::vector<float> var = {/* ... */};
    std::vector<float> m = {/* ... */};
    std::vector<float> v = {/* ... */};
    std::vector<float> grad = {/* ... */};
    
    // 调用 Kernel
    // ...
    
    // 验证结果
    // EXPECT_NEAR(...)
}

// 更多测试用例...
```

### 8.2 ST 测试代码模板

#### 8.2.1 golden_generator.py 模板

```python
# tests/st/golden_generator.py

import numpy as np

def apply_adam_w_cpu(
    var, m, v, grad,
    lr, beta1, beta2, epsilon, weight_decay,
    beta1_power, beta2_power,
    amsgrad=False, maximize=False, max_grad_norm=None
):
    """
    CPU 参考实现：AdamW 参数更新
    """
    # 1. 梯度预处理
    if maximize:
        grad = -grad
    
    # 2. 动量更新
    m_new = beta1 * m + (1 - beta1) * grad
    v_new = beta2 * v + (1 - beta2) * grad * grad
    
    # 3. Beta Power 更新
    beta1_power_new = beta1_power * beta1
    beta2_power_new = beta2_power * beta2
    
    # 4. AMSGrad（可选）
    if amsgrad:
        v_new = np.maximum(v_new, max_grad_norm)
        max_grad_norm_new = v_new
    else:
        max_grad_norm_new = max_grad_norm
    
    # 5. 偏差校正
    m_hat = m_new / (1 - beta1_power_new)
    v_hat = v_new / (1 - beta2_power_new)
    
    # 6. 参数更新
    var_new = var - lr / (np.sqrt(v_hat) + epsilon) * m_hat - lr * weight_decay * var
    
    return var_new, m_new, v_new, beta1_power_new, beta2_power_new, max_grad_norm_new
```

#### 8.2.2 pytest 测试模板

```python
# tests/st/test_cases/test_function.py

import pytest
import numpy as np
import aclruntime
from golden_generator import apply_adam_w_cpu

class TestMyApplyAdamWV2Function:
    """功能测试"""
    
    def test_standard_adam_w_fp32(self):
        """测试标准 AdamW - float32"""
        # 准备输入数据
        shape = (1024,)
        dtype = np.float32
        
        var = np.random.randn(*shape).astype(dtype)
        m = np.random.randn(*shape).astype(dtype)
        v = np.random.randn(*shape).astype(dtype)
        grad = np.random.randn(*shape).astype(dtype)
        
        # 标量参数
        lr = np.array([0.001], dtype=dtype)
        beta1 = np.array([0.9], dtype=dtype)
        beta2 = np.array([0.999], dtype=dtype)
        epsilon = np.array([1e-8], dtype=dtype)
        weight_decay = np.array([0.01], dtype=dtype)
        beta1_power = np.array([0.9], dtype=dtype)
        beta2_power = np.array([0.999], dtype=dtype)
        
        # 调用 NPU 算子
        # npu_result = aclruntime.my_apply_adam_w_v2(...)
        
        # 调用 CPU 参考实现
        cpu_result = apply_adam_w_cpu(
            var, m, v, grad,
            lr[0], beta1[0], beta2[0], epsilon[0], weight_decay[0],
            beta1_power[0], beta2_power[0]
        )
        
        # 验证精度
        # rtol = 1e-5
        # atol = 1e-8
        # np.testing.assert_allclose(npu_result[0], cpu_result[0], rtol=rtol, atol=atol)
        
    # 更多测试用例...
```

---

## 9. 测试验收流程

### 9.1 Phase 验收流程

```
Phase 1 验收:
├─ UT 验收
│  ├─ op_kernel 测试通过
│  └─ Tiling 基础测试通过
└─ ST 验收
   ├─ 基础功能用例通过
   └─ 基础精度达标

Phase 2 验收:
├─ UT 验收
│  ├─ 所有 UT 测试通过
│  └─ 覆盖率 > 80%
└─ ST 验收
   ├─ 所有功能用例通过
   ├─ 所有精度用例通过
   └─ 边界条件用例通过

Phase 3 验收:
├─ UT 验收
│  └─ 保持通过（无回归）
└─ ST 验收
   ├─ 性能测试通过
   └─ 精度无回归
```

### 9.2 最终验收清单

- [ ] **功能验收**
  - [ ] 支持所有声明的数据类型（float16, float32, bfloat16）
  - [ ] 正确实现 AdamW 更新公式
  - [ ] 支持 AMSGrad 变体（amsgrad=true）
  - [ ] 支持 maximize 模式
  - [ ] 支持多维度张量（1-8 维）
  - [ ] 正确处理边界条件

- [ ] **精度验收**
  - [ ] float32: rtol < 1e-5, atol < 1e-8
  - [ ] float16: rtol < 1e-3, atol < 1e-5
  - [ ] bfloat16: rtol < 1e-2, atol < 1e-4
  - [ ] 数值稳定性测试通过（无 NaN/Inf）

- [ ] **性能验收**
  - [ ] 单核性能达标
  - [ ] 多核扩展性良好
  - [ ] 内存带宽利用率 > 60%
  - [ ] AI Core 利用率 > 70%

- [ ] **UT 验收**
  - [ ] 所有 UT 测试通过
  - [ ] 代码覆盖率 > 80%

- [ ] **ST 验收**
  - [ ] 所有 ST 测试通过
  - [ ] L0 级别用例全部通过
  - [ ] L1 级别用例通过率 > 95%
  - [ ] L2 级别用例全部通过

---

## 10. 测试用例统计

### 10.1 总体统计

| 测试级别 | 用例数量 | 测试类型 | 优先级 |
|---------|---------|---------|--------|
| **L0** | 50 | 功能 + 精度 + 异常 | P0 |
| **L1** | 600 | 功能 + 精度 + 边界 + 性能 | P0/P1 |
| **L2** | 50 | 异常 | P2 |
| **总计** | **700** | - | - |

### 10.2 分类统计

| 测试类型 | L0 | L1 | L2 | 总计 |
|---------|----|----|----|----|
| **功能测试** | 20 | 200 | 0 | 220 |
| **精度测试** | 15 | 150 | 0 | 165 |
| **边界测试** | 0 | 100 | 15 | 115 |
| **性能测试** | 0 | 50 | 0 | 50 |
| **异常测试** | 10 | 0 | 35 | 45 |
| **参数组合** | 5 | 100 | 0 | 105 |
| **总计** | **50** | **600** | **50** | **700** |

### 10.3 Phase 分布

| Phase | 用例数量 | 测试重点 | 验收标准 |
|-------|---------|---------|---------|
| **Phase 1** | 50 | 基础功能 + 基础精度 | UT 通过 + ST 基础通过 |
| **Phase 2** | 400 | 完整功能 + 精度 + 边界 | UT 覆盖率 > 80% + ST 全通过 |
| **Phase 3** | 150 | 性能 + 精度回归 | 性能达标 + 无精度回归 |
| **L2 异常** | 50 | 异常场景 | UT 全通过 |
| **总计** | **650** | - | - |

---

**文档版本**: v1.0  
**最后更新**: 2026-03-09  
**作者**: CANNBot
