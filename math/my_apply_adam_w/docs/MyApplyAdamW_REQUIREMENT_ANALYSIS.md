 # MyApplyAdamW 需求文档

## 1. 基本信息

| 项目 | 内容 |
|-----|------|
| **算子名称** | MyApplyAdamW |
| **数学公式** | 见第2节 |
| **仓规划** | ops-math/math/MyApplyAdamW |
| **开发来源** | 对标 TensorFlow ApplyAdamW |
| **目标芯片** | Ascend910B |

## 2. 算子功能描述

### 2.1 功能概述

MyApplyAdamW 是 AdamW 优化器的应用算子，用于在模型训练过程中更新模型参数。AdamW（Adam with Weight Decay）是一种自适应学习率优化算法，它在 Adam 优化器的基础上改进了权重衰减的实现方式，解决了 Adam 中权重衰减与自适应学习率耦合的问题。

### 2.2 数学公式

**标准 AdamW 算法**：

```
输入：var（参数）, m（一阶矩）, v（二阶矩）, grad（梯度）
标量参数：lr（学习率）, beta1（一阶矩衰减率）, beta2（二阶矩衰减率）, epsilon（数值稳定性）, weight_decay（权重衰减）

步骤：
1. m = beta1 * m + (1 - beta1) * grad          // 一阶矩估计（动量）
2. v = beta2 * v + (1 - beta2) * grad^2        // 二阶矩估计（梯度平方动量）
3. var = var - lr * (m / (sqrt(v) + epsilon) + weight_decay * var)  // 参数更新

注意：标准 AdamW 不使用偏差修正，这是与 Adam 的主要区别之一
```

**TensorFlow ApplyAdamW 实现**：

根据 TensorFlow 官方实现，ApplyAdamW 算子支持以下功能：
- 支持一阶矩和二阶矩的更新
- 支持权重衰减
- 支持梯度裁剪（可选）
- 支持学习率衰减（可选）
- 支持AMSGrad变体（可选）

**对标实现的公式**：

```math
m_{t} = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t

v_{t} = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2

\hat{m}_t = \frac{m_t}{1 - \beta_1^t}  // 偏差修正（可选）

\hat{v}_t = \frac{v_t}{1 - \beta_2^t}  // 偏差修正（可选）

\theta_t = \theta_{t-1} - lr \cdot \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \cdot \theta_{t-1}\right)
```

其中：
- θ：模型参数（var）
- m：一阶矩估计
- v：二阶矩估计
- g：梯度（grad）
- lr：学习率
- β₁：一阶矩衰减率（通常 0.9）
- β₂：二阶矩衰减率（通常 0.999）
- ε：数值稳定性常数（通常 1e-8）
- λ：权重衰减系数（weight_decay）

### 2.3 与 Adam 的主要区别

AdamW 与 Adam 的主要区别在于权重衰减的实现方式：

**Adam**：
```
var = var - lr * (m_hat / (sqrt(v_hat) + epsilon)) - lr * weight_decay * var
```

**AdamW**：
```
var = var - lr * (m_hat / (sqrt(v_hat) + epsilon) + weight_decay * var)
```

关键区别：AdamW 将权重衰减项直接加到梯度更新中，而不是作为独立的 L2 正则化项。

## 3. 输入输出规格

### 3.1 输入张量

| 参数名 | 类型 | 形状 | 描述 | 数据类型 |
|-------|------|------|------|---------|
| **var** | 输入/输出 | [N] | 模型参数张量，需要更新的权重 | fp16, fp32, bf16 |
| **m** | 输入/输出 | [N] | 一阶矩估计（梯度动量），与 var 同形状 | fp16, fp32, bf16 |
| **v** | 输入/输出 | [N] | 二阶矩估计（梯度平方动量），与 var 同形状 | fp16, fp32, bf16 |
| **grad** | 输入 | [N] | 梯度张量，与 var 同形状 | fp16, fp32, bf16 |

### 3.2 标量参数

| 参数名 | 类型 | 描述 | 默认值 | 取值范围 |
|-------|------|------|--------|---------|
| **lr** | 标量 | 学习率 | 必需 | (0, +∞) |
| **beta1** | 标量 | 一阶矩衰减率 | 0.9 | [0, 1) |
| **beta2** | 标量 | 二阶矩衰减率 | 0.999 | [0, 1) |
| **epsilon** | 标量 | 数值稳定性常数 | 1e-8 | (0, +∞) |
| **weight_decay** | 标量 | 权重衰减系数 | 0.01 | [0, +∞) |
| **step** | 标量 | 当前训练步数（用于偏差修正） | 可选 | [1, +∞) |

### 3.3 可选属性

| 属性名 | 类型 | 描述 | 默认值 |
|-------|------|------|--------|
| **use_locking** | bool | 是否使用锁保护更新操作 | false |
| **use_nesterov** | bool | 是否使用 Nesterov 动量 | false |
| **amsgrad** | bool | 是否使用 AMSGrad 变体 | false |

### 3.4 输出张量

| 参数名 | 类型 | 形状 | 描述 | 数据类型 |
|-------|------|------|------|---------|
| **var** | 输出 | [N] | 更新后的模型参数 | 同输入 var |
| **m** | 输出 | [N] | 更新后的一阶矩估计 | 同输入 m |
| **v** | 输出 | [N] | 更新后的二阶矩估计 | 同输入 v |

**注意**：var、m、v 既是输入也是输出，采用原地更新方式。

### 3.5 Shape 关系

- var、m、v、grad 四个张量的形状必须完全相同
- 支持 ND 格式（任意维度）
- 支持 dynamic shape

## 4. 数据类型支持

### 4.1 支持的数据类型

| 数据类型 | 是否支持 | 优先级 | 说明 |
|---------|---------|--------|------|
| **fp32** | ✅ | 高 | 训练场景主要使用，精度最高 |
| **fp16** | ✅ | 高 | 训练场景主要使用，显存占用小 |
| **bf16** | ✅ | 中 | 训练场景常用，动态范围大 |
| int8 | ❌ | - | 优化器不支持整型 |
| int32 | ❌ | - | 优化器不支持整型 |

### 4.2 数据类型推导规则

1. **输入一致性**：var、m、v、grad 必须为相同数据类型
2. **输出类型**：输出 var、m、v 与输入类型相同
3. **标量类型**：lr、beta1、beta2、epsilon、weight_decay 等标量参数通常为 fp32 类型
4. **混合精度**：支持混合精度训练场景（如 fp16 参数 + fp32 主副本）

### 4.3 精度要求

| 数据类型 | diff_thd | pct_thd | 说明 |
|---------|----------|---------|------|
| **fp16** | 0.001 | 0.001 | 双千分之一误差容忍度 |
| **fp32** | 0.0001 | 0.0001 | 双万分之一误差容忍度 |
| **bf16** | 0.004 | 0.004 | 双千分之四误差容忍度 |

## 5. 目标环境

### 5.1 服务器类型

| 项目 | 规格 |
|-----|------|
| **芯片类型** | Ascend910B |
| **AI Core 数量** | 24（最大可用） |
| **AIC 数量** | 24 |
| **AIV 数量** | 48 |
| **UB 大小** | 128KB/核 |
| **支持指令集** | arch32 (A2架构) |

### 5.2 CANN 版本

| 项目 | 版本 |
|-----|------|
| **CANN 版本** | 8.5.0 |
| **Ascend C 版本** | 对应 CANN 8.5.0 |
| **Python 版本** | 3.9+ |

### 5.3 开发环境

| 项目 | 路径/版本 |
|-----|----------|
| **CANN 安装目录** | /home/developer/Ascend |
| **算子仓路径** | ops-math/math/MyApplyAdamW |
| **构建系统** | CMake + make |

## 6. 约束条件

### 6.1 功能约束

1. **输入输出关系**：
   - var、m、v、grad 必须具有相同的形状和数据类型
   - 不支持广播操作
   - 所有张量必须位于相同设备上

2. **数值约束**：
   - epsilon 必须 > 0，避免除零错误
   - beta1、beta2 必须 ∈ [0, 1)
   - lr 必须 > 0
   - weight_decay 必须 ≥ 0

3. **内存约束**：
   - 需要同时访问 var、m、v、grad 四个张量
   - UB 空间限制：需要考虑四个张量的切分策略

### 6.2 性能约束

1. **内存访问**：
   - 四次输入读取（var、m、v、grad）
   - 三次输出写入（var、m、v）
   - 需要优化内存访问模式

2. **计算密度**：
   - 每个元素需要多次算术运算（加、减、乘、除、开方）
   - 计算密集型算子

### 6.3 特殊约束

1. **原子操作**：不支持多核并行更新同一位置（use_locking 暂不实现）
2. **梯度裁剪**：Phase 1 不实现，后续可扩展
3. **AMSGrad**：Phase 1 不实现，后续可扩展

## 7. 性能预期

### 7.1 性能指标

| 指标 | 目标值 | 说明 |
|-----|--------|------|
| **计算吞吐** | > 80% AI Core 利用率 | 相对于理论峰值 |
| **内存带宽** | > 70% 带宽利用率 | 考虑多次内存访问 |
| **启动延迟** | < 10 us | 算子启动开销 |

### 7.2 性能优化方向

1. **双缓冲**：GM ↔ UB 双缓冲搬运
2. **流水线**：多阶段流水线并行
3. **向量化**：充分利用 Vector 指令
4. **内存合并**：优化内存访问模式

## 8. 可行性评估

### 8.1 技术可行性

| 评估项 | 结论 | 说明 |
|--------|------|------|
| **算子复杂度** | ⭐⭐⭐⭐ | 中等复杂度，涉及多个张量的原地更新 |
| **API 可用性** | ✅ | Ascend C 支持所有必要算术运算 |
| **内存管理** | ⚠️ | 需要优化四张量的内存访问策略 |
| **性能优化** | ✅ | 可通过双缓冲、流水线等技术优化 |

### 8.2 参考实现

**ops-math 仓库参考**：
- `assign_add`：原地更新算子参考
- `add`、`mul`、`div`、`sqrt`：基本算术运算参考

**TensorFlow 参考实现**：
```python
# TensorFlow ApplyAdamW 伪代码
def apply_adam_w(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay):
    # 一阶矩更新
    m = beta1 * m + (1 - beta1) * grad
    
    # 二阶矩更新
    v = beta2 * v + (1 - beta2) * grad * grad
    
    # 参数更新（包含权重衰减）
    var = var - lr * (m / (sqrt(v) + epsilon) + weight_decay * var)
    
    return var, m, v
```

### 8.3 风险点识别

| 风险项 | 风险等级 | 缓解措施 |
|--------|---------|---------|
| **数值精度** | 中 | 使用高精度中间变量（fp32累加） |
| **内存带宽** | 中 | 双缓冲+流水线优化 |
| **动态Shape** | 低 | 支持动态shape，按实际shape分核 |
| **边界条件** | 低 | 尾块处理，对齐要求 |

### 8.4 开发建议

1. **Phase 1**：实现基本 AdamW 更新逻辑（单TilingKey，固定参数）
2. **Phase 2**：支持多数据类型，优化边界处理
3. **Phase 3**：性能优化（双缓冲、流水线、内存合并）

## 9. 测试策略建议

### 9.1 功能测试

- ✅ 基本功能：验证 AdamW 更新公式的正确性
- ✅ 边界条件：大 shape、小 shape、非对齐 shape
- ✅ 数据类型：fp16、fp32、bf16
- ✅ 数值范围：大值、小值、零值、极值

### 9.2 精度测试

- ✅ 对标 TensorFlow ApplyAdamW
- ✅ 对标 PyTorch AdamW
- ✅ 数值稳定性测试（epsilon 测试）

### 9.3 性能测试

- ✅ 不同 shape 下的性能数据
- ✅ AI Core 利用率
- ✅ 内存带宽利用率

## 10. 开发计划

### 10.1 阶段规划

| 阶段 | 任务 | 预计工作量 |
|-----|------|----------|
| **设计阶段** | 需求分析、方案设计、测试设计 | 1-2 天 |
| **Phase 1** | 基础功能开发（单TilingKey，fp32） | 2-3 天 |
| **Phase 2** | 功能完善（多数据类型，边界处理） | 2-3 天 |
| **Phase 3** | 性能优化（双缓冲，流水线） | 1-2 天 |
| **验收阶段** | 精度验收、性能验收 | 1 天 |

### 10.2 交付物

- [ ] 需求文档（本文档）
- [ ] 详细设计文档
- [ ] 测试设计文档
- [ ] 算子实现代码（op_kernel, op_host）
- [ ] 测试用例（UT, ST）
- [ ] README 文档

## 11. 参考文档

### 11.1 官方文档

- [TensorFlow ApplyAdamW API](https://www.tensorflow.org/api_docs/python/tf/raw_ops/ApplyAdamW)
- [PyTorch AdamW](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)

### 11.2 CANN 文档

- Ascend C API 文档：`asc-devkit/docs/api/context/`
- 算子开发指南：`ops-math/docs/`
- 示例代码：`ops-math/examples/add_example/`

### 11.3 ops-math 参考算子

- `assign_add`：原地更新算子参考
- `add`、`mul`、`div`：基本算术运算参考
- `sqrt`：平方根运算参考

---

**文档版本**：v1.0
**创建时间**：2026-03-02
**最后更新**：2026-03-02
**作者**：ascendc-operator-architect
