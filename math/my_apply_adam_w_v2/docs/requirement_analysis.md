# my_apply_adam_w_v2 算子需求分析文档

## 1. 算子概述

### 1.1 基本信息
- **算子名称**: my_apply_adam_w_v2
- **算子类型**: Math（优化器算子）
- **目标架构**: Ascend 910B（**仅支持 Ascend910B**，不支持 Ascend950 或其他架构）
- **对标框架算子**: PyTorch `torch.optim.AdamW` 优化器
- **框架参考实现**: PyTorch 的 `single_tensor_adamw` 方法（位于 `torch/optim/adamw.py`）
- **CANN 参考实现**: `aclnnApplyAdamWV2` (CANN 8.5.0，位于 `ops-nn/optim/apply_adam_w_v2`)
- **开发时间**: 2026-03-08
- **架构适配说明**: 本算子仅针对 Ascend910B 进行优化和实现，不使用 ATVOSS 框架

### 1.2 功能说明
my_apply_adam_w_v2 实现 AdamW 优化器的参数更新功能，用于深度学习模型训练。AdamW 是 Adam 优化器的改进版本，通过解耦权重衰减（decoupled weight decay）机制，提供更好的泛化性能。

### 1.3 支持的数据类型
- float16
- float32
- bfloat16

---

## 2. 数学原理

### 2.1 标准更新公式

#### 梯度预处理
```
g_t = { -g_t     if maximize = true
      { g_t      if maximize = false
```

#### 一阶动量更新
```
m_t = β₁ · m_{t-1} + (1 - β₁) · g_t
```

#### 二阶动量更新
```
v_t = β₂ · v_{t-1} + (1 - β₂) · g_t²
```

#### 偏差校正项
```
β₁^t = β₁^{t-1} × β₁
β₂^t = β₂^{t-1} × β₂
```

#### AMSGrad 支持（可选）
```
v_t = { max(maxGradNorm, v_t)    if amsgrad = true
      { v_t                       if amsgrad = false
```

#### 偏差校正
```
m̂_t = m_t / (1 - β₁^t)
v̂_t = v_t / (1 - β₂^t)
```

#### 参数更新（AdamW 核心公式）
```
θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t - η · λ · θ_t
```

其中：
- **θ**: 模型参数（var）
- **m**: 一阶动量（梯度的指数移动平均）
- **v**: 二阶动量（梯度平方的指数移动平均）
- **g**: 梯度
- **η (lr)**: 学习率
- **β₁ (beta1)**: 一阶动量衰减系数（通常 0.9）
- **β₂ (beta2)**: 二阶动量衰减系数（通常 0.999）
- **ε (epsilon)**: 数值稳定性常数（通常 1e-8）
- **λ (weight_decay)**: 权重衰减系数

### 2.2 AdamW 与标准 Adam 的区别

#### 标准 Adam
```
θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t
```
权重衰减通过在梯度上添加 `λ·θ` 实现：
```
grad = grad + λ·θ
```

#### AdamW
```
θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t - η·λ·θ_t
```
权重衰减直接在参数更新公式中实现，与梯度更新解耦。

#### 优势
1. **更好的泛化性能**: 解耦权重衰减避免了对动量的影响
2. **更稳定的训练**: 权重衰减不受梯度缩放影响
3. **可重现性**: 与 L2 正则化等价，便于迁移

### 2.3 AMSGrad 变体

AMSGrad 通过维护历史最大二阶动量来解决 Adam 的收敛问题：
```
v_t = max(v_{t-1}, v_t)  # 保存最大值
```

---

## 3. 接口定义

### 3.1 输入张量

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| **var** | aclTensor* | [N1, N2, ..., N8] | float16/float32/bfloat16 | 待更新的权重参数（θ），同时也是输出 |
| **m** | aclTensor* | 同 var | 同 var | 一阶动量，同时也是输出 |
| **v** | aclTensor* | 同 var | 同 var | 二阶动量，同时也是输出 |
| **grad** | aclTensor* | 同 var | 同 var | 梯度数据（g_t） |

### 3.2 标量参数（以 Tensor 形式传入）

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| **beta1_power** | aclTensor* | [1] | 同 var | β₁^{t-1}，更新后返回 β₁^t |
| **beta2_power** | aclTensor* | [1] | 同 var | β₂^{t-1}，更新后返回 β₂^t |
| **lr** | aclTensor* | [1] | 同 var | 学习率（η） |
| **weight_decay** | aclTensor* | [1] | 同 var | 权重衰减系数（λ） |
| **beta1** | aclTensor* | [1] | 同 var | 一阶动量衰减系数 |
| **beta2** | aclTensor* | [1] | 同 var | 二阶动量衰减系数 |
| **epsilon** | aclTensor* | [1] | 同 var | 数值稳定性常数（ε） |

### 3.3 可选参数

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| **max_grad_norm** | aclTensor* | 同 var | 同 var | AMSGrad 使用，保存 v 的历史最大值 |

### 3.4 布尔属性

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| **amsgrad** | bool | false | 是否使用 AMSGrad 变体 |
| **maximize** | bool | false | 是否最大化目标函数（梯度取反） |

### 3.5 输出张量

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| **var** | aclTensor* | 同输入 | 同输入 | 更新后的权重 |
| **m** | aclTensor* | 同输入 | 同输入 | 更新后的一阶动量 |
| **v** | aclTensor* | 同输入 | 同输入 | 更新后的二阶动量 |
| **beta1_power** | aclTensor* | [1] | 同输入 | 更新后的 β₁^t |
| **beta2_power** | aclTensor* | [1] | 同输入 | 更新后的 β₂^t |
| **max_grad_norm** | aclTensor* | 同输入（可选） | 同输入 | 更新后的 v 最大值（amsgrad=true 时） |

---

## 4. 硬件约束

### 4.1 Ascend 910B 硬件特性

| 特性项 | 规格 | 影响 |
|--------|------|------|
| **AI Core 数量** | 多核 | 支持多核并行计算 |
| **Unified Buffer (UB)** | ~1MB/Core | 限制单次处理的数据块大小 |
| **内存对齐** | 32 字节 | 数据地址必须 32 字节对齐 |
| **矢量计算单元** | 支持 | 适合向量化计算 |

### 4.2 数据类型约束

1. **所有输入张量的数据类型必须一致**
2. **支持的数据类型**: float16, float32, bfloat16
3. **标量参数必须与张量数据类型一致**

### 4.3 形状约束

1. **var、m、v、grad 的形状必须完全相同**
2. **支持 1-8 维张量**
3. **标量参数的 shape 必须为 [1]**
4. **支持 ND（N-dimensional）格式**

### 4.4 内存约束

1. **UB 容量限制**: 单次计算的数据量受 UB 大小限制
2. **需要 Tiling**: 大张量需要分块处理
3. **内存对齐**: 所有 Tensor 地址需 32 字节对齐

---

## 5. 性能优化点

### 5.1 计算特点分析

#### 计算密集型操作
- **逐元素乘法**: `m_t = β₁·m_{t-1} + (1-β₁)·g_t`
- **逐元素平方**: `g_t²`
- **逐元素开方**: `√v̂_t`
- **逐元素除法**: `η/(√v̂_t + ε)`

#### 内存访问模式
- **连续读取**: var, m, v, grad（输入）
- **连续写入**: var, m, v（输出）
- **广播标量**: lr, beta1, beta2, epsilon, weight_decay

### 5.2 优化策略

#### 5.2.1 Tiling 策略

**目标**: 将大张量分块处理，适配 UB 大小

**方案**:
1. **Block 级切分**: 按数据量切分为多个 Block
2. **每个 Block 大小**: 考虑 UB 容量，预留中间计算缓冲
3. **Last Block 处理**: 支持非对齐的尾部数据

**预估 UB 占用**:
```
每个 Block 需要的 UB:
- var (输入+输出): block_size
- m (输入+输出): block_size
- v (输入+输出): block_size
- grad (输入): block_size
- 中间结果 (g_t², m̂_t, v̂_t, temp): ~3*block_size

总计: ~7*block_size
```

**推荐 block_size**: 
- float32: ~64KB (16384 elements)
- float16/bfloat16: ~128KB (65536 elements)

#### 5.2.2 双缓冲优化

**目标**: 隐藏内存访问延迟，提高计算利用率

**方案**:
1. **Ping-Pong 缓冲**: 两个缓冲区交替使用
   - Buffer A: 计算 Block i
   - Buffer B: 加载 Block i+1
2. **流水线**:
   ```
   Stage 1: GM -> UB (数据加载)
   Stage 2: UB 计算
   Stage 3: UB -> GM (结果写回)
   ```

**实现要点**:
- 使用 `AscendC::LocalTensor` 管理缓冲
- 使用 `SetFlag/WaitFlag` 实现同步
- 使用 `CopyIn/Calc/CopyOut` 三级流水

#### 5.2.3 向量化计算

**目标**: 利用 AI Core 矢量计算单元

**方案**:
1. **使用矢量 API**:
   - `AscendC::Add`: 加法
   - `AscendC::Mul`: 乘法
   - `AscendC::Div`: 除法
   - `AscendC::Sqrt`: 平方根
   - `AscendC::Mul`: 平方（g_t * g_t）

2. **广播标量优化**:
   - 标量参数通过 `Duplicate` API 广播到整个 UB
   - 避免逐元素标量操作

3. **融合操作**:
   - `MulAdd`: `a*b + c` 融合
   - `Muls`: 标量乘法优化

#### 5.2.4 内存访问优化

**目标**: 减少内存访问次数，提高带宽利用率

**方案**:
1. **连续内存访问**: 确保 Tensor 数据在内存中连续
2. **对齐访问**: 32 字节对齐，提高带宽利用率
3. **合并访问**: 尽量使用大块数据传输
4. **复用中间结果**: 在 UB 中复用 m̂_t, v̂_t 等中间结果

### 5.3 性能瓶颈预估

| 瓶颈点 | 原因 | 优化方案 |
|--------|------|----------|
| **UB 容量** | 需要存储多个中间结果 | 合理 Tiling，复用缓冲 |
| **开方运算** | `√v̂_t` 计算开销大 | 使用硬件 `Sqrt` API |
| **除法运算** | `η/(√v̂_t + ε)` 较慢 | 考虑用乘法代替（预计算倒数） |
| **内存带宽** | 多次读写 var/m/v/grad | 双缓冲 + 流水线 |

### 5.4 优化优先级

1. **Phase 1 - 基础功能**: 单缓冲 + 基本 Tiling
2. **Phase 2 - 功能完善**: 支持 AMSGrad + maximize
3. **Phase 3 - 性能优化**: 双缓冲 + 流水线 + 向量化

---

## 6. 风险项

### 6.1 技术风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **数值稳定性** | 中 | float16 可能溢出/下溢 | 建议优先使用 float32 |
| **UB 容量不足** | 低 | 大 shape 需要多次 Tiling | 合理设计 Tiling 策略 |
| **除零风险** | 低 | ε 参数为 0 时可能除零 | 强制 ε >= 1e-8 |
| **Beta power 累积** | 低 | 长期训练后 beta^t 可能下溢 | 定期重置或使用更高精度 |

### 6.2 实现风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **多输入同步** | 中 | 4 个输入张量需要正确对齐 | 严格检查 shape 一致性 |
| **标量广播** | 低 | 标量参数需要正确广播 | 使用 Duplicate API |
| **内存对齐** | 低 | 地址未对齐导致性能下降 | 确保所有 Tensor 32 字节对齐 |

### 6.3 测试风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **精度对比** | 中 | 需要与参考实现对齐 | 使用 numpy/torch 参考实现 |
| **边界条件** | 中 | 空 shape、shape=1 等特殊情况 | 设计完整的边界测试用例 |
| **数据类型** | 低 | float16 精度损失 | 验证所有支持的数据类型 |

### 6.4 性能风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|--------|----------|------|----------|
| **计算密集** | 中 | 大量逐元素运算 | 充分向量化 |
| **内存密集** | 中 | 4 输入 + 3 输出 | 双缓冲优化 |
| **同步开销** | 低 | 多 Block 同步 | 使用流水线减少同步 |

---

## 7. 验收标准

### 7.1 功能验收

- [ ] 支持所有声明的数据类型（float16, float32, bfloat16）
- [ ] 正确实现 AdamW 更新公式
- [ ] 支持 AMSGrad 变体（amsgrad=true）
- [ ] 支持 maximize 模式
- [ ] 支持多维度张量（1-8 维）
- [ ] 正确处理边界条件（shape=1, 空 shape 等）

### 7.2 精度验收

- [ ] 与参考实现（numpy/torch）结果一致
- [ ] 相对误差 < 1e-5（float32）
- [ ] 相对误差 < 1e-3（float16/bfloat16）
- [ ] 数值稳定性测试通过（无 NaN/Inf）

### 7.3 性能验收

- [ ] 单核性能达标
- [ ] 多核扩展性良好
- [ ] 内存带宽利用率 > 60%
- [ ] AI Core 利用率 > 70%

---

## 8. 参考文档

1. **aclnnApplyAdamW 官方文档**: https://www.hiascend.com/document/detail/zh/canncommercial/850/API/aolapi/context/ops-nn/aclnnApplyAdamW.md
2. **AdamW 论文**: Decoupled Weight Decay Regularization (Loshchilov & Hutter, ICLR 2019)
3. **AMSGrad 论文**: On the Convergence of Adam and Beyond (Reddi et al., ICLR 2018)
4. **Ascend C API 文档**: https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi
5. **Ascend 910B 硬件规格**: CANN 8.5.0 文档

---

## 9. 附录

### 9.1 伪代码实现

```cpp
// 梯度预处理
if (maximize) {
    grad = -grad;
}

// 更新一阶动量
m = beta1 * m + (1 - beta1) * grad;

// 更新二阶动量
v = beta2 * v + (1 - beta2) * grad * grad;

// 更新 beta power
beta1_power = beta1_power * beta1;
beta2_power = beta2_power * beta2;

// AMSGrad（可选）
if (amsgrad) {
    v = max(v, max_grad_norm);
    max_grad_norm = v;
}

// 偏差校正
float m_hat = m / (1 - beta1_power);
float v_hat = v / (1 - beta2_power);

// 参数更新
var = var - lr / (sqrt(v_hat) + epsilon) * m_hat - lr * weight_decay * var;
```

### 9.2 典型参数配置

| 参数 | 典型值 | 范围 |
|------|--------|------|
| lr | 1e-3 | [1e-5, 1e-1] |
| beta1 | 0.9 | [0.9, 0.999] |
| beta2 | 0.999 | [0.99, 0.9999] |
| epsilon | 1e-8 | [1e-10, 1e-6] |
| weight_decay | 0.01 | [0, 0.1] |

---

**文档版本**: v1.1
**最后更新**: 2026-03-09
**作者**: CANNBot
**变更记录**: v1.1 (2026-03-09) - 明确架构限制为仅支持 Ascend910B，去除 ATVOSS 框架依赖说明
