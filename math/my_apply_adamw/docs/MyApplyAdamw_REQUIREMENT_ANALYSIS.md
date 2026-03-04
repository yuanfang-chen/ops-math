# MyApplyAdamw 需求文档

## 基本信息

| 项目 | 内容 |
|------|------|
| **算子名称** | MyApplyAdamw |
| **算子类型** | 优化器算子（Optimizer Operator） |
| **对标接口** | PyTorch `torch.optim.AdamW` |
| **仓规划** | ops-math/math/ |
| **架构要求** | arch32 (DAV_2201) |
| **芯片支持** | Ascend910B 系列（910B1/B2/B3/B4） |
| **开发时间** | 2026-03-03 |

---

## 算子功能描述

### 功能概述

MyApplyAdamw 算子实现 **AdamW 优化器** 的参数更新逻辑。AdamW 是 Adam 优化器的改进版本，由 Loshchilov & Hutter 在论文《Decoupled Weight Decay Regularization》中提出。

**核心特性**：通过**解耦权重衰减（Decoupled Weight Decay）**机制，将权重衰减与梯度更新分离，从而提高模型的泛化能力。

### 与 Adam 的关键差异

| 对比项 | Adam | AdamW |
|--------|------|-------|
| **权重衰减方式** | L2 正则化（加入梯度） | 解耦权重衰减（直接作用于参数） |
| **权重衰减位置** | 梯度累积后 | 参数更新前 |
| **正则化效果** | 受自适应学习率影响 | 不受自适应学习率影响 |
| **泛化能力** | 一般 | 更优 |

---

## 数学公式

### 完整更新公式

对于每个参数 θ，在第 t 步的更新过程如下：

#### 1. 梯度获取

```
g_t = ∇_θ f(θ_{t-1})
```

- g_t：当前梯度
- f(θ)：目标函数

#### 2. 权重衰减（解耦机制，AdamW 核心）

```
θ_t = θ_{t-1} - γ * λ * θ_{t-1}
```

- γ（gamma）：学习率（learning_rate）
- λ（lambda）：权重衰减系数（weight_decay）

**关键点**：权重衰减在动量更新**之前**执行，直接作用于参数本身，而非梯度。

#### 3. 动量更新

**一阶动量（梯度指数移动平均）**：
```
m_t = β_1 * m_{t-1} + (1 - β_1) * g_t
```

**二阶动量（梯度平方指数移动平均）**：
```
v_t = β_2 * v_{t-1} + (1 - β_2) * g_t^2
```

- β_1（beta1）：一阶动量衰减系数，通常 0.9
- β_2（beta2）：二阶动量衰减系数，通常 0.999
- m_t：一阶动量（exp_avg）
- v_t：二阶动量（exp_avg_sq）

#### 4. 偏差修正（Bias Correction）

```
m̂_t = m_t / (1 - β_1^t)
v̂_t = v_t / (1 - β_2^t)
```

- t：当前步数（step）
- 修正原因：初始化为 0 导致初期估计偏低

#### 5. 参数更新

```
θ_t = θ_t - γ * m̂_t / (√v̂_t + ε)
```

- ε（epsilon）：数值稳定性项，防止除零，通常 1e-8

### 完整伪代码

```python
# 输入：var, grad, exp_avg, exp_avg_sq, learning_rate, beta1, beta2, epsilon, weight_decay, step

# Step 1: 权重衰减（解耦）
var = var - learning_rate * weight_decay * var

# Step 2: 动量更新
exp_avg = beta1 * exp_avg + (1 - beta1) * grad
exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad * grad

# Step 3: 偏差修正
bias_correction1 = 1 - beta1 ** step
bias_correction2 = 1 - beta2 ** step
step_size = learning_rate / bias_correction1
exp_avg_sq_hat = exp_avg_sq / bias_correction2

# Step 4: 参数更新
var = var - step_size * exp_avg / (sqrt(exp_avg_sq_hat) + epsilon)

# 输出：更新后的 var, exp_avg, exp_avg_sq
```

---

## 输入输出规格

### 输入张量

| 序号 | 名称 | 数据类型 | Shape | 说明 |
|------|------|---------|-------|------|
| 0 | **var** (参数) | float16, float32, bfloat16 | [任意维度] | 待更新的模型参数 |
| 1 | **grad** (梯度) | float16, float32, bfloat16 | [同 var] | 参数对应的梯度 |
| 2 | **exp_avg** (一阶动量) | float16, float32, bfloat16 | [同 var] | 梯度的指数移动平均 |
| 3 | **exp_avg_sq** (二阶动量) | float16, float32, bfloat16 | [同 var] | 梯度平方的指数移动平均 |

### 输入标量

| 序号 | 名称 | 数据类型 | 默认值 | 说明 |
|------|------|---------|--------|------|
| 4 | **learning_rate** (学习率) | float32 | 1e-3 | 步长系数 |
| 5 | **beta1** (一阶动量系数) | float32 | 0.9 | 一阶动量衰减率 |
| 6 | **beta2** (二阶动量系数) | float32 | 0.999 | 二阶动量衰减率 |
| 7 | **epsilon** (数值稳定性) | float32 | 1e-8 | 防止除零的小常数 |
| 8 | **weight_decay** (权重衰减) | float32 | 1e-2 | 权重衰减系数 |
| 9 | **step** (步数) | int64 | - | 当前训练步数（用于偏差修正） |

### 输出张量

| 序号 | 名称 | 数据类型 | Shape | 说明 |
|------|------|---------|-------|------|
| 0 | **var** (更新后参数) | float16, float32, bfloat16 | [同输入] | 更新后的模型参数（原地更新） |
| 1 | **exp_avg** (更新后一阶动量) | float16, float32, bfloat16 | [同输入] | 更新后的一阶动量（原地更新） |
| 2 | **exp_avg_sq** (更新后二阶动量) | float16, float32, bfloat16 | [同输入] | 更新后的二阶动量（原地更新） |

### 内存布局

- **输入输出共享内存**：var, exp_avg, exp_avg_sq 采用原地更新（In-place）
- **数据对齐要求**：建议 32 字节对齐以优化内存访问性能

---

## 数据类型支持

### 支持的数据类型

| 数据类型 | 支持状态 | 精度要求 | 说明 |
|---------|---------|---------|------|
| **float32** | ✓ 支持 | 双千分之一 | 训练默认精度，数值稳定性最佳 |
| **float16** | ✓ 支持 | 双千分之一 | 混合精度训练，需注意数值范围 |
| **bfloat16** | ✓ 支持 | 双千分之一 | 混合精度训练，动态范围更大 |

### 数据类型约束

1. **类型一致性**：var, grad, exp_avg, exp_avg_sq 必须使用相同的数据类型
2. **标量精度**：learning_rate, beta1, beta2, epsilon, weight_decay 统一使用 float32
3. **混合精度**：算子内部计算建议使用 float32 累加以提高精度

---

## 精度要求

### 误差容忍标准

| 数据类型 | 相对误差阈值 | 绝对误差阈值 | 千分比阈值 |
|---------|-------------|-------------|-----------|
| float32 | 1e-5 | 1e-6 | 0.1% (双千分之一) |
| float16 | 1e-3 | 1e-4 | 0.1% (双千分之一) |
| bfloat16 | 1e-2 | 1e-3 | 0.1% (双千分之一) |

### 测试策略

- **基准实现**：PyTorch torch.optim.AdamW
- **对比方法**：逐元素比较，计算相对误差和绝对误差
- **边界条件**：
  - 极小值：epsilon 附近数值稳定性
  - 极大值：exp_avg_sq 溢出防护
  - 零值处理：grad 全零、var 全零场景

---

## 目标环境

### 硬件环境

| 项目 | 规格 |
|------|------|
| **芯片型号** | Ascend910B3 |
| **架构代号** | DAV_2201 (arch32) |
| **AI Core 数量** | 24 核 |
| **UB 大小** | 1.5 MB/Core |
| **HBM 大小** | 64 GB |

### 软件环境

| 项目 | 版本 |
|------|------|
| **CANN 版本** | 9.0.0 |
| **操作系统** | Linux (Ubuntu 20.04) |
| **编译工具** | CMake 3.20.5, G++ 9.4.0 |

---

## 约束条件

### 功能约束

1. **仅支持 910B 芯片**：按照需求，算子仅支持 Ascend910B 系列（DAV_2201 架构）
2. **不支持 AMSGrad 变体**：当前实现不包含 AMSGrad 扩展
3. **不支持 maximize 模式**：不实现梯度取反的最小化模式
4. **不支持 foreach 批量操作**：单参数组更新

### 性能约束

1. **Shape 限制**：
   - 最小元素数：建议 ≥ 1024 以充分发挥并行优势
   - 最大元素数：受限于 HBM 容量（64 GB）
   - 维度支持：最多 8 维

2. **内存约束**：
   - 临时缓冲区：UB 大小限制
   - 数据对齐：建议 32 字节对齐

3. **数值约束**：
   - learning_rate > 0
   - 0 <= beta1 < 1
   - 0 <= beta2 < 1
   - epsilon > 0
   - weight_decay >= 0
   - step > 0

---

## 可行性评估

### 技术可行性：✓ 可行

#### 1. 算法复杂度分析

| 计算步骤 | 操作类型 | 复杂度 |
|---------|---------|--------|
| 权重衰减 | 乘法、减法 | O(n) |
| 动量更新 | 乘法、加法 | O(n) |
| 平方计算 | 乘法 | O(n) |
| 偏差修正 | 指数、除法 | O(1) 标量 |
| 开方运算 | sqrt | O(n) |
| 参数更新 | 除法、减法 | O(n) |

**总体复杂度**：O(n)，线性复杂度，适合 Ascend NPU 并行执行。

#### 2. 硬件适配性

| 特性 | 910B 支持 | 说明 |
|------|----------|------|
| **向量化计算** | ✓ 支持 | Vector 单元支持 FP16/FP32/BF16 |
| **双缓冲** | ✓ 支持 | 提高 GM -> UB 带宽利用率 |
| **流水线并行** | ✓ 支持 | 多核并行计算 |
| **高精度计算** | ✓ 支持 | 内部可使用 FP32 累加 |

#### 3. 算子仓适配性

- **ops-math 定位**：数学类基础算子，符合优化器算子类别
- **现有参考**：ascendc_config.json 中存在 ApplyAdamW, ApplyAdamWV2, ApplyAdamD 等优化器算子
- **目录规划**：ops-math/math/my_apply_adamw/

#### 4. API 可用性

| 所需 API | Ascend C 支持 | 说明 |
|---------|--------------|------|
| DataCopy | ✓ | GM <-> UB 数据搬运 |
| Mul, Add, Sub, Div | ✓ | 基础数学运算 |
| Sqrt | ✓ | 开方运算 |
| Cast | ✓ | 数据类型转换 |
| Duplicate | ✓ | 标量广播到向量 |

### 风险评估

#### 高风险项

| 风险 | 等级 | 影响 | 缓解措施 |
|------|------|------|---------|
| **数值精度** | 中 | FP16 数值范围限制，可能溢出或精度损失 | 内部使用 FP32 累加，添加溢出保护 |
| **大 Shape 性能** | 低 | 超大参数更新性能 | 优化 Tiling 策略，多核并行 |

#### 中风险项

| 风险 | 等级 | 影响 | 缓解措施 |
|------|------|------|---------|
| **偏差修正精度** | 中 | beta1^step, beta2^step 指数计算精度 | 使用高精度标量计算 |
| **UB 空间限制** | 低 | 大 shape 需要分块处理 | 合理的 Tiling 策略 |

### 依赖分析

#### 外部依赖

| 依赖项 | 版本要求 | 用途 |
|--------|---------|------|
| CANN | 9.0.0+ | Ascend C 编译框架 |
| PyTorch | 2.0+ | 测试基准实现 |

#### 内部依赖

- 无特殊内部依赖

---

## 开发建议

### 实现优先级

1. **Phase 1 - 基础功能**：
   - FP32 数据类型支持
   - 基础 Shape（1D ~ 4D）
   - 单核实现

2. **Phase 2 - 功能完善**：
   - FP16/BF16 数据类型支持
   - 高维 Shape（5D ~ 8D）
   - 多核并行
   - 边界条件处理

3. **Phase 3 - 性能优化**：
   - 双缓冲优化
   - 流水线优化
   - 内存访问优化

### 测试覆盖

1. **功能测试**：
   - 不同 dtype 精度验证
   - 不同 shape 维度验证
   - 边界值测试（零值、极值）

2. **精度测试**：
   - 与 PyTorch AdamW 对比
   - 误差统计（均值、方差、最大值）

3. **性能测试**：
   - 不同 shape 吞吐量
   - AI Core 利用率

---

## 参考资料

### 学术论文

1. **AdamW 原论文**：Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019
   - https://arxiv.org/abs/1711.05101

2. **Adam 原论文**：Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015
   - https://arxiv.org/abs/1412.6980

### 参考实现

1. **PyTorch AdamW 源码**：
   - https://github.com/pytorch/pytorch/blob/main/torch/optim/adamw.py
   - https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html

2. **CANN 算子仓参考**：
   - ops-math/scripts/kernel/binary_config/ascendc_config.json（ApplyAdamW 系列配置）

3. **Ascend C 开发指南**：
   - asc-devkit/docs/（API 文档）
   - ops-math/docs/zh/develop/aicore_develop_guide.md

---

## 附录

### PyTorch AdamW 默认参数

```python
torch.optim.AdamW(
    params,              # 待优化参数
    lr=1e-3,            # 学习率 (0.001)
    betas=(0.9, 0.999), # 动量系数
    eps=1e-8,           # 数值稳定性
    weight_decay=1e-2,  # 权重衰减 (0.01)
    amsgrad=False,      # 不使用 AMSGrad
    maximize=False,     # 不使用 maximize 模式
)
```

### 数据流图

```
输入：
  var (GM) ─────────────┐
  grad (GM) ────────────┤
  exp_avg (GM) ─────────┤
  exp_avg_sq (GM) ──────┤
  标量参数 ──────────────┤
                        │
                        ▼
                  ┌─────────────┐
                  │  Tiling     │
                  │  切分策略    │
                  └─────────────┘
                        │
                        ▼
                  ┌─────────────┐
                  │  GM -> UB   │
                  │  数据搬运    │
                  └─────────────┘
                        │
                        ▼
                  ┌─────────────┐
                  │  AI Core    │
                  │  并行计算    │
                  │  - 权重衰减  │
                  │  - 动量更新  │
                  │  - 偏差修正  │
                  │  - 参数更新  │
                  └─────────────┘
                        │
                        ▼
                  ┌─────────────┐
                  │  UB -> GM   │
                  │  结果回写    │
                  └─────────────┘
                        │
                        ▼
输出：
  var (GM, 原地更新) ────┘
  exp_avg (GM, 原地更新)
  exp_avg_sq (GM, 原地更新)
```

---

**文档版本**：v1.0  
**创建时间**：2026-03-03  
**最后更新**：2026-03-03