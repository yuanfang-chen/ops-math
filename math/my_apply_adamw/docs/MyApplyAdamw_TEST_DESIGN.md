# MyApplyAdamw 测试设计文档

## 文档信息

| 项目 | 内容 |
|------|------|
| **算子名称** | MyApplyAdamw |
| **版本号** | v1.0 |
| **创建时间** | 2026-03-03 |
| **测试架构师** | CANNBot |
| **对标实现** | PyTorch torch.optim.AdamW |
| **目标架构** | arch32 (DAV_2201) |
| **目标芯片** | Ascend910B 系列（910B1/B2/B3/B4） |

---

## 1. 测试设计概述

### 1.1 测试目标

MyApplyAdamw 算子实现 AdamW 优化器的参数更新逻辑，是深度学习训练中最常用的优化器之一。测试设计需要验证：

1. **功能正确性**：与 PyTorch AdamW 实现完全一致
2. **精度达标**：不同数据类型满足精度要求
3. **性能达标**：充分利用 Ascend NPU 硬件性能
4. **边界处理**：正确处理各种边界条件
5. **异常拦截**：Host 侧正确拦截非法输入

### 1.2 测试策略

| 测试类型 | 测试级别 | 测试环境 | 测试重点 |
|---------|---------|---------|---------|
| **UT 测试** | L2 | Host（无需 NPU） | 异常场景、参数校验、边界条件 |
| **ST 测试** | L0/L1 | NPU/仿真 | 功能正确性、精度验证、性能验证 |

### 1.3 测试覆盖维度

```
测试覆盖维度：
├─ 数据类型（3种）
│  ├─ FP32（训练默认精度）
│  ├─ FP16（混合精度训练）
│  └─ BF16（混合精度训练）
│
├─ Shape 维度（8种）
│  ├─ 1D（向量）
│  ├─ 2D（矩阵）
│  ├─ 3D（序列）
│  ├─ 4D（图像）
│  ├─ 5D（视频）
│  ├─ 6D（高维）
│  ├─ 7D（高维）
│  └─ 8D（高维）
│
├─ 参数组合（6种标量）
│  ├─ learning_rate（学习率）
│  ├─ beta1（一阶动量系数）
│  ├─ beta2（二阶动量系数）
│  ├─ epsilon（数值稳定性）
│  ├─ weight_decay（权重衰减）
│  └─ step（训练步数）
│
├─ 边界条件
│  ├─ 极小值（epsilon 附近）
│  ├─ 极大值（接近溢出）
│  ├─ 零值（grad/var 全零）
│  └─ 特殊值（step=1, step 很大）
│
└─ 异常场景
   ├─ 非法参数（lr<=0, beta 越界）
   ├─ Shape 不匹配
   └─ dtype 不一致
```

---

## 2. 输入处理与分析

### 2.1 算子元数据表

#### 2.1.1 输入张量

| 序号 | 参数名 | 参数类型 | 数据类型 | Shape | 约束条件 | 说明 |
|------|--------|---------|---------|-------|---------|------|
| 0 | var | Tensor | float16, float32, bfloat16 | [任意维度] | 必须与 grad/exp_avg/exp_avg_sq 同 shape 和 dtype | 待更新的模型参数（in-place） |
| 1 | grad | Tensor | float16, float32, bfloat16 | [同 var] | 必须与 var 同 shape 和 dtype | 参数对应的梯度 |
| 2 | exp_avg | Tensor | float16, float32, bfloat16 | [同 var] | 必须与 var 同 shape 和 dtype | 一阶动量（in-place） |
| 3 | exp_avg_sq | Tensor | float16, float32, bfloat16 | [同 var] | 必须与 var 同 shape 和 dtype | 二阶动量（in-place） |

#### 2.1.2 输入标量

| 序号 | 参数名 | 参数类型 | 数据类型 | 默认值 | 取值范围 | 说明 |
|------|--------|---------|---------|--------|---------|------|
| 4 | learning_rate | Scalar | float32 | 1e-3 | (0, +∞) | 学习率，必须大于 0 |
| 5 | beta1 | Scalar | float32 | 0.9 | [0, 1) | 一阶动量衰减系数 |
| 6 | beta2 | Scalar | float32 | 0.999 | [0, 1) | 二阶动量衰减系数 |
| 7 | epsilon | Scalar | float32 | 1e-8 | (0, +∞) | 数值稳定性项，防止除零 |
| 8 | weight_decay | Scalar | float32 | 1e-2 | [0, +∞) | 权重衰减系数 |
| 9 | step | Scalar | int64 | - | [1, +∞) | 当前训练步数，必须 ≥ 1 |

#### 2.1.3 输出张量

| 序号 | 参数名 | 参数类型 | 数据类型 | Shape | 说明 |
|------|--------|---------|---------|-------|------|
| 0 | var | Tensor | float16, float32, bfloat16 | [同输入] | 更新后的模型参数（in-place） |
| 1 | exp_avg | Tensor | float16, float32, bfloat16 | [同输入] | 更新后的一阶动量（in-place） |
| 2 | exp_avg_sq | Tensor | float16, float32, bfloat16 | [同输入] | 更新后的二阶动量（in-place） |

### 2.2 参数依赖关系表

#### 2.2.1 数据类型依赖

| 依赖项 | 约束条件 | 说明 |
|--------|---------|------|
| var.dtype == grad.dtype | 必须 | 所有输入张量必须使用相同数据类型 |
| var.dtype == exp_avg.dtype | 必须 | 所有输入张量必须使用相同数据类型 |
| var.dtype == exp_avg_sq.dtype | 必须 | 所有输入张量必须使用相同数据类型 |
| 标量参数 | 统一使用 float32 | learning_rate/beta1/beta2/epsilon/weight_decay 统一使用 float32 |
| step | int64 | 训练步数必须为 int64 |

#### 2.2.2 Shape 依赖

| 依赖项 | 约束条件 | 说明 |
|--------|---------|------|
| var.shape == grad.shape | 必须 | 所有张量必须具有相同的 shape |
| var.shape == exp_avg.shape | 必须 | 所有张量必须具有相同的 shape |
| var.shape == exp_avg_sq.shape | 必须 | 所有张量必须具有相同的 shape |
| 维度限制 | ≤ 8 维 | 最多支持 8 维张量 |
| 元素数限制 | ≥ 1024 | 建议元素数 ≥ 1024 以充分发挥并行优势 |

#### 2.2.3 数值依赖

| 参数 | 取值范围 | 约束条件 | 说明 |
|------|---------|---------|------|
| learning_rate | (0, +∞) | 必须 > 0 | 学习率为 0 或负数无意义 |
| beta1 | [0, 1) | 必须 ∈ [0, 1) | 等于 1 会导致偏差修正除零 |
| beta2 | [0, 1) | 必须 ∈ [0, 1) | 等于 1 会导致偏差修正除零 |
| epsilon | (0, +∞) | 必须 > 0 | 为 0 会导致除零错误 |
| weight_decay | [0, +∞) | 必须 ≥ 0 | 负数无意义 |
| step | [1, +∞) | 必须 ≥ 1 | 为 0 会导致偏差修正除零 |

#### 2.2.4 内存依赖

| 依赖项 | 约束条件 | 说明 |
|--------|---------|------|
| var/exp_avg/exp_avg_sq | In-place 更新 | 三个张量原地更新，输入输出共享内存 |
| 数据对齐 | 建议 32 字节对齐 | 优化内存访问性能 |
| UB 限制 | 受限于 1.5MB/Core | 大 shape 需要分块处理 |

---

## 3. 测试点分析

### 3.1 L0 级别测试点（门槛用例）

**目标**：核心功能直通，覆盖所有参数，≤50 个用例

**用例编号规则**：`OP-MyApplyAdamw-L0-{测试类别}-{序号:03d}`

#### 3.1.1 基础功能测试（L0-001 ~ L0-010）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L0-001 | FP32 基础功能验证 | shape=[1024, 1024], dtype=FP32, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-2, step=100 | PASS，相对误差 < 1e-5 | FP32 默认精度验证 |
| L0-002 | FP16 基础功能验证 | shape=[1024, 1024], dtype=FP16, 默认参数 | PASS，相对误差 < 1e-3 | FP16 混合精度验证 |
| L0-003 | BF16 基础功能验证 | shape=[1024, 1024], dtype=BF16, 默认参数 | PASS，相对误差 < 1e-2 | BF16 混合精度验证 |
| L0-004 | 1D Shape 验证 | shape=[4096], dtype=FP32, 默认参数 | PASS，精度达标 | 1D 向量场景 |
| L0-005 | 2D Shape 验证 | shape=[256, 256], dtype=FP32, 默认参数 | PASS，精度达标 | 2D 矩阵场景 |
| L0-006 | 4D Shape 验证 | shape=[16, 64, 64, 64], dtype=FP32, 默认参数 | PASS，精度达标 | 4D 图像场景 |
| L0-007 | 小 learning_rate | shape=[1024, 1024], dtype=FP32, lr=1e-5 | PASS，精度达标 | 小学习率场景 |
| L0-008 | 大 learning_rate | shape=[1024, 1024], dtype=FP32, lr=1e-1 | PASS，精度达标 | 大学习率场景 |
| L0-009 | 不同 beta1 | shape=[1024, 1024], dtype=FP32, beta1=0.85 | PASS，精度达标 | 不同一阶动量系数 |
| L0-010 | 不同 beta2 | shape=[1024, 1024], dtype=FP32, beta2=0.99 | PASS，精度达标 | 不同二阶动量系数 |

#### 3.1.2 核心参数组合（L0-011 ~ L0-020）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L0-011 | weight_decay=0 | shape=[1024, 1024], dtype=FP32, wd=0 | PASS，无权重衰减 | 禁用权重衰减 |
| L0-012 | 大 weight_decay | shape=[1024, 1024], dtype=FP32, wd=1e-1 | PASS，精度达标 | 大权重衰减场景 |
| L0-013 | step=1（偏差修正显著） | shape=[1024, 1024], dtype=FP32, step=1 | PASS，精度达标 | 偏差修正最显著 |
| L0-014 | step=1000 | shape=[1024, 1024], dtype=FP32, step=1000 | PASS，精度达标 | 偏差修正接近 1 |
| L0-015 | 小 epsilon | shape=[1024, 1024], dtype=FP32, eps=1e-10 | PASS，精度达标 | 小 epsilon 场景 |
| L0-016 | 大 epsilon | shape=[1024, 1024], dtype=FP32, eps=1e-5 | PASS，精度达标 | 大 epsilon 场景 |
| L0-017 | FP16 小 shape | shape=[512, 512], dtype=FP16, 默认参数 | PASS，精度达标 | FP16 小规模验证 |
| L0-018 | BF16 小 shape | shape=[512, 512], dtype=BF16, 默认参数 | PASS，精度达标 | BF16 小规模验证 |
| L0-019 | 3D Shape | shape=[16, 256, 256], dtype=FP32, 默认参数 | PASS，精度达标 | 3D 序列场景 |
| L0-020 | 5D Shape | shape=[4, 16, 64, 64, 64], dtype=FP32, 默认参数 | PASS，精度达标 | 5D 视频场景 |

#### 3.1.3 边界条件（L0-021 ~ L0-030）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L0-021 | grad 全零 | shape=[1024, 1024], dtype=FP32, grad=全零 | PASS，var 仅权重衰减 | 梯度全零场景 |
| L0-022 | var 初始为零 | shape=[1024, 1024], dtype=FP32, var=全零 | PASS，精度达标 | 参数初始化为零 |
| L0-023 | exp_avg 全零 | shape=[1024, 1024], dtype=FP32, exp_avg=全零 | PASS，首次动量更新 | 初始一阶动量为零 |
| L0-024 | exp_avg_sq 全零 | shape=[1024, 1024], dtype=FP32, exp_avg_sq=全零 | PASS，首次动量更新 | 初始二阶动量为零 |
| L0-025 | 小元素数（1024） | shape=[1024], dtype=FP32, 默认参数 | PASS，精度达标 | 最小元素数场景 |
| L0-026 | beta1=0 | shape=[1024, 1024], dtype=FP32, beta1=0 | PASS，无动量累积 | 一阶动量系数为 0 |
| L0-027 | beta2=0 | shape=[1024, 1024], dtype=FP32, beta2=0 | PASS，无动量累积 | 二阶动量系数为 0 |
| L0-028 | learning_rate 下界 | shape=[1024, 1024], dtype=FP32, lr=1e-8 | PASS，精度达标 | 接近 0 的学习率 |
| L0-029 | learning_rate 上界 | shape=[1024, 1024], dtype=FP32, lr=1.0 | PASS，精度达标 | 大学习率 |
| L0-030 | step 很大 | shape=[1024, 1024], dtype=FP32, step=10000 | PASS，精度达标 | 偏差修正接近 1 |

**L0 总计**：30 个用例

---

### 3.2 L1 级别测试点（功能用例）

**目标**：BC 组合测试，正常+典型边界+DFX，500~700 个用例

**用例编号规则**：`OP-MyApplyAdamw-L1-{测试类别}-{序号:03d}`

#### 3.2.1 数据类型组合（L1-001 ~ L1-100）

**FP32 组合（34 个）**：

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-001 | FP32 + 1D 小 | shape=[2048], dtype=FP32, 默认参数 | PASS | FP32 1D 小规模 |
| L1-002 | FP32 + 1D 中 | shape=[8192], dtype=FP32, 默认参数 | PASS | FP32 1D 中规模 |
| L1-003 | FP32 + 1D 大 | shape=[32768], dtype=FP32, 默认参数 | PASS | FP32 1D 大规模 |
| L1-004 | FP32 + 2D 小 | shape=[64, 64], dtype=FP32, 默认参数 | PASS | FP32 2D 小规模 |
| ... | ... | ... | ... | ... |
| L1-034 | FP32 + 8D | shape=[2,2,2,2,2,2,2,2], dtype=FP32 | PASS | FP32 8D 高维 |

**FP16 组合（33 个）**：

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-035 | FP16 + 1D 小 | shape=[2048], dtype=FP16, 默认参数 | PASS | FP16 1D 小规模 |
| ... | ... | ... | ... | ... |
| L1-067 | FP16 + 8D | shape=[2,2,2,2,2,2,2,2], dtype=FP16 | PASS | FP16 8D 高维 |

**BF16 组合（33 个）**：

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-068 | BF16 + 1D 小 | shape=[2048], dtype=BF16, 默认参数 | PASS | BF16 1D 小规模 |
| ... | ... | ... | ... | ... |
| L1-100 | BF16 + 8D | shape=[2,2,2,2,2,2,2,2], dtype=BF16 | PASS | BF16 8D 高维 |

#### 3.2.2 Shape 泛化性（L1-101 ~ L1-250）

**原则**：严禁多条用例共用一个 shape，使用随机生成确保唯一性

| 用例类别 | Shape 范围 | 用例数 | 说明 |
|---------|-----------|-------|------|
| 1D | [1K, 10K, 100K, 1M] | 20 | 一维向量，不同规模 |
| 2D | [(32,32), (128,128), (512,512), (1024,1024), (4096,4096)] | 40 | 二维矩阵，不同规模 |
| 3D | [(8,256,256), (16,128,128), (32,64,64)] | 30 | 三维序列，不同规模 |
| 4D | [(2,64,64,64), (4,32,128,128), (8,16,256,256)] | 30 | 四维图像，不同规模 |
| 5D | [(2,4,16,64,64), (4,8,32,128,128)] | 20 | 五维视频，不同规模 |
| 6D | [(2,2,8,32,64,64), (4,4,16,128,128,128)] | 10 | 六维高维 |
| 7D | [(2,2,2,8,32,64,64)] | 5 | 七维高维 |
| 8D | [(2,2,2,2,4,16,32,32)] | 5 | 八维高维 |
| 非对齐 | [1023, 1025, 2047, 4095] | 20 | 非对齐 shape |
| 质数 | [1009, 2003, 4001, 8009] | 10 | 质数 shape |

**总计**：190 个 shape 组合

#### 3.2.3 参数组合（L1-251 ~ L1-450）

**learning_rate 组合（40 个）**：

| lr 范围 | 用例数 | 典型值 |
|---------|-------|--------|
| [1e-8, 1e-6] | 5 | 1e-8, 1e-7, 1e-6 |
| [1e-5, 1e-4] | 10 | 1e-5, 5e-5, 1e-4 |
| [1e-4, 1e-3] | 10 | 1e-4, 5e-4, 1e-3 |
| [1e-3, 1e-2] | 5 | 1e-3, 5e-3, 1e-2 |
| [1e-2, 1e-1] | 5 | 1e-2, 5e-2, 1e-1 |
| [1e-1, 1.0] | 5 | 1e-1, 5e-1, 1.0 |

**beta1 组合（30 个）**：

| beta1 范围 | 用例数 | 典型值 |
|-----------|-------|--------|
| [0.0, 0.1] | 5 | 0.0, 0.05, 0.1 |
| [0.1, 0.5] | 5 | 0.2, 0.3, 0.4, 0.5 |
| [0.5, 0.9] | 10 | 0.6, 0.7, 0.8, 0.85, 0.9 |
| [0.9, 0.99] | 10 | 0.9, 0.92, 0.95, 0.97, 0.99 |

**beta2 组合（30 个）**：

| beta2 范围 | 用例数 | 典型值 |
|-----------|-------|--------|
| [0.0, 0.9] | 5 | 0.0, 0.5, 0.9 |
| [0.9, 0.99] | 10 | 0.9, 0.92, 0.95, 0.97, 0.99 |
| [0.99, 0.999] | 10 | 0.99, 0.995, 0.999 |
| [0.999, 0.9999] | 5 | 0.999, 0.9995, 0.9999 |

**epsilon 组合（20 个）**：

| epsilon 范围 | 用例数 | 典型值 |
|-------------|-------|--------|
| [1e-12, 1e-10] | 5 | 1e-12, 1e-11, 1e-10 |
| [1e-10, 1e-8] | 5 | 1e-10, 1e-9, 1e-8 |
| [1e-8, 1e-6] | 5 | 1e-8, 1e-7, 1e-6 |
| [1e-6, 1e-4] | 5 | 1e-6, 1e-5, 1e-4 |

**weight_decay 组合（20 个）**：

| wd 范围 | 用例数 | 典型值 |
|--------|-------|--------|
| [0, 1e-4] | 5 | 0, 1e-5, 1e-4 |
| [1e-4, 1e-2] | 5 | 1e-4, 1e-3, 1e-2 |
| [1e-2, 1e-1] | 5 | 1e-2, 5e-2, 1e-1 |
| [1e-1, 1.0] | 5 | 1e-1, 5e-1, 1.0 |

**step 组合（30 个）**：

| step 范围 | 用例数 | 典型值 | 说明 |
|----------|-------|--------|------|
| [1, 10] | 10 | 1, 2, 3, 5, 10 | 偏差修正最显著 |
| [10, 100] | 5 | 10, 20, 50, 100 | 偏差修正较显著 |
| [100, 1000] | 5 | 100, 500, 1000 | 偏差修正较弱 |
| [1000, 10000] | 5 | 1000, 5000, 10000 | 偏差修正接近 1 |
| [10000, 100000] | 5 | 10000, 50000, 100000 | 偏差修正几乎为 1 |

#### 3.2.4 边界条件（L1-451 ~ L1-550）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-451 | grad 全零 + wd=0 | shape=[2048, 2048], dtype=FP32, grad=0, wd=0 | PASS，var 不变 | 梯度全零且无权重衰减 |
| L1-452 | grad 全零 + wd>0 | shape=[2048, 2048], dtype=FP32, grad=0, wd=1e-2 | PASS，var 仅权重衰减 | 梯度全零有权重衰减 |
| L1-453 | var 接近零 | shape=[2048, 2048], dtype=FP32, var≈1e-10 | PASS，精度达标 | 参数接近零 |
| L1-454 | grad 接近零 | shape=[2048, 2048], dtype=FP32, grad≈1e-10 | PASS，精度达标 | 梯度接近零 |
| L1-455 | exp_avg 接近零 | shape=[2048, 2048], dtype=FP32, exp_avg≈1e-10 | PASS，精度达标 | 一阶动量接近零 |
| L1-456 | exp_avg_sq 接近零 | shape=[2048, 2048], dtype=FP32, exp_avg_sq≈1e-10 | PASS，精度达标 | 二阶动量接近零 |
| L1-457 | grad 极大值（FP32） | shape=[2048, 2048], dtype=FP32, grad≈1e10 | PASS，精度达标 | FP32 大梯度 |
| L1-458 | grad 极大值（FP16） | shape=[2048, 2048], dtype=FP16, grad≈1e3 | PASS，精度达标 | FP16 大梯度（避免溢出） |
| L1-459 | grad 极大值（BF16） | shape=[2048, 2048], dtype=BF16, grad≈1e10 | PASS，精度达标 | BF16 大梯度 |
| L1-460 | var 极大值 | shape=[2048, 2048], dtype=FP32, var≈1e10 | PASS，精度达标 | 参数极大值 |
| ... | ... | ... | ... | ... |

#### 3.2.5 数值精度测试（L1-551 ~ L1-600）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-551 | FP32 精度临界点 | shape=[1024, 1024], dtype=FP32, grad≈1e-5 | PASS，相对误差 < 1e-5 | FP32 精度极限 |
| L1-552 | FP16 精度临界点 | shape=[1024, 1024], dtype=FP16, grad≈1e-3 | PASS，相对误差 < 1e-3 | FP16 精度极限 |
| L1-553 | BF16 精度临界点 | shape=[1024, 1024], dtype=BF16, grad≈1e-2 | PASS，相对误差 < 1e-2 | BF16 精度极限 |
| ... | ... | ... | ... | ... |

#### 3.2.6 性能测试（L1-601 ~ L1-650）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L1-601 | 大 shape 性能（1M 元素） | shape=[1024, 1024], dtype=FP32 | PASS，AI Core 利用率 > 80% | 大规模性能验证 |
| L1-602 | 大 shape 性能（10M 元素） | shape=[4096, 2560], dtype=FP32 | PASS，性能达标 | 超大规模性能验证 |
| L1-603 | 多核并行性能 | shape=[8192, 8192], dtype=FP32 | PASS，多核加速比 > 10x | 多核性能验证 |
| ... | ... | ... | ... | ... |

**L1 总计**：650 个用例

---

### 3.3 L2 级别测试点（异常用例）

**目标**：异常测试场景，≤50 个用例

**用例编号规则**：`OP-MyApplyAdamw-L2-{测试类别}-{序号:03d}`

#### 3.3.1 非法参数（L2-001 ~ L2-020）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L2-001 | learning_rate = 0 | shape=[1024, 1024], dtype=FP32, lr=0 | FAIL，错误码 501000 | lr 必须 > 0 |
| L2-002 | learning_rate < 0 | shape=[1024, 1024], dtype=FP32, lr=-1e-3 | FAIL，错误码 501000 | lr 必须 > 0 |
| L2-003 | beta1 = 1 | shape=[1024, 1024], dtype=FP32, beta1=1 | FAIL，错误码 501000 | beta1 必须 < 1 |
| L2-004 | beta1 > 1 | shape=[1024, 1024], dtype=FP32, beta1=1.1 | FAIL，错误码 501000 | beta1 必须 < 1 |
| L2-005 | beta1 < 0 | shape=[1024, 1024], dtype=FP32, beta1=-0.1 | FAIL，错误码 501000 | beta1 必须 ≥ 0 |
| L2-006 | beta2 = 1 | shape=[1024, 1024], dtype=FP32, beta2=1 | FAIL，错误码 501000 | beta2 必须 < 1 |
| L2-007 | beta2 > 1 | shape=[1024, 1024], dtype=FP32, beta2=1.1 | FAIL，错误码 501000 | beta2 必须 < 1 |
| L2-008 | beta2 < 0 | shape=[1024, 1024], dtype=FP32, beta2=-0.1 | FAIL，错误码 501000 | beta2 必须 ≥ 0 |
| L2-009 | epsilon = 0 | shape=[1024, 1024], dtype=FP32, eps=0 | FAIL，错误码 501000 | eps 必须 > 0 |
| L2-010 | epsilon < 0 | shape=[1024, 1024], dtype=FP32, eps=-1e-8 | FAIL，错误码 501000 | eps 必须 > 0 |
| L2-011 | weight_decay < 0 | shape=[1024, 1024], dtype=FP32, wd=-1e-2 | FAIL，错误码 501000 | wd 必须 ≥ 0 |
| L2-012 | step = 0 | shape=[1024, 1024], dtype=FP32, step=0 | FAIL，错误码 501000 | step 必须 ≥ 1 |
| L2-013 | step < 0 | shape=[1024, 1024], dtype=FP32, step=-1 | FAIL，错误码 501000 | step 必须 ≥ 1 |
| L2-014 | learning_rate = NaN | shape=[1024, 1024], dtype=FP32, lr=NaN | FAIL，错误码 501000 | lr 不能为 NaN |
| L2-015 | learning_rate = Inf | shape=[1024, 1024], dtype=FP32, lr=Inf | FAIL，错误码 501000 | lr 不能为 Inf |
| L2-016 | beta1 = NaN | shape=[1024, 1024], dtype=FP32, beta1=NaN | FAIL，错误码 501000 | beta1 不能为 NaN |
| L2-017 | beta1 = Inf | shape=[1024, 1024], dtype=FP32, beta1=Inf | FAIL，错误码 501000 | beta1 不能为 Inf |
| L2-018 | beta2 = NaN | shape=[1024, 1024], dtype=FP32, beta2=NaN | FAIL，错误码 501000 | beta2 不能为 NaN |
| L2-019 | beta2 = Inf | shape=[1024, 1024], dtype=FP32, beta2=Inf | FAIL，错误码 501000 | beta2 不能为 Inf |
| L2-020 | step 类型错误 | shape=[1024, 1024], dtype=FP32, step=1.5 | FAIL，错误码 501000 | step 必须为 int64 |

#### 3.3.2 Shape 不匹配（L2-021 ~ L2-030）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L2-021 | var.shape != grad.shape | var=[1024, 1024], grad=[2048, 1024] | FAIL，错误码 501001 | Shape 必须一致 |
| L2-022 | var.shape != exp_avg.shape | var=[1024, 1024], exp_avg=[1024, 2048] | FAIL，错误码 501001 | Shape 必须一致 |
| L2-023 | var.shape != exp_avg_sq.shape | var=[1024, 1024], exp_avg_sq=[512, 512] | FAIL，错误码 501001 | Shape 必须一致 |
| L2-024 | var 维度 != grad 维度 | var=[1024, 1024], grad=[1024] | FAIL，错误码 501001 | 维度必须一致 |
| L2-025 | var 维度 != exp_avg 维度 | var=[1024, 1024, 1024], exp_avg=[1024, 1024] | FAIL，错误码 501001 | 维度必须一致 |
| L2-026 | var 维度 > 8 | var=[2,2,2,2,2,2,2,2,2] | FAIL，错误码 501001 | 最多 8 维 |
| L2-027 | grad 维度 > 8 | grad=[2,2,2,2,2,2,2,2,2] | FAIL，错误码 501001 | 最多 8 维 |
| L2-028 | exp_avg 维度 > 8 | exp_avg=[2,2,2,2,2,2,2,2,2] | FAIL，错误码 501001 | 最多 8 维 |
| L2-029 | exp_avg_sq 维度 > 8 | exp_avg_sq=[2,2,2,2,2,2,2,2,2] | FAIL，错误码 501001 | 最多 8 维 |
| L2-030 | var 元素数 < 1 | var=[0] | FAIL，错误码 501001 | 元素数必须 > 0 |

#### 3.3.3 dtype 不一致（L2-031 ~ L2-040）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L2-031 | var.dtype != grad.dtype | var=FP32, grad=FP16 | FAIL，错误码 501002 | dtype 必须一致 |
| L2-032 | var.dtype != exp_avg.dtype | var=FP32, exp_avg=FP16 | FAIL，错误码 501002 | dtype 必须一致 |
| L2-033 | var.dtype != exp_avg_sq.dtype | var=FP32, exp_avg_sq=BF16 | FAIL，错误码 501002 | dtype 必须一致 |
| L2-034 | var.dtype = INT32 | var=INT32, grad=INT32 | FAIL，错误码 501002 | 不支持 INT32 |
| L2-035 | var.dtype = INT64 | var=INT64, grad=INT64 | FAIL，错误码 501002 | 不支持 INT64 |
| L2-036 | var.dtype = UINT8 | var=UINT8, grad=UINT8 | FAIL，错误码 501002 | 不支持 UINT8 |
| L2-037 | var.dtype = BOOL | var=BOOL, grad=BOOL | FAIL，错误码 501002 | 不支持 BOOL |
| L2-038 | grad.dtype = INT32 | var=FP32, grad=INT32 | FAIL，错误码 501002 | 不支持 INT32 |
| L2-039 | exp_avg.dtype = INT32 | var=FP32, exp_avg=INT32 | FAIL，错误码 501002 | 不支持 INT32 |
| L2-040 | exp_avg_sq.dtype = INT32 | var=FP32, exp_avg_sq=INT32 | FAIL，错误码 501002 | 不支持 INT32 |

#### 3.3.4 其他异常（L2-041 ~ L2-050）

| 用例编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|---------|---------|---------|---------|------------|
| L2-041 | var 为空指针 | var=nullptr | FAIL，错误码 501003 | 输入不能为空 |
| L2-042 | grad 为空指针 | grad=nullptr | FAIL，错误码 501003 | 输入不能为空 |
| L2-043 | exp_avg 为空指针 | exp_avg=nullptr | FAIL，错误码 501003 | 输入不能为空 |
| L2-044 | exp_avg_sq 为空指针 | exp_avg_sq=nullptr | FAIL，错误码 501003 | 输入不能为空 |
| L2-045 | learning_rate 缺失 | 缺少 learning_rate 参数 | FAIL，错误码 501003 | 必填参数缺失 |
| L2-046 | beta1 缺失 | 缺少 beta1 参数 | FAIL，错误码 501003 | 必填参数缺失 |
| L2-047 | beta2 缺失 | 缺少 beta2 参数 | FAIL，错误码 501003 | 必填参数缺失 |
| L2-048 | epsilon 缺失 | 缺少 epsilon 参数 | FAIL，错误码 501003 | 必填参数缺失 |
| L2-049 | weight_decay 缺失 | 缺少 weight_decay 参数 | FAIL，错误码 501003 | 必填参数缺失 |
| L2-050 | step 缺失 | 缺少 step 参数 | FAIL，错误码 501003 | 必填参数缺失 |

**L2 总计**：50 个用例

---

## 4. 精度标准

### 4.1 误差容忍标准

| 数据类型 | 相对误差阈值 | 绝对误差阈值 | 千分比阈值 | 说明 |
|---------|-------------|-------------|-----------|------|
| **float32** | 1e-5 | 1e-6 | 0.1% | 训练默认精度，数值稳定性最佳 |
| **float16** | 1e-3 | 1e-4 | 0.1% | 混合精度训练，需注意数值范围 |
| **bfloat16** | 1e-2 | 1e-3 | 0.1% | 混合精度训练，动态范围更大 |

### 4.2 对标实现

**基准实现**：PyTorch `torch.optim.AdamW`

**对比方法**：
1. **逐元素比较**：计算 NPU 输出与 PyTorch 输出的相对误差和绝对误差
2. **统计误差**：计算均值、方差、最大值、最小值
3. **通过条件**：相对误差 < 阈值 且 千分比 < 0.1%

### 4.3 精度验证流程

```python
def verify_accuracy(npu_output, torch_output, dtype):
    """
    精度验证
    
    Args:
        npu_output: NPU 输出
        torch_output: PyTorch 输出
        dtype: 数据类型
    
    Returns:
        bool: 是否通过精度验证
    """
    # 计算相对误差
    rel_error = torch.abs(npu_output - torch_output) / (torch.abs(torch_output) + 1e-8)
    max_rel_error = torch.max(rel_error).item()
    
    # 计算绝对误差
    abs_error = torch.abs(npu_output - torch_output)
    max_abs_error = torch.max(abs_error).item()
    
    # 计算千分比
    threshold = {
        torch.float32: 1e-5,
        torch.float16: 1e-3,
        torch.bfloat16: 1e-2,
    }[dtype]
    
    pct = torch.sum(rel_error > threshold).item() / rel_error.numel()
    
    # 验证
    assert max_rel_error < threshold, f"Relative error {max_rel_error} exceeds threshold {threshold}"
    assert pct < 0.001, f"Percentage {pct} exceeds 0.1%"
    
    return True
```

---

## 5. 验收标准

### 5.1 功能验收

| 验收项 | 验收标准 | 验证方法 |
|--------|---------|---------|
| **FP32 精度** | 相对误差 < 1e-5 | L0/L1 用例全部通过 |
| **FP16 精度** | 相对误差 < 1e-3 | L0/L1 用例全部通过 |
| **BF16 精度** | 相对误差 < 1e-2 | L0/L1 用例全部通过 |
| **Shape 支持** | 1D ~ 8D 全部支持 | L0/L1 用例全部通过 |
| **参数组合** | 所有参数组合正确 | L0/L1 用例全部通过 |
| **边界条件** | 边界条件正确处理 | L0/L1 用例全部通过 |
| **异常拦截** | 异常场景正确拦截 | L2 用例全部通过 |

### 5.2 性能验收

| 验收项 | 验收标准 | 验证方法 |
|--------|---------|---------|
| **AI Core 利用率** | > 80% | 大 shape 用例（> 1M 元素） |
| **多核加速比** | > 10x（24 核） | 多核并行用例 |
| **性能对比** | 优于 PyTorch CPU 5x 以上 | 性能基准测试 |

### 5.3 测试覆盖率

| 覆盖维度 | 覆盖目标 | 验证方法 |
|---------|---------|---------|
| **数据类型** | FP32/FP16/BF16 全覆盖 | L0/L1 用例统计 |
| **Shape 维度** | 1D ~ 8D 全覆盖 | L0/L1 用例统计 |
| **参数组合** | BC 组合全覆盖 | L0/L1 用例统计 |
| **边界条件** | 所有关键边界覆盖 | L0/L1 用例统计 |
| **异常场景** | 所有异常场景覆盖 | L2 用例统计 |
| **UT 覆盖率** | > 90% | 代码覆盖率工具 |

---

## 6. 测试执行计划

### 6.1 Phase 1：基础功能验证

**时间**：第 1 天

**任务**：
1. ✅ 执行 L0 级别用例（30 个）
2. ✅ 验证 FP32 基础功能
3. ✅ 验证 FP16/BF16 基础功能
4. ✅ 验证不同 Shape（1D/2D/4D）
5. ✅ 验证核心参数组合

**验收标准**：
- L0 用例通过率 = 100%
- FP32 相对误差 < 1e-5
- FP16/BF16 相对误差 < 1e-3

### 6.2 Phase 2：完整功能验证

**时间**：第 2-3 天

**任务**：
1. ✅ 执行 L1 级别用例（650 个）
2. ✅ 验证所有数据类型组合
3. ✅ 验证所有 Shape 泛化性
4. ✅ 验证所有参数组合
5. ✅ 验证边界条件
6. ✅ 执行 L2 级别用例（50 个）

**验收标准**：
- L1 用例通过率 = 100%
- L2 用例通过率 = 100%
- UT 覆盖率 > 90%

### 6.3 Phase 3：性能验证

**时间**：第 4 天

**任务**：
1. ✅ 执行性能测试用例
2. ✅ 验证 AI Core 利用率
3. ✅ 验证多核加速比
4. ✅ 对比 PyTorch 性能

**验收标准**：
- AI Core 利用率 > 80%
- 多核加速比 > 10x
- 性能优于 PyTorch CPU 5x 以上

---

## 7. 测试数据生成策略

### 7.1 Shape 生成策略

**原则**：严禁多条用例共用一个 shape，使用随机生成确保唯一性

```python
import random

def generate_unique_shape(dim, min_elements=1024, max_elements=10*1024*1024):
    """
    生成唯一的 shape
    
    Args:
        dim: 维度（1~8）
        min_elements: 最小元素数
        max_elements: 最大元素数
    
    Returns:
        tuple: shape
    """
    while True:
        # 随机生成每个维度的大小
        shape = []
        remaining_elements = random.randint(min_elements, max_elements)
        
        for i in range(dim - 1):
            # 随机选择维度大小（2 的幂次或质数）
            if random.random() < 0.5:
                # 2 的幂次
                max_power = int(np.log2(remaining_elements))
                power = random.randint(1, max_power)
                dim_size = 2 ** power
            else:
                # 随机数
                dim_size = random.randint(2, min(remaining_elements, 1024))
            
            shape.append(dim_size)
            remaining_elements = remaining_elements // dim_size
        
        # 最后一个维度
        shape.append(remaining_elements)
        
        # 检查是否唯一
        shape_tuple = tuple(shape)
        if shape_tuple not in used_shapes:
            used_shapes.add(shape_tuple)
            return shape_tuple
```

### 7.2 数值生成策略

**原则**：支持范围内均匀覆盖取值，严禁多条用例使用相同数值

```python
import numpy as np

def generate_random_value(dtype, range_type='normal'):
    """
    生成随机数值
    
    Args:
        dtype: 数据类型（FP32/FP16/BF16）
        range_type: 范围类型（normal/boundary/extreme）
    
    Returns:
        float: 随机数值
    """
    if range_type == 'normal':
        # 正常范围：[-1, 1]
        return np.random.uniform(-1, 1)
    elif range_type == 'boundary':
        # 边界范围：接近 0 或接近最大值
        if np.random.random() < 0.5:
            return np.random.uniform(-1e-5, 1e-5)
        else:
            if dtype == np.float16:
                return np.random.uniform(100, 500)
            else:
                return np.random.uniform(1e5, 1e10)
    elif range_type == 'extreme':
        # 极端范围：最大值或最小值
        if dtype == np.float16:
            return np.random.choice([1e-8, 1e3])
        elif dtype == np.float32:
            return np.random.choice([1e-10, 1e10])
        else:  # bfloat16
            return np.random.choice([1e-10, 1e10])
```

### 7.3 参数组合生成策略

**原则**：BC 组合全覆盖，确保每个参数取值都有覆盖

```python
def generate_parameter_combinations():
    """
    生成参数组合
    
    Returns:
        list: 参数组合列表
    """
    learning_rates = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    beta1s = [0.0, 0.5, 0.85, 0.9, 0.95, 0.99]
    beta2s = [0.0, 0.9, 0.99, 0.999, 0.9999]
    epsilons = [1e-10, 1e-8, 1e-6, 1e-4]
    weight_decays = [0, 1e-4, 1e-2, 1e-1]
    steps = [1, 10, 100, 1000, 10000]
    
    combinations = []
    for lr in learning_rates:
        for beta1 in beta1s:
            for beta2 in beta2s:
                for eps in epsilons:
                    for wd in weight_decays:
                        for step in steps:
                            combinations.append({
                                'learning_rate': lr,
                                'beta1': beta1,
                                'beta2': beta2,
                                'epsilon': eps,
                                'weight_decay': wd,
                                'step': step,
                            })
    
    return combinations
```

---

## 8. 附录

### 8.1 测试用例统计

| 测试级别 | 用例数量 | 测试重点 |
|---------|---------|---------|
| **L0** | 30 | 核心功能直通，覆盖所有参数 |
| **L1** | 650 | BC 组合测试，正常+典型边界+DFX |
| **L2** | 50 | 异常测试场景 |
| **总计** | 730 | 完整测试覆盖 |

### 8.2 测试环境

| 项目 | 规格 |
|------|------|
| **芯片型号** | Ascend910B3 |
| **架构代号** | DAV_2201 (arch32) |
| **AI Core 数量** | 24 核 |
| **UB 大小** | 1.5 MB/Core |
| **HBM 大小** | 64 GB |
| **CANN 版本** | 9.0.0 |
| **操作系统** | Linux (Ubuntu 20.04) |
| **PyTorch 版本** | 2.0+ |

### 8.3 参考资料

1. **需求分析文档**：`docs/MyApplyAdamw_REQUIREMENT_ANALYSIS.md`
2. **详细设计文档**：`docs/MyApplyAdamw_DETAILED_DESIGN.md`
3. **PyTorch AdamW**：https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
4. **AdamW 论文**：Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019

---

**文档版本**：v1.0  
**创建时间**：2026-03-03  
**最后更新**：2026-03-03  
**作者**：CANNBot  
**审核状态**：待审核
