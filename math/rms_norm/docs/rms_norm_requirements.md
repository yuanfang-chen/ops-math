# RmsNorm 算子需求分析

## 1. 算子概述

### 1.1 算子名称
- **算子名称**: RmsNorm (Root Mean Square Layer Normalization)
- **算子类型**: 归一化算子
- **所属分类**: ops-math

### 1.2 算子功能
RmsNorm是一种归一化方法，用于深度学习模型中对输入张量进行归一化处理。与LayerNorm相比，RmsNorm省去了均值计算，只使用均方根进行归一化，计算效率更高。

### 1.3 数学公式

$$
y = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

其中：
- $x$: 输入张量
- $n$: 归一化维度的大小
- $\epsilon$: 防止除零的小常数，默认值为 $1e-6$
- $\gamma$: 可学习的缩放参数（weight）
- $y$: 输出张量

## 2. 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| **Ascend 910B** | **√** |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas 推理系列产品 | √ |
| Atlas 训练系列产品 | √ |

## 3. 输入输出规格

### 3.1 输入参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | Shape说明 |
|-------|----------|------|---------|---------|----------|
| x | 输入 | 输入张量 | FLOAT32, FLOAT16, BFLOAT16 | ND | [*, norm_size] |
| gamma (weight) | 输入 | 缩放参数 | 与x相同 | ND | [norm_size] |

### 3.2 输出参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | Shape说明 |
|-------|----------|------|---------|---------|----------|
| y | 输出 | 归一化后的输出张量 | 与x相同 | ND | 与x相同 |

### 3.3 属性参数

| 参数名 | 类型 | 默认值 | 描述 |
|-------|------|-------|------|
| epsilon | float | 1e-6 | 防止除零的小常数 |
| normalized_shape | List[int] | - | 归一化维度的大小列表 |

## 4. 支持的数据类型

| 数据类型 | 支持情况 |
|---------|---------|
| FLOAT32 | ✓ |
| FLOAT16 | ✓ |
| BFLOAT16 | ✓ |

## 5. 支持的Shape规格

### 5.1 输入Shape限制
- **rank范围**: [1, 8]
- **norm_size限制**: 
  - 最小值: 1
  - 最大值: 65535 (UB容量限制)
- **总元素数**: 限制在可用内存范围内

### 5.2 典型Shape场景

| 场景 | 输入Shape | normalized_shape | 说明 |
|-----|----------|-----------------|------|
| 大语言模型 | [batch, seq_len, hidden_size] | [hidden_size] | Transformer归一化 |
| 推理场景 | [batch, hidden_size] | [hidden_size] | 批量推理 |
| 小模型 | [hidden_size] | [hidden_size] | 单样本处理 |

## 6. 精度要求

### 6.1 相对误差要求
- **FLOAT32**: 相对误差 ≤ 1e-5
- **FLOAT16**: 相对误差 ≤ 1e-3
- **BFLOAT16**: 相对误差 ≤ 1e-2

### 6.2 特殊值处理
- 输入包含NaN时，输出对应位置为NaN
- 输入包含Inf时，输出对应位置为Inf或NaN（取决于计算过程）

## 7. 性能要求

### 7.1 延迟要求
- 小Shape (norm_size ≤ 4096): < 0.1ms
- 中Shape (4096 < norm_size ≤ 32768): < 0.5ms
- 大Shape (norm_size > 32768): < 2ms

### 7.2 带宽利用率
- 目标: > 80% 理论带宽

### 7.3 计算效率
- AI Core利用率: > 70%

## 8. 并行策略

### 8.1 多核切分
- **行切分**: 不同行分配到不同AI Core处理
- **列切分**: 当norm_size超过UB容量时，进行列切分

### 8.2 UB切分
- **双缓冲**: 使用Ping-Pong Buffer提高数据搬运效率
- **流水线**: 数据搬运与计算并行

## 9. 内存使用

### 9.1 UB使用估算
- 输入buffer: norm_size * sizeof(dtype)
- 输出buffer: norm_size * sizeof(dtype)
- gamma buffer: norm_size * sizeof(dtype)
- 临时buffer: norm_size * sizeof(float32) (用于累加)
- **总计**: 约 4 * norm_size * sizeof(dtype)

### 9.2 GM使用估算
- 输入GM: batch * seq_len * norm_size * sizeof(dtype)
- 输出GM: batch * seq_len * norm_size * sizeof(dtype)

## 10. 边界条件

### 10.1 输入验证
- gamma shape必须与x的归一化维度一致
- epsilon必须大于0
- normalized_shape必须与x的尾部维度匹配

### 10.2 异常处理
- Shape不匹配: 返回错误码
- 数据类型不支持: 返回错误码
- 内存不足: 返回错误码

## 11. 参考实现

### 11.1 PyTorch参考
```python
import torch

def rms_norm(x, gamma, epsilon=1e-6):
    # x: [*, norm_size]
    # gamma: [norm_size]
    variance = x.pow(2).mean(-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + epsilon)
    return x_normed * gamma
```

### 11.2 参考论文
- **Root Mean Square Layer Normalization**
- 作者: Jingfeng Zhang et al.
- 发表: NeurIPS 2019
- 链接: https://arxiv.org/abs/1910.07467

## 12. 应用场景

### 12.1 大语言模型
- LLaMA系列模型
- Qwen系列模型
- 其他使用RmsNorm的Transformer模型

### 12.2 推荐系统
- 特征归一化
- 嵌入向量归一化

## 13. 依赖关系

### 13.1 系统依赖
- CANN 版本: >= 8.0
- Ascend C 版本: >= 8.0

### 13.2 算子依赖
- 无特殊算子依赖

## 14. 版本规划

| 版本 | 功能 | 状态 |
|-----|------|------|
| v1.0 | 支持FLOAT32/FLOAT16/BFLOAT16基础功能 | 开发中 |
| v1.1 | 性能优化，支持更大Shape | 规划中 |
| v2.0 | 支持FP8精度 | 规划中 |
