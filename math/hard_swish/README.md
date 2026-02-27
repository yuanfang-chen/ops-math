# HardSwish

## 产品支持情况

| 产品 | 是否支持 |
|:-----| :------: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- **算子功能**：计算输入张量每个元素的 hard_swish 激活值。

- **计算公式**：

$$out = hard\_swish(x) = x \times \frac{clamp(x + 3, 0, 6)}{6}$$

分段表示：

$$
hard\_swish(x) = \begin{cases}
0 & \text{if } x \le -3 \\
x & \text{if } x \ge 3 \\
x \times \frac{x + 3}{6} & \text{if } -3 < x < 3
\end{cases}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|---------------|------|---------|---------|
| x | 输入 | 待进行hard_swish计算的输入张量 | FLOAT16、FLOAT | ND |
| y | 输出 | hard_swish计算的输出张量 | FLOAT16、FLOAT | ND |

## 约束说明

- 仅支持 Ascend910B 芯片
- 输入输出数据类型必须一致
- 输入输出 shape 必须一致
- 支持的维度：1D ~ 8D

## 精度要求

- **float16**: 双千分之一（相对误差 <= 0.001）
- **float32**: 双万分之一（相对误差 <= 0.0001）

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| aclnn调用 | [test_aclnn_hard_swish.cpp](./examples/test_aclnn_hard_swish.cpp) | 通过 aclnnHardSwish 接口调用 |
| 图模式调用 | - | 通过算子 IR 构图调用 |

## 算子实现

本算子使用 **ElementwiseSch + DAG** 模板实现：

- **DAG 计算图**: Add → Max → Min → Div → Mul
- **模板框架**: atvoss/elewise/elewise_sch.h
- **架构目录**: arch32 (DAV_2201)
