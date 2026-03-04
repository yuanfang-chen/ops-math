# HardSwishV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 算子功能：计算输入张量逐元素的HardSwish激活值。

- 计算公式：

$$
y = x \cdot \frac{\text{ReLU6}(x + 3)}{6}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|----------------|------|----------|----------|
| x | 输入 | 待进行HardSwish计算的输入张量 | FLOAT16, FLOAT | ND |
| y | 输出 | HardSwish计算结果 | FLOAT16, FLOAT | ND |
