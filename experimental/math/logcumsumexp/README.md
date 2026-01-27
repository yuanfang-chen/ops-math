参考提供的 `Logcumsumexp` 样例和您提供的 `Logcumsumexp` 算子实现代码，以下是为您编写的 README 文档。

---

# Logcumsumexp

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |

## 功能说明

- **算子功能**： 计算输入张量在指定维度上的累积指数和的对数（Logarithm of the Cumulative Sum of Exponentials）。该算子通常用于机器学习中的概率计算，通过在对数域进行累加来防止数值下溢或上溢。

- **计算公式**：
  数学表达如下（沿 `dim` 维度）：
  $$
    y_i = \log(\sum_{j=0}^{i} \exp(x_j))
  $$

  在实现上，为保证数值稳定性，采用 LogSumExp 的迭代公式：
  $$
    \text{accum}_i = \max(\text{accum}_{i-1}, x_i) + \log(1 + \exp(\min(\text{accum}_{i-1}, x_i) - \max(\text{accum}_{i-1}, x_i)))
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>输入张量</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>输出张量，形状与输入相同</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>属性</td>
      <td>进行累积计算的维度</td>
      <td>INT</td>
      <td>N/A</td>
    </tr>
  </tbody></table>


### 不足
**连续维计算性能瓶颈**：当 `dim` 为最后一维时，为例对齐精度，当前的实现采用了**串行标量计算**（Scalar Loop）。

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn调用 | [test_aclnn_logcumsumexp](./examples/test_aclnn_logcumsumexp.cpp) | 通过aclnnLogcumsumexp接口方式调用Logcumsumexp算子  |