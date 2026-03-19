# ReduceNansum

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|

## 功能说明

- 算子功能：对输入Tensor沿指定维度计算元素之和，忽略NaN值。

- 计算公式：

$$
y = \sum_{i} x_i, \quad \text{其中 } x_i \text{ 为非NaN值}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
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
      <td>x</td>
      <td>输入</td>
      <td>待进行reduce_nansum计算的入参</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>属性</td>
      <td>指定要缩减的维度</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdims</td>
      <td>属性</td>
      <td>是否保持缩减后的维度，默认为false</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>reduce_nansum计算的出参</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 支持的输入shape：2维tensor
- 支持的缩减维度：0（按行缩减）、1（按列缩减）或-1（全部缩减）

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_reduce_nansum](./examples/test_aclnn_reduce_nansum.cpp) | 通过[aclnnReduceNansum](./docs/aclnnReduceNansum.md)接口方式调用ReduceNansum算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| enkilee | 个人开发者 | ReduceNansum | 2025/03/19 | ReduceNansum算子适配开源仓 |
