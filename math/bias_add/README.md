# BiasAdd

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 950PR/Ascend 950DT</term> |√|
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |

## 功能说明

- 算子功能：将一个偏置向量逐元素地加到输入张量的最后一个维度上。

- 计算公式：

  $$
  y = x + bias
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
      <td>待进行计算的入参，公式中的x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>偏置</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>属性</td>
      <td>决定通道维度位置</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，公式中的y。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式调用 | [test_geir_bias_add](./examples/test_geir_bias_add.cpp)   | 通过[算子IR](./op_graph/bias_add_proto.h)构图方式调用BiasAdd算子。