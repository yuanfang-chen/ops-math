# ReduceLogSumExp

## 贡献说明

| 贡献者 | 贡献方   | 贡献算子        | 贡献时间  | 贡献内容                |
| ------ | -------- | --------------- | --------- | ----------------------- |
| jiay0u | 中山大学 | ReduceLogSumExp | 2025/12/7 | 新增ReduceLogSumExp算子 |

## 产品支持情况

| 产品                                                               | 是否支持 |
| ------------------------------------------------------------------ | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品                        |    √    |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 |    √    |

## 功能说明

- 算子功能：对输入张量指定维度进行对数-求和-指数（LogSumExp）归约计算，核心计算逻辑为对数化的指数和 $log(sum(exp(x)))$。
- 计算公式：

  $$
  y = \log\left(\sum_{i \in \text{axes}} \exp(x_i)\right)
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
      <td>待进行ReduceLogSumExp计算的输入张量，用于指定输出张量的形状和数据类型</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>输入</td>
      <td>可为int/tuple/list类型，用于指定归约的维度</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keep_dims</td>
      <td>属性</td>
      <td>默认false，若设置为True则保留长度为1的归约维度</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>算子输出张量：输入x大小除去归约维度数，若keep_dims==true则维度数不变</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

* 输入张量维度不能超过20，输入axes可以为负数

## 调用说明

| 调用方式   | 调用样例             | 说明                                                                      |
| ---------- | -------------------- | ------------------------------------------------------------------------- |
| aclnn调用  | test_aclnn_logsumexp | 通过aclnn接口直调方式调用ReduceLogSumExp算子，精度和性能不低于原有TBE版本 |
| 图模式调用 | -                    | 适配图模式调用方式，具体实现基于算子IR构图                                |