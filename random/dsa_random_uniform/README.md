# DSARandomUniform

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                     |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                             |    ×     |

## 功能说明

- 算子功能：返回一个随机数张量，该随机数是从独立均匀分布中获取。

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
      <td>outShape</td>
      <td>输入</td>
      <td>获取输出shape的大小。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>输入</td>
      <td>获取随机种子。</td>
      <td>UINT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td>获取随机数的偏移值。</td>
      <td>UINT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>low</td>
      <td>输入</td>
      <td>获取随机数的均值。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT32、UINT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>high</td>
      <td>输入</td>
      <td>获取随机数的标准差。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT32、UINT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>获取输出的tensor。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT32、UINT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_inplace_random](./examples/test_aclnn_inplace_random.cpp) | 通过[aclnnInplaceRandom](docs/aclnnInplaceRandom.md)接口方式调用DSARandomUniform算子。 |
