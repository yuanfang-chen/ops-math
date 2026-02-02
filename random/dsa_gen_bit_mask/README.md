# DSAGenBitMask

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |    x     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                     |    ×     |
| <term>Atlas 推理系列产品</term>                             |    x     |
| <term>Atlas 训练系列产品</term>                             |    x     |

## 功能说明

- 算子功能：训练过程中，按照概率prob生成mask，用于元素置零。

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
      <td>count</td>
      <td>输入</td>
      <td>获取输入count的大小。</td>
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
      <td>ND</td>
    </tr>
    <tr>
      <td>dropout</td>
      <td>输入</td>
      <td>获取保活系数。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>获取输出的tensor。</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_bernoulli](./examples/test_aclnn_bernoulli.cpp) | 通过[aclnnBernoulli](docs/aclnnBernoulli&aclnnInplaceBernoulli.md)接口方式调用DSAGenBitMask算子。 |
| aclnn调用 | [test_aclnn_inplace_bernoulli](./examples/test_aclnn_inplace_bernoulli.cpp) | 通过[aclnnInplaceBernoulli](docs/aclnnBernoulli&aclnnInplaceBernoulli.md)接口方式调用DSAGenBitMask算子。 |
| aclnn调用 | [test_dropout](./examples/test_dropout.cpp) | 通过[aclnnDropout](docs/aclnnDropout.md)接口方式调用DSAGenBitMask算子。 |
| aclnn调用 | [test_aclnn_dropout_gen_mask](./examples/test_dropout_gen_mask.cpp) | 通过[aclnnDropoutGenMask](docs/aclnnDropoutGenMask.md)接口方式调用DSAGenBitMask算子。 |
| aclnn调用 | [test_aclnn_dropout_gen_mask_v2](./examples/test_dropout_gen_mask_v2.cpp) | 通过[aclnnDropoutGenMaskV2](docs/aclnnDropoutGenMaskV2.md)接口方式调用DSAGenBitMask算子。 |



