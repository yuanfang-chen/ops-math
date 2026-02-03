# BlockCopy

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    √     |

## 功能说明

- 算子功能：完成KV数据块的搬移操作，在业务场景中，kvcache的形状相同，为\[blockCount,blockSize,numHead,headSize], 一个blockSize\*numhead\*headSize为一个block,该算子把kvcache中某些block拷贝到另一些block的位置上。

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
      <td>kCache</td>
      <td>输入</td>
      <td>kCache数据</td>
      <td>INT8, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>vCache</td>
      <td>输入</td>
      <td>vCache数据</td>
      <td>INT8, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>srcBlockIndices</td>
      <td>输入</td>
      <td>源block地址</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dstBlockIndices</td>
      <td>输入</td>
      <td>目标block地址，每一个源block地址可以对应多个目标block地址</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cumSum</td>
      <td>输入</td>
      <td>标识源block地址与目标block地址List的在dstBlockIndices中的结束位置,srcBlockIndices[i]对应dstBlockIndices[cumSum[i-1]:cumSum[i]-1],特殊的srcBlockIndices[0]对应dstBlockIndices[0:cumSum[0]-1]</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

  1. 一个block index不可能同时出现在srcBlockIndices和dstBlockIndices上
  2. dstBlockIndices中的block index不重复，即不可能有两个不同的block拷贝到同一个block中

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn调用 | [test_aclnn_add](./examples/test_aclnn_add.cpp) | 通过[aclnnAdd和aclnnInplaceAdd](./docs/aclnnAdd&aclnnInplaceAdd.md)接口方式调用Add算子  |
| 图模式调用 | [test_geir_add](./examples/test_geir_add.cpp)   | 通过[算子IR](./op_graph/add_proto.h)构图方式调用Add算子                                      |
