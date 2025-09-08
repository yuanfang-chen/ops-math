# AddLora

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>昇腾910_95 AI处理器</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品 </term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas 200/300/500 推理产品</term>       |     ×    |

## 功能说明

- 算子功能：

  将输入x根据输入索引indices，分别和对应的weightA，weightB相乘，然后将结果累加到输入y上并输出。

- 计算公式：

  给定输入张量 `x`，最后一维的长度为 `2d`，函数 `AddLora` 进行以下计算：

  1. 将x根据indices中的索引进行重排，对应同一组权重的x排列在一起。
  
  2. 循环每个Lora分组，分别拿相应的x和weightA做矩阵乘：
     
     $$
     Z1 = x_{i} \cdot weightA[i, layerIdx, :, :]
     $$
  
  3. 得到的`Z1`继续和weightB做矩阵乘：
     
     $$
     Z2 = Z1 \cdot weightB[i, layerIdx, :, :] \times scale
     $$
  
  4. 最终把`Z2`输出累加到y上：
    
     $$
     \text{out} = y[:, yOffset: yOffset+ySliceSize] + Z2
     $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>y</td>
      <td>输入</td>
      <td>公式中的输入y。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>公式中的输入x。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weightB</td>
      <td>输入</td>
      <td>公式中的输入weightB。</td>
      <td>FLOAT16</td>
      <td><ul><li>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件：数据格式支持ND。</li><li>Atlas 推理系列产品：数据格式支持ND、NZ。</li></ul></td>
    </tr>
     <tr>
      <td>indices</td>
      <td>输入</td>
      <td>公式中的输入indices。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weightAOptional</td>
      <td>输入</td>
      <td>公式中的输入weightAOptional。</td>
      <td>FLOAT16</td>
      <td><ul><li>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件：数据格式支持ND。</li><li>Atlas 推理系列产品：数据格式支持ND、NZ。</li></ul></td>
    </tr>
    <tr>
      <td>layerIdx</td>
      <td>属性</td>
      <td><ul><li>表示层数索引。</li><li>值需要小于`weightB`的第二个维度`L`。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>属性</td>
      <td>缩放系数。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOffset</td>
      <td>属性</td>
      <td><ul><li>y更新时的偏移量。</li><li>值需要小于`y`的第二个维度`H3`。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ySliceSize</td>
      <td>属性</td>
      <td><ul><li>y更新时的范围。</li><li>值需要小于`y`的第二个维度`H3`。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的out。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_add_lora](./examples/test_aclnn_add_lora.cpp) | 通过[aclnnAddLora](./docs/aclnnAddLora.md)接口方式调用AddLora算子。    |
| 图模式调用 | [test_geir_add_lora](./examples/test_geir_add_lora.cpp)   | 通过[算子IR](./op_graph/add_lora_proto.h)构图方式调用AddLora算子。 |

