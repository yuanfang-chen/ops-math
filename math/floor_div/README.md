# FloorDiv

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|x|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品|√|

## 功能说明

- 算子功能：为输入的两个张量的每一个元素进行除法运算后，将结果向下取整。

- 计算公式：

For float16、float32：
$$out=\lfloor \frac{self}{other} \rfloor$$

For float32、int32、int8、uint8、bfloat16：
$$
dtype=self.dtype\\
out=cast(\lfloor\frac{cast(self,float32)}{cast(other, float32)}\rfloor,dtype)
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
      <td>input_x</td>
      <td>输入</td>
      <td>待进行FloorDiv计算的入参，公式中的self。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT8、INT32、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_y</td>
      <td>输入</td>
      <td>待进行FloorDiv计算的入参，公式中的other。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT8、INT32、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>进行FloorDiv计算的出参，公式中的out。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT8、INT32、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_floor_div](./examples/test_aclnn_floor_div-int32.cpp) | 通过[aclnnFloorDiv](./docs/aclnnFloorDiv.md)接口方式调用FloorDiv算子。 |
| 图模式调用 | [test_geir_FloorDiv](./examples/test_geir_floor_div.cpp)   | 通过[算子IR](./op_graph/floor_div_proto.h)构图方式调用FloorDiv算子。 |
