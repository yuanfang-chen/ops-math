# `IsFinite`算子简介

## 功能描述
判断张量中哪些元素是有限数值，即不是inf、-inf或nan。

## 算子规格

<table>
<tr><td rowspan="1" align="center">算子类型(OpType)</td><td colspan="4" align="center">IsFinite</td></tr>
</tr>
<tr><td rowspan="2" align="center">算子输入</td><td align="center">name</td><td align="center">type</td><td align="center">data type</td><td align="center">format</td></tr>
<tr><td align="center">x</td><td align="center">tensor</td><td align="center">bfloat16,float16,float32</td><td align="center">ND</td></tr>
</tr>
</tr>
<tr><td rowspan="1" align="center">算子输出</td><td align="center">y</td><td align="center">tensor</td><td align="center">bfloat16,float16,float32</td><td align="center">ND</td></tr>
</tr>
<tr><td rowspan="1" align="center">核函数名</td><td colspan="4" align="center">is_finite</td></tr>
</table>


## 支持的产品型号

- Atlas 训练系列产品
- Atlas 推理系列产品
- Atlas A2 训练系列产品
- Atlas 800I A2 推理产品
- Atlas 200I/500 A2 推理产品

## 约束说明

无

## 算子调用

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| eager_mode | [test_aclnn_is_finite](./examples/eager_mode/test_aclnn_is_finite.cpp) | 通过[aclnnIsFinite](./docs/aclnnIsFinite.md)接口的方式调用IsFinite算子。 |
| graph_mode | [test_geir_is_finite](./examples/graph_mode/test_geir_is_finite.cpp)   | 通过[IR](./graph_plugin/is_finite_proto.h)构图的方式调用IsFinite算子。   |
