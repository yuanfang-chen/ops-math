# Floorv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------- |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √        |

## 功能说明

- 算子功能：返回输入Tensor中每个元素向下取整的结果。

- 计算公式：
  $$
  out_i = \lfloorv self_i \rfloorv
  $$
  其中 $\lfloorv x \rfloorv$ 表示不大于 $x$ 的最大整数。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述                                                         | 数据类型 | 数据格式 |
| :----- | :------------- | :----------------------------------------------------------- | :------- | :------- |
| self   | 输入张量       | 需要进行向下取整的输入张量。                                 | 见下方   | ND、NCHW、NHWC、HWCN、NDHWC、NCDHW       |
| out    | 输出           | 向下取整的结果，shape与self相同，dtype与self相同。 | 同self   | ND、NCHW、NHWC、HWCN、NDHWC、NCDHW       |

- <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>：数据类型支持FLOAT、FLOAT16。

## 约束说明

- 当前版本仅支持 FLOAT 和 FLOAT16 两种数据类型。
- 对于浮点类型（FLOAT、FLOAT16），执行向下取整操作。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| :-------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| aclnn接口 | [test_aclnn_floorv](experimental/math/floorv/examples/test_aclnn_floorv.cpp) | 通过[aclnnFloorv](experimental/math/floorv/docs/aclnnFloorv&aclnnInplaceFloorv.md)接口方式调用floorv算子。 |

