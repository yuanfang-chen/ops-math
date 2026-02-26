# MyTensorEqual 需求文档

## 基本信息
- **算子名称**：MyTensorEqual
- **数学公式**：`out = (self == other) ? True : False`
- **仓规划**：ops-math/comparison/MyTensorEqual
- **对标算子**：Torch torch.equal(input, other)

## 功能描述

计算两个Tensor是否有相同的大小和元素值，返回一个Bool类型的结果。

- 如果两个Tensor的shape相同且所有元素值都相等，返回True
- 否则返回False

## 输入输出规格

### 输入
- **self**：第一个输入Tensor
  - shape：任意维度（≤8维）
  - dtype：FLOAT16、FLOAT、INT32、INT8、UINT8、BOOL、DOUBLE、INT64、INT16、UINT16、UINT32、UINT64、BFLOAT16
  - format：ND
  - 支持非连续Tensor
  
- **other**：第二个输入Tensor
  - shape：任意维度（≤8维）
  - dtype：FLOAT16、FLOAT、INT32、INT8、UINT8、BOOL、DOUBLE、INT64、INT16、UINT16、UINT32、UINT64、BFLOAT16
  - format：ND
  - 支持非连续Tensor
  - 说明：other与self的数据类型需满足互推导关系

### 输出
- **out**：比较结果
  - shape：[1]
  - dtype：BOOL
  - 说明：包含一个布尔值，表示两个Tensor是否完全相等

## 数据类型支持

**A2/A3系列产品支持**：
- [x] FLOAT16
- [x] FLOAT
- [x] BFLOAT16
- [x] INT8
- [x] UINT8
- [x] INT16
- [x] UINT16
- [x] INT32
- [x] INT64
- [x] UINT32
- [x] UINT64
- [x] BOOL
- [x] DOUBLE

**Atlas 训练/推理系列产品支持**：
- [x] FLOAT16
- [x] FLOAT
- [x] DOUBLE

## 精度要求

由于输出为BOOL类型，无精度误差要求，要求结果完全正确。

## 目标环境

- **服务器类型**：Atlas A2 训练系列产品 / Atlas A3 训练系列产品
- **芯片类型**：ascend910b / ascend910_93
- **AI Core 数量**：≤24（910B）

## 约束条件

1. 输入Tensor维度不超过8维
2. 输出Tensor的shape必须为[1]
3. self和other的数据类型需满足互推导规则
4. 如果最后2轴合轴小于16，前面的轴合轴超大时可能导致算子执行超时

## 性能预期

暂无明确性能指标要求。

## 参考算子

- **ops-math/math/tensor_equal**：功能相同的已有算子，可作为开发参考
- **Torch torch.equal**：对标算子
