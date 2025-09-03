# IsFinite

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |

## 功能说明

- 算子功能：判断张量中哪些元素是有限数值，即不是inf、-inf或nan。
- 计算公式：
  $$
  out_i=(input_i != \pm inf) \: and \: (input_i!= nan)
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述            | 数据类型                   | 数据格式 |
|-----|----------|---------------|------------------------|------|
| x   | 输入       | 公式中的输入张量input | BFLOAT16、FLOAT16、FLOAT | ND   |
| y   | 输出       | 公式中的输出张量out   | BFLOAT16、FLOAT16、FLOAT | ND   |
- <term>Atlas训练系列产品</term>：不支持BFLOAT16


## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_is_finite](./examples/eager_mode/test_aclnn_is_finite.cpp) | 通过[aclnnIsFinite](./docs/aclnnIsFinite.md)接口方式调用IsFinite算子。    |
| 图模式调用 | [test_geir_is_finite](./examples/graph_mode/test_geir_is_finite.cpp)   | 通过[算子IR](./op_graph/is_finite_proto.h)构图方式调用IsFinite算子。 |


