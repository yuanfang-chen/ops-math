# 项目文档

## 产品文档

- [AOL算子加速库接口](https://hiascend.com/document/redirect/CannCommercialOplist)
- [图融合和UB融合规则参考](https://hiascend.com/document/redirect/CannCommercial-graphubfusionref)
- [应用开发（C&C++）> 单算子调用](https://hiascend.com/document/redirect/canncommercial-aclcppdevg)

## 基本概念
-   [两段式接口](./context/两段式接口.md)
-   [数据结构](./context/数据结构.md)
-   [数据类型](./context/数据类型.md)
-   [数据格式](./context/数据格式.md)
-   [非连续的Tensor](./context/非连续的Tensor.md)
-   [broadcast关系](./context/broadcast关系.md)
-   [互推导关系](./context/互推导关系.md)
-   [互转换关系](./context/互转换关系.md)
-   [量化介绍](./context/量化介绍.md)
-   [sparse模式介绍](./context/sparse_mode参数说明.md)

## 算子原型
| 算子分类    | 算子目录                                     | 算子IR            | 支持的产品            | 说明                             |
|---------|------------------------------------------|-------------------|------------------|---------------------------------|
| math    | abs                                      | [Abs](../math/abs/graph_plugin/abs_proto.h)                  | Atlas A2/A3 | 实现张量的绝对值运算。        |
|math| add_lora                                 |  [AddLora](../math/add_lora/graph_plugin/add_lora_proto.h) | Atlas A2/A3 |为神经网络添加LoRA（Low-Rank Adaptation）层功能，通过低秩分解减少参数数量。|
|math| angle_v2                                 |  [AngleV2](../math/angle_v2/graph_plugin/angle_v2_proto.h) | Atlas A2/A3 |计算给定输入张量的element_wise angle（以弧度为单位）。|
|math| cast                                     |  [Cast](../math/cast/graph_plugin/cast_proto.h)  | Atlas A2/A3 |实现张量数据类型转换。|
|math| diag_v2                                  |  [DiagV2](../math/diag_v2/graph_plugin/diag_v2_proto.h) | Atlas A2/A3 |用于提取对角线元素或构造一个对角矩阵。|
|math| grouped_bias_add_grad                    |  [GroupedBiasAddGrad](../math/grouped_bias_add_grad/graph_plugin/grouped_bias_add_grad_proto.h) | Atlas A2/A3 |分组偏置加法（GroupedBiasAdd）的反向传播。|
|math| hans_decode                              |  [HansDecode](../math/hans_decode/graph_plugin/hans_decode_proto.h) | Atlas A2/A3 |对压缩后的张量基于PDF进行解码，同时基于mantissa重组回复张量。|
|math| hans_encode                              |  [HansEncode](../math/hans_encode/graph_plugin/hans_encode_proto.h)| Atlas A2/A3 |对输张量指数位所在字节实现PDF统计，按PDF分布统计进行无损压缩。|
|math| histogram_v2                             |  [HistogramV2](../math/histogram_v2/graph_plugin/histogram_v2_proto.h) | Atlas A2/A3 |计算张量值分布的函数。|
|math| [is_finite](../math/is_finite/README.md) | [IsFinite](../math/is_finite/graph_plugin/is_finite_proto.h) | Atlas A2/A3 | 判断张量中哪些元素是有限数值，即不是inf、-inf或nan。 |
|math| is_inf                                   |  [IsInf](../math/is_inf/graph_plugin/is_inf_proto.h) | Atlas A2/A3 |判断张量中哪些元素是无限大值，即是inf、-inf。|
|math| lin_space                                |  [LinSpace](../math/lin_space/graph_plugin/lin_space_proto.h)   | Atlas A2/A3 |生成一个等间隔数值序列。|
|math| right_shift                              |  [RightShift](../math/right_shift/graph_plugin/right_shift_proto.h)  | Atlas A2/A3 |对张量执行按位右移操作。|
|conversion| as_strided                               | [AsStrided](../conversion/as_strided/graph_plugin/as_strided_proto.h)    | Atlas A2/A3 |xxxx。|
|conversion| broadcast_to                             | [BroadcastTo](../conversion/broadcast_to/graph_plugin/broadcast_to_proto.h)    | Atlas A2/A3 |xxxx。|


## 算子aclnn接口
|    接口名   |      说明     |
|-----------|------------|
|[aclnnAbs](../math/abs/docs/aclnnAbs.md)|实现张量的绝对值运算。|
|[aclnnAddLora](../math/add_lora/docs/aclnnAddLora.md)|为神经网络添加LoRA（Low-Rank Adaptation）层功能，通过低秩分解减少参数数量。|
|[aclnnCast](../math/cast/docs/aclnnCast.md)|实现张量数据类型转换。|
|[aclnnGroupedBiasAddGrad](../math/grouped_bias_add_grad/docs/aclnnGroupedBiasAddGrad.md)|分组偏置加法（GroupedBiasAdd）的反向传播。|
|[aclnnHansDecode](../math/hans_decode/docs/aclnnHansDecode.md)|对压缩后的张量基于PDF进行解码，同时基于mantissa（尾数）重组回复张量。|
|[aclnnHansEncode](../math/hans_encode/docs/aclnnHansEncode.md)|对张量的指数位所在字节实现PDF统计，按PDF分布统计进行无损压缩。|
| [aclnnIsFinite](../math/is_finite/docs/aclnnIsFinite.md) | 判断张量中哪些元素是有限数值，即不是inf、-inf或nan。 |
| [aclnnIsInf](../math/is_inf/docs/aclnnIsInf.md) | 判断张量中哪些元素是无限大值，即是inf、-inf。 |
| [aclnnLinspace](../math/lin_space/docs/aclnnLinspace.md) | 生成一个等间隔数值序列。 |

## 融合规则
|  融合Pass  |    说明    |
|---------|------------|
|[xxPass](../math/xxx/xx.md)|xxxx。|

## 算子开发示例
本章以`AddExample`算子为例，介绍算子的开发过程和对应的交付件。参考[算子开发样例](../example/add_example/README.md)。


`AddExample`算子实现了两个数据相加，返回相加结果的功能。对应的数学表达式为：

```
z = x + y
```
## 算子调用示例
本章以XXX算子为例，分别介绍单算子模式、图模式和主流AI框架（PyTorch）的调用，开发者请根据实际需要选择合适的调用方式。
- [单算子模式调用算子示例](../example/add_example/examples/eager_mode/README.md)
- [图模式调用算子示例](../example/add_example/examples/graph_mode/README.md)
- [PyTorch调用算子示例](context/PyTorch调用示例.md)
