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
| 算子分类 |  算子名  |    说明    |
|---------|---------|------------|
|math|[abs](../math/abs/graph_plugin/abs_proto.h)|实现张量绝对值运算。|
|math|[add_lora](../math/add_lora/graph_plugin/add_lora_proto.h)|实现张量xx运算。|
|math|[angle_v2](../math/angle_v2/graph_plugin/angle_v2_proto.h)|实现张量xx运算。|
|math| [cast](../math/cast/graph_plugin/cast_proto.h)               |实现张量xx运算。|
|math|[diag_v2](../math/diag_v2/graph_plugin/diag_v2_proto.h)|实现张量xx运算。|
|math|[grouped_bias_add_grad](../math/grouped_bias_add_grad/graph_plugin/grouped_bias_add_grad_proto.h)|实现张量xx运算。|
|math|[hans_decode](../math/hans_decode/graph_plugin/hans_decode_proto.h)|实现张量xx运算。|
|math|[hans_encode](../math/hans_encode/graph_plugin/hans_encode_proto.h)|实现张量xx运算。|
|math|[histogram_v2](../math/histogram_v2/graph_plugin/histogram_v2_proto.h)|实现张量xx运算。|
|math|[is_finite](../math/is_finite/graph_plugin/is_finite_proto.h)|实现张量xx运算。|
|math|[is_inf](../math/is_inf/graph_plugin/is_inf_proto.h)|实现张量xx运算。|
|math|[lin_space](../math/lin_space/graph_plugin/lin_space_proto.h)|实现张量xx运算。|
|math|[right_shift](../math/right_shift/graph_plugin/right_shift_proto.h)|实现张量xx运算。|
|conversion|[as_strided](../conversion/as_strided/graph_plugin/as_strided_proto.h)|实现张量xx运算。|
|conversion|[broadcast_to](../conversion/broadcast_to/graph_plugin/broadcast_to_proto.h)|实现张量xx运算。|
|conversion|[xx](../conversion/is_inf/graph_plugin/is_inf_proto.h)|实现张量xx运算。|


## 算子接口（aclnn）
|    接口名   |      说明     |
|-----------|------------|
|[aclnnAbs](../math/abs/docs/aclnnAbs.md)|实现张量的绝对值运算。|
|[aclnnAddLora](../math/add_lora/docs/aclnnAddLora.md)|张量求绝对值运算。|
| xx | xx |

## 融合规则
|  融合Pass  |    说明    |
|---------|------------|
|[xxPass](../math/xxx/xx.md)|xxxx。|
| xx | xx |

## 算子开发示例
本章以XXX算子为例，从如下方面介绍算子的开发过程和对应的交付件：
1. 算子Kernel实现。
2. 算子Tiling实现。
3. xxx

## 算子调用示例
本章以XXX算子为例，分别介绍单算子模式、图模式和主流AI框架（PyTorch）的调用，开发者请根据实际需要选择合适的调用方式。
- [单算子模式调用算子示例](context/单算子调用示例.md)
- [图模式调用算子示例](context/图模式调用示例.md)
- [PyTorch调用算子示例](context/PyTorch调用示例.md)
