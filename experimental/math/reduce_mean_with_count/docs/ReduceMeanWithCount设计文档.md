# 1 需求背景

# 1.1 需求来源

通过社区任务完成开源仓ReduceMeanWithCount算子贡献的需求。

# 1.2 背景介绍

## 1.2.1 ReduceMeanWithCount算子实现优化

基于ReduceMeanWithCount算子历史TBE版本使用Ascend C编程语言进行优化。

ReduceMeanWithCount算子（TBE）实现路径和相关API路径

ReduceMeanWithCount算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl

ReduceMeanWithCount算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

## 1.2.2 ReduceMeanWithCount算子现状分析

### 1.2.2.1 TBE算子支持的数据类型和数据格式

输入张量 `x`, `count`, `count_sum` 支持 `float16`, `float32`, `int8`, `uint8`, `bfloat16` 五种格式的输入。

支持在指定维度上进行归约求和运算，支持多轴归约。

支持keep_dims属性控制输出维度是否保持。

### 1.2.2.2 TBE算子实现描述

TBE算子涉及对输入数据类型进行转换。

1. 如果输入类型是float32，则采用float32计算。

2. 如果输入类型是float16，且平台支持、impl_mode启用高性能计算模式时，使用float16计算。否则采用float32计算。

3. 如果输入类型是int8或uint8，则采用float32计算。

转换类型后，调用`vmul`、`vdiv`、`reduce_sum`接口实现表达式

$$y=\sum [(x\times \mathtt{count})/\mathtt{count\_sum}]$$

reduce_sum在归约时，会对归约轴进行正则化，首先将负数轴转化为正数，然后将归约轴进行排序。涉及多个归约轴时，依次归约每一个轴。归约轴为空时，计算`input*1`。

### 1.2.2.3 TBE算子实现流程图

![TBE算子实现流程图](TBE_procedure.png)

# 2 需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配Aclnn接口和图模式调用。

## 2.3 需求模块设计

### 2.3.1 AscendC算子原型

|    名称    |   类别   |     dtype      | format | shape  |     介绍     |
| --------- | -------- | -------------- | ------ | ------ | ------------ |
| x         | 输入     | fp16/fp32/bf16 | ND     | all    | 输入         |
| count     | 输入     | fp16/fp32/bf16 | ND     | 同输入 | 输入         |
| count_sum | 输入     | fp16/fp32/bf16 | ND     | 0D     | 输入         |
| y         | 输出     | fp16/fp32/bf16 | ND     | 同输入 | 输出         |
| axes      | 可选属性 | int32/int64    | ND     | 1D/0D  | 要缩减的维度 |
| keep_dims | 可选属性 | bool           | ND     |        | 是否保留维度 |

### 2.3.2 AscendC算子相关约束

Atlas A2 训练系列产品/Atlas 800I A2推理产品float16、float32、bfloat16。

不支持int8、uint8。

axes中不能出现重复维度。

# 3 需求详细设计

## 3.1 使能方式

|     上层框架     | 涉及的框架勾选 |
| ---------------- | -------------- |
| TF训练/推理      |                |
| Pytorch训练/推理 |                |
| ATC推理          | √              |
| Aclnn直调        | √              |
| OPAT调优         |                |
| SGAT子图切分     |                |

## 3.2 需求总体设计

### 3.2.1 host侧设计

由于没有`AscendC::Divs`，需要在host侧计算1/count_sum，便于kernel侧使用`AscendC::Muls`

#### 3.2.1.1 tiling策略

ReduceMeanWithCount算子需要考虑维度信息。

在host侧获取x的shape大小，各维度大小为shapeNum[]，维数为dimNum，归约轴为axes[]，归约轴维数为axesNum。在host侧获取axes参数及keep_dims参数。

实现函数对归约轴axes[]进行正则化：计算需要缩减的维度，将负数轴正则化为正数，处理超出范围与重复的情况。针对shapeNum[]中大小为1的维度，不进行缩减。

需要将host侧获取的shapeNum[]、dimNum、axes[]、axesNum、keep_dims属性传到kernel侧。

需要根据支持情况，决定是否转换数据格式，如bfloat转float32、float16转float32等。

任务均分：根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

#### 3.2.1.2 分核策略

优先使用满核的原则。

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

#### 3.2.1.3 数据分块和内存优化策略

充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到ReduceMeanWithCountTilingData对象中。

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### 3.2.1.4 tilingkey规划策略

需要tilingkey的情况：需要感知host侧信息对kernel侧走不同分支。

在host侧获取x的shape大小，根据最后归约的大小，确定不同的tilingkey。

### 3.2.2 kernel侧设计

#### 3.2.2.1 kernel侧实现描述

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

由于支持Ascend C开发的硬件中AscendC::Mul支持half、int16_t、int32_t、float数据的输入，可以直接将bfloat16的数据都转成float32进行计算，其余数据类型保持原类型计算。

计算分为四步：（1）确定数据类型，将bfloat转float32，根据支持情况，确定是否将float16转float32。计算(x * count) / count_sum，第二阶段根据axes[]进行归约。

归约时，根据归约轴，从低维开始，利用AscendC::WholeReduceSum依次执行每一次归约。

根据不同的tilingkey执行不同的核函数。

#### 3.2.2.2 AscendC实现流程图

![AscendC算子实现流程图](AscendC_procedure.png)

#### 3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因

由于AscendC::Mul、AscendC::Muls API不支持，因此AscendC算子实现不支持int64、double 数据类型。

## 3.3 支持硬件

|       支持的芯片版本       | 涉及勾选 |
| ------------------------- | -------- |
| 香橙派OrangePi AIpro      |          |
| Atlas 200I/500 A2推理产品 |          |
| Atlas 800I/T A2           | √        |

## 3.4 算子约束限制

不支持int64、double 数据类型。

不支持广播。

# 4 特性交叉分析

# 5 可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| -------- | ------------------- | -------- |
| 精度标准 | 不低于TBE版本        |          |
| 性能标准 | 不低于TBE版本        |          |

## 5.2 兼容性分析

新算子，不涉及兼容性分析