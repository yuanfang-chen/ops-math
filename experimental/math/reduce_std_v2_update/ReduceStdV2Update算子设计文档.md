# ReduceStdV2Update算子设计方案

## 需求背景

### 需求来源

基于ReduceStdV2Update算子历史TBE版本使用Ascend C编程语言进行优化。

### 背景介绍

ReduceStdV2Update算子实现优化

### 现状分析

通过对ReduceStdV2Update算子TBE版本的功能分析，当前支持的能力如下：

① 输入张量x和均值张量mean支持float16、float32、bfloat16数据格式
② ReduceStdV2Update算子计算输入张量沿指定维度的方差或标准差，支持有偏估计和无偏估计（贝塞尔校正）
③ 计算过程包括：计算(x - mean)、计算(x - mean)^2、沿指定维度求和、根据if_std参数决定是否计算平方根
④ 支持维度保持（keepdim）功能，输出维度与输入保持一致
⑤ 支持校正值（correction）参数，用于自定义无偏估计的校正系数

ReduceStdV2Update算子TBE版本的实现路径和相关API路径：

- 算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl
- 算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

ReduceStdV2Update算子TBE版本的整体计算流程如下图所示：
![image.png](https://raw.gitcode.com/user-images/assets/9506667/ff1e2c73-5ff2-4c88-8f76-8616f83d040f/image.png 'image.png')

## 需求分析

### 外部组件依赖

不涉及外部组件依赖。

### 内部适配模块

适配Aclnn接口和图模式调用。

### 需求模块设计

#### 算子原型

| 名称       | 类别 | dtype                    | format | shape                     | 介绍                                     | 默认值    |
| ---------- | ---- | ------------------------ | ------ | ------------------------- | ---------------------------------------- | --------- |
| x          | 输入 | float16/float32/bfloat16 | ND     | all                       | 输入张量                                 | -         |
| mean       | 输入 | float16/float32/bfloat16 | ND     | 同x                       | 均值张量，形状需与x一致                  | -         |
| output_var | 输出 | float16/float32/bfloat16 | ND     | 同输入（根据keepdim调整） | 输出方差或标准差                         | -         |
| dim        | 属性 | int列表                  | -      | -                         | 要计算的维度列表，None表示对所有维度规约 | **None**  |
| if_std     | 属性 | bool                     | -      | -                         | 控制输出是标准差(True)还是方差(False)    | **False** |
| unbiased   | 属性 | bool                     | -      | -                         | 控制是否使用贝塞尔校正（无偏估计）       | **True**  |
| keepdim    | 属性 | bool                     | -      | -                         | 是否保持输出维度                         | **False** |
| correction | 属性 | int                      | -      | -                         | 如果unbiased为True，贝塞尔校正的校正值   | **1**     |

#### 相关约束

Atlas A2 训练系列产品/Atlas 800I A2推理产品支持float16、float32、bfloat16数据格式。





## 需求详细设计

### 3.2.1 host侧设计：

#### tiling策略：

当输入数据不需要特殊维度处理时，算子计算过程主要涉及沿指定维度的规约操作。在host侧需要获取输入张量的形状信息、计算维度信息，并根据这些信息计算每个核心需要处理的数据量。

在需要保持维度（keepdim=True）的情况下，输出形状与输入形状相同，但规约维度的大小为1。在不需要保持维度（keepdim=False）的情况下，输出形状会移除规约维度。

需要将host侧获取的输入形状、规约维度、输出形状以及相关的计算参数（unbiased、correction等）传到kernel侧。

#### 任务均分：

coreNum根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

对于规约操作，需要考虑不同维度上的数据分布，确保规约计算正确性。

#### 批量搬运：

tileBlockNum和tileDataNum计算单次搬运的数据量，通过finalSmallTileNum和finalBigTileNum确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

#### 分核策略

优先使用满核的原则。

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

#### 数据分块和内存优化策略

充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到ReduceStdV2UpdateTilingData对象中。

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### tilingkey规划策略

需要tilingkey的情况：需要感知host侧信息对kernel侧走不同分支。

在host侧获取数据类型信息，如果输入为float16类型，在kernel侧需要转换为float32进行计算以提高精度（tilingkey为0），否则保持原类型计算（tilingkey为1）。

#### 数据检测：

对输入张量和均值张量的形状一致性进行检查，如果形状不一致，返回错误信息。

检查规约维度索引是否合法（在有效范围内），处理负索引情况。

检查数据类型是否支持，目前支持float16、float32、bfloat16。





### 3.2.2 kernel侧设计：

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

#### 数据类型处理：

由于支持Ascend C开发的硬件中相关计算API支持float16和float32、bfloat16数据类型，可以直接进行计算。对于float16输入，为了提高计算精度，可以在kernel侧转换为float32进行计算，计算完成后再转换回float16。

#### 计算流程：

1. CopyIn阶段：从global memory搬运数据到UB memory
2. Compute阶段：
   a. 计算x - mean（逐元素相减）
   b. 计算(x - mean)^2（逐元素平方）
   c. 根据unbiased参数选择系数：如果unbiased为True，使用1/(N-correction)系数；否则使用1/N系数
   d. 乘以系数
   e. 沿指定维度进行规约求和（reduce_sum）
   f. 如果if_std为True，计算平方根得到标准差；否则直接输出方差
   g. 根据keepdim参数调整输出形状
3. CopyOut阶段：将计算结果从UB memory搬运到global memory

#### 规约操作优化：

对于沿多个维度的规约操作，需要进行多级规约优化，减少中间结果的存储和传输开销。

可以使用原子操作或规约树算法对部分和进行累加。

#### 内存使用优化：

对于大规模张量，可以使用双缓冲（double buffer）技术重叠数据搬运和计算。

对于中间结果，合理规划UB内存使用，避免内存溢出。

Ascend C的ReduceStdV2Update算子流程见下图。
![微信图片_2026-03-31_093427_292.png](https://raw.gitcode.com/user-images/assets/9506667/0978151e-ea92-471d-a296-05a8a72f63cd/微信图片_2026-03-31_093427_292.png '微信图片_2026-03-31_093427_292.png')


## 支持硬件

| 支持的芯片版本            | 涉及勾选 |
| ------------------------- | -------- |
| Atlas 800I/T A2           | √        |
| Atlas 200I/500 A2推理产品 |          |
| 香橙派OrangePi AIpro      |          |

## 算子约束限制

1. 输入张量x和均值张量mean必须具有相同的形状
2. 规约维度dim必须在输入张量的有效维度范围内（0到rank-1）
3. 支持的数据类型：float16、float32、bfloat16
4. 校正值correction必须为非负整数
5. 当unbiased为True且correction大于等于规约维度元素总数时，系数计算可能出现除零错误，需要避免

## 特性交叉分析

### 精度分析

- float16计算精度：由于方差计算涉及平方操作，数值范围可能扩大，float16可能精度不足，特别是对于大数值输入
- 精度提升策略：对于float16输入，在计算过程中转换为float32，最终输出时再转换回float16
- 平方根计算：使用高精度模式（impl_mode="high_precision"）确保标准差计算精度

### 性能分析

- 计算复杂度：O(N)，其中N为规约维度元素总数
- 内存访问：需要读取输入x和mean，写入输出
- 并行性：沿非规约维度具有良好的并行性

## 可维可测分析

### 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| -------- | -------------------- | -------- |
| 精度标准 | 不低于TBE版本        |          |
| 性能标准 | 不低于TBE版本        |          |

### 精度验证方法

1. 与CPU参考实现对比，使用相同输入和参数
2. 验证不同数据类型（float16/float32）下的计算结果一致性
3. 验证边界情况：全零输入、全相同值输入、大数值输入等
4. 验证不同参数组合（unbiased、correction、keepdim等）下的正确性

### 性能测试方法

1. 测试不同输入形状下的执行时间
2. 测试不同规约维度组合下的性能
3. 测试大数据量下的内存使用和带宽利用率
4. 与TBE版本进行性能对比

## 兼容性分析

新算子，不涉及兼容性分析。需要确保与现有TBE版本的接口兼容，支持相同的参数和行为。

