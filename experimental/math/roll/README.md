# 1	需求背景（required）
## 1.1	需求来源
Cann训练营社区任务
## 1.2	背景介绍
### 1.2.1	Roll算子实现优化
基于Roll算子历史TBE版本使用Ascend C编程语言进行优化。
Roll算子（TBE）实现路径和相关API路径
Roll算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl
Roll算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl
### 1.2.2	 Roll算子现状分析
通过对Roll算子TBE版本的功能分析，当前支持的能力如下：
①	Roll支持float16，float32，int32，int8，uint32，uint8，bfloat16七种数据类型。
②	Roll算子不涉及广播
③	Roll算子的tbe实现总数如下：
1.	算子首先初始化 Tik 实例，并根据输入数据类型（dtype）计算数据块大小（block）、UB（统一缓冲区）大小等硬件相关参数。
2.	从 Global Memory (GM) 中加载 tiling_gm 参数，这些参数决定了并行计算的策略（Tiling Mode）。
3.	根据TILING_MODE做不同的搬运策略：
TILING_MODE0时，根据 Core ID 计算每个核心的偏移量（move_offset）和处理数量。它会进一步调用 roll_compute_each_core 来处理数据。
TILING_MODE1时，直接计算输入（in_offset）和输出（out_offset）的偏移量，然后进行简单的数据搬运（data_move），或者使用 data_move_pad 处理边界。
住：TILING_MODE2的情况代码中未出现
4.	roll_compute_each_core方法中的核心逻辑：
分块处理：为了适应 UB 的大小，数据被切分为多个 ub_tensor_size 大小的块进行处理。
双缓冲优化：代码中检测了循环次数（loop_time），如果大于 1，则开启双缓冲（Double Buffer）以优化内存搬运和计算的并行度。
边界处理 中，当数据移动导致索引越界（超出数组长度）或负索引时，代码通过模运算（%）和加减操作修正偏移量。
在 roll_compute_each_loop 中，它判断是否需要将数据分为“前段”（从当前偏移到末尾）和“后段”（从开头到剩余长度）分别搬运，这是实现 roll 循环滚动效果的关键。
5.	根据前面的一系列计算，最终利用 tik_instance.data_move 将处理好的数据从 UB 搬运回 GM（Global Memory）作为输出。 

# 2	需求分析
## 2.1	 外部组件依赖
不涉及外部组件依赖。
## 2.2	 内部适配模块
适配Aclnn接口和图模式调用。
## 2.3	 需求模块设计
### 2.3.1	 算子原型
1)	原型设计
| 名称 | 类别  | dtype | format |shape |介绍 |
| -------- | -------- | -------- |-------- |-------- |-------- |
| x     | 输入     | fp16/fp32/bf16/int32/int8/uint8/uint32     |ND     |all     |输入     |
| y     | 输出     | fp16/fp32/bf16/int32/int8/uint8/uint32     |ND     |all     |输出     |
| shifts     | 属性     | int32     |list_int     |all     |属性     |
| dims     | 属性     | int32     |list_int     |all     |属性     |




2)	相关约束
Atlas A2 训练系列产品/Atlas 800I A2推理产品float16，float32，int32，int8，uint32，uint8，bfloat16

# 3	 需求详细设计
## 3.1	 使能方式


|上层框架 | 涉及的框架勾选 |
| -------- | -------- |
| TF训练/推理     |      |
| Pytorch训练/推理     |      |
| ATC推理     | √     |
| Aclnn直调     | √     |
| OPAT调优     |      |
| SGAT子图切分     |      |



## 3.2	 需求总体设计
### 3.2.1  host侧设计：
tiling策略： 
当前算子不需要广播，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。
任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。
批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。
1)	分核策略
优先使用满核的原则。
如果核间能均分，可视作无大小核区分，大核小核数据块一致；
如果核间不能均分，需要将余出的数据块分配到前几个核上。
输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。
UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。
2)	数据分块和内存优化策略
充分使用UB空间的原则。
需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。
UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。
Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。
数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。
设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到RollTilingData对象中。
这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。
3)	tilingkey规划策略
目前规划不需要用到tilingkey

数据检测：

由于Roll算子只需要搬运，而不需要计算，所以不存在数据类型转换的需要，只需要检测确保设计需求中的数据类型能进行拷贝即可；

### 3.2.2 kernel侧设计：
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
1)	Roll算子是一个数据搬运算子，与Add等有计算的算子不同的是在核间不需要进行计算，也就不存在精度问题，主要看搬运位置是否准确的问题
2)	在Compute方法中，主要是计算各种偏移量或者搬运数据的长度，往前搬还是往后搬的判断，没有使用vector或者cube的算力进行计算的需要
3)	算子先从xGM搬运一部分连续的数据到local_tensor，然后根据前面的计算结果再搬运到yGm的对应位置

## 3.3	支持硬件
| 支持的芯片版本|涉及勾选 |
| -------- | -------- |
| 香橙派OrangePi AIpro	     |      |
| Atlas 200I/500 A2推理产品	     | Text     |
| Atlas 800I/T A2     | √     |


## 3.4	算子约束限制
不支持广播。
# 4	特性交叉分析
# 5	可维可测分析
## 5.1	精度标准/性能标准
| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| -------- | -------- | -------- |
| 精度标准     | 不低于TBE版本     | Text     |
| 性能标准     | 不低于TBE版本     | Text     |


## 5.2	兼容性分析
新算子，不涉及兼容性分析
