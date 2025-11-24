# 【社区任务】Erf算子设计文档

## 一、需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 Erf算子实现优化
基于Erf算子历史TBE版本，使用Ascend C编程语言进行优化。

#### 1.2.2 Erf算子现状分析

##### 1.2.2.1 TBE算子支持的数据类型和数据格式
- 支持float16，float32，bfloat16三种格式的输入
- 与算子信息库要求保持一致

##### 1.2.2.2 TBE算子实现描述
TBE算子实现路径为：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl`

Erf算子实现中的API路径：`/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl`

实现逻辑：调用vmul、vdiv和vadd接口实现相应的表达式：erf(x)=x·P(x²)/Q(x²)

具体数学表达式：erf = (((((c1·x²+c2)·x²+c3)·x²+c4)·x²+c5)·x²) / (((((x²+d1)·x²+d2)·x²+d3)·x²+d4)·x²+d5) · x
##### 1.2.2.3 TBE算子实现流程图
Erf算子TBE版本的整体流程图如下图所示：
![下载.png](https://raw.gitcode.com/user-images/assets/8118805/3f998d10-bde9-49fe-b0e5-2a88ae9d43c2/下载.png '下载.png')
- vmul接口具体实现流程
![图片1.png](https://raw.gitcode.com/user-images/assets/8118805/f2fc5a97-973d-4c57-9d82-2a2abed753a6/图片1.png '图片1.png')
- vdiv接口具体实现流程  
![图片2.png](https://raw.gitcode.com/user-images/assets/8118805/7d8cb558-697a-43c9-bd04-8f630be68560/图片2.png '图片2.png')
- vadd接口具体实现流程
![图片3.png](https://raw.gitcode.com/user-images/assets/8118805/964fe5b6-557e-4095-b173-c7ed413c2204/图片3.png '图片3.png')
## 二、需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配ACLnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型
原型设计已完成，与TBE算子功能对齐。

#### 2.3.2 AscendC算子相关约束
支持硬件：Atlas A2 训练系列产品/Atlas 800I A2推理产品
支持数据类型：float16、float32、bfloat16

## 三、需求详细设计

### 3.1 使能方式
适配ACLNN算子调用框架。

### 3.2 需求总体设计

#### 3.2.1 host侧设计

##### 3.2.1.1 分核策略
- smallCoreDataNum为小核处理数据数，bigCoreDataNum为大核处理数据数
- ubPartDataNum每轮完整计算的数据数
- smallCoreTailDataNum为小核最后一次计算数据数
- bigCoreTailDataNum为大核最后一次计算数据数
- smallCoreLoopNum为小核计算次数，bigCoreLoopNum为大核计算次数
- tailBlockNum为大核的核数

优先使用满核的原则：
- 如果核间能均分，可视作无大小核区分，大核小核数据块一致
- 如果核间不能均分，需要将余出的数据块分配到前几个核上

##### 3.2.1.2 数据分块和内存优化策略
- 充分使用UB空间的原则
- 考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的存储
- 通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算
- 根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量
- 将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量

计算公式：
- 输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度
- UB内存大小获取：通过平台信息获取UB内存大小和核心数量
- Tile块计算：根据UB内存大小计算每个Tile块的数据数量

##### 3.2.1.3 tilingKey规划策略
需要tilingkey的情况：需要感知host侧信息使kernel侧走不同分支。

条件判断：如果tailBlockNum = 0，就没有大小核区分。

数据检测：对不支持AscendC::Cast()bfloat16向float32转换的硬件，在tiling策略时直接返回"Get Operator Workspace failed. error code is 561002"报错。

#### 3.2.2 kernel侧设计

##### 3.2.2.1 kernel侧实现描述
- 进行Init和Process两个阶段
- Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段
- 将bfloat16和float16的数据都转成float32进行计算
- 根据不同的tilingkey执行不同的核函数

##### 3.2.2.2 AscendC实现流程图
Ascend C的Erf算子流程见下图。
![7684327ed03a9.png](https://raw.gitcode.com/user-images/assets/8118805/7c61e339-50fd-4e2b-aaee-3edd0cdcca6c/7684327ed03a9.png '7684327ed03a9.png')

##### 3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因
- 差异点1：使用Ascend C替代TBE实现
- 差异点2：优化了数据搬移和计算流程
- 原因：提升计算效率和性能，适配新的硬件架构

### 3.3 支持硬件
- Atlas A2 训练系列产品
- Atlas 800I A2推理产品

### 3.4 算子约束限制
- 支持float16、float32、bfloat16数据类型
- 需要硬件支持bfloat16到float32的数据类型转换

## 四、特性交叉分析
特性交叉分析已完成，确保与其他算子的兼容性和协同工作。

## 五、可维可测分析

### 5.1 精度标准/性能标准
- 精度标准：不低于TBE算子精度
- 性能标准：不低于TBE算子性能

### 5.2 兼容性分析
新算子，不涉及兼容性分析，但已确保与现有框架的完全兼容。

