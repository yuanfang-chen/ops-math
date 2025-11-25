# 【社区任务】ReduceLogSumExp算子设计文档

## 1. 需求背景

### 1.1 需求背景

通过社区任务完成开源仓ReduceLogSumExp算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 ReduceLogSumExp算子实现优化

基于ReduceLogSumExp算子历史TBE版本使用Ascend C编程语言进行优化。
ReduceLogSumExp算子（TBE）实现路径和相关API路径
kernel实现：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/reduce_log_sum_exp.py
算子原型：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h
算子信息库：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

#### 1.2.2 ReduceLogSumExp算子现状分析

##### 1.2.2.1 TBE算子支持的数据类型和数据格式

| 名称      | 类别 | dtype       | format | 
| --------- | ---- | ----------- | ------ |
| x         | 输入 | float16, float   | ND     |
| axes      | 输入 | int32, int64 | ND     | 
| keep_dims | 属性 | bool        |        |       
| y         | 输出 | float16, float   | ND     | 

##### 1.2.2.2 TBE算子实现流程和整体流程图
通过对ReduceLogSumExp算子TBE版本的功能分析，当前支持的能力如下：
ReduceLogSumExp算子TBE版本的整体流程图如下图所示：
![1.png](https://raw.gitcode.com/user-images/assets/7649531/ee4d73fa-b6a1-4c8b-b811-ad7f75b101ac/1.png "1.png")
reduce_log_sum_exp_compute接口集体实现如下图所示：
![2.png](https://raw.gitcode.com/user-images/assets/7649531/fab1c061-45d4-49ca-9331-3fc9ef899dab/2.png "2.png")

## 2. 需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配Aclnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型

| 名称      | 类别 | dtype       | format | shape | 介绍                                                                |
| --------- | ---- | ----------- | ------ | ----- | ------------------------------------------------------------------- |
| x         | 输入 | fp16/fp32   | ND     | all   | 输入张量，用于指定输出张量的形状和数据类型                          |
| axes      | 输入 | int32/int64 | ND     | all   | 可为int / tuple / list， 用于指定减少的维度                         |
| keep_dims | 属性 | bool        |        |       | 默认false, 如果它被设置为True，它将保留长度为1的缩小尺寸            |
| y         | 输出 | fp16/fp32   | ND     | all   | 本算子输出：输入 x 大小除去reduce维数，若keep_dim == true则维数不变 |

#### 2.3.2 AscendC算子相关约束

无

## 3. 需求详细设计

### 3.1 使能方式

aclnn直调

### 3.2 需求总体设计

#### 3.2.1 host侧设计：

当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

在广播的情况下，在host侧获取x、axes等输入的相应shape大小以及各自的维度dim信息，得到各维度大小为shapeNum[i], 维度数量为dimNum， 规约维度为axes[i]， 规约大小为axesNum。

除了规约维度全部维度大小之积为outputDataNum， 全部shape相乘结果即输入数据大小inputNum, 最后一个规约维度大小为cycleDataNum，所有规约维度之积除以cycleDataNum为cycleNum。

计算公式如下：

$$
inputNum = \prod_{i=0}^{dimNum - 1} shapeNum_i
$$

$$
cycleDataNum = axes[axesNum - 1]
$$

$$
cycleDataNum = \frac{\prod_{0}^{axesNum - 1}axes_i}{cycleDataNum}
$$

$$
outputDataNum = \frac{inputNum}{\prod_{0}^{axesNum - 1}axes_i}
$$

##### 3.2.1.1 分核策略

优先使用满核的原则。
如果核间能均分，可视作无大小核区分，大核小核数据块一致；
如果核间不能均分，需要将余出的数据块分配到前几个核上。
输入数据大小计算：通过outputDataNum参数和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量coreDataNum，具体代码如下：

```cpp
coreDataNum = outputDataNum / coreNum
tailCoreNum = outputDataNum % coreNum
smallCoreNum = coreDataNum;
bigCoreNum = coreDataNum + 1;
```

##### 3.2.1.2 数据分块和内存优化策略

充分使用UB空间的原则。
需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。
UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。
Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。计算如下：
由于DataCopyPad目标数的32位对齐的特性，align32Length需要除以32而不是inputTypeLen

```cpp
platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
align32Length = ((cycleDataNum * inputTypeLen + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE / 32;
inputBlockNum = align32Length / BLOCK_SIZE;
tileBlockNum = (ubSize / BLOCK_SIZE / BUFFER_NUM) / ubDataNumber;
tileDataNum = tileBlockNum * BLOCK_SIZE / inputTypeLen;
tileNum = inputBlockNum / tileBlockNum;
finaltileNum = (inputBlockNum % tileBlockNum == 0) ? tileNum : tileNum + 1;
tailDataNum = coreDataNum - (tileDataNum * tileNum);

```

数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。
设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到TilingData中。
这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。计算时，每次搬运tileDataNum个数， 总共计算cycleDataNum个数。

##### 3.2.1.3 tilingkey规划策略

不需要tilingkey的情况。

#### 3.2.2 kernel侧设计：

##### kernel侧实现描述

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

根据BlockIdx计算出需要计算的coreDataNumIdx以及Offset，循环coreDataNum次

循环cycleNum次，每次执行以下操作

CopyIn：对于每个tile，直接读入tileDataNum个数据。
Compute：分两类讨论，若输入为fp16, 设置mask为0x8000u， 用GatherMask读取出真正的tileDataNum个数，然后利用Cast转换为fp32, 对读入的然后运算ReduceSum，Log， 最后再Cast回fp16；
												  若输入为fp32, 设置mask为0x80808080u， 用GatherMask读取出真正的tileDataNum个数，对读入的然后运算ReduceSum，Log。
CopyOut：对于输出DataCopy一个数即可。

##### 3.2.2.2 AscendC实现流程图

流程图大致如下：
![3.png](https://raw.gitcode.com/user-images/assets/7649531/49d98658-cfb9-4ab2-9b7f-56989ed88222/3.png '3.png')

##### 3.2.2.3 AscendC实现流程图与TBE流程图存在差异点和原因

因为TBE算子reducesum是支持多维axes的reduce操作，且不会受到reduce取数的不连续的影响。因此，在Ascend C的aicore实现中，不能完全按照TBE实现。这里利用cycleNum次循环替代了多维axes的操作，每次进行最后一维的reduce，从而实现从多维降一维。

因为AscendC中exp api天然支持float32，因此，当输入数据类型为float16时，不需要考虑+9的偏置，直接使用Cast转换为float32计算即可。

### 3.3 算子支持硬件型号

* Atlas A2 训练系列产品
* Atlas 800I A2推理产品

## 4. 特性交叉分析

无

## 5. 可维可测分析

### 5.1 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| -------- | -------------------- | -------- |
| 精度标准 | 不低于TBE版本        |          |
| 性能标准 | 不低于TBE版本        |          |

### 5.2 兼容性分析

新算子，不涉及兼容性分析

## 关联的Issue

暂无

## 测试

多个aclnn调用测试代码

## 文档更新

新增设计文档Readme.md

## 类型标签

- [ ] Bug修复
- [ ] 新特性
- [ ] 性能优化
- [ ] 文档更新
- [X] 其他，请描述：社区任务要求的设计文档