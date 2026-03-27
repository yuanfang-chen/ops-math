# DiagPart 算子设计方案

## 1 需求分析

### 1.1 外部组件依赖

不涉及外部组件依赖。

### 1.2 内部适配模块

适配Aclnn接口和图模式调用。

### 1.3 需求模块设计

#### 1.3.1 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|-------|--------|-------|------|
| DiagPart | 基础算子 | float16/float32/int32 | ND | all | 提取输入张量的对角线元素，生成包含原始对角线值的新张量 |

#### 1.3.2 原型设计

**Input_data**

| 参数名称 | 属性 | dtype | format | shape | 说明 |
|----------|------|-------|--------|-------|------|
| Input_data | 输入 | float16/float32/int32 | ND | all | 输入张量 |

**y**

| 参数名称 | 属性 | dtype | format | shape | 说明 |
|----------|------|-------|--------|-------|------|
| y | 输出 | float16/float32/int32 | ND | 同输入 | 对角线元素输出张量 |

#### 1.3.3 算子输入输出约束

支持的数据类型：float16、float32、int32

**示例：**
```
输入 x:    [1, 2, 3]
输出 res:  [[1, 0, 0]
            [0, 2, 0]
            [0, 0, 3]]
```

## 2 需求详细设计

### 2.1 host侧设计

#### 2.1.1 tiling策略

算子在host侧主要完成输入数据的shape解析和tiling参数的计算。

**shape维度处理：**

- DiagPart算子处理的输入为1维或n维张量，输出形状为输入形状拼接自身
- 如果输入形状为[D1, D2, ..., Dk]，则输出形状为[D1, D2, ..., Dk, D1, D2, ..., Dk]
- 对角线元素个数等于输入张量的元素总数

**任务均分策略：**

- coreNum：根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀
- tiling_line_num：输入的对角线元素个数
- tiling_act_core_num：实际使用的AI Core数量
- tiling_each_core_line_num：每个核心处理的行数（除最后一个核心外）
- tiling_last_core_line_num：最后一个核心处理的行数

**UB内存优化策略：**

- 充分使用UB空间的原则
- 需要考虑不同硬件的UB大小不同
- 单核内切分的大小需要综合考虑assist矩阵（128x128）的存储需求

**UB内存大小获取：**

- 通过GetCoreMemSize函数获取UB内存的大小
- 用于后续的数据切分计算

**Tile块计算：**

- 根据UB内存大小和预定义的BLOCK_SIZE，计算出每个Tile块的数据数量
- 128x128 assist矩阵需要占用一定的UB空间

**数据切分：**

- 将输入数据按照计算出的Tile块大小进行切分
- 计算出每个core需要处理的数据块数量和剩余数据量

### 2.2 tilingkey规划策略

DiagPart算子不需要tilingkey区分，因为：

- 算子计算过程仅涉及输入数据的对角线提取，不涉及广播操作
- 不需要感知host侧信息对kernel侧走不同分支

### 2.3 数据检测

- 对不支持的数据类型进行检测，仅支持float16、float32、int32
- 如果输入数据类型不在支持列表中，tiling策略时返回错误

## 3 kernel侧设计

### 3.1 整体流程

kernel侧设计包含Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

### 3.2 TBE算子流程

TBE版本的DiagPart算子流程如下图所示：

![TBE算子流程图](diag_part_tbe.drawio)

### 3.3 Ascend C算子流程

Ascend C版本的DiagPart算子流程如下图所示：

![Ascend C算子流程图](diag_part_ascendc.drawio)

### 3.4 Init阶段

**功能说明：**

- 创建GM张量（input_x_gm、output_gm、tiling_gm）
- 创建UB张量（input_x_ub、assist_ub）
- 初始化assist矩阵（128x128单位矩阵）

**assist矩阵初始化：**

```
assist_data[i][j] = 0, 当 i != j
assist_data[i][j] = assist_value, 当 i == j

assist_value = 0xFFFF (float16)
assist_value = 0xFFFFFFFF (float32/int32)
```

### 3.5 CopyIn阶段（数据搬入）

**功能说明：**

- 从GM搬移tiling参数到UB
- 从GM搬移assist矩阵到UB
- 根据分片策略将输入数据搬入UB

**普通形状路径：**

- 使用128x128分块进行数据搬移
- 根据tiling_line_num % data_each_block判断使用连续搬移还是逐行搬移

**小形状路径：**

- 当tiling_line_num < 128时使用
- 单次搬移所有数据到UB

### 3.6 Compute阶段（计算）

**功能说明：**

- 使用VAND指令将对角线位置的值保留
- 使用VOR指令将结果累积到输出对应位置

**算法实现：**

1. VAND向量按位与：将输入数据与assist矩阵进行按位与操作，利用assist矩阵的对角线特性保留原始值

2. VOR向量按位或累积：将按位与结果进行累积，得到最终的对角线输出

**数据类型处理：**

| 输入数据类型 | dtype_flag | 处理方式 |
|------------|------------|----------|
| float16 | 1 | 单次处理compute_num个元素 |
| float32/int32 | 2 | 单次处理compute_num/2个元素 |

### 3.7 CopyOut阶段（数据搬出）

**功能说明：**

- 将UB中的计算结果写回GM

## 4 支持硬件

### 4.1 芯片版本支持

| 芯片 | 支持情况 |
|------|----------|
| Atlas 200I/500 A2推理产品 | √ |
| Atlas 800I/T A2 | √ |
| Atlas A2 训练系列产品 | √ |

## 5 算子约束限制

### 5.1 功能约束

- 仅支持提取对角线元素，不支持其他对角线操作
- 输入数据类型仅支持float16、float32、int32

### 5.2 内存约束

- UB空间需要预留tiling参数和assist矩阵的空间
- GM张量使用MAX_INT64大小的逻辑空间

## 6 特性交叉分析

### 6.1 动态Shape支持

- 支持动态Shape输入
- 支持动态Rank输入

### 6.2 动态编译

- 支持动态编译静态优化

## 7 可维可测分析

### 7.1 精度标准

- 精度标准不低于TBE版本

### 7.2 性能标准

- 性能标准不低于TBE版本

## 8 验收标准

| 标准类型 | 描述 | 标准来源 |
|----------|------|----------|
| 精度标准 | 不低于TBE版本 | 与TBE版本对比 |
| 性能标准 | 不低于TBE版本 | 与TBE版本对比 |
| 兼容性分析 | 新算子，不涉及兼容性分析 | - |
