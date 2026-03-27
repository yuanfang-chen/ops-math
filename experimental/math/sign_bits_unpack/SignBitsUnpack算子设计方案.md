# SignBitsUnpack 算子设计方案

## 一、需求背景

### 1.1 需求来源
本算子开发任务来源于昇腾CANN算子开源社区，基于SignBitsUnpack算子历史TBE版本使用Ascend C编程语言进行优化实现。

### 1.2 背景介绍
SignBitsUnpack算子主要用于深度学习训练过程中Adam优化器状态的解包操作。在大规模模型训练中，优化器状态（如momentum）占用大量内存。通过将符号位打包存储可以显著减少内存占用，SignBitsUnpack负责将打包后的uint8数据解包恢复为float16或float32数据。

### 1.3 SignBitsUnpack算子（TBE）实现路径和相关API路径

**SignBitsUnpack算子实现路径：**
- kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/
- 算子原型：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
- 算子信息库：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

**参考代码样例：**
- https://gitcode.com/cann/ops-math/tree/master/experimental
- https://gitcode.com/atom_00/ops-math/tree/master/math/sign_bits_unpack

### 1.4 SignBitsUnpack算子现状分析

通过对SignBitsUnpack算子TBE版本的功能分析，当前支持的能力如下：

① **输入输出数据类型支持：**
- 输入self支持UINT8格式的输入
- 输出out支持FLOAT16、FLOAT两种格式的输出（由dtype参数决定）
- size参数支持INT64格式

② **数据格式支持：**
- 输入输出数据格式支持ND格式

③ **功能特性：**
- 将uint8类型1位Adam拆包为float32或者float16
- 支持空tensor场景
- 支持非连续的Tensor
- 默认确定性实现

④ **计算逻辑：**
- 从uint8字节中提取8个独立的符号位
- 将符号位转换为float16或float32数值
- 支持两种输出数据类型的分支处理

## 二、需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配Aclnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 算子原型

**原型设计：**

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|-------|--------|-------|------|
| self | 输入 | UINT8 | ND | all | 计算输入：1D张量，包含打包的符号位数据 |
| size | 输入 | INT64 | - | scalar | reshape时输出张量的第一个维度 |
| dtype | 输入 | - | - | scalar | 量化输出Tensor的数据类型，支持ACL_FLOAT16、ACL_FLOAT |
| out | 输出 | FLOAT16/FLOAT | ND | 由size决定 | 计算输出：解包后的float数据 |

**相关约束：**
- Atlas A2 训练系列产品/Atlas 800I A2推理产品
- 支持UINT8输入，FLOAT16、FLOAT输出
- 暂不支持int64、double数据类型
- 暂不支持广播操作

**上层框架支持：**

| 上层框架 | 涉及的框架勾选 |
|----------|----------------|
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

**支持的芯片版本：**

| 支持的芯片版本 | 涉及勾选 |
|----------------|----------|
| 香橙派OrangePi AIpro | |
| Atlas 200I/500 A2推理产品 | |
| Atlas 800I/T A2 | √ |

## 三、需求详细设计

### 3.1 使能方式
通过Aclnn两段式接口使能：
1. 先调用aclnnSignBitsUnpackGetWorkspaceSize获取workspace大小和执行器
2. 再调用aclnnSignBitsUnpack执行计算

### 3.2 需求总体设计

#### 3.2.1 Host侧设计

**Tiling策略：**

由于暂不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

1. **输入数据大小计算：**
   - 通过GetInputShape获取输入self的shape
   - 输入数据类型为UINT8，每个元素占1字节
   - 计算输入数据的总字节数

2. **输出数据大小计算：**
   - 输出元素个数 = 输入元素个数 × 8（每个uint8包含8个符号位）
   - 根据dtype参数确定输出数据类型大小：
     - FLOAT16：每个元素占2字节
     - FLOAT：每个元素占4字节

**任务均分：**
- coreNum根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀
- 批量搬运：tileBlockNum和tileDataNum计算单次搬运的数据量，通过finalSmallTileNum和finalBigTileNum确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

**分核策略：**
- 优先使用满核的原则
- 如果核间能均分，可视作无大小核区分，大核小核数据块一致
- 如果核间不能均分，需要将余出的数据块分配到前几个核上

**数据分块和内存优化策略：**
- 充分使用UB空间的原则
- 需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小
- UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算
- Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量
- 数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量
- 设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到SignBitsUnpackTilingData对象中

**Tilingkey规划策略：**
需要tilingkey的情况：需要感知host侧信息对kernel侧走不同分支。在host侧获取dtype参数，如果dtype为ACL_FLOAT16则tilingkey为0，如果dtype为ACL_FLOAT则tilingkey为1。

**数据检测：**
- 检测输入self的数据类型是否为UINT8
- 检测输出out的数据类型是否为FLOAT16或FLOAT
- 检测size参数是否大于0
- 对不支持的数据类型返回相应错误码

#### 3.2.2 Kernel侧设计

**计算阶段划分：**
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**数据类型处理策略：**
- 输入数据为UINT8，直接处理
- 输出数据根据dtype参数和tilingkey决定：
  - tilingkey为0：输出为FLOAT16
  - tilingkey为1：输出为FLOAT
- 在kernel侧完成位提取和类型转换

**核心计算逻辑：**
1. **位提取**：从每个uint8字节中提取8个独立的位
   - 使用位掩码操作提取每一位
   - 支持little-endian或big-endian位序（根据实际需求确定）

2. **数值转换**：将提取的位值转换为float
   - 位值0 → +1.0
   - 位值1 → -1.0（Adam优化器常用表示方式）

3. **向量化处理**：利用Ascend C的Vector单元进行批量处理
   - 一次处理多个uint8字节
   - 使用查表法加速转换过程

**CopyIn阶段：**
- 将uint8输入数据从Global Memory搬入Unified Buffer
- 考虑使用double buffer优化数据搬运

**Compute阶段：**
- 根据tilingkey选择不同的输出数据类型分支
- 实现位提取和数值转换
- 优化位操作性能

**CopyOut阶段：**
- 将float16/float32输出数据从Unified Buffer搬出到Global Memory
- 确保数据格式正确

**根据不同的tilingkey执行不同的核函数：**
- tilingkey = 0：输出FLOAT16
- tilingkey = 1：输出FLOAT

**Ascend C的SignBitsUnpack算子流程：**

```
Init阶段
  ↓
Process阶段
  ├─ CopyIn：uint8输入数据从GM→UB
  ├─ Compute：
  │   ├─ 位提取（从uint8提取8个位）
  │   ├─ 数值转换（位→float）
  │   └─ 类型转换（根据tilingkey选择float16或float32）
  └─ CopyOut：float输出数据从UB→GM
```

### 3.3 支持硬件
- Atlas A2 训练系列产品
- Atlas 800I/T A2

### 3.4 算子约束限制
- 暂不支持广播操作
- 暂不支持int64、double数据类型
- 输入数据类型必须为UINT8
- 输出数据类型必须为FLOAT16或FLOAT

### 3.5 特性交叉分析
本算子为基础位操作算子，与其他特性无特殊交叉影响。

### 3.6 可维可测分析
- 提供aclnn直调测试接口
- 支持泛化测试
- 支持性能profiling

### 3.7 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
|----------|----------------------|----------|
| 精度标准 | 不低于TBE版本 | 任务书要求 |
| 性能标准 | 不低于TBE版本，所有核场景不低于95% | 任务书要求 |

### 3.8 兼容性分析
新算子，不涉及兼容性分析。
