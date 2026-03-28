# SignBitsUnpack 算子设计方案

## 一、需求背景

### 1.1 需求来源
本算子开发任务来源于昇腾CANN算子开源社区，基于SignBitsUnpack算子历史TBE版本使用Ascend C编程语言进行优化实现。

### 1.2 背景介绍
SignBitsUnpack算子主要用于深度学习训练过程中Adam优化器状态的解包操作。在大规模模型训练中，优化器状态（如momentum）占用大量内存。通过将符号位打包存储可以显著减少内存占用，SignBitsUnpack负责将打包后的uint8数据解包恢复为float16或float32数据。

**内存优化原理：**
- 原始数据：每个float32/float16占用4/2字节
- 打包后：每8个符号位压缩为1个uint8字节
- 压缩比：约1:32（float32，8×4字节→1字节）或1:16（float16，8×2字节→1字节）

### 1.3 SignBitsUnpack算子现状分析

**① 输入输出数据类型支持：**
- 输入self支持UINT8格式的输入
- 输出out支持FLOAT16、FLOAT两种格式的输出（由dtype参数决定）
- size参数支持INT64格式

**② 数据格式支持：**
- 输入输出数据格式支持ND格式

**③ 功能特性：**
- 将uint8类型符号位拆包为float32或者float16
- 支持空tensor场景
- 支持非连续的Tensor
- 默认确定性实现

**④ 计算逻辑：**
- 从uint8字节中提取8个独立的符号位（bit 0为最低位）
- 将符号位转换为float16或float32数值（bit 0→+1.0, bit 1→-1.0）
- 支持两种输出数据类型的分支处理

## 二、TBE算子运行流程分析

### 2.1 TBE算子整体流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     TBE SignBitsUnpack 算子运行流程图                        │
└─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────┐
  │      开始        │
  └────────┬────────┘
           │
           ▼
┌──────────────────────────┐
│ aclnnSignBitsUnpackGet   │
│ WorkspaceSize            │
│ (第一段接口)              │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐     ┌─────────────────┐
│    创建OpExecutor        │────►│ 初始化执行器     │
└──────────┬───────────────┘     └─────────────────┘
           │
           ▼
┌──────────────────────────┐
│      参数检查            │
│    (CheckParams)         │
└──────────┬───────────────┘
           │
     ┌─────┴─────┬───────────────┬───────────────┬───────────────┐
     ▼           ▼               ▼               ▼               ▼
┌─────────┐ ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│CheckNot │ │CheckDtype│  │Check     │  │CheckValue│  │CheckShape│
│Null     │ │Valid     │  │Format    │  │          │  │          │
│         │ │          │  │          │  │          │  │          │
│self/out │ │芯片类型   │  │format    │  │size > 0  │  │self: 1维 │
│非nullptr│ │UINT8     │  │必须为ND  │  │可被8整除 │  │out: 2维  │
└────┬────┘ └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
     │           │             │             │             │
     └───────────┴─────────────┴─────────────┴─────────────┘
                           │
           ┌───────────────┴───────────────┐
           │                               │
           ▼                               ▼
    ┌─────────────┐                ┌─────────────┐
    │  检查通过    │                │  检查失败    │
    │             │                │             │
    │ 继续执行    │                │ 返回错误码   │
    └──────┬──────┘                └─────────────┘
           │
           ▼
┌──────────────────────────┐     ┌─────────────────┐
│      空tensor处理        │────►│ 空tensor直接返回 │
│  (selfNum==0或           │     │ ACL_SUCCESS     │
│   outNum==0)             │     └─────────────────┘
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐     ┌──────────────────────────┐
│    Contiguous转换        │────►│ 非连续tensor转连续        │
│                          │     │ workspace_0              │
└──────────┬───────────────┘     └──────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  调用SignBitsUnpack Kernel│
│  (workspace_1)           │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│      Kernel执行          │
│  ┌────────────────────┐  │
│  │ 输入: self连续数据  │  │
│  │ 计算: uint8→8×float │  │
│  │ 输出: castOut      │  │
│  │       [size, N]    │  │
│  └────────────────────┘  │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐     ┌──────────────────────────┐
│      ViewCopy            │────►│ 支持非连续输出            │
│                          │     │ 结果拷贝到out            │
└──────────┬───────────────┘     └──────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  获取workspace大小       │
│  释放executor            │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ aclnnSignBitsUnpack      │
│ (第二段接口)              │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  CommonOpExecutorRun     │
│  框架调度AI Core执行      │
└──────────┬───────────────┘
           │
           ▼
  ┌─────────────────┐
  │      结束        │
  └─────────────────┘
```

### 2.2 TBE算子关键特点

**① 两段式接口设计：**
- 第一段 `aclnnSignBitsUnpackGetWorkspaceSize`: 参数检查、workspace计算、执行器创建
- 第二段 `aclnnSignBitsUnpack`: 实际执行计算

**② 严格的参数校验：**
- 芯片版本检查 (仅支持ASCEND310P/ASCEND910B/ASCEND910_93)
- 数据类型检查 (self: UINT8, out: FLOAT/FLOAT16)
- Format检查 (必须是ND)
- Shape检查 (self: 1维, out: 2维)
- 数值检查 (size > 0, 可被8整除)

**③ 内存管理：**
- 使用OpExecutor管理内存生命周期
- Contiguous转换确保输入连续
- ViewCopy支持非连续输出

**④ TBE Kernel内部执行流程：**
```
TBE Kernel执行 (由框架调度)
│
├─► 1. 数据分块
│   └─ 根据UB大小自动分块
│
├─► 2. 数据搬入 (GM→UB)
│   └─ 使用data_move搬入uint8数据
│
├─► 3. 位提取计算
│   ├─ 遍历每个uint8字节
│   ├─ 提取8个符号位 (bit 0→+1.0, bit 1→-1.0)
│   └─ 根据dtype转换为float16或float32
│
├─► 4. 数据搬出 (UB→GM)
│   └─ 使用data_move搬出float数据到workspace
│
├─► 5. 非连续输出处理
│   └─ 使用ViewCopy将结果拷贝到非连续输出tensor
│
└─► 6. 循环处理直到所有数据完成
```

## 三、AscendC算子设计方案

### 3.1 AscendC与TBE流程对比

| 阶段 | TBE实现 | AscendC实现 | 差异说明 |
|------|---------|-------------|----------|
| 参数检查 | Host侧C++代码检查 | Host侧C++代码检查 | 保持一致 |
| 数据类型 | 运行时通过dtype参数决定 | 编译时通过tilingkey决定 | AscendC使用模板优化 |
| 内存管理 | OpExecutor自动管理 | TPipe + TQue手动管理 | AscendC更精细控制 |
| 并行策略 | 框架自动调度 | 显式多核+双缓冲Pipeline | AscendC显式控制并行 |
| 计算优化 | 依赖TBE编译器优化 | 查表法+向量化+双缓冲 | AscendC手动优化 |

### 3.2 AscendC算子运行流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      AscendC SignBitsUnpack 算子运行流程                     │
└─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────┐
  │      开始        │
  └────────┬────────┘
           │
           ▼
┌──────────────────────────┐
│  SignBitsUnpackTilingFunc│
│   (Host侧Tiling计算)      │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│      参数检查            │
│  (GetShapeAttrsInfo)     │
└──────────┬───────────────┘
           │
     ┌─────┴─────┬───────────────┐
     ▼           ▼               ▼
┌─────────┐ ┌──────────┐  ┌──────────┐
│输入shape │ │ 输出shape │  │数据类型  │
│检查     │ │ 检查      │  │检查      │
│         │ │          │  │          │
│inputX   │ │ outY     │  │DT_FLOAT  │
│outY     │ │ shape匹配 │  │DT_FLOAT16│
└────┬────┘ └────┬─────┘  └────┬─────┘
     │           │             │
     └───────────┴─────────────┘
                 │
                 ▼
┌──────────────────────────┐     ┌─────────────────┐
│      空tensor处理        │────►│ totalIdx <= 0   │
│                          │     │ 直接返回        │
└──────────┬───────────────┘     └─────────────────┘
           │
           ▼
┌──────────────────────────┐
│    获取平台信息           │
│  (GetPlatformInfo)       │
│                          │
│  - ubSize (UB大小)       │
│  - coreNum (核心数)      │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│      Tiling计算          │
│                          │
│  tileDataNum =           │
│  (ubSize/32/2/5)         │
│                          │
│  coreNum = min(coreNum,  │
│  blocksTotal)            │
│                          │
│  bigCore/smallCore分配   │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│    设置TilingKey         │
│                          │
│  DT_FLOAT16: SCH_MODE_0  │
│  DT_FLOAT:   SCH_MODE_1  │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│                    多核并行处理 (AI Core)              │
│                                                      │
│   ┌─────────────────────────────────────────────┐   │
│   │  Core 0: 处理数据块 bigCoreDataNum          │   │
│   │  Core 1: 处理数据块 bigCoreDataNum          │   │
│   │  ...                                         │   │
│   │  Core N: 处理数据块 smallCoreDataNum        │   │
│   └─────────────────────────────────────────────┘   │
│                                                      │
└───────┬──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────┐
│              单核处理流程 (双缓冲Pipeline)            │
│                                                      │
│   ┌─────────────────────────────────────────────┐   │
│   │  Init:                                      │   │
│   │  - inputGM.SetGlobalBuffer()                │   │
│   │  - outputGM.SetGlobalBuffer()               │   │
│   │  - pipe.InitBuffer(inputQueue)              │   │
│   │  - pipe.InitBuffer(outputQueue)             │   │
│   └─────────────────────────────────────────────┘   │
│                        │                             │
│                        ▼                             │
│   ┌─────────────────────────────────────────────┐   │
│   │  Process:                                   │   │
│   │  for i in range(tileNum):                   │   │
│   │    CopyIn(i)  ──► Compute(i) ──► CopyOut(i) │   │
│   │                                             │   │
│   │  CopyIn:                                    │   │
│   │  - AllocTensor()                            │   │
│   │  - DataCopy(GM→UB)                          │   │
│   │  - EnQue()                                  │   │
│   │                                             │   │
│   │  Compute:                                   │   │
│   │  - DeQue()                                  │   │
│   │  - AllocTensor()                            │   │
│   │  - lookupTable[byte][bit]                   │   │
│   │  - EnQue()                                  │   │
│   │  - FreeTensor()                             │   │
│   │                                             │   │
│   │  CopyOut:                                   │   │
│   │  - DeQue()                                  │   │
│   │  - DataCopy(UB→GM)                          │   │
│   │  - FreeTensor()                             │   │
│   └─────────────────────────────────────────────┘   │
│                                                      │
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────┐
│  数据同步等待     │  ──► 所有Core完成计算
│   (SyncAll)      │
└──────┬───────────┘
       │
       ▼
  ┌─────────────────┐
  │      结束        │
  └─────────────────┘
```

### 3.3 核心差异详解

**① 计算调度方式：**
- **TBE**: 框架自动调度，开发者只需定义计算逻辑
- **AscendC**: 显式控制多核并行，手动分配任务到各Core

**② 内存管理方式：**
- **TBE**: OpExecutor自动管理，Contiguous/ViewCopy自动处理
- **AscendC**: TPipe显式管理UB内存，手动控制CopyIn/CopyOut

**③ 数据类型处理：**
- **TBE**: 运行时通过dtype参数动态选择分支
- **AscendC**: 编译时通过tilingkey+模板静态确定，减少运行时开销

**④ 性能优化手段：**
- **TBE**: 依赖TBE编译器自动优化
- **AscendC**: 手动实现查表法、双缓冲、向量化等优化

## 四、需求分析

### 4.1 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|-------|--------|-------|------|
| self | 输入 | UINT8 | ND | [N] | 计算输入：1D张量，包含打包的符号位数据，N为元素个数 |
| size | 输入 | INT64 | - | scalar | reshape时输出张量的第一个维度 |
| dtype | 输入 | - | - | scalar | 量化输出Tensor的数据类型，支持ACL_FLOAT16、ACL_FLOAT |
| out | 输出 | FLOAT16/FLOAT | ND | [size, (N*8)/size] | 计算输出：解包后的float数据，2维，总元素数 = N × 8 |

**相关约束：**
- Atlas A2 训练系列产品/Atlas 800I/T A2产品
- 支持UINT8输入，FLOAT16、FLOAT输出
- 暂不支持int64、double数据类型
- 暂不支持广播操作
- self必须是1维，out必须是2维
- (N * 8) % size == 0，其中N为self元素个数

**上层框架支持：**

| 上层框架 | 涉及的框架勾选 |
|----------|----------------|
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

## 五、需求详细设计

### 5.1 使能方式
通过Aclnn两段式接口使能：
1. 先调用aclnnSignBitsUnpackGetWorkspaceSize获取workspace大小和执行器
2. 再调用aclnnSignBitsUnpack执行计算

### 5.2 Host侧设计

**Tiling策略：**

由于暂不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

**1. Shape和属性信息获取：**

设计要点：
- 获取输入输出的Shape信息，进行匹配检查
- 检查最后一维是否满足 `out_dim = input_dim * 8`
- 验证输出数据类型是否为FLOAT16或FLOAT

**2. 输入输出数据大小计算：**

| 参数 | 计算方式 | 说明 |
|------|----------|------|
| totalIdx | `inputX->GetOriginShape().GetShapeSize()` | 输入元素总数 |
| inputBytes | 1 | UINT8 = 1字节 |
| outNum | totalIdx × 8 | 输出元素总数（每个uint8解包为8个float）|

**任务均分策略：**

1. **平台信息获取：** 通过GetPlatformInfo获取UB大小和AI Core数量
2. **核心计算逻辑：**
   - 计算tile块大小：`tileDataNum = (ubSize / BLOCK_SIZE / BUFFER_NUM / ubDataNumber) * BLOCK_SIZE`
   - 计算总块数：`blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1) / BLOCK_SIZE`
   - 大小核分配：前`tailBlockNum`个大核多处理一个block

3. **分核策略：**
   - 优先使用满核的原则
   - 如果核间能均分，可视作无大小核区分
   - 如果核间不能均分，余数分配给前几个大核

4. **数据分块和内存优化策略：**
   - 充分使用UB空间
   - 考虑不同硬件的UB大小、double buffer、临时数据存储
   - 通过GetCoreMemSize获取UB内存大小

**Tilingkey规划策略：**

| 数据类型 | TilingKey | 说明 |
|----------|-----------|------|
| DT_FLOAT16 | ELEMENTWISE_TPL_SCH_MODE_0 | FP16分支 |
| DT_FLOAT | ELEMENTWISE_TPL_SCH_MODE_1 | FP32分支 |

**数据检测：**
- 检测输入self的数据类型是否为UINT8
- 检测输出out的数据类型是否为FLOAT16或FLOAT
- 检测size参数是否大于0
- 检测self是否为1维，out是否为2维
- 检测(N * 8) % size == 0，确保输出shape为整数
- 空tensor处理：totalIdx <= 0时直接返回

### 5.3 Kernel侧设计

**计算阶段划分：**
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段，采用双缓冲流水线优化。

**数据类型处理策略：**
- 输入数据为UINT8，直接处理
- 输出数据根据dtype参数和tilingkey决定：
  - tilingkey为SCH_MODE_0：输出为FLOAT16
  - tilingkey为SCH_MODE_1：输出为FLOAT
- 在kernel侧完成位提取和类型转换
- 使用模板化避免代码重复

**核心计算逻辑 - 查表法加速：**

| 项目 | 说明 |
|------|------|
| 查表大小 | 256条目 × 8 float = 2048 float ≈ 8KB |
| 存储位置 | `__constant__`常量内存 |
| 访问方式 | `lookupTable[byte][bit]` |
| 数值映射 | bit 0 → +1.0, bit 1 → -1.0 |

**双缓冲Pipeline实现：**

```
Process阶段 - 双缓冲流水线
  ├─ loopCount = tileNum
  ├─ processDataNum = tileDataNum (初始值)
  ├─ for i in range(loopCount):
  │   ├─ if (i == tileNum - 1): processDataNum = tailDataNum
  │   ├─ CopyIn(i): uint8输入数据从GM→UB
  │   ├─ Compute(i): 查表法计算
  │   │   └─ lookupTable[byte][bit] 查表转换
  │   └─ CopyOut(i): float输出数据从UB→GM
```

**根据不同的tilingkey执行不同的核函数：**
- SCH_MODE_0: 实例化 `SignBitsUnpack<half>` 处理FP16
- SCH_MODE_1: 实例化 `SignBitsUnpack<float>` 处理FP32

### 5.4 支持硬件
- Atlas A2 训练系列产品
- Atlas 800I/T A2

### 5.5 算子约束限制
- 暂不支持广播操作
- 暂不支持int64、double数据类型
- 输入数据类型必须为UINT8
- 输出数据类型必须为FLOAT16或FLOAT
- self必须是1维tensor
- out必须是2维tensor
- (N * 8) % size == 0，其中N为self元素个数

### 5.8 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度标准 | 不低于TBE版本 | 任务书要求 |
| 性能标准 | 不低于TBE版本，所有核场景不低于95% | 任务书要求 |

## 六、代码文件清单

| 序号 | 文件路径 | 文件类型 | 功能说明 |
|------|----------|----------|----------|
| 1 | `op_kernel/sign_bits_unpack.h` | Kernel头文件 | 核心计算类定义和实现 |
| 2 | `op_kernel/sign_bits_unpack.cpp` | Kernel源文件 | 核函数入口 |
| 3 | `op_kernel/sign_bits_unpack_tiling_data.h` | Kernel头文件 | Tiling数据结构定义 |
| 4 | `op_kernel/sign_bits_unpack_tiling_key.h` | Kernel头文件 | TilingKey宏定义 |
| 5 | `op_host/sign_bits_unpack_tiling.cpp` | Host源文件 | Tiling计算实现 |
| 6 | `op_host/sign_bits_unpack.cpp` | Host源文件 | 算子原型注册 |

**关键常量定义：**
- `BLOCK_SIZE = 32` - 数据对齐块大小
- `BUFFER_NUM = 2` - 双缓冲
- `WS_SYS_SIZE = 16MB` - 系统workspace
- `ubDataNumber = 5` - UB数据使用因子

## 七、关键设计决策

### 7.1 为什么使用查表法？
- **原因**：位操作是顺序依赖的，查表法可以一次获取8个结果，显著提高并行度
- **对比**：逐位提取需要8次操作，查表法只需1次内存访问
- **查表大小**：256条目 × 8 float = 2048 float ≈ 8KB，非常小
- **实现细节**：使用`__constant__`修饰符存储在常量内存中，访问速度快

### 7.2 为什么使用双缓冲？
- **原因**：掩盖数据搬运延迟，计算和搬运并行执行
- **实现方式**：BUFFER_NUM = 2，通过TPipe和TQue管理
- **预期收益**：性能提升30%-50%

### 7.3 为什么使用模板？
- **原因**：支持FLOAT16和FLOAT两种输出类型，避免代码重复
- **实现方式**：`template <typename T>`，T可以是half或float
- **编译时确定**：通过TilingKey在编译时确定具体类型，无运行时开销

### 7.4 AscendC相比TBE的优势
- **显式控制**：可以精细控制内存、并行、流水线
- **编译时优化**：通过模板和tilingkey实现编译时类型确定
- **性能可预测**：手动优化策略，性能更可控
- **查表法加速**：针对位操作的特殊优化

## 八、性能预期指标

| 场景 | 数据量 | 预期吞吐 | 预期延迟 |
|------|--------|---------|---------|
| 小核 | 64KB | ≥TBE的100% | ≤TBE的100% |
| 中核 | 1MB | ≥TBE的100% | ≤TBE的100% |
| 大核 | 16MB | ≥TBE的100% | ≤TBE的100% |
| 满核 | 128MB | ≥TBE的95% | ≤TBE的105% |

## 九、关键优化点清单

| 优化项 | 状态 | 说明 |
|--------|------|------|
| 查表法加速位操作 | ✅ 已完成 | 256×8查找表，8KB常量内存 |
| 双缓冲流水线 | ✅ 已完成 | BUFFER_NUM=2，掩盖搬运延迟 |
| 模板化类型支持 | ✅ 已完成 | 编译时确定FLOAT16/FLOAT分支 |
| 精确UB内存管理 | ✅ 已完成 | 基于UB大小动态计算tileDataNum |
| Global Memory访问对齐 | ✅ 已完成 | BLOCK_SIZE=32字节对齐 |
| 大小核负载均衡 | ✅ 已完成 | tailBlockNum机制分配余数 |
| 空tensor处理 | ✅ 已完成 | totalIdx<=0时直接返回 |

## 十、代码参考

完整代码实现请参考：`code_reference.md`

该文件包含：
- Host侧完整代码（sign_bits_unpack_tiling.cpp）
- Kernel侧完整代码（sign_bits_unpack.h）
- Kernel入口函数（sign_bits_unpack.cpp）
- Tiling数据结构定义
