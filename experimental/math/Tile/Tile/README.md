【社区任务】Tile算子设计文档
# Tile算子Ascend C版本设计文档

## 1 需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 Tile算子实现优化
- **TBE算子源码获取路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/tile.py`
- **算子信息库路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json`

#### 1.2.2 Tile算子现状分析

**1.2.2.1 TBE算子支持的数据类型和数据格式**

基于对Tile算子TBE版本实现代码的分析，其支持的数据类型和数据格式如下：

- **输入 input_x**：支持数据类型为 `float16`, `float32`, `int8`, `uint8`, `int32`, `bool`, `int64`, `bfloat16`, `int16`, `uint16`, `uint32`；数据格式支持 `ND`（表示支持任意维度的张量）
- **输入 multiples**：支持数据类型为 `int32`, `int64`；数据格式支持 `ND`（但必须为1-D向量）
- **输出 output_x**：输出数据类型与 `input_x` 相同；数据格式支持 `ND`（广播后的形状）

> 说明：代码中通过 `check_list = ("float16", "float32", "int8", "uint8", "int32", "bool", "int64", "bfloat16", "int16", "uint16", "uint32", "uint64", "complex64")` 明确列出了支持的数据类型。对于 `bool` 类型，在计算过程中会转换为 `int8` 处理。对于 `int8`/`uint8` 类型，会cast到 `float16` 计算再cast回原类型。上述数据类型及格式定义与算子信息库完全一致。

**1.2.2.2 TBE算子实现流程**

Tile算子的TBE版本实现流程如下：

1.  **参数校验与形状推导**：对输入张量 `input_x` 和 `multiples` 的数据类型和形状进行校验。使用 `adapt_shape_compute` 处理维度对齐和补1，使用 `shape_util.broadcast_shapes` 推导广播后的形状 `shape_max`，以便处理不同维度的输入
2.  **数据类型预处理**：若输入数据类型为 `int8`, `uint8`，将其转换为 `float16` 以保障计算精度。若输入数据类型为 `bool`，则转换为 `int8`
3.  **未知rank处理**：若输入为未知rank，使用placeholder占位
4.  **核心计算**：复用 `tbe.broadcast` 指令将 `input_x` 广播至目标形状 `shape_max`，实现Tile语义
5.  **类型恢复**：若原类型为 `int8`/`uint8`，计算后cast回原类型
6.  **调度与编译**：使用 `tbe.auto_schedule` 自动生成计算调度策略，并通过 `tbe.build` 将算子编译生成可在昇腾AI处理器上运行的二进制代码

**整体流程图如下：**
flowchart TD
    A[输入参数: input_x, multiples, output_x, kernel_name] --> B{参数合法性检查}
    B --> B1[para_check: 检查 input_x dtype 在支持列表]
    B1 --> B2[若 bool → 转为 int8]
    B1 --> B3[para_check: 检查 multiples dtype 为 int32/int64]
    B3 --> B4[检查 multiples shape 为 1-D]
    B4 -->|合法| D[解析 shape]
    B4 -->|非法| Error1[抛错: multiples should be 1-D]

    D --> F{是否 Unknown Rank?}
    F -->|是| G[兜底处理: 复制 input_x 作为 placeholder]
    F -->|否| H[正常流程]

    H --> I[adapt_shape_compute()<br>维度对齐、高维补1、1维展开]
    I --> J[得到最终 compile_shape]

    J --> K[classify() → 通常 ELEWISE_WITH_BROADCAST]

    K --> L{遍历每组输入}
    L --> M[tbe.compute()]
    M --> N[variable_shape() 获取动态 shape]
    N --> O[创建 placeholder: data & multiples]
    O --> P[tile_compute()<br>• broadcast_shapes 计算 shape_max<br>• cast int8/uint8 to float16<br>• tbe.broadcast 完成 Tile<br>• cast back if needed]
    P --> Q[收集 tensors]

    Q --> R[tvm.target.cce()]
    R --> S[tbe.auto_schedule(res)<br>自动优化双缓冲、Vector Duplicate、多核分块等]
    S --> T[收集所有 schedule]
    T --> U[tbe.build()<br>编译生成 .o + json<br>注册到算子库]

    U --> V[Tile 算子编译完成<br>运行时直接调用高性能核]

    style I fill:#ffeb3b,stroke:#f57c00,color:#000
    style P fill:#ffeb3b,stroke:#f57c00,color:#000
    style S fill:#4caf50,stroke:#2e7d32,color:#fff
    style U fill:#2196f3,stroke:#1565c0,color:#fff

**Tile算子计算核心流程 (tile_compute)**

`tile_compute` 是执行具体Tile计算的函数，其流程如下：

1.  **获取输入信息**：获取输入张量 `input_x` 的数据类型 `dtype` 和形状 `shape_data`
2.  **形状广播**：调用 `shape_util.broadcast_shapes` 计算输入张量广播后的形状 `shape_max`
3.  **数据类型判断与转换**：若输入数据类型为 `int8`, `uint8`，将其转换为 `float16`
4.  **广播计算**：调用 `tbe.broadcast` 将输入数据广播至 `shape_max`
5.  **结果转换**：若原类型为 `int8`/`uint8`，cast回原类型

**tile_compute 流程图如下：**
flowchart TD
    A[开始Tile计算] --> B[获取输入张量信息<br>dtype, shape_data, multiples]
    B --> C[计算广播后形状<br>shape_max]
    C --> D{数据类型判断}
    
    D -- "int8/uint8" --> E[cast_to float16]
    D -- "其他类型" --> F[直接进入计算]
    
    E --> G[核心计算：tbe.broadcast]
    F --> G
    
    G --> H{数据类型是否为int8/uint8?}
    
    H -- 是 --> I[cast_to 原类型]
    H -- 否 --> J[直接输出res]
    
    I --> K[返回结果张量res]
    J --> K
    K --> L[结束]

## 2 需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖

### 2.2 内部适配模块
适配Aclnn接口和图模式调用

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型
与TBE算子对齐

| 名称 | 类别 | dtype | format | shape | 介绍 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| x | 输入 | float16, float32, int8, uint8, int32, bool, int64, bfloat16, int16, uint16, uint32, uint64, complex64 | ND | all | 输入张量x |
| multiples | 输入 | int32, int64 | ND | all | 重复倍数向量 |
| output | 输出 | 与x相同 | ND | all | Tile后输出张量 |

#### 2.3.2 Ascend C算子相关约束
- **支持硬件**：Atlas A2训练系列产品
- **计算模式**：支持动态shape和multiples，支持ND格式

## 3 需求详细设计

### 3.1 使能方式

| 上层框架 | 涉及的框架勾选 |
| :--- | :--- |
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

### 3.2 需求总体设计

#### 3.2.1 Host侧设计

**3.2.1.1 分核策略**
- 采用SPMD（Single-Program Multiple-Data）数据并行策略
- 优先使用满核原则，根据数据总量和AI Core数量均衡分配计算任务
- 当数据量能在核间均分时，各核处理相同大小的数据块；不能均分时，余数数据分配给前几个核处理
- 小数据量场景下使用单核处理，大数据量时采用多核并行处理

**3.2.1.2 数据分块和内存优化策略**
- **UB内存大小获取**：通过`GetCoreMemSize`函数获取UB内存大小，作为数据切分依据
- **Tile块计算**：根据UB内存大小、输入数据类型及双缓冲机制，计算每个Tile块的最佳数据量
- **数据切分**：将输入数据按Tile块大小切分，计算每个core处理的数据块数量和最后一个block的剩余数据量

**3.2.1.3 tilingKey规划策略**
- 不需要复杂的tilingKey参数，使用基本的分块参数即可

#### 3.2.2 kernel 侧设计

**3.2.2.1 kernel侧实现描述**
1.  采用Ascend C矢量编程范式，包含`Init`和`Process`两个阶段，其中`Process`包括数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）三个阶段
2.  数据类型处理：对于整数类型和布尔类型，直接进行复制；对于浮点类型，使用Ascend C提供的vector指令
3.  核心计算调用`VectorRepeat`或类似API，沿指定维度重复输入数据
4.  输出结果与输入类型相同

**3.2.2.2 AscendC实现流程图**
flowchart TD
    TD[开始：Host 侧准备 TilingData]   
    A --> B[Host 侧：计算输入/输出 4D 分量（in_n/in_c/in_h/in_w、out_n/out_c/out_h/out_w）、各维重复倍数（mul_n/mul_c/mul_h/mul_w）、总元素数 totalLength，并写入 GM tiling 区域]  
    B --> C[设备初始化与内存分配]  
    C --> D[核函数入口：读取 tilingData，判断是否仅 H/W 方向重复（mul_n==1 && mul_c==1）]  

    subgraph 分支1 [高性能路径（KernelTileHwUb）]  
    D --> E1[条件满足 → 进入 KernelTileHwUb.Init]  
    E1 --> F1[Init：将 N×C×H 展平为 totalInRows，每行长度 = in_w；按 BlockIdx 计算本核负责的连续行区间(rowsBegin, rowsEnd)]  
    F1 --> G1[Init：设置 GlobalTensor（xGm/yGm）基址与长度，初始化双缓冲队列（inQueue/outQueue，BUFFER_NUM=2）]  
    G1 --> H1[Process：进入行循环（rowsPerCore）]  
    H1 --> I1[CopyIn 任务：从 xGm 整行（in_w 个元素）Vector DataCopy → UB inLocal → EnQue]  
    I1 --> J1[Compute 任务：对每个元素执行 mul_w 次重复赋值 → 生成完整 out_w 长行（outLocal）]    
    J1 --> K1[CopyOut 任务：连续执行 mul_h 次 Vector DataCopy 写回 yGm]   
    K1 --> L1[双缓冲流水：下一行的 CopyIn 与当前行的 Compute/CopyOut 并行执行]  
    L1 --> M1[所有行处理完毕 → 本核返回]  
    M1 --> U[Host 侧回收资源]  
    end

    subgraph 分支2 [通用标量路径]  
    D --> E2[条件不满足 → 进入 ComputeTile4DScalar]  
    E2 --> F2[计算本核负责的输出一维索引区间 [start, end)（totalLength 均匀分块）]  
    F2 --> G2[循环遍历 oidx ∈ [start, end)]  
    G2 --> H2[输出坐标逆向分解：oidx → (on, oc, oh, ow)（连续取模+除法）]  
    H2 --> I2[输入坐标映射：in_n_idx = on % in_n（带边界保护），同理计算 c/h/w]  
    I2 --> J2[使用预计算 NCHW stride 计算输入一维偏移 iidx]  
    J2 --> K2[单元素标量复制：y[oidx] = x[iidx]]  
    K2 --> G2  
    K2 --> U  
    end
    U --> W[结束]

**3.2.2.3 AscendC实现与TBE实现的差异点及原因**
1.  **实现方式不同**：TBE复用broadcast指令实现Tile，而Ascend C使用vector repeat或循环复制实现，以适应动态shape
2.  **数据类型处理**：TBE需要cast int8/uint8到float16，而Ascend C支持原生类型处理
3.  **输出格式**：TBE依赖tbe.broadcast，Ascend C直接vector操作
4.  **性能优化**：Ascend C利用AI Core的向量计算单元，通过SIMD架构单指令多数据操作，提高复制效率

### 3.3 支持硬件
Atlas A2训练系列产品

### 3.4 算子约束限制
- **支持数据类型**：输入支持half/float/int等（所有类型），multiples为int
- **输出类型**：与输入相同
- **地址对齐**：操作数地址需要32字节对齐
- **广播支持**：支持动态广播，需要调用方提供multiples

## 4 特性交叉分析
无

## 5 可维可测分析

### 5.1 精度标准
- **int8/uint8/int32/bool**：无精度误差（精确复制）
- **float16**：1e-3（考虑浮点数精度限制）
- **float32**：1e-4（考虑浮点数精度限制）

### 5.2 兼容性分析
- 与TBE版本的Tile算子功能保持一致，但实现方式更贴近硬件，效率更高
- 支持昇腾AI处理器全系列产品，具有良好的硬件兼容性