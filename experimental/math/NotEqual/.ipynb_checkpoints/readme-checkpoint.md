【社区任务】NotEqual算子设计文档
# NotEqual算子Ascend C版本设计文档

## 1 需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 NotEqual算子实现优化
- **TBE算子源码获取路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/not_equal.py`
- **算子信息库路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json`

#### 1.2.2 NotEqual算子现状分析

**1.2.2.1 TBE算子支持的数据类型和数据格式**

基于对NotEqual算子TBE版本实现代码的分析，其支持的数据类型和数据格式如下：

- **输入 input_x**：支持数据类型为 `float16`, `float32`, `int32`, `int8`, `uint8`, `bool`；数据格式支持 `ND`（表示支持任意维度的张量）
- **输入 input_y**：支持数据类型与 `input_x` 相同；数据格式支持 `ND`
- **输出 output_z**：输出数据类型为 `int8`（比较结果，0表示相等，1表示不相等）；数据格式通常与输入广播后的形状一致

> 说明：代码中通过 `check_list = ("float16", "float32", "int32", "int8", "uint8", "bool")` 明确列出了支持的数据类型。对于 `bool` 类型，在计算过程中会转换为 `int8` 处理。输出为 `int8` 类型，用于存放逐元素比较的结果（0或1）

**1.2.2.2 TBE算子实现流程**

NotEqual算子的TBE版本实现流程如下：

1.  **参数校验与形状推导**：对输入张量 `input_x` 和 `input_y` 的数据类型和形状进行校验。使用 `shape_util.broadcast_shapes` 推导广播后的形状 `shape_broadcast`，以便处理不同形状的输入张量
2.  **数据类型预处理**：若输入数据类型为 `int8`, `uint8`, `int32`，将其转换为 `float16` 以保障计算精度。若输入数据类型为 `bool`，则转换为 `int8`
3.  **常量准备与广播**：根据输入数据类型（`float32` 或 `float16`/`int8`/`uint8`/`int32` 转换后的 `float16`）准备相应的极小值常量（`tensor_min`）和放大系数常量（`tensor_mul`，对于 `float32` 还有 `tensor_mul1`），并将这些常量广播至 `shape_broadcast` 指定的形状
4.  **输入张量广播**：将输入张量 `input_x` 和 `input_y` 广播至统一的 `shape_broadcast` 形状
5.  **核心比较计算**：采用基于误差容限的近似比较方法，而非直接的逐元素不等比较。具体步骤包括：
    -   计算两输入张量的差值：`res_vsub = tbe.vsub(input_x, input_y)`
    -   计算差值的绝对值：`res_vabs = tbe.vabs(res_vsub)`
    -   将绝对差值钳位至预设的极小值：`res_min = tbe.vmin(res_vabs, tensor_min)`
    -   使用放大系数对钳位后的差值进行多次放大（`float32` 放大三次，其他类型放大两次）
    -   将放大后的结果转换为 `int8` 类型作为最终输出
6.  **调度与编译**：使用 `tbe.auto_schedule` 自动生成计算调度策略，并通过 `tbe.build` 将算子编译生成可在昇腾AI处理器上运行的二进制代码

**整体流程图如下：**
flowchart TD
    A[开始] --> B[参数校验与形状推导]
    B --> C[数据类型判断与预处理]
    C --> D{数据类型是否为float32?}
    
    D -- 是 --> E[设置FP32常量<br>SCALAR_MIN_FP32<br>SCALAR_MUL_FP32等]
    D -- 否 --> F[设置FP16常量<br>SCALAR_MIN_FP16<br>SCALAR_MUL_FP16等]
    
    E --> G[数据类型转换<br>int8/uint8/int32转float16]
    F --> G
    
    G --> H[张量广播<br>将输入x和y广播至统一形状]
    
    H --> I[核心计算：基于误差容限的比较]
    I --> I1[计算差值 res_vsub = vsub(x, y)]
    I1 --> I2[计算绝对值 res_vabs = vabs(res_vsub)]
    I2 --> I3[钳位至极小值 res_min = vmin(res_vabs, tensor_min)]
    I3 --> I4[误差放大 res_vmul = vmul(res_min, tensor_mul)]
    
    I4 --> J{数据类型是否为float32?}
    J -- 是 --> K[进行第三次乘法放大<br>res_vmul2 = vmul(res_vmul1, tensor_mul1)]
    J -- 否 --> L[跳过第三次放大]
    
    K --> M[结果转换为int8类型]
    L --> M
    
    M --> N[自动调度与编译]
    N --> O[生成算子二进制文件]
    O --> P[结束]

**NotEqual算子计算核心流程 (not_equal_compute)**

`not_equal_compute` 是执行具体比较计算的函数，其流程如下：

1.  **获取输入信息**：获取输入张量 `input_x` 的数据类型 `dtype_x` 和形状 `shape_x`, `shape_y`
2.  **形状广播**：调用 `shape_util.broadcast_shapes` 计算输入张量广播后的形状 `shape_broadcast`
3.  **数据类型判断与常量设置**：根据 `dtype_x` 是否为 `float32`，设置对应的极小值常量（`SCALAR_MIN_FP32` 或 `SCALAR_MIN_FP16`）和放大系数常量（`SCALAR_MUL_FP32`/`SCALAR_MUL2_FP32` 或 `SCALAR_MUL_FP16`）
4.  **数据类型转换**：若输入数据类型为 `int8`, `uint8`, `int32`，将其转换为 `float16`
5.  **广播输入与常量**：将输入张量和常量广播至统一的 `shape_broadcast` 形状
6.  **近似不等比较**：
    -   计算输入张量的差值 `res_vsub`
    -   计算差值的绝对值 `res_vabs`
    -   将绝对差值限制在极小值 `tensor_min` 之内，得到 `res_min`
    -   对 `res_min` 进行乘法放大（次数根据数据类型决定）
7.  **结果转换**：将放大后的张量转换为 `int8` 类型作为比较结果输出

**NotEqual_compute 流程图如下：**
flowchart TD
    A[开始NotEqual计算] --> B[获取输入张量信息<br>dtype_x, shape_x, shape_y]
    B --> C[计算广播后形状<br>shape_broadcast]
    C --> D{数据类型判断}
    
    D -- "float32" --> E[设置FP32常量<br>SCALAR_MIN_FP32, SCALAR_MUL_FP32, SCALAR_MUL2_FP32]
    D -- "其他类型" --> F[设置FP16常量<br>SCALAR_MIN_FP16, SCALAR_MUL_FP16]
    
    E --> G[数据类型预处理]
    F --> G
    
    G --> H[广播输入张量<br>input_x, input_y至统一形状]
    H --> I[核心计算：误差容限比较]
    
    subgraph I [误差容限比较流程]
        I1[计算差值 res_vsub = vsub(x, y)] --> 
        I2[计算绝对值 res_vabs = vabs(res_vsub)] --> 
        I3[钳位操作 res_min = vmin(res_vabs, tensor_min)] --> 
        I4[首次放大 res_vmul = vmul(res_min, tensor_mul)]
        
        I4 --> I5{数据类型是否为float32?}
        I5 -- 是 --> I6[二次放大 res_vmul1 = vmul(res_vmul, tensor_mul)] --> 
        I7[三次放大 res_vmul2 = vmul(res_vmul1, tensor_mul1)] --> I8[转换结果 res = cast_to(res_vmul2, 'int8')]
        I5 -- 否 --> I9[二次放大 res_vmul1 = vmul(res_vmul, tensor_mul)] --> I10[转换结果 res = cast_to(res_vmul1, 'int8')]
    end
    
    I8 --> J[返回结果张量res]
    I10 --> J
    J --> K[结束]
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
| x | 输入 | float16, float32, int32, int8, uint8, bool | ND | all | 输入张量x |
| y | 输入 | float16, float32, int32, int8, uint8, bool | ND | all | 输入张量y |
| output | 输出 | int8 | ND | all | 比较结果，1表示不相等，0表示相等 |

#### 2.3.2 Ascend C算子相关约束
- **支持硬件**：Atlas A2训练系列产品
- **计算模式**：支持NE（not-equal）比较模式，逐元素比较两个tensor的大小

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
2.  数据类型处理：对于整数类型和布尔类型，直接进行比较；对于浮点类型，使用Ascend C提供的比较指令
3.  核心计算调用`CompareScalar`API，使用`CMPMODE::NE`（不等于）模式进行逐元素比较
4.  输出结果为int8类型，其中1表示不相等，0表示相等

**3.2.2.2 AscendC实现流程图**
flowchart TD
    A[开始: NotEqual算子调用] --> B{Host侧: 准备与调度}
    B --> C[设备初始化与内存分配]
    C --> D[数据切分与多核任务分配]
    D --> E[内核调用符启动核函数]
    
    E --> F[Device侧: 核函数执行]
    F --> G[Init: 内存初始化]
    G --> H[Process: 核心处理流程]
    
    H --> I[循环处理每个数据块]
    I --> J{CopyIn任务}
    J --> K[从Global Memory搬入输入张量x, y]
    K --> L[数据放入VECIN队列]
    
    L --> M{Compute任务}
    M --> N[从VECIN队列取出x, y]
    N --> O[调用Compare API，模式为CMPMODE::NE]
    O --> P[结果放入VECOUT队列]
    
    P --> Q{CopyOut任务}
    Q --> R[从VECOUT队列取出结果]
    R --> S[结果搬出至Global Memory]
    
    S --> T{所有数据块处理完毕?}
    T -- 否 --> I
    T -- 是 --> U[核函数执行完成]
    
    U --> V[Host侧: 回收资源]
    V --> W[结果返回上层框架]
    W --> X[结束]

**3.2.2.3 AscendC实现与TBE实现的差异点及原因**
1.  **比较方式不同**：TBE使用基于误差容限的近似比较方法（差值绝对值与极小值比较），而Ascend C直接使用硬件指令`CompareScalar`的NE模式进行精确比较
2.  **数据类型处理**：TBE需要将非float32类型转换为float32以确保精度，而Ascend C的`CompareScalar`支持half/float原生比较
3.  **输出格式**：TBE输出需要经过复杂的放大和转换流程，Ascend C直接输出比较结果
4.  **性能优化**：Ascend C利用AI Core的向量计算单元，通过SIMD架构单指令多数据操作，提高比较效率

### 3.3 支持硬件
Atlas A2训练系列产品

### 3.4 算子约束限制
- **支持数据类型**：输入支持half/float（所有比较模式），int32_t（仅支持EQ模式）
- **输出类型**：输出为uint8_t类型，比较结果按比特位表示
- **地址对齐**：操作数地址需要32字节对齐
- **广播支持**：不支持自动广播，需要调用方确保输入张量形状一致

## 4 特性交叉分析
无

## 5 可维可测分析

### 5.1 精度标准
- **int8/uint8/int32/bool**：无精度误差（精确比较）
- **float16**：1e-3（考虑浮点数精度限制）
- **float32**：1e-4（考虑浮点数精度限制）

### 5.2 兼容性分析
- 与TBE版本的NotEqual算子功能保持一致，但实现方式更贴近硬件，效率更高
- 支持昇腾AI处理器全系列产品，具有良好的硬件兼容性