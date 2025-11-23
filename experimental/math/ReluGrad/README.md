# 1. 需求背景（Required）

## 1.1 需求来源

- **来源活动**：2025昇腾CANN训练营第二期（算子开发方向）。
- **任务编号**：Task ID 15。
- **任务目标**：响应昇腾算子众智计划，丰富Ascend C算子库生态。本任务要求基于Ascend C编程语言重构Round算子，以替换原有的TBE（DSL/Python）实现，旨在提升算子在Atlas A2系列处理器上的执行性能与维护性。

## 1.2 背景介绍

当前的ReluGrad算子通常基于TBE DSL（Tensor Boost Engine Domain Specific Language）开发。为了进一步挖掘硬件算力，提升算子在复杂场景下的调度效率，本项目计划在昇腾NPU（Atlas A2训练系列产品）上，使用Ascend C（C++ Native Programming）编程范式重新实现该算子。

### 1.2.1 ReluGrad算子实现优化
（TBE）实现路径和相关API路径

- TBE算子参考实现路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/relu_grad.py

- 算子原型定义路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/math_ops.h

- 算子信息库路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 ReluGrad算子现状分析

#### 1.2.2.1 TBE算子支持的数据类型和数据格式
| **参数名** | **名称** | **类别** | **数据类型 (dtype)**       | **数据格式 (format)** | **Shape** | **描述**         |
| ---------- | -------- | -------- | -------------------------- | --------------------- | --------- | ---------------- |
| **input0**      | gradients   | 输入     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | All       | 上游的梯度张量 |
| **input1**      | features   | 输入     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | All       | Relu的前向特征值 |
| **output0**      | backprops  | 输出     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | 同输入    | 反向传播结果 |
#### 1.2.2.2 TBE算子实现描述
$$ReLUGrad(grad,x) = grad⋅1 \, (x>0)$$
ReLU反向算子用来计算该激活函数的梯度：当输入特征（features）大于零时，输出为上游梯度（gradients）；反之，当输入特征小于等于零时，则输出零。
TBE的实现逻辑主要包括五个核心模块和三个核心函数：
- 参数检查模块：负责检查输入参数的合法性，包括数据类型、形状匹配等
- 类型转换模块：处理特殊数据类型（如 int8、uint8、bfloat16）的转换逻辑
- 广播处理模块：实现输入梯度和输入特征的形状广播，确保两者形状一致
- 梯度计算模块：核心计算模块，实现 ReLU 梯度的计算逻辑
- 调度与构建模块：负责 TVM 计算图的调度和算子构建
![image.png](https://raw.gitcode.com/user-images/assets/8189749/9bbb930f-4f77-42a8-bf13-df0155c83cda/image.png 'image.png')
1. relu_grad函数：算子入口函数，负责参数检查、输入处理和算子构建
2. relu_grad_compute函数：核心计算函数，根据不同数据类型实现ReLU梯度的计算逻辑
3. calculate_one_or_zero函数：辅助函数，生成与输入特征对应的掩码张量
#### 1.2.2.3 TBE算子实现流程图
```mermaid
graph TD
    A([开始 relu_grad 接口]) --> B[参数校验<br>检查 input_gradients 与 input_features dtype<br>是否一致且在支持列表]

    B --> C[classify 输入<br>ELEWISE_WITH_BROADCAST 模式<br>拆成多组  g x]

    C --> D[遍历每组 g x]
    D --> E[创建 TVM placeholder<br>tensor_g  tensor_x]

    E --> F[调用 relu_grad_compute]

    %% compute 内部
    F --> G{需要类型转换?}
    G -->|int8 uint8| G1[cast_to float16<br>trans_type=float16]
    G -->|bfloat16| G2[cast_to float32<br>trans_type=float32]
    G -->|其他| G3[保持原 dtype<br>trans_type=原类型]

    G1 --> H[broadcast 对齐形状]
    G2 --> H
    G3 --> H

    H --> I{after V200 且 dtype 在 float16 float32}
    I -->|是| J1[vcmp  input_features  0  le  bit<br>vsel  0  input_gradients]
    I -->|否| K{dtype 为 int64?}

    K -->|是| J2[vcmp  input_features  0  le  bool<br>cast_to bool<br>vsel  0  input_gradients]
    K -->|否| L[调用 calculate_one_or_zero<br>生成 0 1 掩码]

    L --> M[vmul  input_gradients  掩码]

    J1 --> N{需要 cast 回?}
    J2 --> N
    M --> N

    N -->|原 int8 uint8| O1[cast_to 原类型  f1628IntegerFlag]
    N -->|原 bfloat16| O2[round 转回 bfloat16]
    N -->|其他| O3[保持]

    O1 --> P[返回结果 Tensor]
    O2 --> P
    O3 --> P

    P --> Q[tbe.auto_schedule]
    Q --> R[tbe.build 生成调度与二进制]
    R --> S([结束 得到 backprops])
```
# 2. 需求分析

## 2.1 外部组件依赖

本设计不涉及第三方库（如OpenCV, Protobuf等）的依赖，完全基于CANN提供的Ascend C基础库（`kernel_operator.h` 等）进行开发。

## 2.2 内部适配模块

- **Aclnn接口适配**：需提供适配层的胶水代码，支持上层应用通过 `aclnnRound` 接口直接调用。
- **图模式适配**：支持在Graph模式下通过算子原型推导并执行。

## 2.3 需求模块设计

### 2.3.1 AscendC算子原型
| **参数名** | **名称** | **类别** | **数据类型 (dtype)**       | **数据格式 (format)** | **Shape** | **描述**         |
| ---------- | -------- | -------- | -------------------------- | --------------------- | --------- | ---------------- |
| **input0**      | gradients   | 输入     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | All       | 上游的梯度张量 |
| **input1**      | features   | 输入     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | All       | Relu的前向特征值 |
| **output0**      | backprops  | 输出     | float16,float,int32,int8,uint8,bfloat16,int64 | ND                    | 同输入    | 反向传播结果 |
### 2.3.2 AscendC算子相关约束

# 3. 需求详细设计

## 3.1 使能方式
| **上层框架**     | **涉及勾选** | **说明**                          |
| ---------------- | ------------ | --------------------------------- |
| TF训练/推理      |              |                                   |
| Pytorch训练/推理 |              |                                   |
| **ATC推理**      | **√**        | 支持通过ATC工具进行模型转换       |
| **Aclnn直调**    | **√**        | 支持单算子API调用，便于测试与集成 |
| OPAT调优         |              |                                   |
| SGAT子图切分     |              |                                   |
## 3.2 需求总体设计

### 3.2.1 host侧设计
Host侧主要负责计算任务的切分策略（Tiling），并将计算参数传递给Device侧。根据输入形状计算线程布局，每个线程块处理16x16或32x32的子张量切片。

### 3.2.2 kernel侧设计
#### 3.2.2.1 kernel侧实现描述
Kernel侧基于Vector编程范式，采用 **SPMD (Single Program Multiple Data)** 模型，通过标准的 CopyIn -> Compute -> CopyOut 三段式流水线。
宿主端负责资源管理、数据传输并启动核函数，核函数通过向量指令（vcmp/vsel/vmul）实现高效并行；每个线程从 Global Memory 加载 tile 数据到 Shared Memory，根据不同数据类型确定计算路径：
1. float16/float32(v200+平台) 这里走优化路径：vcmp+vsel，通过向量比较input_feat 是否大于零生成掩码，根据掩码选择**0**或 input_grad
2. int64 这里走专用路径：vcmp+cast+vsel，生成关于比较结果的bool类型掩码并通过**cast**格式化为标准bool张量，然后根据True和False选择对应结果
3. int32/uint8等走通过路径：掩码生成+vmul，通过调用calculate_one_or_zero生成掩码，多次vmul得到0/1掩码，然后梯度与掩码相乘拿到结果
#### 3.2.2.2 AscendC实现流程图
```mermaid
graph TD
    A0([Host 输入 gradients  features]) --> A1{参数检查}
    A1 -->|类型一致  形状合法  地址有效| A2[申请 Device 内存<br>创建 Stream]
    A2 --> A3[H2D 拷贝]
    A3 --> A4[Host 端类型转换<br>int8 uint8→float16<br>bfloat16→float32]
    A4 --> A5[调用 aclLaunchKernel]
    
    subgraph Device 核函数
        B0([GlobalTensor 加载]) --> B1[LocalTensor 预取]
        B1 --> B2{数据类型?}
        B2 -->|float16 float32| B3[VecMaskGen le 0<br>VecSel 0 grad]
        B2 -->|int64| B4[VecMaskGen le 0 bool<br>VecSel 0 grad]
        B2 -->|其余| B5[VecMin+VecMax 生成掩码<br>VecMul grad mask]
        B3 --> B6[Local→Global 写回]
        B4 --> B6
        B5 --> B6
        B6 --> B7([输出 backprop])
    end
    
    A5 --> B0
    B7 --> A6[Device→Host 拷贝]
    A6 --> A7[类型还原]
    A7 --> A8([Host 得到 backprops])
```
#### 3.2.2.3 AscendC关键差异
- AscendC 需手动管理内存（aclrtMalloc/aclrtFree）和 线程布局（Grid/Block 计算），TBE 由框架自动调度。
- AscendC 直接使用硬件指令（vcmp/vsel），TBE 基于 TVM 生成计算图。
- AscendC 支持更细粒度的优化（如 Shared Memory 配置、指令重排），适合高性能场景。
## 3.3 支持硬件
### 产品支持情况

| 产品                                                                | 是否支持 |
|:----------------------------------------------------------------- |:----:|
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √    |

## 3.4 算子约束限制
- **广播限制**：本次任务明确指出暂不支持广播，输入输出Shape必须严格匹配。
- **内存限制**：输入数据量过大超过Global Memory限制时无法处理（通常由框架层切分，算子层假设数据已在GM中）。

# 4. 特性交叉分析
暂不涉及

# 5. 可维可测分析
## 5.1 精度标准/性能标准
精度不低于TBE，性能不低于TBE
## 5.2 兼容性分析
新算子，不涉及兼容性分析

