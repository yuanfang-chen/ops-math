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
#### 1.2.2.3 TBE算子实现流程图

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
Host侧主要负责计算任务的切分策略（Tiling），并将计算参数传递给Device侧。

### 3.2.2 kernel侧设计
#### 3.2.2.1 kernel侧实现描述
Kernel侧基于Vector编程范式，采用 **SPMD (Single Program Multiple Data)** 模型，通过标准的 CopyIn -> Compute -> CopyOut 三段式流水线。

#### 3.2.2.2 AscendC实现流程图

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

