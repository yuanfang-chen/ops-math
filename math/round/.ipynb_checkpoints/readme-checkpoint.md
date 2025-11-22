## 1. 需求背景（Required）

### 1.1 需求来源

- **来源活动**：2025昇腾CANN训练营第二期（算子开发方向）。
- **任务编号**：Task ID 27。
- **任务目标**：响应昇腾算子众智计划，丰富Ascend C算子库生态。本任务要求基于Ascend C编程语言重构Round算子，以替换原有的TBE（DSL/Python）实现，旨在提升算子在Atlas A2系列处理器上的执行性能与维护性。

### 1.2 背景介绍

当前的Round算子通常基于TBE DSL（Tensor Boost Engine Domain Specific Language）开发。为了进一步挖掘硬件算力，提升算子在复杂场景下的调度效率，本项目计划在昇腾NPU（Atlas A2训练系列产品）上，使用Ascend C（C++ Native Programming）编程范式重新实现该算子。

**核心目标**：

1. **功能对齐**：实现与原有TBE算子完全一致的数学功能，支持float16、float32、bfloat16数据类型。
2. **性能提升**：利用Ascend C对Tiling（切分）和Kernel（核函数）的精细控制，确保在全核运行场景下，性能不低于原有TBE实现的95%，并力争持平或超越。
3. **架构演进**：适应CANN架构从DSL向Ascend C原生开发的演进趋势。

### 1.3 Round算子（TBE）实现路径和相关API路径

- TBE算子参考实现路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/round.py

- 算子原型定义路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/math_ops.h

- 算子信息库路径：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

### 1.4 Round算子现状分析

通过对现有TBE版本Round算子的源码及行为分析，其核心特征如下：

1. **输入输出支持**：
   - 支持 `float16`, `float32`, `bfloat16` 三种浮点格式。
   - 任务书明确：`int64`, `double` 暂不支持。
2. **广播支持**：
   - Round为一元Element-wise（逐元素）算子。
   - 输入 `x` 与输出 `y` 的 Shape 严格一致，不涉及多输入广播（Broadcast）场景。
3. **计算逻辑**：
   - 数学表达式：$y = \text{round}(x)$。
   - **舍入规则**：采用 **"Round Half to Even"**（银行家舍入法）。即：
     - 小数部分 $< 0.5$：舍去。
     - 小数部分 $> 0.5$：进位。
     - 小数部分 $= 0.5$：向最近的偶数舍入（例如 $1.5 \to 2$, $2.5 \to 2$）。
   - TBE实现通常调用 `vround` 或相关Vector指令实现。

**Round算子TBE版本的逻辑抽象流程图：**

![img](http://www.kdocs.cn/api/v3/office/copy/MC9IV0plbGwzTVN1ejRUTDF4blJyQ2p4b3dNclRDK3BuVkJNOGVEZWdNODYra21yNG9IcmRkK2dLcjJabFBmSU1oRnNnU1ZQUThFekVuM2k1b3c3RTI4QmRNckRCVG45K0VxOUR4dnRiSytaZGlaL29MUmdpY051eURXYWFLRW5IUnBzVzdxQnpRQzdPbXVlNUkxdU1UYjdvRU5wY2hVV1NpZ09lSFdNK3lsY0t5SXJmb2dQUVo4WWRrQzlXTXNPSEdsbys4WE1ueFI1UzlTa2N0WTZ4bzNzeTc2a3MyaWZXWlRQN2NJYmFaaU9aQUlLVzZveENPOWl4ZEJTMGd2eEVxUk5tVmhYeTI4PQ==/attach/object/2K3JT4BDABAD6?)

## 2. 需求分析

### 2.1 外部组件依赖

本设计不涉及第三方库（如OpenCV, Protobuf等）的依赖，完全基于CANN提供的Ascend C基础库（`kernel_operator.h` 等）进行开发。

### 2.2 内部适配模块

- **Aclnn接口适配**：需提供适配层的胶水代码，支持上层应用通过 `aclnnRound` 接口直接调用。
- **图模式适配**：支持在Graph模式下通过算子原型推导并执行。

## 3. 需求模块设计

### 3.1 算子原型

**原型定义**

| **参数名** | **类别** | **数据类型 (dtype)**       | **数据格式 (format)** | **Shape** | **描述**         |
| ---------- | -------- | -------------------------- | --------------------- | --------- | ---------------- |
| **x**      | 输入     | float16, float32, bfloat16 | ND                    | All       | 待处理的输入张量 |
| **y**      | 输出     | float16, float32, bfloat16 | ND                    | 同输入    | 舍入后的整数结果 |

**相关约束**

- **硬件平台**：Atlas A2 训练系列产品（Ascend 910B）。
- **数据一致性**：输出Shape必须与输入Shape完全一致。

### 3.2 需求详细设计

#### 3.2.1 使能方式

| **上层框架**     | **涉及勾选** | **说明**                          |
| ---------------- | ------------ | --------------------------------- |
| TF训练/推理      |              |                                   |
| Pytorch训练/推理 |              |                                   |
| **ATC推理**      | **√**        | 支持通过ATC工具进行模型转换       |
| **Aclnn直调**    | **√**        | 支持单算子API调用，便于测试与集成 |
| OPAT调优         |              |                                   |
| SGAT子图切分     |              |                                   |

#### 3.2.2 Host侧设计 (Tiling与调度)

Host侧主要负责计算任务的切分策略（Tiling），并将计算参数传递给Device侧。

1. 数据扁平化处理 (Flattening)：

由于Round是Element-wise操作，且输入输出一一对应，计算过程不依赖数据的空间结构（如H, W, C）。因此，在Host侧可直接将高维Tensor视为一维连续向量处理。

- 输入：`TotalLength`（总元素个数）。
- 优势：简化坐标计算，统一处理逻辑。

1. **分核策略 (Block Tiling)**：
   - **满核利用**：优先使用设备上的所有可用AI Core（`BlockDim`）。
   - **均分逻辑**：
     - 计算平均每核处理的数据量：`AvgBlockSize = TotalLength / CoreNum`。
     - 计算余数：`Remainder = TotalLength % CoreNum`。
   - **前缀分配策略**：
     - 前 `Remainder` 个核，每核处理 `AvgBlockSize + 1` 个数据。
     - 剩余核，每核处理 `AvgBlockSize` 个数据。
     - 计算每个核的全局偏移量 `GlobalOffset`，确保数据不重不漏。
2. 核心切分策略 (UB Tiling)：

由于AI Core的Unified Buffer (UB) 容量有限（通常为192KB或256KB），无法一次性加载所有数据。需将单核任务进一步切分为多个小块（Tile）分批处理。

- **双缓冲 (Double Buffer)**：
  - 设置 `BUFFER_NUM = 2`。
  - 将UB分为两组Ping-Pong Buffer，允许在TQueue队列中实现“上一块计算”与“下一块搬运”的并行执行，掩盖Memory I/O延迟。
- **Tile大小计算**：
  - `ElementSize`：数据类型字节数（fp32=4, fp16/bf16=2）。
  - `MaxNumInUB`：UB总容量 / `ElementSize`。
  - `TileLength`：`(MaxNumInUB / BUFFER_NUM)`。
  - **32字节对齐**：为满足DMA搬运效率，`TileLength` 对应的字节数建议向下对齐到32字节的倍数。
- **切分结果**：
  - `TileNum`：当前核需要循环处理的次数。
  - `LastTileLength`：最后一次循环处理的数据量。

1. **Tiling结构体设计**：

```
struct RoundTilingData {
    uint32_t totalLength;    // 该核处理的总长度
    uint32_t tileNum;        // 循环次数
    uint32_t tileLength;     // 标准Tile长度
    uint32_t lastTileLength; // 尾块长度
    uint32_t globalOffset;   // 该核在Global Memory的起始偏移
    // ... 预留字段
};
```

1. **Tiling Key规划**：
   - Round算子逻辑单一，无特殊分支（如TransData或Broadcast分支），因此统一使用 `tilingKey = 0`。
   - **异常拦截**：在Host侧校验输入Dtype，若遇到不支持的类型（如int64），直接返回错误。

#### 3.2.3 Kernel侧设计 (核函数实现)

Kernel侧基于Vector编程范式，采用 **SPMD (Single Program Multiple Data)** 模型。

1. 总体流程：

采用标准的 CopyIn -> Compute -> CopyOut 三段式流水线。

1. **初始化 (Init)**：
   - 解析 Host 传入的 `RoundTilingData`。
   - 根据 `globalOffset` 设置 `xGm` (Global Memory 输入) 和 `yGm` (Global Memory 输出) 的起始地址。
   - 初始化 `TPipe`，分配 `inQueueX` 和 `outQueueY` 的内存块（大小为 `TileLength * sizeof(T)`）。
2. 处理循环 (Process)：

循环 tileNum 次，对每个Tile执行以下操作：

- **CopyIn (搬入)**：
  - 从 `inQueueX` 申请一块空闲 LocalTensor。
  - 使用 `DataCopy` 指令，将 `xGm` 中的数据搬运到 LocalTensor。
  - 将 LocalTensor 放入 `inQueueX` 队列。
  - **注：开启双缓冲后，该步骤可与Compute并行。**
- **Compute (计算)**：
  - 从 `inQueueX` 取出填充好的 LocalTensor (`xLocal`)。
  - 从 `outQueueY` 申请一块空闲 LocalTensor (`yLocal`)。
  - **核心计算**：调用 `AscendC::Round(yLocal, xLocal, length)` 接口。
    - **针对 bfloat16**：若硬件指令集原生支持 bf16 Round，直接调用。若不支持，需先 Cast 为 float32 -> Round -> Cast 回 bf16。鉴于Atlas A2架构，通常具备较好的bf16支持，优先尝试原生指令。
  - 将 `yLocal` 放入 `outQueueY` 队列。
  - 释放 `xLocal`。
- **CopyOut (搬出)**：
  - 从 `outQueueY` 取出计算好的 LocalTensor。
  - 使用 `DataCopy` 指令，将数据搬运回 `yGm`。
  - 释放 LocalTensor。

1. **Kernel执行流图**：

![img](http://www.kdocs.cn/api/v3/office/copy/MC9IV0plbGwzTVN1ejRUTDF4blJyQ2p4b3dNclRDK3BuVkJNOGVEZWdNODYra21yNG9IcmRkK2dLcjJabFBmSU1oRnNnU1ZQUThFekVuM2k1b3c3RTI4QmRNckRCVG45K0VxOUR4dnRiSytaZGlaL29MUmdpY051eURXYWFLRW5IUnBzVzdxQnpRQzdPbXVlNUkxdU1UYjdvRU5wY2hVV1NpZ09lSFdNK3lsY0t5SXJmb2dQUVo4WWRrQzlXTXNPSEdsbys4WE1ueFI1UzlTa2N0WTZ4bzNzeTc2a3MyaWZXWlRQN2NJYmFaaU9aQUlLVzZveENPOWl4ZEJTMGd2eEVxUk5tVmhYeTI4PQ==/attach/object/PNEZZ4BDACAFS?)

### 3.3 支持硬件

| **支持的芯片版本**        | **涉及勾选** | **说明**                            |
| ------------------------- | ------------ | ----------------------------------- |
| 香橙派OrangePi AIpro      |              |                                     |
| Atlas 200I/500 A2推理产品 |              |                                     |
| **Atlas 800I/T A2**       | **√**        | **Atlas A2 训练系列 (Ascend 910B)** |

### 3.4 算子约束限制

- **广播限制**：本次任务明确指出暂不支持广播，输入输出Shape必须严格匹配。
- **数据类型**：暂不支持 `int64`, `double`。若输入为这些类型，需在Host侧拦截或转由AI CPU处理（本任务仅关注AI Core实现）。
- **内存限制**：输入数据量过大超过Global Memory限制时无法处理（通常由框架层切分，算子层假设数据已在GM中）。

### 3.5 特性交叉分析

- **混合精度**：虽然支持多种类型，但Round是一元算子，不存在Input1为fp16、Input2为fp32的混合场景。
- **非连续Tensor**：本设计基于连续内存模型。若支持非连续Tensor，需在Host侧进行额外的Stride计算（本任务暂按连续Tensor设计）。

### 3.6 可维可测分析

#### 3.6.1 精度标准 (Accuracy)

- **基准**：与PyTorch的 `torch.round` 或原有TBE算子输出进行对比。
- **误差阈值**：
  - `float32`: 绝对误差 < 1e-4
  - `float16` / `bfloat16`: 绝对误差 < 1e-3
- **边界测试点**：
  - 正负数：`1.2`, `-1.2`
  - 中间值（.5）：`0.5` (应为0), `1.5` (应为2), `2.5` (应为2), `-1.5` (应为-2)。**这是验收的关键点**。
  - 极大极小值、0、NaN、Inf。

#### 3.6.2 性能标准 (Performance)

- **对比对象**：CANN原有内置的TBE算子。
- **达标要求**：
  - **单核性能**：不低于TBE算子。
  - **多核性能**：在使用所有核进行计算时，性能需不低于原有TBE算子的 **95%**。
- **测试方法**：使用 `msprof` 工具采集算子执行时间，计算 `Throughput` (Element/us)。

### 3.7 兼容性分析

- 本算子为新开发算子（或替换现有实现），在保持API接口（原型）不变的前提下，对上层应用透明，不破坏现有兼容性。
- 针对Atlas A2特定指令优化，可能无法直接在旧版Atlas 200DK上运行（需重新编译或适配）。