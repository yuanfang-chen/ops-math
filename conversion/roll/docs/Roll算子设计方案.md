# 1 需求背景（required）

## 1.1 需求来源

基于内置 TBE Roll 算子，完成 Ascend C 版本重写，并满足功能、精度和性能验收要求。

## 1.2 背景介绍

### 1.2.1 Roll算子实现优化

基于 Roll 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化。

### 1.2.2 Roll算子（TBE）实现路径和相关API路径

Roll 算子内置 TBE 参考实现路径如下：

- `/usr/local/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/roll.py`
- `/usr/local/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/roll_apt.py`
- `/usr/local/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_math/dynamic/roll_apt.py`

Roll 算子当前仓库中的接口和实现路径如下：

- `conversion/roll/op_api`
- `conversion/roll/op_host`
- `conversion/roll/op_kernel`
- `conversion/roll/op_graph`

### 1.2.3 Roll算子现状分析

通过对 Roll 算子 TBE 版本和当前仓库 Ascend C 版本的功能分析，当前支持的能力如下：

① `x` 和 `y` 当前支持 `float16`、`float32`、`bfloat16`、`int8`、`uint8`、`int32`、`uint32`、`int64`、`bool` 九种类型输入输出。  
② 算子不涉及广播，输出 shape 与输入 shape 保持一致。  
③ `shifts` 和 `dims` 支持多轴输入；当 `dims` 为空时，按 flatten 后的一维张量进行 roll。  
④ 当前 Ascend C 版本采用 `op_api + op_host + op_kernel` 分层实现，其中 `op_api` 负责参数校验、连续化和路径选择，`op_host` 负责 tiling，`op_kernel` 负责实际搬运计算。  
⑤ 多轴 roll 当前通过逐轴执行实现；单轴场景直接下沉到底层 Roll kernel，多轴场景由接口层组合调度。

Roll 算子 TBE 版本的整体流程图如下图所示：

```mermaid
flowchart TD
    A[输入 x / shifts / dims]
    B[参数检查与合法性校验]
    C[dims / shifts 归一化]
    D[按目标轴选择单轴或多轴处理路径]
    E[调用底层 Roll 实现]
    F[输出结果 y]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

Roll 算子 Ascend C 版本的整体流程如下：

1. `op_api` 完成参数检查、`dims/shifts` 归一化、非连续输入连续化以及路径选择。
2. `op_host` 完成 `MergeAxes`、`RemoveShapeOne`、切核、切 UB 和 `tilingKey` 规划。
3. `op_kernel` 根据 `tilingKey` 执行块搬运或非对齐搬运逻辑，输出结果。

## 2 需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 算子原型

#### 2.3.2 原型设计

| 名称 | 类别 | dtype | format | shape | 介绍 |
|---|---|---|---|---|---|
| `x` | 输入 | `fp16/fp32/bf16/int8/uint8/int32/uint32/int64/bool` | `ND` | all | 输入 |
| `shifts` | 属性 | `int64[]` | - | `size=1` 或与 `dims` 等长 | 位移数组 |
| `dims` | 属性 | `int64[]` | - | `size=0..8` | 维度数组 |
| `y` | 输出 | 同输入 | `ND` | 同输入 | 输出 |

#### 2.3.3 相关约束

Atlas A2 训练系列产品 / Atlas 800I A2 推理产品当前支持 `float16`、`float32`、`bfloat16`、`int8`、`uint8`、`int32`、`uint32`、`int64`、`bool`；数据格式仅支持 `ND`；不支持广播。

## 3 需求详细设计

### 3.1 使能方式

| 上层框架 | 涉及的框架勾选 |
|---|---|
| TF训练/推理 |  |
| Pytorch训练/推理 |  |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 |  |
| SGAT子图切分 |  |

### 3.2 需求总体设计

#### 3.2.1 host侧设计

**tiling策略：**  
Roll 不涉及广播，host 侧核心任务不是广播形状推导，而是基于输入 shape、stride、`dims/shifts` 规划最优搬运方式。  
在 host 侧首先完成以下预处理：

- 对 `dims` 做 wrap，统一到 `[0, dim-1]`
- 对 `shifts` 按对应轴长度取模归一化
- 对连续 `shift=0` 的轴执行 `MergeAxes`
- 对 `shape=1` 的轴执行 `RemoveShapeOne`
- 计算规约后 shape 的 stride

在此基础上，host 侧根据切分轴位置和是否对齐，规划不同 `tilingKey`，并将 `shapes`、`strides`、`shifts`、`perCoreElements`、`lastCoreElements`、`maxElements` 等参数传递到 kernel 侧。

**任务均分：**  
coreNum 根据输入数据总量、切分轴大小和 UB 可容纳元素数动态调整，优先使用满核，确保每个核心处理的数据块尽量均匀。

**批量搬运：**  
对于 `dim=0` 或可以规约成整块 slab 的场景，优先采用整块搬运；对于切到 H/W 的场景，利用 `perCoreElements`、`lastCoreElements` 和 `MoveParam` 组织成少量批次搬运，减少逐元素索引更新开销。

**分核策略**

- 优先使用满核的原则。
- 如果核间能均分，可视作无大小核区分，大核和小核处理的数据块一致。
- 如果核间不能均分，需要将余出的数据块分配到前几个核上。
- 对 `leading-axis shift only` 场景，优先使用 slab partition，减少核心从逻辑块中间起跑带来的额外索引和搬运开销。

**输入数据大小计算：**  
通过输入 shape 和 dtype 长度计算总元素数与总字节数；对单轴 roll，还需要额外计算目标轴长度、前缀长度和后缀长度，用于路径选择。

**UB内存大小和核心数量获取：**  
通过平台信息获取 UB 大小和可用核心数，再结合 `BUFFER_NUM`、对齐要求和 dtype 大小计算单核可处理元素数。

**数据分块和内存优化策略**

- 充分使用 UB 空间的原则。
- 需要考虑不同硬件的 UB 大小差异、double buffer 需求、kernel 内部临时变量和对齐开销。
- 对主路径优先保证单次搬运尽量大、搬运次数尽量少。
- 对小 shape 和非对齐场景，允许采用更小粒度切分，但仍需保证 `CopyIn/CopyOut` 和 `MoveParam` 的一致性。

**tilingkey规划策略**

当前 Roll 规划的关键 `tilingKey` 如下：

- `10000`：一维 SIMD 场景
- `20000`：UB 切分轴在 H 之前
- `30000`：UB 切到 H 且 W 位移对齐
- `30001`：UB 切到 H 但 W 位移不对齐
- `40000`：UB 直接切到 W
- `50000`：小尾轴且 W 有 shift
- `50001`：小尾轴且 W 无 shift
- `60000`：空 tensor

host 侧需要根据输入 shape、切分轴位置、对齐情况和 `shift` 分布选择对应分支；kernel 侧依据 `tilingKey` 走不同实现路径。

**数据检测：**

- 当 `dims` 非空时，`shifts.size()` 必须与 `dims.size()` 相等。
- 当 `dims` 为空时，`shifts.size()` 必须为 1。
- `dims` 取值必须在 `[-x.dim(), x.dim() - 1]` 范围内。
- `x` 最大支持 8 维。
- 空 tensor 直接返回。
- 0 维 tensor 仅允许 `dims.size()==0 && shifts.size()==1`。
- 非连续 tensor 在接口层先做 `Contiguous`。

#### 3.2.2 kernel侧设计

kernel 侧分为 `Init` 和 `Process` 两个阶段，其中 `Process` 包含数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）三个阶段。

kernel 侧设计要点如下：

- 对对齐场景，优先将 roll 规约为连续块搬运，减少标量索引更新。
- 对 `leading-axis shift only` 场景，优先采用 slab block move 快路径。
- 对切到 H 且 W 对齐的场景，优先组织 2 段或 4 段块搬运。
- 对 W 非对齐和小尾轴场景，退化到更细粒度搬运逻辑。
- `bool` 和部分 byte 类型在接口层已经完成 reinterpret 或路径规约，kernel 侧按最终 dtype 执行实际搬运。

Ascend C 的 Roll 算子流程如下：

1. `Init` 读取 host 下发的 tiling 数据。
2. `CopyIn` 根据当前 core 的起始偏移和处理长度从 GM 搬运数据。
3. `Compute` 计算输入下标到输出下标的映射，或直接复用预规划的搬运参数。
4. `CopyOut` 将结果写回输出 GM。

### 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
|---|---|
| 香橙派OrangePi AIpro |  |
| Atlas 200I/500 A2推理产品 |  |
| Atlas 800I/T A2 | √ |

## 3.4 算子约束限制

- 数据格式仅支持 `ND`。
- 不支持广播。
- 输入和输出 shape 必须一致。
- `dims` 非空时，`shifts` 和 `dims` 必须等长。
- `dims` 为空时，只允许单个 `shift`，语义为 flatten roll。
- 最大支持 8 维。
- 支持空 tensor 和 0 维 tensor。
- 多轴场景当前通过逐轴执行完成，因此整体性能与单轴 kernel 性能强相关。

## 4 特性交叉分析

## 5 可维可测分析

- 可维：当前设计已经覆盖 `0..8` 维输入、`dims.size()=0..8`、API 全部 9 种 dtype、空 tensor、0 维 tensor、非连续 tensor、多轴和负轴场景。
- 可测：正确性可通过 builtin 与 custom 逐 case 对拍完成；性能采用 builtin TBE 与 custom Ascend C 的 case by case exact replay 方式评估。
- 可优化：host 侧可调优 `tilingKey` 和切核策略，kernel 侧可调优块搬运与非对齐搬运路径，接口层可调优不同 dtype/shape 的路径选择。

### 5.1 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
|---|---|---|
| 精度标准 | 不低于 TBE 版本 | `Roll算子开发任务.docx` |
| 性能标准 | 所有核参与计算场景下性能不低于 TBE 版本的 95%，整体目标与 TBE 持平 | `Roll算子开发任务.docx` |

### 5.2 兼容性分析

本次为 Roll 算子的 Ascend C 自定义实现增强，不改变 `aclnnRoll` 对外接口原型和语义；用户侧调用方式保持不变，兼容性风险主要集中在内部路径选择、tiling 分支和不同 dtype 的性能差异，不涉及接口级不兼容。
