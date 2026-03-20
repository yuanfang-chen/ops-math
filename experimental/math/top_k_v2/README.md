# TopKV2 算子设计方案

## 1. 需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 TopKV2 算子实现优化

基于 TopKV2 算子历史 TBE 版本使用 Ascend C 编程语言进行优化。

**TopKV2 算子（TBE）实现路径和相关 API 路径：**

- TopKV2 算子实现路径为：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl`
- TopKV2 算子实现中的 API 路径：`/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl`

#### 1.2.2 TopKV2 算子现状分析

通过对 TopKV2 算子 TBE 版本的功能分析，当前支持的能力如下：

1. 输入张量 x 支持 float16、float32、bfloat16 三种格式的输入，k 参数支持 int32 格式的输入。
2. TopKV2 算子支持在指定维度上获取前 k 个最大或最小值及其索引。
3. 支持通过 largest 属性控制返回最大值还是最小值，largest=True 返回最大值，largest=False 返回最小值。
4. 支持通过 sorted 属性控制输出结果是否按值排序。
5. 支持通过 dim 属性指定计算的维度，默认为最后一个维度（-1）。
6. 支持动态形状和动态 rank 输入。

**TopKV2 算子 TBE 版本的整体流程图如下图所示：**

```mermaid
flowchart TD
    A[开始 TopKV2 算子] --> B[参数检查与验证]

    subgraph B [参数检查阶段]
        B1[检查输入输出参数] --> B2[验证数据类型<br>float16/float32/bfloat16]
        B2 --> B3[检查k参数类型<br>int32]
    end

    B --> C[计算模式分类]
    C --> D[OpPatternMode.SORT模式]

    D --> E[TVM计算图构建]

    subgraph E [核心计算流程]
        E1[创建输入placeholder<br>data_input, k_input] --> E2{数据类型判断}
        E2 -- bfloat16 --> E3[转换为float32计算]
        E2 -- float16/float32 --> E4[直接使用原类型]

        E3 --> E5[确定排序方向<br>largest=True: descend<br>largest=False: ascend]
        E4 --> E5

        E5 --> E6[调用tbe.topk接口<br>获取values和indices]
        E6 --> E7{需要类型还原?}
        E7 -- 是/bfloat16 --> E8[转换回bfloat16]
        E7 -- 否 --> E9[保持当前类型]

        E8 --> E10[输出values和indices]
        E9 --> E10
    end

    E10 --> F[TopKV2计算完成]

```

## 2. 需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口调用。

### 2.3 需求模块设计

#### 2.3.1 算子原型

| 名称      | 类别  | dtype                | format | shape | 介绍                |
| --------- | ----- | -------------------- | :------: | :-----: | ------------------- |
| x         | 输入  | fp16/fp32/bf16       | ND     | all   | 输入张量            |
| k         | 输入  | int32                | ND     | 标量  | 要获取的前k个元素数量 |
| values    | 输出  | fp16/fp32/bf16       | ND     | 根据k确定 | 输出值张量        |
| indices   | 输出  | int32                | ND     | 根据k确定 | 输出索引张量      |
| sorted    | 属性  | bool                 | -     | - | 输出结果是否按值排序 |
| dim       | 属性  | int                  | -     | - | 指定计算的维度    |
| largest   | 属性  | bool                 | -     | - | true返回最大值，false返回最小值   |

**3) 相关约束**

Atlas A2 训练系列产品/Atlas 800I A2 推理产品支持 float16、float32、bfloat16。

## 3. 需求详细设计

### 3.1 使能方式

| 上层框架          | 涉及的框架勾选 |
| ----------------- | -------------- |
| TF 训练/推理      |                |
| Pytorch 训练/推理 |                |
| ATC 推理          | √              |
| Aclnn 直调        | √              |
| OPAT 调优         |                |
| SGAT 子图切分     |                |

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

**Tiling 策略：**

TopKV2 算子需要在指定维度上进行排序并获取前 k 个元素。在 host 侧需要获取输入张量 x 的 shape 大小、k 值以及 dim、largest 和 sorted 属性。

首先，通过函数实现输入的 shape 维度和 k、dim 参数的合法性验证，确保 看、dim 参数在有效范围内。再根据 TopK 规则，计算输出张量的 shape 大小。需要将 host 侧获取的输入形状、k 值、dim 属性、largest 属性、sorted 属性传到 kernel 侧。

- **任务均分**：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。
- **批量搬运**：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。

**1) 分核策略**

优先使用满核的原则。

- 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
- 如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算：通过 GetInputShape 和 GetDataTypeLength 函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

UB 内存大小和核心数量获取：通过平台信息获取 UB 内存大小和核心数量，并根据这些信息调整核心数量。

**2) 数据分块和内存优化策略**

充分使用 UB 空间的原则。

需要考虑不同硬件的 UB 大小不同、是否开启 double buffer、kernel 侧 API 实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

- UB 内存大小获取：通过 GetCoreMemSize 函数获取 UB 内存的大小，用于后续的数据切分计算。
- Tile 块计算：根据 UB 内存大小和预定义的 BLOCK_SIZE 及 BUFFER_NUM，计算出每个 Tile 块的数据数量。
- 数据切分：将输入数据按照计算出的 Tile 块大小进行切分，计算出每个 core 需要处理的数据块数量和最后一个 block 的剩余数据量。
- 设置切分参数：将计算出的切分参数（如每个 core 的数据量、Tile 块大小、k 值、dim 信息等）设置到 TopKV2TilingData 对象中。

**3) Tiling Key 规划策略**

需要 tilingkey 的情况：需要感知 host 侧信息对 kernel 侧走不同分支。

- tilingkey = 0：float16/32 数据类型，直接进行 TopK 计算
- tilingkey = 1：bfloat16 数据类型，需要先转换为 float32 进行计算

#### 3.2.2 Kernel 侧设计

进行 Init 和 Process 两个阶段，其中 Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. 由于支持 Ascend C 开发的硬件中 AscendC::TopK 支持 float16、float32 数据的输入，对于 bfloat16 数据需要先转换为 float32 进行计算，计算完成后再转换回 bfloat16。
2. 在 kernel 侧的 copyin 阶段完成数据的搬运，首先获取 host 侧存储的输入 shape、k 值、dim 属性、 largest 属性。
3. 在 compute 阶段，根据 largest 属性确定排序方向（降序或升序），调用 AscendC::TopK 进行计算，获取前 k 个值及其索引。
4. 如果 sorted 属性为 true，输出结果按值排序；如果 sorted 属性为 false，输出结果顺序不保证。

**Ascend C 的 TopKV2 算子流程图：**

```mermaid
flowchart TD
    A[开始 TopKV2 算子] --> B[Init阶段]

    subgraph B [Init阶段]
        B1[获取TilingData] --> B2[初始化输入输出Tensor]
        B2 --> B3[获取shape、k、dim、largest等参数]
    end

    B --> C[Process阶段]

    subgraph C [Process阶段]
        C1[CopyIn: 数据搬入] --> C2{数据类型判断}
        C2 -- bfloat16 --> C3[转换为float32]
        C2 -- float16/float32 --> C4[保持原类型]

        C3 --> C5[Compute: TopK计算]
        C4 --> C5

        subgraph C5 [Compute阶段]
            D1[根据largest确定排序方向] --> D2[调用TopK API]
            D2 --> D3[获取values和indices]
        end

        C5 --> C6{需要类型还原?}
        C6 -- 是/bfloat16 --> C7[转换回bfloat16]
        C6 -- 否 --> C8[保持当前类型]

        C7 --> C9[CopyOut: 数据搬出]
        C8 --> C9
    end

    C9 --> E[TopKV2计算完成]

```

**Ascend C 实现流程图与 TBE 流程图存在的差异点和原因：**

1. TBE 版本使用 tbe.topk 接口，Ascend C 版本需要使用 Ascend C 的 TopK API，两者在接口调用上存在差异，但核心计算逻辑一致。
2. TBE 版本在计算图构建阶段处理数据类型转换，Ascend C 版本在 kernel 侧的 compute 阶段处理数据类型转换。

### 3.3 支持硬件

| 支持的芯片版本                | 涉及勾选 |
| ----------------------------- | -------- |
| 香橙派 OrangePi AIpro         |          |
| Atlas 200I/500 A2 推理产品    |          |
| Atlas 800I/T A2               | √        |

### 3.4 算子约束限制

- 不支持广播。
- k 值必须大于 0 且小于等于指定维度的长度。
- dim 参数必须在有效范围内（-rank <= dim < rank）。
- 输入张量的 rank 必须大于等于 1。

## 4. 特性交叉分析

暂不涉及。

## 5. 可维可测分析

### 5.1 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| -------- | ---------------------- | -------- |
| 精度标准 | 不低于 TBE 版本        |          |
| 性能标准 | 不低于 TBE 版本        |          |

### 5.2 兼容性分析

新算子，不涉及兼容性分析。
