# 需求背景

## 需求来源

通过社区任务完成开源仓算子贡献的需求

## 背景介绍

### tanh_grad算子实现优化

基于tanh_grad算子历史TBE版本使用Ascend C编程语言进行优化。
tanh_grad TBE算子源码路径：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/tanh_grad.py
tanh_grad TBE算子信息库路径：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

### tanh_grad算子现状分析

#### TBE算子支持的数据类型和数据格式

tanh_grad TBE算子输入数据input_data支持 bfloat16, float16, float32 输入。

#### TBE算子实现描述

1. 数据类型检查，验证输入输出参数的完整性和合法性，确保数据类型支持（float16/float32/bfloat16）
2. 根据数据类型进行计算模式分类，为每个分类实例生成计算图和张量
3. 调用计算逻辑
4. 广播处理，确保两个输入张量形状兼容
5. 若输入类型为float16，则需要float16转float32以提高精度
6. 计算 tanh_grad = (1 - y²) * dy
7. 若输入类型为float16，则需要转换回原类型

#### TBE算子实现流程图

```mermaid
flowchart TD
    A[开始 TanhGrad 算子] --> B[参数检查与验证]

    subgraph B [参数检查阶段]
        B1[检查输入输出参数] --> B2[验证数据类型<br>float16/float32/bfloat16]
        B2 --> B3[形状兼容性检查]
    end

    B --> C[计算模式分类]
    C --> D{识别计算模式}
    D --> E[ELEWISE_WITH_BROADCAST<br>逐元素操作+广播]

    E --> F[TVM计算图构建]

    subgraph F [核心计算流程]
        F1[创建输入placeholder<br>data_y, data_dy] --> F2[形状广播处理]

        F2 --> F3{数据类型判断}
        F3 -- float16 --> F4[转换为float32计算]
        F3 -- float32/bfloat16 --> F5[直接使用原类型]

        F4 --> F6[计算 y²<br>tbe.vmul]
        F5 --> F6

        F6 --> F7[计算 -y²<br>tbe.vmuls]
        F7 --> F8[计算 1 - y²<br>tbe.vadds]
        F8 --> F9["计算 (1-y²) * dy<br>tbe.vmul"]

        F9 --> F10{需要类型还原?}
        F10 -- 是/float16 --> F11[转换回float16]
        F10 -- 否 --> F12[保持当前类型]

        F11 --> F13[输出结果res]
        F12 --> F13
    end

    F13 --> G[TanhGrad计算完成]

```

# 需求分析

## 外部组件依赖

无

## 内部适配模块

适配aclnn接口

## 需求模块设计

### AscendC算子原型

| 参数名 | 类别   | 描述   | 数据类型                       | 数据格式                                              |
|:---:|:----:|:----:|:--------------------------:|:-------------------------------------------------:|
| y   | 输入张量 | 输入张量 | bfloat16, float16, float32 | FRACTAL_NZ,NC1HWC0,ND |
| dy  | 输入张量 | 输入张量 | bfloat16, float16, float32 | FRACTAL_NZ,NC1HWC0,ND                             |
| z   | 输出张量 | 输出张量 | 与input一致                   | 与input一致                                          |

### AscendC算子相关约束

算子暂不支持广播操作

# 需求详细设计

## 使能方式

支持aclnn直调

## 需求总体设计

### host侧设计

算子暂不支持广播操作，可以将host侧将数据视为一维向量，只需要考虑数据个数，不考虑数据维度信息。

任务均分：采用数据并行策略，将输入数据均匀分配到多个AI Core上。

批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

#### 分核策略

1. 优先使用满核的原则。

2. 采用数据并行策略，将输入数据均匀分配到多个AI Core上。

3. 优先使用满核原则，充分利用硬件资源。

4. 数据分配原则：
   当总数据量能被核数整除时，各核处理相等数据块；
   当不能整除时，前 remainder = total_size % core_num 个核多处理1个数据块；
   单核处理数据量不超过硬件限制。

5. 输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

6. UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

#### 数据分块和内存优化策略

1. 充分使用UB空间的原则。

2. 需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。
   UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。
   Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。
   数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。
   设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到TilingData对象中。
   这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### tilingkey规划策略

1. 需要tilingkey的情况：需要感知host侧信息对kernel侧走不同分支。

2. 不需要tilingkey的情况：host侧的处理是通用的，无特殊属性等决定kernel的分支。

### kernel侧设计

#### kernel侧实现描述

进行Init和Process两个阶段，其中Process包括计算（Compute）、搬出（CopyOut）两个阶段。

1. 依照TBE实现，对于float32类型数据的输入，保持原类型计算。
2. 依照TBE实现，对于float16类型数据的输入，转为float32类型计算。
3. 对支持AscendC::Cast()bfloat16向float32转换的硬件，转为float32类型计算。
4. 对不支持AscendC::Cast()bfloat16向float32转换的硬件直接报错。
5. Ascend C 的 tanh_grad算子流程见下图。

#### AscendC实现流程图

```mermaid
graph TD
    A[input] --> B[调用shape_util.broadcast_shapes]
    B --> C{dtype == float16 or dtype == bfloat16}
    C --是--> D[case to float32]
    C --否--> E[保持原类型]
    C --不支持bfloat16向float32转换--> O[报错]
    D --> F[vmul]
    E --> F[vmul]
    F --> H[vmuls]
    H --> I[adds]
    I --> J[vmul]
   J --> K{dtype == float16 or dtype == bfloat16}
   K--dtype == float16--> L[case to float16]
    K--dtype == bfloat16--> P[case to bfloat16]
    K --否--> M[保持原类型]
     L --> N[return]
    M --> N[return]
    P --> N[return]
```

#### AscendC实现流程图与TBE流程图存在的差异点和原因

AscendC实现流程图与TBE流程图主要差异在于对bf16类型数据的处理，TBE中对bf16类型数据进行直接计算，而在AscendC中则要对其进行处理，对支持AscendC::Cast()bfloat16向float32转换的硬件，转为float32类型计算；对不支持AscendC::Cast()bfloat16向float32转换的硬件直接报错。

## 支持硬件

Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件

## 算子约束限制

算子暂不支持广播操作

# 特性交叉分析

暂不涉及

# 可维可测分析

## 精度标准/性能标准

精度不低于TBE，性能不低于TBE

## 兼容性分析

暂不涉及
