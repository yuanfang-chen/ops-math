## 1. **需求背景**

## **1.1需求来源**

## **1.2 背景介绍**

## **1.2.1 Rsqrt_grad算子实现优化**

基于rsqrt_grad历史TBE算子进行Ascend C算子进行开发。

Rsqrt_grad的TBE算子实现和算子原型以及信息库实现路径如下：

1.kernel 实现：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/rsqrt_grad.py

2.算子原型库：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/elewise_calculation_ops.h:1512:REG_OP(RsqrtGrad)

3.算子信息库：

/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend310b/aic-ascend310b-ops-info-legacy.json

## **1.2.2Rsqrt_grad算子实现分析**

计算公式：

![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps1.jpg) 

①支持数据类型和格式：

算子实现支持bfloat16 (Brain Floating Point)、float16 (半精度浮点数)、float32 (单精度浮点数)、int32 (32位有符号整型)、int8 (8位有符号整型)，目前无需支持广播。

②TBE算子实现过程：

当输入数据为float16或int8精度时，由于梯度和三次方计算产生的精度和溢出问题，为确保在运行官方代码进行验证时最终计算结果的准确性，算子内部采用“升精度计算，降精度输出”的策略，具体实现过程如下： 

 1.计算前统一升精度：在执行乘法运算前，如果输入数据格式为float16或者int8类型，将输入数据 ![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps2.jpg)和![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps3.jpg)以及常数![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps4.jpg) 统一转换为 float32 精度。若非float16或者int8类型，则保持精度不变，并且-0.5常数必须和输入y精度保持一致。

 2.高精度乘法运算：算子的核心导数计算逻辑在高精度空间下完成，相关精度转换应在计算前完成，避免溢出问题。

 3.计算结束后做精度还原，如果输入精度是float16,计算出的精度应该为float32,需要将float32转回float16。如果输入精度是int8,计算出的精度应该为float32,需要将float32转到int32类型，再通过截取低8位来获取最终结果,而不是直接转回int8。其他精度数据计算后保持原有精度，直接输出。

③TBE代码实现整体流程如图1.1.2

![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps5.jpg) 

图 1.2 rsqrt_grad TBE算子整体实现流程图

## **2.需求分析**

## **2.1外部组件依赖**

不涉及外部组件依赖。

## **2.2内部组件依赖**

支持aclnn调用。

 

（一）功能实现要求

1、与原 TBE 算子核心功能完全对齐，支持原算子对应的所有数据类型、数据格式；暂无需支持 int64、double 数据类型，暂无需支持广播操作。

2、必须实现算子泛化功能，满足各类合法输入场景的计算需求。

（二）性能要求

1.算子整体性能需与原 TBE 实现算子持平；

2.暂仅要求所有核参与计算场景下，性能不低于原 TBE 算子的 95%。

3.如小shape无法达标（10us以下场景相差3us），提供性能仿真图和分析结论证明Ascend C实现与TBE完全一致或优于TBE实现。

（三）精度要求

算子计算精度需满足AscendOpTest工具默认阈值。

 

## **2.****3需求模块设计**

**2.3.1算子原型**

| 名称 | 类别 | dtype                               | format | shape    | 介绍                 |
| ---- | ---- | ----------------------------------- | ------ | -------- | -------------------- |
| y    | 输入 | bfloat16/float16/float32/int32/int8 | ND     | all      | 前向计算的输出结果   |
| dy   | 输入 | bfloat16/float16/float32/int32/int8 | ND     | all      | 上一层传回的梯度     |
| dx   | 输出 | 与输入数据类型保持一致              | ND     | 保持一致 | 计算出的反向梯度结果 |

2）Ascend算子相关约束：根据文档要求暂不支持广播

## **3. 需求详细设计**

## **3.1使能方式**

| 上层架构         | 涉及的架构勾选 |
| ---------------- | -------------- |
| TF训练/推理      |                |
| Pytorch训练/推理 |                |
| ATC推理          |                |
| Aclnn调用        | √              |
| OPAT调优         |                |
| SGAT子图切分     |                |

## **3.2需求总体设计**

## **3.2.1 host侧实现**

Rsqrt_grad算子开发任务文档中明确要求不必支持广播、int64和double类型的数据、因此本次算子设计并不考虑广播操作的影响。在 Host 侧的核心任务是实现高效的内存调度与数据切分（Tiling）。针对 RsqrtGrad 算子的计算特性，Host 侧代码需动态获取硬件规格与输入数据属性，通过合理的统一缓冲区（UB）划分与多核（AI Core）负载均衡策略，计算出最优的切分参数，并下发至 Device 侧执行。

1）本算子采用基于数据量自适应的大小核负载均衡策略。由于硬件底层的 DMA 数据搬运受限于 32 Bytes 对齐规则，算子的分核调度均以 32 Bytes 为最小分配粒度。具体的分配逻辑如下：

系统首先预估单次完整的数据搬运块大小（tileDataNum）。如果算子接收到的总数据量极小，甚至不足以填满一个基础的数据切块，仅启动 1 个 AI Core 完成所有工作，从而避免多核启动和上下文切换带来的额外性能开销。

对于数据较多的情况，首先会将数据的总字节数向 32 Bytes 向上取整对齐，并折算为总数据块数（totalBlockNum）。实际启动的 AI Core 数量（coreNum）将取“硬件最大可用核数”与“总数据块数”中的较小值，确保没有核心处于空载状态。

2）大小核分配

当总数据块数无法被激活的物理核数完美整除时，系统执行大小核分配算法。首先通过整除运算得出每个核心应分担的基础块数（everyCoreInputBlockNum），然后通过取余运算得出多余的尾块数（tailBlockNum）。系统将前 tailBlockNum 个核心定义为大核，在基础块数上额外多分配 1 个数据块,剩余的核心定义为小核，仅处理基础块数的数据。

3）数据分块和内存优化策略

充分利用统一缓冲空间（UB）。为了在计算时掩盖数据搬运的耗时，输入变量与输出变量需要分配双缓冲空间。根据输入数据的精度类型和硬件的特性决定 UB 的逻辑切分份数。

BF16、FP32和int32 场景：计算不易发生溢出，无需额外的临时空间。输入与输出变量各自占用双缓冲。

FP16 / INT8 场景：由于包含多次乘法及次幂运算，低精度数据存在极大的溢出风险。Host 侧需提前为 Device 侧的 Cast 精度转换指令预留出等量的 FP32 临时缓冲区（TBuf），具体预留空间有待考虑。

在确定了切分份数后，Host 侧将全局 UB 容量按 32 Bytes 进行基础块折算，并均分给各个逻辑缓冲区，得出单个缓冲区所能容纳的最大 32B 块数（tileBlockNum）。随后，根据具体数据类型的字节长度，将该块数转换为单次 Vector 引擎可处理的实际元素个数（tileDataNum）。

最终会结合前述的大小核任务量，利用该元素个数计算出各个核心需要完整执行的循环次数，以及最后一次循环需要处理的尾块数据量（TailDataNum），将其封装进 Tiling 结构体中。

4）tilingkey规划策略

由于文档设计要求可以不考虑广播情况，保留tilingkey模板，没有设计。为了避免大量初始化代码冗余，因输入数据精度差异所导致的处理过程不同，在kernel侧通过代码判断分支来进行处理。

## **3.2.2 kernel侧实现**

Ascend C Kernel 侧的设计严格对齐 TBE 源码的处理流程，主要包括Init（）和process（）两个阶段。Init（）过程主要用于初始化相关参数变量，初始化缓冲区管理进程。process（）过程包括 CopyIn -> Compute -> CopyOut 的标准流水线架构完成数据处理。

1）Init()负责初始化host侧传入的tiling结构体，获取切分后的tiling结构体中的属性用于初始化coreDataNum、tileNum和tailDataNum等参数，并且根据大核和小核的划分策略，获取正确的globalBufferIndex。初始化缓冲区队列，输入数据精度为int8和float16类型时需要额外申请缓冲区用于保存float32和int32的数据。

2）Process（）负责数据搬运和计算部分。

CopyIn将数据从GlobalMemery搬入LocalMemery预先申请好的空间内。

Compute（）对于 FP32、BFP16 及 INT32 等宽数据类型，在原生精度下调用底层 Vector Core 的 Mul 和 Muls 指令连续完成矢量乘法；对于在连乘运算中可能发生数值溢出的 FP16 与 INT8 类型，则触发高精度转换防止溢出。算子首先将低精度输入强转（Cast）至 FP32 精度，并在该安全空间内完成非线性计算。特别地，针对 INT8 类型的精度还原，算子将 FP32 计算结果转换为 int32_t，利用底层 And 指令与常数 0xFF 进行按位与操作强行截取低 8 位数据，最后再次 Cast 回 int8_t类型。

CopyOut()将数据从LocalMemery搬运至GlobalMemery，并且释放空间。

3）Ascend C实现流程图如下：

![img](file:///C:\Users\86188\AppData\Local\Temp\ksohtml43492\wps6.jpg) 

4）AscendC实现流程图与TBE流程图存在的差异点和原因

实现流程图有部分差异，在TBE算子实现过程中，结算结果后精度转回时判断条件为

  if dtype_input_y in ("int32", "float16"):

​    res = tbe.cast_to(res, dtype_input_y, f1628IntegerFlag=True)

但经过考虑后，由于int32在整个计算过程并没有进行精度转换，搬运和计算全过程保持int32精度，因此在Ascend C实现过程中，精度返回只从float16和int8两种情况考虑，不再判断int32类型。

 

## **3.3 支持硬件**

适配硬件：Atlas A2 训练系列产品

## **3.4 算子约束限制**

暂无需支持 int64、double 数据类型，暂无需支持广播操作。

## **4.****特性交叉分析**

## **5.可维可测分析**

## **5.1 精度/性能标准**

| 验收标准 | 描述（不涉及说明原因）              | 标准来源 |
| -------- | ----------------------------------- | -------- |
| 精度标准 | 与TBE版本保持一致                   |          |
| 性能标准 | 算子整体性能需与原 TBE 实现算子持平 |          |

 

## **5.2兼容性分析**

新算子、暂不考虑兼容性