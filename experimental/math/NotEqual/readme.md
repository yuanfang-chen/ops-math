【社区任务】NotEqual算子设计文档
1. 需求背景
1.1 需求来源
通过社区任务完成开源仓算子贡献的需求
1.2 背景介绍
1.2.1 NotEqual算子实现优化
TEB算子源码获取路径：
• Kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/not_equal.py
    算子信息库路径
• /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
1.2.2 NotEqual算子现状分析
1.2.2.1 TBE算子支持的数据类型和数据格式
基于对NotEqual算子TBE版本实现代码的分析，其支持的数据类型和数据格式如下：
输入 input_x：支持数据类型为 float16, float32, int32, int8, uint8, bool；数据格式支持 ND（表示支持任意维度的张量）。
输入 input_y：支持数据类型与 input_x相同；数据格式支持 ND。
输出 output_z：输出数据类型为 int8（比较结果，0表示相等，1表示不相等）；数据格式通常与输入广播后的形状一致。
说明：代码中通过 check_list = ("float16", "float32", "int32", "int8", "uint8", "bool")明确列出了支持的数据类型。对于 bool类型，在计算过程中会转换为 int8处理。输出为 int8类型，用于存放逐元素比较的结果（0或1）。
1.2.2.2 TBE算子实现流程
NotEqual算子的TBE版本实现流程如下：
1.参数校验与形状推导：对输入张量 input_x和 input_y的数据类型和形状进行校验。使用 shape_util.broadcast_shapes推导广播后的形状 shape_broadcast，以便处理不同形状的输入张量。
2.数据类型预处理：
若输入数据类型为 int8, uint8, int32，将其转换为 float16以保障计算精度。若输入数据类型为 bool，则转换为 int8。
3.常量准备与广播：
根据输入数据类型（float32或 float16/int8/uint8/int32转换后的 float16）准备相应的极小值常量（tensor_min）和放大系数常量（tensor_mul, 对于 float32还有 tensor_mul1），并将这些常量广播至 shape_broadcast指定的形状。
4.输入张量广播：
将输入张量 input_x和 input_y广播至统一的 shape_broadcast形状。
5.核心比较计算：
采用基于误差容限的近似比较方法，而非直接的逐元素不等比较。具体步骤包括：
计算两输入张量的差值：res_vsub = tbe.vsub(input_x, input_y)
计算差值的绝对值：res_vabs = tbe.vabs(res_vsub)
将绝对差值钳位至预设的极小值：res_min = tbe.vmin(res_vabs, tensor_min)
使用放大系数对钳位后的差值进行多次放大（float32放大三次，其他类型放大两次）：例如 res_vmul = tbe.vmul(res_min, tensor_mul)，res_vmul1 = tbe.vmul(res_vmul, tensor_mul)（对于 float32还有 res_vmul2 = tbe.vmul(res_vmul1, tensor_mul1)）
将放大后的结果转换为 int8类型作为最终输出：res = tbe.cast_to(res_vmul2, "int8", True)（针对 float32）或 res = tbe.cast_to(res_vmul1, "int8", True)（针对其他类型）
6.
调度与编译：使用 tbe.auto_schedule自动生成计算调度策略，并通过 tbe.build将算子编译生成可在昇腾AI处理器上运行的二进制代码
整体流程图如下所示：
开始 → 参数校验与形状推导 → 数据类型预处理 → 常量准备与广播 → 输入张量广播 → 核心比较计算 → 调度与编译 → 结束NotEqual算子计算核心流程 (not_equal_compute)
not_equal_compute是执行具体比较计算的函数，其流程如下：
1.获取输入信息：
获取输入张量 input_x的数据类型 dtype_x和形状 shape_x, shape_y。
2.形状广播：
调用 shape_util.broadcast_shapes计算输入张量广播后的形状 shape_broadcast。
3.数据类型判断与常量设置：
根据 dtype_x是否为 float32，设置对应的极小值常量（SCALAR_MIN_FP32或 SCALAR_MIN_FP16）和放大系数常量（SCALAR_MUL_FP32/SCALAR_MUL2_FP32或 SCALAR_MUL_FP16）。
4.数据类型转换：
若输入数据类型为 int8, uint8, int32，将其转换为 float16。
5.广播输入与常量：
将输入张量和常量广播至统一的 shape_broadcast形状。
6.近似不等比较：
计算输入张量的差值 res_vsub。
计算差值的绝对值 res_vabs。
将绝对差值限制在极小值 tensor_min之内，得到 res_min。
对 res_min进行乘法放大（次数根据数据类型决定），得到 res_vmul, res_vmul1（对于 float32还有 res_vmul2）。
7.
结果转换：将放大后的张量转换为 int8类型作为比较结果输出。
NotEqual_compute 流程图如下：

开始 → 获取输入数据类型和形状 → 计算广播后形状 → 根据数据类型设置常量 → 转换非浮点输入为float16 → 广播输入和常量 → 计算差值绝对值并限制 → 放大差值 → 转换为int8输出 → 结束分析说明
NotEqual算子的TBE实现采用了基于误差容限的近似比较方法来处理浮点数比较，这种方法比直接使用 !=操作符更为稳健，可避免浮点数精度误差导致的误判。其实现考虑了数据类型转换、形状广播以及针对不同数据类型的计算精度优化。算子信息库的配置需确保与代码中支持的数据类型和格式保持一致。
2 需求分析
2.1外部组件依赖
不涉及外部组件依赖
2.2 内部适配模块
适配Aclnn接口和图模式调用。
2.3 需求模块设计
2.3.1 AscendC算子原型
与TBE算子对齐
名称
类别
dtype
format
shape
介绍

x
输入
float16, float32, int32, int8, uint8, bool
ND
all
输入张量x

y
输入
float16, float32, int32, int8, uint8, bool
ND
all
输入张量y

output
输出
int8
ND
all
比较结果，1表示不相等，0表示相等

2.3.2 Ascend C算子相关约束
支持硬件：Atlas A2训练系列产品
计算模式：支持NE（not-equal）比较模式，逐元素比较两个tensor的大小
3. 需求详细设计
3.1 使能方式
上层框架
涉及的框架勾选

TF训练/推理


Pytorch训练/推理


ATC推理
√

Aclnn直调
√

OPAT调优


SGAT子图切分


3.2 需求总体设计
3.2.1 Host侧设计
3.2.1.1 分核策略
优先使用满核原则，根据数据总量和AI Core数量均衡分配计算任务
当数据量能在核间均分时，各核处理相同大小的数据块；不能均分时，余数数据分配给前几个核处理
小数据量场景下使用单核处理，大数据量时采用多核并行处理
3.2.1.2 数据分块和内存优化策略
UB内存大小获取：通过GetCoreMemSize函数获取UB内存大小，作为数据切分依据
Tile块计算：根据UB内存大小、输入数据类型及双缓冲机制，计算每个Tile块的最佳数据量
数据切分：将输入数据按Tile块大小切分，计算每个core处理的数据块数量和最后一个block的剩余数据量
3.2.1.3 tilingKey规划策略
不需要tilingKey参数
3.2.2 kernel 侧设计
3.2.2.1 kernel侧实现描述
1.采用Ascend C矢量编程范式，包含Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段
2.数据类型处理：对于整数类型和布尔类型，直接进行比较；对于浮点类型，使用Ascend C提供的比较指令
3.核心计算调用CompareScalarAPI，使用CMPMODE::NE（不等于）模式进行逐元素比较
4.输出结果为int8类型，其中1表示不相等，0表示相等

3.2.2.2 AscendC实现流程图
开始 → 初始化设备 → 分配内存 → 数据切分 → 调用核函数 → 数据搬入 → 比较计算 → 数据搬出 → 释放资源 → 结束
3.2.2.3 AscendC实现与TBE实现的差异点及原因
比较方式不同：TBE使用基于误差容限的近似比较方法（差值绝对值与极小值比较），而Ascend C直接使用硬件指令CompareScalar的NE模式进行精确比较
2.数据类型处理：TBE需要将非float32类型转换为float32以确保精度，而Ascend C的CompareScalar支持half/float原生比较，对int32_t支持EQ模式
3.输出格式：TBE输出需要经过复杂的放大和转换流程，Ascend C直接输出uint8_t类型的结果比特位
4.性能优化：Ascend C利用AI Core的向量计算单元，通过SIMD架构单指令多数据操作，提高比较效率
3.3 支持硬件
Atlas A2训练系列产品
3.4 算子约束限制
支持数据类型：输入支持half/float（所有比较模式），int32_t（仅支持EQ模式）
•输出类型：输出为uint8_t类型，比较结果按比特位表示
•地址对齐：操作数地址需要32字节对齐
•广播支持：不支持自动广播，需要调用方确保输入张量形状一致
4. 特性交叉分析
无
5. 可维可测分析
5.1 精度标准
int8/uint8/int32/bool：无精度误差（精确比较）
float16：1e-3（考虑浮点数精度限制）
float32：1e-4（考虑浮点数精度限制）

5.2 兼容性分析
与TBE版本的NotEqual算子功能保持一致，但实现方式更贴近硬件，效率更高
