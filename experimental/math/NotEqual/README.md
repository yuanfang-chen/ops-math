【社区任务】NotEqual算子设计文档

1. 需求背景

1.1 需求来源

通过社区任务完成开源仓算子贡献的需求

1.2 背景介绍

NotEqual算子是一种基础比较算子，用于逐元素比较两个输入张量是否不相等。在AI推理和模型运算中，比较操作是构成条件判断、掩码生成等复杂逻辑的基础。

1.2.1 TBE算子支持的数据类型和数据格式

• 支持数据类型：half, float, int32, int16, int8, uint8, bool

• 支持数据格式：ND, 5D, FRACTAL_NZ等常用格式

• 输出数据类型：bool（true表示不相等，false表示相等）

1.2.2 TBE算子实现描述

TBE实现的NotEqual算子基于TVM框架，通过逐元素比较实现不等判断。主要流程包括：
• 输入张量广播对齐

• 逐元素比较运算

• 结果掩码生成

1.2.3 TBE算子实现流程图

graph TD
    A[输入张量A] --> C{形状广播}
    B[输入张量B] --> C
    C --> D[逐元素比较]
    D --> E[结果掩码生成]
    E --> F[输出bool张量]


2. 需求分析

2.1 外部组件依赖

与TBE实现逻辑和实现方案进行详细描述，与TBE源码逻辑完全一致：
• 输入输出张量形状匹配逻辑

• 数据类型转换规则

• 广播机制实现

2.2 内部适配模块

根据实际情况选择已适配的外部依赖：
• Ascend C运行时库

• 基础数学运算库

• 内存管理模块

2.3 需求模块设计

除《算子任务书》中不要求适配的部分外，其他TBE算子对齐：
• 支持所有TBE NotEqual算子的数据类型组合

• 保持相同的广播语义

• 输出结果与TBE实现完全一致

3. 需求详细设计

3.1 使能方式

填写与TBE算子相比缺失那些功能：
当前Ascend C实现与TBE功能完全对齐，无功能缺失

3.1.1 分核策略

描述算子数据分核策略：
• 采用满核优先原则，最大限度利用硬件计算资源

• 支持动态分核，根据输入数据量自动选择最优核数

• 小数据量场景支持单核处理，大数据量场景启用多核并行

3.2 方案设计

3.2.1 host侧设计

3.2.1.1 数据块切分策略和LocalMemory使用情况
描述数据块切分策略和LocalMemory使用情况，需要给出详细描述和计算公式：

数据切分策略：
// 单核处理数据量计算
int32_t perCoreSize = totalSize / coreNum;
int32_t remainder = totalSize % coreNum;

// 前remainder个核多处理1个数据块
for (int i = 0; i < coreNum; ++i) {
    if (i < remainder) {
        coreDataSize[i] = perCoreSize + 1;
    } else {
        coreDataSize[i] = perCoreSize;
    }
}


LocalMemory使用分析：
• 输入缓冲区：2 × blockSize × sizeof(dataType)

• 输出缓冲区：blockSize × sizeof(bool)

• 临时缓冲区：用于数据类型转换和中间计算

3.2.1.2 数据分块和内存优化策略
描述tilingKey的设置条件：
• 采用通用tiling策略，不依赖特殊tilingKey

• 根据硬件UB大小动态调整分块大小

• 支持double buffer优化提升数据吞吐

3.2.2 kernel侧设计

3.2.2.1 kernel侧实现描述
描述Ascend C算子 kernel设计，与TBE源码流程保持一致：
class NotEqualKernel {
public:
    __aicore__ void Init();          // 初始化
    __aicore__ void Process();       // 处理流程
    
private:
    __aicore__ void CopyIn();        // 数据搬入
    __aicore__ void Compute();       // 计算逻辑
    __aicore__ void CopyOut();       // 数据搬出
};


3.2.2.2 AscendC实现流程图
根据实际AscendC算子设计输出流程图（需要重点关注）：
flowchart TD
    A[Start] --> B[Init初始化]
    B --> C[Process处理]
    
    C --> D{CopyIn数据搬入}
    D --> E[输入张量A搬入UB]
    D --> F[输入张量B搬入UB]
    E --> G[数据形状广播对齐]
    F --> G
    
    G --> H[NotEqual比较计算]
    H --> I{数据类型处理}
    I --> J[浮点数比较<br>支持NaN处理]
    I --> K[整数比较<br>直接比特比较]
    I --> L[布尔值比较<br>逻辑运算]
    
    J --> M[结果掩码生成]
    K --> M
    L --> M
    
    M --> N[bool结果输出]
    N --> O{CopyOut数据搬出}
    O --> P[结果写回Global Memory]
    P --> Q[End]


3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因
详细描述 Ascend C与TBE两者实现中存在的差异点，并给出原因：

差异点 TBE实现 Ascend C实现 差异原因

计算方式 基于TVM张量运算 基于Ascend C指令集 硬件架构差异

内存管理 自动内存分配 显式UB管理 性能优化需求

并行策略 自动并行化 显式多核并行 充分利用AI Core

数据搬运 隐式数据流动 显式CopyIn/CopyOut 内存层级优化

3.3 支持硬件

与《算子任务书》要求支持的硬件保持一致：
• Atlas 200/500 A2推理产品

• Atlas 800I/T A2训练服务器

3.4 算子约束限制

填写Ascend C算子的约束限制，如不支持什么数据类型，参数只支持哪几种场景等：

数据类型约束：
• 支持：half, float, int32, int16, int8, uint8, bool

• 不支持：double, complex64, complex128

形状约束：
• 最大支持8维张量

• 单维度最大长度受硬件内存限制

• 支持自动广播，但需要符合广播规则

性能约束：
• 小张量（<1000元素）可能无法充分发挥并行优势

• 极高维张量可能因内存限制需要特殊处理

4. 特性交叉分析

4.1 功能特性分析

• 精度特性：与TBE实现保持bit位一致

• 性能特性：利用硬件并行能力，性能不低于TBE实现

• 兼容特性：完全兼容现有模型和框架接口

4.2 场景适配分析

• 训练场景：支持梯度计算中的比较操作

• 推理场景：高效执行模型中的条件判断逻辑

• 边缘场景：适配边缘设备资源约束

5. 可维可测分析

5.1 精度标准/性能标准

精度不低于TBE，性能不低于TBE

精度标准：
• 数值结果与TBE实现完全一致

• 特殊值处理（如NaN、Inf）符合IEEE标准

• 边界条件测试覆盖率100%

性能标准：
• 小数据量场景：延迟优化，提升响应速度

• 大数据量场景：吞吐优化，充分利用硬件并行性

• 内存使用：UB利用率达到80%以上

5.2 兼容性分析

前向兼容：
• 支持现有所有调用NotEqual算子的模型

• 接口与TBE实现完全一致，无需修改用户代码

后向兼容：
• 预留接口扩展能力，支持未来数据类型

• 架构设计支持硬件升级和功能扩展

测试覆盖：
• 单元测试：覆盖所有数据类型组合和边界条件

• 集成测试：在典型模型中验证功能正确性

• 性能测试：对比TBE实现确保性能达标

6. 总结

本设计文档详细描述了NotEqual算子的Ascend C实现方案，涵盖了从需求分析到详细设计的完整流程。通过遵循Ascend C编程范式，该算子能够在昇腾AI处理器上高效运行，为AI模型提供高性能的不等比较操作支持，同时确保与现有TBE实现的完全兼容性。