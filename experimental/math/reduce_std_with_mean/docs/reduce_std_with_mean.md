## 需求背景	

### 需求来源			
- 通过社区任务完成开源仓算子贡献的需求

### 背景介绍

- 算子功能: 创建一个与给定张量形状相同且所有元素都为 1 的新张量。
1. reduce_std_with_mean算子实现优化
   - kernel实现：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/
   - 算子原型：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
   - 算子信息库：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

2. reduce_std_with_mean算子现状分析	
   1. TBE算子支持的数据类型和数据格式
      - reduce_std_with_mean算子输入数据input_data支持FLOAT16、FLOAT32、INT32、INT8、UINT8、BF16、BOOL数据类型，ND数据格式的输入。
      - 输出数据类型与输入数据类型保持一致。
   2. TBE算子实现描述
      1. 第一阶段：输入预处理与数据准备
         1. 步骤1：输入参数检查
            - 验证传入的x张量、mean均值张量及各项配置参数
            - 确保所有必需参数完整且格式正确
            - 进行基本的参数有效性验证
         2. 步骤2：数据类型检查与处理
            - 检查输入张量的数据类型
            - 根据数据类型执行分支处理：
               2.1 如果为float16或bfloat16：执行数据类型上转操作，转换为float32格式
               2.2 如果为float32：保持原有数据类型不变
      2. 第二阶段：统计计算基础准备
         1. 步骤3：计算reduce维度
            - 解析dim参数指定的计算维度
            - 确定需要进行统计计算的维度空间
            - 支持单维度或多维度联合计算
         2. 步骤4：计算reduce元素个数
            - 在指定的维度空间内统计参与计算的元素总数N
            - 为后续方差计算提供样本量基础
         3. 步骤5：广播均值张量
            - 将mean张量进行维度扩展
            - 确保与x张量形状完全匹配
            - 为逐元素计算做好准备
      3. 第三阶段：方差核心计算流程
         1. 步骤6：计算 x - μ
            - 执行张量减法运算
            - 得到每个元素与均值的偏差量
            - 形成方差计算的基础数据
         2. 步骤7：计算 (x-μ)²
            - 执行张量减法运算
            - 得到每个元素与均值的偏差量
            - 形成方差计算的基础数据
            - 对偏差量进行平方运算
            - 消除正负符号影响
            - 得到平方偏差张量
         3. 步骤8：方差系数选择（基于unbiased参数）
            - 根据unbiased参数值进行分支判断：
               8.1 如果unbiased=True：使用无偏估计，系数为1/(N-correction)
               8.2 如果unbiased=False：使用有偏估计，系数为1/N
         4. 步骤9：加权计算与求和
            - 将平方偏差张量与选定系数相乘
            - 在指定维度上进行累加操作
      4. 第四阶段：输出结果定制化处理
         1. 步骤10：输出格式选择（基于invert参数）
            - 根据invert参数值进行最终输出分支判断：
               10.1 如果invert=False：进入标准差输出路径
               10.2 如果invert=True：进入倒数方差输出路径
         2. 步骤11：标准差输出路径（invert=False）
            - 对方差值进行平方根运算
            - 得到标准差结果
         3. 步骤12：倒数方差输出路径（invert=True）
            - 计算方差加epsilon：添加极小值ε防止除零错误
            - 计算倒数：得到var_epsilon = 1/(var+ε)
            - 计算平方根：对倒数进行平方根运算
      5. 第五阶段：结果后处理与返回
         1. 步骤13：类型转换回原输入类型
            - 将计算结果的数据类型还原
            - 确保与原始输入类型一致
            - 保证接口兼容性
         2. 步骤14：返回结果
             - 输出最终处理完成的统计量
             - 流程执行结束
             - 返回计算结果给调用方
   3. TBE算子实现流程图
      - reduce_std_with_mean算子TBE版本的整体流程图如下图所示：

```mermaid
flowchart TD
    A[开始 ReduceStdWithMean] --> B[输入参数检查]
    B --> C{数据类型检查}
    C -->|float16/bfloat16| D[上转为float32]
    C -->|float32| E[保持原类型]
    D --> F[计算reduce维度]
    E --> F
    F --> G[计算reduce元素个数]
    G --> H[广播均值张量]
    H --> I[计算 x - μ]
    I --> J[计算 x-μ 的平方]
    J --> K{unbiased参数判断}
    K --> |True| L["使用无偏估计<br>系数=1/(N-correction)"]
    K --> |False| M["使用有偏估计<br>系数=1/N"]
    L --> N[乘以系数得到var_muls]
    M --> N
    N --> O[沿dim维度求和得到方差]
    O --> P{invert参数判断}
    P -->|False| Q["计算标准差<br>y = sqrt(var)"]
    P -->|True| R[计算方差加epsilon]
    R --> S["计算倒数 var_epsilon = 1/(var+ε)"]
    S --> T["计算平方根 y = sqrt(var_epsilon)"]
    Q --> U[类型转换回原输入类型]
    T --> U
    U --> V[返回结果]
```

## 需求分析

1. 外部组件依赖
   <!-- 根据实际情况选择已适配的外部依赖 -->
2. 内部适配模块
   <!-- 根据实际情况选择已适配的内部模块 -->
3. 需求模块设计
   1. AscendC算子原型
      <!-- 除《算子任务书》中不要求适配的部分外，其他TBE算子对齐 -->
   2. AscendC算子相关约束
      <!-- 填写与TBE算子相比缺失那些功能 -->

## 需求详细设计

### 使能方式

参考ops-math/math/reduce_std_with_mean已有API，使用 aclnnStdMeanCorrectionGetWorkspaceSize 和 aclnnStdMeanCorrection 接口，使用此算子。

### 需求总体设计

#### host侧设计

1. 分核策略
   1. 优先使用满核的原则，根据x的shape和reduce维度，优先在最高维度分core;
   3. 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
   4. 如果核间不能均分，需要将余出的数据块分配到前几个核上;
   5. 数据量很小时，直接使用单核处理或多核处理，不再使用满核。

2. 数据分块和内存优化策略：单core内切分策略
   1. 基于UB大小，计算每个core处理的数据块大小，尽量充分利用UB空间。
   2. 开启double buffer。如果数据量很小则不开启。
   3. 划分一部分UB空间用于中间数据存储。
3. tilingKey规划策略
   1. 按invert参数，分成2个tilingKey。

#### kernel侧设计

   1. kernel侧实现描述
      1. 进行Init和Process两个阶段，其中Process包括搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
      2. CopyIn 阶段：从 Global Memory 读取分块后的输入数据，存储至UB。
      3. Compute 阶段：按以下流程执行计算：
         1. 如果是float16/bfloat16类型，需要先上转为float32类型。
         2. 将mean广播到与x相同的shape。
         3. 计算 x-mean 的平方
         4. 根据unbiased参数判断是否使用无偏估计
            1. 如果是True，系数=1/(N-correction)；
            2. 如果是False，系数=1/N。
            3. 计算(x-mean)^2 * 系数
         5. 计算标准差或标准差的倒数
            1. 如果是invert=False:
               1. 计算标准差：sqrt(sum(((x-mean)^2)*系数))
            2. 如果是invert=True:
               1. 计算标准差的倒数：1/(sqrt(sum(((x-mean)^2)*系数)) + epsilon)
         6. 除以N-correction（N为元素个数，correction为是否使用无偏估计的参数）
         7. 如果输入是float16/bfloat16类型，需要将结果下转为float16/bfloat16类型。
      4. CopyOut 阶段：将计算得到的标准差，写入 Global Memory。
   2. AscendC实现流程图
   reduce_std_with_mean算子流程见下图。

```mermaid
graph TD
    Start[开始计算] --> TypeCheck1{数据类型检查}
    
    TypeCheck1 -->|float16/bfloat16| ConvertUp[上转为float32]
    TypeCheck1 -->|float32| KeepFloat32[保持float32]
    
    ConvertUp --> Broadcast[广播mean到相同shape]
    KeepFloat32 --> Broadcast
    
    Broadcast --> Subtract[计算 x-mean]
    Subtract --> Square[计算平方 x-mean²]
    Square --> Sum[求和操作]
    
    Sum --> UnbiasedCheck{unbiased参数判断}
    
    UnbiasedCheck -->|True| UnbiasedCalc["系数=1/(N-correction)"]
    UnbiasedCheck -->|False| BiasedCalc[系数=1/N]
    
    UnbiasedCalc --> Multiply[乘以系数]
    BiasedCalc --> Multiply
    
    Multiply --> InvertCheck{invert参数判断}
    
    InvertCheck -->|False| StdPath[标准差计算路径]
    InvertCheck -->|True| InvertPath[倒数标准差路径]
    
    StdPath --> Sqrt[计算平方根]
    Sqrt --> TypeCheck2{原始数据类型检查}
    
    InvertPath --> AddEpsilon[加epsilon]
    AddEpsilon --> Reciprocal[计算倒数]
    Reciprocal --> SqrtInvert[计算平方根]
    SqrtInvert --> TypeCheck2
    
    TypeCheck2 -->|float16/bfloat16| ConvertDown[下转为原始类型]
    TypeCheck2 -->|float32| KeepResult[保持结果]
    
    ConvertDown --> End[计算完成]
    KeepResult --> End

```

#### AscendC实现流程图与TBE流程图存在的差异点和原因

1. TBE的实现主要是利用已有的Broadcast算子和Cast算子间接实现的，受限于算子支持类型的限制，多了一些中间步骤。
2. 而Ascend C算子的实现则是直接在UB中初始化一个全为1的tensor，然后进行将结果输出，可以直接支持各种数据类型，不需要Cast。
3. 实现差异并不会带来精度变化。

### 支持硬件

| 产品                                                                            | 是否支持 |
| :------------------------------------------------------------------------------ | :------: |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |


### 算子约束限制

| 参数名     | 类别     | 描述               | 数据类型               | 数据格式     |
| :--------- | :------- | :----------------- | :--------------------- | :----------- |
| x          | 输入张量 | 输入张量。         | FLOAT16、FLOAT32、BF16 | NCHW,NHWC,ND |
| mean       | 输入张量 | 输入张量。         | FLOAT16、FLOAT32、BF16 | NCHW,NHWC,ND |
| dim        | 输入参数 | 计算维度           | INT32                  | attribute    |
| unbiased   | 输入参数 | 是否使用无偏估计   | BOOL                   | attribute    |
| keepdim    | 输入参数 | 是否保持维度       | BOOL                   | attribute    |
| invert     | 输入参数 | 是否输出方差的倒数 | BOOL                   | attribute    |
| epsilon    | 输入参数 | 防止除零的小常数   | FLOAT32                | attribute    |
| correction | 输入参数 | 偏差校正值         | INT32                  | attribute    |
| y          | 输出张量 | 输出张量。         | FLOAT16、FLOAT32、BF16 | NCHW,NHWC,ND |

## 特性交叉分析

无

## 可维可测分析

### 精度标准/性能标准

精度不低于TBE，性能不低于TBE

### 兼容性分析

无
