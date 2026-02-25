## 需求背景	

### 需求来源			
- 通过社区任务完成开源仓算子贡献的需求

### 背景介绍

- 算子功能: 计算rsqrt反向传播，计算公式：z = -0.5 × y³ × dy。
1. rsqrt_grad算子实现优化
   - kernel实现：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/rsqrt_grad.py
   - 算子原型：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
   - 算子信息库：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

2. rsqrt_grad算子现状分析	
   1. TBE算子支持的数据类型和数据格式
      - rsqrt_grad算子输入数据input_data支持FLOAT16、FLOAT32、INT32、INT8、BF16数据类型，ND数据格式的输入。
      - 输出数据类型与输入数据类型保持一致。
   2. TBE算子实现描述
      1. 反向平方根（rsqrt）的梯度计算，用于神经网络的反向传播。计算过程基于数学公式：梯度 = -0.5 × y³ × dy，其中：
        - y是前向传播的输出（input_y）
        - dy是上游传来的梯度（input_dy）
      2. 计算步骤详解：
        类型处理：获取输入 input_y的数据类型 dtype_input_y
        创建常量 rsqrt_const = -0.5（通过 tvm.const(Constant.SCALAR)实现）
        特殊处理低精度类型：若输入是 int8或 float16：将常量转为 float32类型
        将 input_y和 input_dy提升为 float32
       3. 核心计算（向量化操作）：
            1. res_vmul  = input_y × input_y    # 计算 y²
            2. res_vmul1 = res_vmul × input_y    # 计算 y³ (y² × y)
            3. res_vmul2 = res_vmul1 × input_dy  # 计算 y³·dy
            4. res = res_vmul2 × rsqrt_const     # 乘系数：-0.5 × y³·dy
        4. 结果后处理：
           1. 若原始类型是 int8/int32/float16：将结果从 float32降回原始类型（使用 tbe.cast_to）
           2. 其他类型直接返回计算结果
   3. TBE算子实现流程图	
      - rsqrt_grad算子TBE版本的整体流程图如下图所示：

```mermaid
flowchart TD
    A([开始]) --> B[获取 input_y 的数据类型 dtype_input_y]
    B --> C[设置 rsqrt_const]
    
    C --> D{dtype_input_y 是 int8 或 float16?}
    D -- 是 --> E[重设 rsqrt_const 为 float32 类型]
    E --> F[将 input_y 转为 float32]
    F --> G[将 input_dy 转为 float32]
    D -- 否 --> H[保持原始类型]
    
    G --> I[计算 res_vmul = input_y * input_y]
    H --> I
    I --> J[计算 res_vmul1 = res_vmul * input_y]
    J --> K[计算 res_vmul2 = res_vmul1 * input_dy]
    K --> L[计算 res = res_vmul2 * rsqrt_const]
    
    L --> M{dtype_input_y 是 int8/int32/float16?}
    M -- 是 --> N[将 res 转回原始 dtype]
    M -- 否 --> O[保持当前类型]
    N --> P[返回 res]
    O --> P
    P --> Q([结束])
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

参考ops-math/math/rsqrt_grad，使用op::SqrtGrad图模式，调用此算子。

### 需求总体设计	

#### host侧设计

1. 分核策略	
   1. 优先使用满核的原则。
   2. 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
   3. 如果核间不能均分，需要将余出的数据块分配到前几个核上。
   4. 数据量很小时，直接使用单核处理，不再用多核。

2. 数据分块和内存优化策略	
   单core内切分策略
   1. 充分使用UB空间的原则。
   2. 需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

3. tilingKey规划策略	
   1. 只用一个tilingKey。

#### kernel侧设计	
   1. kernel侧实现描述	
      - 进行Init和Process两个阶段，其中Process包括搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
      - 从GM搬入 input_y 和 input_dy 到UB中。
      - 如果输入时int8或float16，需要将input_y和input_dy转为float32
      - 核心计算（向量化操作）：
          1. res_vmul  = input_y × input_y    # 计算 y²
          2. res_vmul1 = res_vmul × input_y    # 计算 y³ (y² × y)
          3. res_vmul2 = res_vmul1 × input_dy  # 计算 y³·dy
          4. res = res_vmul2 × rsqrt_const     # 乘系数：-0.5 × y³·dy
      - 如果输入时int8或int32或float16，需要将res转为float32
      - 将UB中的tensor搬出到Global Memory中。
   2. AscendC实现流程图	
   rsqrt_grad算子流程见下图。

```mermaid
flowchart TD
    A([开始]) --> B[获取 input_y 的数据类型 dtype_input_y]
    B --> C[设置 rsqrt_const]
    
    C --> D{dtype_input_y 是 int8 或 float16?}
    D -- 是 --> E[重设 rsqrt_const 为 float32 类型]
    E --> F[将 input_y 转为 float32]
    F --> G[将 input_dy 转为 float32]
    D -- 否 --> H[保持原始类型]
    
    G --> I[计算 res_vmul = input_y * input_y]
    H --> I
    I --> J[计算 res_vmul1 = res_vmul * input_y]
    J --> K[计算 res_vmul2 = res_vmul1 * input_dy]
    K --> L[计算 res = res_vmul2 * rsqrt_const]
    
    L --> M{dtype_input_y 是 int8/int32/float16?}
    M -- 是 --> N[将 res 转回原始 dtype]
    M -- 否 --> O[保持当前类型]
    N --> P[返回 res]
    O --> P
    P --> Q([结束])
```

#### AscendC实现流程图与TBE流程图存在的差异点和原因


### 支持硬件

| 产品                                                                            | 是否支持 |
| :------------------------------------------------------------------------------ | :------: |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |


### 算子约束限制

| 参数名 | 类别     | 描述       | 数据类型                            | 数据格式 |
| :----- | :------- | :--------- | :---------------------------------- | :------- |
| y      | 输入张量 | 输入张量。 | BF16、FLOAT16, FLOAT32、INT32、INT8 | ND       |
| dy     | 输入张量 | 输入张量。 | BF16、FLOAT16, FLOAT32、INT32、INT8 | ND       |
| z      | 输出张量 | 输出张量。 | BF16、FLOAT16, FLOAT32、INT32、INT8 | ND       |


## 特性交叉分析

无

## 可维可测分析	

### 精度标准/性能标准

精度不低于TBE，性能不低于TBE

### 兼容性分析

无
