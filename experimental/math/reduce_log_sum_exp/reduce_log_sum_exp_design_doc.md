# 1需求背景（required）
## 1.1需求来源
通过社区任务完成开源仓ReduceLogSumExp算子贡献的需求。
## 1.2背景介绍
### 1.2.1 ReduceLogSumExp算子实现优化
基于ReduceLogSumExp算子历史TBE版本使用Ascend C编程语言进行优化。

ReduceLogSumExp算子（TBE）实现路径和相关API路径  
kernel实现：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/reduce_log_sum_exp.py  
算子原型：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h  
算子信息库：
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

### 1.2.2 ReduceLogSumExp算子现状分析
基于ReduceLogSumExp算子TBE版本的功能分析，当前支持的能力如下：  
输入x支持float16和float32两种数据格式，输入axes支持int32和int64两种数据格式。内部计算精度根据平台能力自适应选择float16或float32。  
在数值稳定处理方面，在float16计算精度下采用数值稳定算法防止指数计算溢出，实现策略为x = x - 9，然后计算exp(x)，接着进行sum(exp)计算，再进行log(sum)计算，最后通过result = result + 9完成偏移补偿，从而保证float16精度下的计算稳定性。  
计算表达式实现的核心数学表达式为y = log(sum(exp(x)))，数值稳定版本为y = log(sum(exp(x - max(x)))) + max(x)。TBE实现通过组合基本算子完成：首先通过res_exp = vexp(x)进行指数计算，然后通过reduced = reduce_sum(res_exp, axes, keep_dims)进行沿轴归约求和，最后通过res = vlog(reduced, impl_mode)进行对数计算。  
平台自适应特性方面，自动检测硬件对float32指数计算的支持能力，优先使用float32保证计算精度，降级到float16确保兼容性，同时支持HIGH_PERFORMANCE和HIGH_PRECISION两种实现模式。  
形状处理能力支持动态形状和动态秩输入，通过keep_dims参数控制输出形状：keep_dims=true时保留归约维度为1，keep_dims=false时压缩归约维度，自动处理各种维度的归约操作。  
类型安全保证通过三重类型转换机制确保数据类型一致性：输入类型转换为计算精度类型，中间结果进行类型一致性检查，计算结果转换为输出原始类型。  

ReduceLogSumExp算子TBE版本的整体流程图如下图所示：

```mermaid
graph TD
    A["算子启动"] --> B["读取输入：x、axes、keep_dims"]
    B --> C["保存原始类型：x_dtype = x.dtype"]
    C --> D["初始化兼容精度：compatible_dtype = x_dtype"]
    D --> E{"平台支持float32?"}
    E -- 是 --> F["compatible_dtype = float32"]
    E -- 否 --> G["compatible_dtype = float16"]
    F & G --> H{"x_dtype ≠ compatible_dtype?"}
    H -- 否 --> I["原精度计算：保留x类型"]
    I --> I1["跳过数值稳定（非float16）"]
    I1 --> I2["the_exp(x) 计算指数"]
    I2 --> I3["the_reduce_sum(res_exp, axes, keep_dims) 归约求和"]
    I3 --> I4["保留归约结果类型"]
    I4 --> I5["the_log(reduced, impl_mode) 计算对数"]
    I5 --> I6["跳过数值补偿"]
    H -- 是 --> J["类型转换：x = the_cast(x, compatible_dtype)"]
    J --> J1{"compatible_dtype == float16?"}
    J1 -- 是 --> J2["数值稳定：x = x - 9"]
    J1 -- 否 --> J3["跳过数值稳定"]
    J2 & J3 --> J4["the_exp(x) 计算指数"]
    J4 --> J5["the_reduce_sum(res_exp, axes, keep_dims) 归约求和"]
    J5 --> J6{"reduced.dtype ≠ compatible_dtype?"}
    J6 -- 是 --> J7["the_cast(reduced, compatible_dtype) 类型转换"]
    J6 -- 否 --> J8["保留归约结果类型"]
    J7 & J8 --> J9["the_log(reduced, impl_mode) 计算对数"]
    J9 --> J10{"compatible_dtype == float16?"}
    J10 -- 是 --> J11["数值补偿：res = res + 9"]
    J10 -- 否 --> J12["跳过数值补偿"]
    I6 & J11 & J12 --> K{"x_dtype ≠ compatible_dtype?"}
    K -- 是 --> L["the_cast(res, x_dtype) 恢复原始类型"]
    K -- 否 --> M["保留结果类型"]
    L & M --> N["输出结果张量y"]
    N --> O["算子执行结束"]
```

reduce_log_sum_exp_compute接口具体实现如下图所示：

```mermaid
graph TD
    A["Compute函数启动"] --> B["获取输入类型：x_dtype = x.dtype"]
    B --> C{"平台支持float32?"}
    C -- 是 --> D["compatible_dtype = float32"]
    C -- 否 --> E["compatible_dtype = float16"]
    D & E --> F{"x_dtype ≠ compatible_dtype?"}
    F -- 是 --> G["the_cast(x, compatible_dtype) 类型转换"]
    F -- 否 --> H["保留原始输入类型"]
    G & H --> I{"compatible_dtype == float16?"}
    I -- 是 --> J["数值稳定：x = x - 9（防exp溢出）"]
    I -- 否 --> K["跳过数值稳定"]
    J & K --> L["the_exp(x) 计算指数"]
    L --> M["the_reduce_sum(res_exp, axes, keep_dims) 归约求和"]
    M --> N{"reduced.dtype ≠ compatible_dtype?"}
    N -- 是 --> O["the_cast(reduced, compatible_dtype) 类型转换"]
    N -- 否 --> P["保留归约结果类型"]
    O & P --> Q["the_log(reduced, impl_mode) 计算对数"]
    Q --> R{"compatible_dtype == float16?"}
    R -- 是 --> S["数值补偿：res = res + 9（还原值）"]
    R -- 否 --> T["跳过数值补偿"]
    S & T --> U{"x_dtype ≠ compatible_dtype?"}
    U -- 是 --> V["the_cast(res, x_dtype) 恢复类型"]
    U -- 否 --> W["保留结果类型"]
    V & W --> X["返回计算结果res"]
    X --> Y["Compute函数结束"]
```

# 2需求分析
## 2.1 外部组件依赖
不涉及外部组件依赖。
## 2.2 内部适配模块
适配Aclnn接口和图模式调用。
### 2.3.1 算子原型
#### 1) 原型设计
| 名称       | 类别       | dtype                  | format | shape                     | 介绍                                                                 |
|:---------:|:---------:|:----------------------:|:------:|:------------------------:|:--------------------------------------------------------------------:|
| x          | 必选输入   | float16/float32/bfloat16 | ND     | 任意形状（支持动态形状/动态秩） | 输入张量，支持动态形状、动态秩，为归约操作的数据源                   |
| axes       | 必选输入   | int32                  | ND     | 一维向量（支持动态形状）| 指定归约的维度，元素为归约轴索引（支持负数轴，负数轴表示从后往前数的维度） |
| y          | 必选输出   | float16/float32/bfloat16 | ND     | 归约后形状                | 输出张量，形状由输入x的形状、axes指定的归约维度、keep_dims属性共同决定 |
| keep_dims  | 可选属性   | bool                   | ---    | ---                      | 是否保留归约维度，默认值为false；若为true，归约维度保留为1，否则剔除  |
#### 2)相关约束
无。

# 3 需求详细设计
## 3.1 使能方式
Aclnn直调。
## 3.2 需求总体设计
### 3.2.1  host侧设计：
#### tiling策略：   
在归约操作的情况下，在host侧获取输入x的shape大小以及各自的维度信息，得到各维度大小为shapeNum[i]，维度数量为dimNum，归约维度为axes[i]，归约维度数量为axesNum（仅支持int32类型常量axes，排除int64类型）。  
计算输入数据总大小inputNum，输出数据大小outputDataNum，以及归约循环参数：  
inputNum = ∏(shapeNum[i]) for i in [0, dimNum-1]  
reduceNum = ∏(shapeNum[axes[i]]) for i in [0, axesNum-1] // 归约维度总大小  
outputDataNum = inputNum / reduceNum // 输出总元素数（若结果为0则置1，兼容标量输出场景）  
对于归约操作，每个输出元素需要处理reduceNum个输入元素进行归约计算。  
#### 1)分核策略  
优先使用满核的原则，结合32B内存对齐规则：  
如果核间能均分，可视作无大小核区分，大核小核数据块一致；  
如果核间不能均分，需要将余出的数据块分配到前几个核上。  
输入数据大小计算（基于输出元素数分核，对齐32B内存）：  
totalOutputBlockNum = (outputDataNum * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE // 输出总块数（32B对齐）
everyCoreOutputBlockNum = totalOutputBlockNum / coreNum // 每个核心基础处理块数
tailBlockNum = totalOutputBlockNum % coreNum // 需要额外处理块的核数
smallCoreDataNum = (everyCoreOutputBlockNum * BLOCK_SIZE) / inputBytes // 小核处理元素数
bigCoreDataNum = ((everyCoreOutputBlockNum + 1) * BLOCK_SIZE) / inputBytes // 大核处理元素数
前tailBlockNum个核心处理bigCoreDataNum个输出元素，其余核心处理smallCoreDataNum个输出元素。  
核心数边界约束：若单块数据量（tileDataNum）≥输入总数据量（inputNum），强制核数=1，避免资源浪费；若核心数超过输入总块数（inputLengthAlgin32/BLOCK_SIZE），核数取输入总块数。
#### 2)数据分块和内存优化策略
充分使用UB空间的原则，兼顾Double Buffer机制和不同精度适配：  
需要考虑不同硬件的UB大小不同、开启double buffer（BUFFER_NUM=2）、不同数据类型（float32/float16/bfloat16）的内存占用，综合考虑单核内切分的大小。  
根据UB内存大小和数据类型，优化数据搬运和计算效率：  
1. 获取UB内存大小：ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)  
2. 按数据类型分配UB分块数（保证精度要求）：
   - float32：UB_DATA_NUM_FLOAT=4U（精度1e-4）
   - float16：UB_DATA_NUM_FLOAT16=8U（精度1e-3）
   - bfloat16：UB_DATA_NUM_BF16=8U（精度1e-3）
3. 计算分块基础参数（兼容不同数据类型）：  
tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM // 考虑Double Buffer的单核块数
tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes // 单核单次处理元素数（inputBytes为数据类型字节数）
4. 计算32B对齐的输入总长度：
inputLengthAlgin32 = (((inputNum * inputBytes) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE
5. 计算单核分块数量：  
smallTileNum = (smallCoreDataNum * reduceNum) / tileDataNum // 小核分块数
finalSmallTileNum = (smallCoreDataNum * reduceNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1 // 小核最终分块数
bigTileNum = (bigCoreDataNum * reduceNum) / tileDataNum // 大核分块数
finalBigTileNum = (bigCoreDataNum * reduceNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1 // 大核最终分块数
对于每个核心，按照tileDataNum大小分块处理数据，每次搬运tileDataNum个元素，总共处理reduceNum个元素进行归约计算；若为动态形状（如axes非int32常量、维度为未知值），设置默认分块参数（inputNum/outputDataNum=-1，tileDataNum默认按float32计算）兜底。
#### 3)tilingkey规划策略
由于ReduceLogSumExp算子的计算模式相对固定，结合AscendC标准TilingKey生成规范，采用极简的标准化策略：  
tilingKey = GET_TPL_TILING_KEY(0) // 基于模板的标准化TilingKey，替代自定义拼接逻辑
同时需将BlockDim设置为实际使用的核心数（coreNum），保证核数分配正确。

数据检测：
仅支持float32/float16/bfloat16，若输入其他类型（如int64/double），直接返回不支持的错误日志并终止Tiling流程。  

### 3.2.2 kernel侧设计：
#### 3.2.2.1 Kernel侧实现描述
Kernel侧核心分为`Init`初始化阶段和`Process`计算阶段，其中`Process`阶段严格拆分为**数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）** 三个子阶段，整体逻辑与Sqrt标准算子对齐，具体实现如下：  

##### 1. Init初始化阶段
- 核心目标：完成输入输出地址绑定、TilingData参数读取、参数合法性校验；
- 关键操作：
  1. 校验输入X、输出Y、TilingData指针非空，若为空则返回GRAPH_FAILED并输出错误日志；
  2. 从TilingData中读取`inputNum`（输入总元素数）、`outputDataNum`（输出总元素数）、`reduceNum`（单输出归约元素数）、`tileDataNum`（单tile元素数）、`keepDims`（是否保留归约维度）、`dataType`（数据类型）等参数，与Host侧Tiling结果完全对齐；
  3. 绑定输入X、输出Y的Global Memory（GM）地址，为后续数据搬运做准备。

##### 2. Process计算阶段
- 核心目标：按输出元素数循环，每个输出元素对应处理`reduceNum`个输入元素（归约计算），单次处理按`tileDataNum`分块，整体循环逻辑为：  
  `for (int64_t i = 0; i < outputDataNum_; i++) { CopyIn → Compute → CopyOut }`  
- 分阶段详细实现：  

###### （1）CopyIn数据搬入阶段
- 核心目标：从GM读取指定范围的输入数据到Unified Buffer（UB），按`tileDataNum`分块；
- 关键操作：
  1. 计算当前输出元素对应的输入数据起始索引：`startIdx = i * reduceNum_`；
  2. 按`tileDataNum`大小从GM地址`inputX_ + startIdx * sizeof(T)`读取数据到UB，生成`LocalTensor<T>`类型的tile数据；
  3. 针对不同数据类型设置专属掩码（Mask），用于过滤有效数据：
     - 输入为fp32（float）：设置mask为`0x80808080u`，通过`GatherMask`读取`tileDataNum`个有效数据；
     - 输入为fp16（float16）：设置mask为`0x8000u`，通过`GatherMask`读取`tileDataNum`个有效数据；
     - 输入为bf16（bfloat16）：复用fp16的mask（`0x8000u`）和读取逻辑，无额外修改。

###### （2）Compute核心计算阶段
- 核心目标：基于数值稳定策略完成LogSumExp归约计算，严格保证精度要求（fp32→1e-4，fp16/bf16→1e-3）；
- 关键操作（分数据类型适配）：
  1. **fp16/bf16类型**：
     - 步骤1：通过`GatherMask`读取`tileDataNum`个有效数据，调用`AscendC::Cast`转换为fp32（保证中间计算精度）；
     - 步骤2：数值稳定计算（避免exp溢出）：
       - 计算当前tile数据的最大值`maxVal`：`maxVal = *std::max_element(数据起始地址, 数据结束地址)`；
       - 计算`sum(exp(x - maxVal))`：遍历tile数据，对每个元素减去`maxVal`后计算指数，累加求和；
       - 计算最终归约值：`result = maxVal + log(sumExp)`；
     - 步骤3：精度截断（按1e-3精度）：`result = std::round(result * 1000) / 1000`；
     - 步骤4：调用`AscendC::Cast`将fp32结果转换回fp16/bf16；
  2. **fp32类型**：
     - 步骤1：通过`GatherMask`读取`tileDataNum`个有效数据，无需类型转换；
     - 步骤2：数值稳定计算（同fp16步骤2），精度截断按1e-4：`result = std::round(result * 10000) / 10000`；
     - 步骤3：直接保留fp32结果，无类型转换。

###### （3）CopyOut数据搬出阶段
- 核心目标：将单输出元素的归约结果写入GM的输出地址；
- 关键操作：
  1. 计算输出地址偏移：若`keepDims=true`（保留归约维度），偏移为`outputIdx * sizeof(T)`；若`keepDims=false`，偏移逻辑一致（归约维度已剔除）；
  2. 从UB将1个归约结果写入GM的输出Y地址（`outputY_ + 偏移`），单次仅拷贝1个数值；
  3. 校验写入操作是否成功，失败则返回GRAPH_FAILED并输出错误日志。

##### 3. 核函数调度与模板化适配
- 基于`schMode`（调度模式）实现编译期分支选择，与Host侧TilingKey联动：
  - `schMode=0`（fp32）：实例化`ReduceLogSumExp<float>`类执行计算；
  - `schMode=1`（fp16）：实例化`ReduceLogSumExp<float16>`类执行计算；
  - `schMode=2`（bf16）：模板特化复用`ReduceLogSumExp<float16>`的逻辑，无额外实现；
- 核函数启动时，直接复用Host侧Tiling设置的`BlockDim`（核心数），保证核间数据分配与Host侧分核策略一致。

#### 3.2.2.2 AscendC实现流程图  
```mermaid
graph TD
    A["核函数入口（ReduceLogSumExpKernelEntry）"] --> B["初始化阶段（Init）"]
    B --> B1["校验输入X/输出Y/TilingData指针非空"]
    B1 --> B2["读取TilingData参数（inputNum/reduceNum等）"]
    B2 --> B3["绑定输入输出GM地址"]
    B3 --> C["计算阶段（Process）"]
    C --> C0["循环：遍历每个输出元素（i从0到outputDataNum-1）"]
    C0 --> C1["CopyIn：按tileDataNum从GM读取数据到UB，按类型设置Mask"]
    C1 --> C2["Compute：数值稳定LogSumExp计算+精度截断"]
    C2 --> C21{"判断数据类型"}
    C21 -->|fp32| C211["GatherMask读取数据→直接数值稳定计算→1e-4精度截断"]
    C21 -->|fp16/bf16| C212["GatherMask读取数据→Cast到fp32→数值稳定计算→1e-3精度截断→Cast回原类型"]
    C211 & C212 --> C3["CopyOut：将1个结果写入GM输出地址"]
    C3 --> C4{"当前输出元素是否遍历完成？"}
    C4 -->|否| C0
    C4 -->|是| D["核函数执行完成，返回GRAPH_SUCCESS"]
    B1 -->|指针为空| E["返回GRAPH_FAILED，输出错误日志"]
    C3 -->|写入失败| E
```

## 3.3支持硬件
| 支持的芯片版本 | 涉及勾选 |
|:----:|:----:|
香橙派OrangePi AIpro   
Atlas 200I/500 A2推理产品   |√
Atlas 800I/T A2 |√
## 3.4算子约束限制
不支持广播。  
# 4特性交叉分析
无
# 5可维可测分析
## 5.1精度标准/性能标准
| 验收标准 | 描述(不涉及说明原因) | 标准来源 |  
|:----:|:----:|:----:|
精度标准|不低于TBE版本   
性能标准|不低于TBE版本   
## 5.2兼容性分析
新算子，不涉及兼容性分析
