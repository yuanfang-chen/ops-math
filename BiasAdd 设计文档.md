# BiasAdd 算子设计文档

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

**算子功能**：为输入张量的每一个元素加上一个偏差值，bias 沿 C 维度进行广播。

**计算公式**：

$$out_i = x_i + bias_i$$

### 1.3 BiasAdd 算子实现优化

| 资源类型             | 路径                                                                                                     |
| -------------------- | -------------------------------------------------------------------------------------------------------- |
| TBE Kernel 实现      | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/bias_add.py`    |
| 算子原型             | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/bias_add.h`                         |
| 算子信息库           | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/bias_add.ini` |

### 1.4 BiasAdd 算子现状分析

#### 1.4.1 TBE 算子支持的数据类型和数据格式

| 参数        | 数据类型                              | 数据格式                    |
| ----------- | ------------------------------------- | --------------------------- |
| 输入 x      | BFLOAT16, FLOAT16, FLOAT32, INT32     | NCHW, NHWC, NCDHW, NDHWC, ND |
| 输入 bias   | 与 x 一致                             | ND（固定）                  |
| 输出 y      | 与 x 一致                             | 与 x 一致                   |

#### 1.4.2 TBE 算子实现描述

##### 1.4.2.1 参数校验与初始化阶段

TBE 算子在入口函数中进行全面的参数校验：

**输入参数校验**：
- 校验输入 x 的 rank >= 2，确保输入为有效张量
- 校验 bias 的 rank == 1，确保 bias 为一维向量
- 校验数据类型一致性：x、bias、y 的数据类型必须相同
- 校验 C 维度匹配：bias 长度必须等于 x 在 C 维度的大小
- 校验 data_format 属性，仅支持 NCHW、NHWC、NCDHW、NDHWC

**数据类型校验**：
- 支持的数据类型：BFLOAT16、FLOAT16、FLOAT32、INT32
- 不支持的数据类型：INT64、DOUBLE（任务书明确要求）

##### 1.4.2.2 Tiling 阶段

TBE 的 Tiling 阶段负责将输入数据划分为多个小块，以实现并行计算：

**分核策略**：
- 获取 AI Core 核心数量 `total_core_num`
- 根据输入数据量计算需要的核心数
- 大 shape 场景采用满核策略
- 小 shape 场景自动调整核心分配

**分核计算公式**：
```
# 计算总元素数
total_elements = prod(x.shape)

# 计算每个核心处理的元素数
elements_per_core = ceil(total_elements / core_num)

# 对齐到 32 字节
# 32 字节对齐是 AI Core 数据搬运的基本要求
# 对于不同数据类型，对齐元素数不同：
#   - float32/int32:  32/4 = 8 个元素
#   - float16/bfloat16: 32/2 = 16 个元素
align_elements = 32 / sizeof(dtype)
elements_per_core = ceil(elements_per_core / align_elements) * align_elements

# 计算实际使用的核心数
used_core_num = ceil(total_elements / elements_per_core)
```

**数据切分策略**：
- 根据输入 shape 计算 `total_elements`
- 计算每个核心处理的数据量 `elements_per_core`
- 考虑 32 字节对齐要求进行数据切分（每个数据块元素数需为 8 的倍数）
- 生成 Tiling 参数供 Kernel 使用

**Tiling 参数结构**：
```python
tiling_param = {
    'total_elements': total_elements,       # 总元素数
    'core_num': used_core_num,              # 使用核心数
    'elements_per_core': elements_per_core, # 每核心元素数
    'bias_length': bias_length,             # bias 长度
    'c_axis': c_axis,                       # C 维度位置
    'block_length': elements_per_core,      # 每块数据长度
}
```

##### 1.4.2.3 广播处理阶段

TBE 中 bias 广播处理的核心逻辑：

**确定 C 维度位置**：
- 根据 data_format 属性确定 C 维度位置：
  - **NCHW/NCDHW**：C 维度在位置 1（x.shape[1]）
  - **NHWC/NDHWC**：C 维度在位置 -1（x.shape[-1]）
  - **ND 格式**：根据 data_format 属性判断 C 维度位置

**创建广播 shape**：
- NCHW 格式：`[1, C, 1, 1]`
- NHWC 格式：`[1, 1, 1, C]`
- NCDHW 格式：`[1, C, 1, 1, 1]`
- NDHWC 格式：`[1, 1, 1, 1, C]`

**TBE broadcast 接口使用**：
```python
# TBE broadcast 接口参数说明
# broadcast(input_tensor, output_shape, output_dtype=None, name="broadcast")
# 参数：
#   - input_tensor: 输入张量，即 bias 向量
#   - output_shape: 广播后的目标形状，如 [1, C, 1, 1]
#   - output_dtype: 输出数据类型，默认与输入一致
#   - name: 算子名称

# 示例：将 bias 广播到与 x 相同的 shape
bias_broadcast = tbe.broadcast(bias, broadcast_shape, output_dtype=dtype)
```

**广播实现**：
- 使用 TBE 的 `broadcast` 接口扩展 bias 维度
- 广播后的 bias shape 与 x 的 shape 在非 C 维度上为 1，C 维度保持不变
- 广播操作在 UB 中完成，避免额外的内存开销

##### 1.4.2.4 计算执行阶段

TBE 计算阶段的核心流程：

**数据搬运**：
- 从 Global Memory 搬运输入 x 到 UB（Unified Buffer）
- 从 Global Memory 搬运 bias 到 UB，同时完成广播
- 数据搬运需满足 32 字节对齐要求

**TBE vadd 指令使用**：
```python
# TBE vadd 指令参数说明
# vadd(lhs, rhs, output, high_precision=False, name="vadd")
# 参数：
#   - lhs: 左操作数张量（输入 x）
#   - rhs: 右操作数张量（广播后的 bias）
#   - output: 输出张量（结果 y）
#   - high_precision: 是否使用高精度模式，默认 False
#   - name: 算子名称

# 示例：执行逐元素加法
y = tbe.vadd(x, bias_broadcast, high_precision=False)
```

**计算逻辑**：
- 在 UB 中执行逐元素加法：`y = x + bias_broadcast`
- 使用 TBE 的 `vadd` 指令进行向量加法
- 支持多核并行计算，每个核心处理 `elements_per_core` 个元素

**结果搬运**：
- 将计算结果从 UB 搬运到 Global Memory
- 输出 shape 与输入 x 相同

##### 1.4.2.5 内存管理

TBE 内存管理策略：

**UB 内存分配**：
- UB 空间需容纳输入 x、广播后 bias、输出 y 三份数据
- 根据数据类型计算每份数据占用的空间
- 自动计算最优的数据分块大小

**内存优化**：
- 小 shape 场景：一次性处理全部数据
- 大 shape 场景：分块处理，循环搬运计算
- 复用 UB 空间减少内存占用

#### 1.4.3 TBE 算子实现流程图

```mermaid
flowchart TD
    A[开始：执行 BiasAdd 算子入口函数] --> B[参数校验]
    
    subgraph B [参数校验]
        B1[检查 x rank >= 2]
        B2[检查 bias rank == 1]
        B3[检查数据类型一致性]
        B4[检查 C 维度匹配]
        B5[检查 data_format 合法性]
    end
    
    B --> C[确定 C 维度位置]
    
    subgraph C [确定 C 维度位置]
        C1[解析 data_format 属性]
        C2[NCHW/NCDHW: axis=1]
        C3[NHWC/NDHWC: axis=-1]
        C4[ND: 根据属性判断]
    end
    
    C --> D[广播处理]
    
    subgraph D [广播处理]
        D1[创建广播 shape]
        D2[扩展 bias 维度]
    end
    
    D --> E[逐元素加法]
    E --> E1[y = x + bias_broadcast]
    
    E1 --> F[输出结果]
    F --> F1[输出 y，shape 与 x 相同]
    
    F1 --> G[结束]
    
    style A fill:#e1f5fe
    style G fill:#e8f5e9
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#fff3e0
    style E1 fill:#f3e5f5
    style F1 fill:#e8f5e9
```

---

## 二、需求分析

### 2.1 外部组件依赖

| 依赖项     | 说明                                                     |
| ---------- | -------------------------------------------------------- |
| ATVOSS 库  | 广播模板库，提供 BroadcastSch、BroadcastBaseTiling 等模板 |
| AscendC    | 算子开发语言及运行时 API                                 |
| CANN 框架  | Ascend Computing Architecture，提供算子注册和调用机制   |

### 2.2 内部适配模块

| 模块                   | 作用                                           |
| ---------------------- | ---------------------------------------------- |
| BroadcastBaseTiling    | 广播 Tiling 模板，自动计算分核和数据切分策略   |
| BroadcastSch           | 广播调度器，执行 CopyInBrc→Add→CopyOut 流程    |
| InferShape4Elewise     | 逐元素算子形状推导，用于 InferShape 实现       |
| BiasAddCompileInfo     | 编译信息结构体，存储 coreNum、ubSize 等        |

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

**输入输出定义**：

| 参数名 | 类型   | 数据类型                           | 数据格式                    | shape    | 说明                |
| ------ | ------ | ---------------------------------- | --------------------------- | -------- | ------------------- |
| x      | 输入   | BFLOAT16, FLOAT16, FLOAT32, INT32  | NCHW, NHWC, NCDHW, NDHWC, ND | rank ≥ 2 | 输入张量            |
| bias   | 输入   | 与 x 一致                          | ND                          | [C]      | 偏置向量，1 维张量  |
| y      | 输出   | 与 x 一致                          | 与 x 一致                   | 与 x 相同 | 输出张量            |

**属性定义**：

| 属性名      | 类型   | 默认值  | 说明                              |
| ----------- | ------ | ------- | --------------------------------- |
| data_format | string | "NHWC"  | 数据格式，支持 NCHW/NHWC/NCDHW/NDHWC |

**AI Core 配置项**：

| 配置项                        | 值    | 说明         |
| ----------------------------- | ----- | ------------ |
| DynamicCompileStaticFlag      | true  | 支持静态编译 |
| DynamicFormatFlag             | false | 不支持动态格式 |
| DynamicRankSupportFlag        | true  | 支持动态秩   |
| DynamicShapeSupportFlag       | true  | 支持动态 Shape |
| NeedCheckSupportFlag          | false | 不需要检查支持 |
| PrecisionReduceFlag           | true  | 精度递进     |

#### 2.3.2 动态特性支持

| 特性       | 是否支持 | 配置项                           |
| ---------- | -------- | -------------------------------- |
| 动态 Shape | ✔        | DynamicShapeSupportFlag = true   |
| 动态 Rank  | ✔        | DynamicRankSupportFlag = true    |
| 动态 Format | ❌       | DynamicFormatFlag = false        |

#### 2.3.3 二进制配置矩阵

共 **20** 种二进制组合：

| 数据类型   | 格式组合                          | 数量 |
| ---------- | --------------------------------- | ---- |
| BFLOAT16   | ND, NCHW, NHWC, NCDHW, NDHWC      | 5    |
| FLOAT16    | ND, NCHW, NHWC, NCDHW, NDHWC      | 5    |
| FLOAT32    | ND, NCHW, NHWC, NCDHW, NDHWC      | 5    |
| INT32      | ND, NCHW, NHWC, NCDHW, NDHWC      | 5    |

**二进制文件命名规则**：`BiasAdd_{dtype}_{format}`，如 `BiasAdd_FLOAT16_NCHW`

#### 2.3.4 算子约束

| 约束项         | 约束条件                             | 错误日志                                                                 |
| -------------- | ------------------------------------ | ------------------------------------------------------------------------ |
| x rank         | >= 2                                 | `"the x shape rank must >= 2."`                                          |
| bias rank      | == 1                                 | `"the bias shape rank must equal to 1."`                                 |
| 数据类型一致性 | x、bias、y 数据类型必须完全相同      | `"dtype of x[%s] != dtype of bias[%s]."`                                 |
| C 维度匹配     | bias 长度必须等于 x 在 C 维度的大小  | `"C-dimension(x_shape[1]) must equal to bias length."`                   |
| data_format 合法性 | 仅支持 NCHW/NHWC/NCDHW/NDHWC    | `"[attr]data_format only support NCHW, NHWC, NCDHW, NDHWC."`            |

---

## 三、需求详细设计

### 3.1 使能方式

通过 ACLNN 接口调用：`aclnnBiasAdd`。

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

##### 3.2.1.1 分核策略

采用 ATVOSS 广播模板（`BroadcastBaseTiling`）自动管理分核：

- 优先使用满核原则
- 从平台信息获取 AIV 核心数
- 根据数据量动态调整核心分配
- 模板自动处理核心间负载均衡

```cpp
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
```

**BiasAddCompileInfo 结构体定义**：

```cpp
struct BiasAddCompileInfo {
    std::vector<int64_t> broadcastBiasShape;  // 广播后的 bias 形状
    uint64_t          coreNum;                // 核心数量
    uint64_t          ubSize;                 // UB 大小
    bool              isUnknownRank;          // 是否为未知秩
};
```

##### 3.2.1.2 数据分块和内存优化策略

**UB 内存使用策略**：

UB 空间分配原则：充分利用 UB 空间，支持输入 x、bias 和输出 y 三份数据。

内存优化级别：`MemLevel::LEVEL_2`，表示中等优化级别，模板自动管理内存复用。

**内存计算公式**：

设输入 x 的元素个数为 N，数据类型字节数为 sizeof(T)：

```
# 每块数据大小（字节）
blockSize = N × sizeof(T)

# UB 总需求（字节）
UB_required = blockSize × 3 = 3 × N × sizeof(T)

# 数据类型字节数
# float32:  sizeof(T) = 4 字节
# float16:  sizeof(T) = 2 字节
# bfloat16: sizeof(T) = 2 字节
# int32:    sizeof(T) = 4 字节

# 可用核心数计算
UB_capacity = ascendcPlatform.GetCoreMemSize(UB)  # 获取 UB 容量
total_core_num = ascendcPlatform.GetCoreNumAiv()  # 获取总核心数

# 根据数据量计算使用的核心数
max_elements_per_core = floor(UB_capacity / (3 × sizeof(T)))
used_core_num = min(total_core_num, ceil(N / max_elements_per_core))

# 每核心处理元素数
elements_per_core = ceil(N / used_core_num)
```

**UB 内存分配示意**：
```
UB 内存分配：
├── 输入 x 数据块：    blockSize 字节
├── 输入 bias 数据块： blockSize 字节（广播后）
└── 输出 y 数据块：    blockSize 字节

总 UB 使用量 = blockSize × 3
```

**数据搬移要求**：

- 数据搬移需满足 block 对齐要求（32 字节）
- 非对齐数据使用 DataCopyPad 接口

##### 3.2.1.3 TilingKey 规划策略

TilingKey 由 ATVOSS 模板根据数据量自动选择，使用 `GET_TPL_TILING_KEY` 宏：

```cpp
tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
```

TilingKey 由 `schMode` 决定，模板自动根据数据量和硬件资源选择最优调度模式。

##### 3.2.1.4 Tiling 数据类型分支

根据输入数据类型选择不同的模板实例化（命名空间为 `BiasAddOp`）：

```cpp
if (xDType == ge::DT_BF16 || xDType == ge::DT_FLOAT16) {
    BroadcastBaseTiling<BiasAddOp::BiasAddCompute<half>::OpDag> brcBaseTiling(context_);
} else if (xDType == ge::DT_FLOAT) {
    BroadcastBaseTiling<BiasAddOp::BiasAddCompute<float>::OpDag> brcBaseTiling(context_);
} else if (xDType == ge::DT_INT32) {
    BroadcastBaseTiling<BiasAddOp::BiasAddCompute<int32_t>::OpDag> brcBaseTiling(context_);
} else {
    OP_LOGE(context_->GetNodeName(), "input dtype is only support int32, float16, bf16, float!");
    return ge::GRAPH_FAILED;
}
```

##### 3.2.1.5 错误处理日志

| 错误条件                              | 错误日志                                                                                                                     |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| x rank < 2                            | `"the x shape rank must >= 2."`                                                                                              |
| bias rank != 1                        | `"the bias shape rank must equal to 1."`                                                                                     |
| data_format 不合法                    | `"[attr]data_format only support NCHW, NHWC, NCDHW, NDHWC."`                                                                 |
| x 与 bias dtype 不一致                | `"dtype of x[%s] != dtype of bias[%s]."`                                                                                     |
| x 与 output dtype 不一致              | `"dtype of x[%s] != dtype of output[%s]."`                                                                                   |
| ND 格式+NCHW/NCDHW 时 C 维度不匹配    | `"C-dimension(x_shape[1]) must equal to bias length when the format of x is ND and [attr]data_format is included in [NCHW, NCDHW]."` |
| ND 格式+NHWC/NDHWC 时 C 维度不匹配    | `"C-dimension(x_shape[-1]) must equal to bias length when the format of x is ND and [attr]data_format is included in [NHWC, NDHWC]."` |
| NCHW/NCDHW 格式 C 维度不匹配          | `"C-dimension(x_shape[1]) must equal to bias length."`                                                                       |
| NHWC/NDHWC 格式 C 维度不匹配          | `"C-dimension(x_shape[-1]) must equal to bias length."`                                                                      |
| x 格式不支持                          | `"the format of x is not supported."`                                                                                        |
| dtype 不支持                          | `"input dtype is only support int32, float16, bf16, float!"`                                                                 |
| InferBiasShape 失败                   | `"InferBiasShape error!"`                                                                                                    |

**不支持的数据类型说明**：
- **INT64**：任务书明确要求暂不支持
- **DOUBLE**：任务书明确要求暂不支持

##### 3.2.1.6 形状推导

形状推导使用逐元素算子的通用推导函数：

```cpp
static ge::graphStatus InferShape4BiasAdd(gert::InferShapeContext* context)
{
    OP_LOGI("Begin InferShape4BiasAdd");
    return Ops::Base::InferShape4Elewise(context);
}
```

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 Kernel 侧实现描述

采用 ATVOSS 广播模板（`BroadcastSch`）实现，包含 **CopyInBrc**、**Add**、**CopyOut** 三个阶段：

**CopyInBrc 阶段**：

- 从 GM 搬入输入 x 到 UB
- 从 GM 搬入输入 bias 到 UB，同时进行广播处理
- 广播规则：根据 Tiling 阶段计算的 broadcast shape 扩展 bias

**Compute 阶段**：

- 在 UB 中执行逐元素加法：`y = x + bias_broadcast`
- 使用 `Vec::Add` 模板接口

**CopyOut 阶段**：

- 将 UB 中的输出 y 搬出到 GM

**Kernel 入口函数**：

```cpp
template <uint64_t schMode>
__global__ __aicore__ void bias_add(GM_ADDR x, GM_ADDR bias, GM_ADDR y, 
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    using OpDag = BiasAddOp::BiasAddCompute<DTYPE_X>::OpDag;
    BroadcastSch<schMode, OpDag> sch(tiling);
    sch.Process(x, bias, y);
}
```

**说明**：

- `DTYPE_X` 宏由编译框架自动定义，表示输入 x 的数据类型（如 `float`、`half`、`int32_t` 等）
- `schMode` 模板参数由 Host 侧 Tiling 阶段确定并传递
- `BroadcastSch` 是 ATVOSS 库提供的广播调度器模板

##### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    subgraph GM [Global Memory]
        GM_X[GM: x]
        GM_bias[GM: bias]
        GM_y[GM: y]
    end
    
    subgraph UB [Unified Buffer]
        direction TB
        CopyInX[Vec::CopyInBrc<T><br/>从 GM 搬入 x]
        CopyInBias[Vec::CopyInBrc<T><br/>搬入并广播 bias]
        Add[Vec::Add<T><br/>y = x + bias_brc]
        CopyOut[Vec::CopyOut<T><br/>UB 搬出到 GM]
    end
    
    GM_X --> CopyInX
    CopyInX --> Add
    
    GM_bias --> CopyInBias
    CopyInBias --> Add
    
    Add --> CopyOut
    CopyOut --> GM_y
    
    style GM fill:#f5f5f5,stroke:#333,stroke-width:2px
    style UB fill:#e3f2fd,stroke:#333,stroke-width:2px
    style GM_X fill:#bbdefb
    style GM_bias fill:#bbdefb
    style GM_y fill:#c8e6c9
    style CopyInX fill:#fff3e0
    style CopyInBias fill:#fff3e0
    style Add fill:#f3e5f5
    style CopyOut fill:#fff3e0
```

##### 3.2.2.3 Ascend C 与 TBE 实现差异分析

| 差异点     | TBE 实现                           | Ascend C 实现                              | 原因说明                           |
| ---------- | ---------------------------------- | ------------------------------------------ | ---------------------------------- |
| 广播处理   | 显式计算广播 shape 后调用广播 API  | CopyInBrc 隐式处理广播                     | ATVOSS 模板封装了广播逻辑，代码更简洁 |
| 内存管理   | 手动管理中间 tensor                | 模板自动管理 UB 内存（MemLevel::LEVEL_2）  | 模板提供了统一的内存优化策略       |
| 分核策略   | 手动计算分核参数                   | BroadcastBaseTiling 自动计算               | 模板封装了分核逻辑，减少重复代码   |
| 代码结构   | 单一 compute 函数                  | DAG 图定义                                 | DAG 方式更易于优化和并行化         |

**核心差异原因**：

ATVOSS 是更高层的抽象模板，封装了广播、分核等通用逻辑，可复用于其他广播类算子，同时内置了针对 AI Core 的优化策略。

---

### 3.3 支持硬件

| 产品                                                        | AI 处理器型号   | 是否支持 |
| ----------------------------------------------------------- | --------------- | -------- |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 | ascend910b      | ✔        |

**平台配置代码**：

```cpp
this->AICore().AddConfig("ascend910b");
```

### 3.4 算子约束限制

| 约束项         | 约束条件                             |
| -------------- | ------------------------------------ |
| 输入 x 的 rank | 必须 >= 2                            |
| 输入 bias 的 rank | 必须 == 1                         |
| 数据类型一致性 | x、bias、y 的数据类型必须完全相同    |
| C 维度匹配     | bias 的长度必须等于 x 在 C 维度的大小 |
| data_format 属性 | 仅支持 NCHW、NHWC、NCDHW、NDHWC    |
| 输出 shape     | 与输入 x 保持一致                    |

---

## 四、特性交叉分析

### 4.1 数据类型与格式交叉

| 数据类型   | NCHW | NHWC | NCDHW | NDHWC | ND  |
| ---------- | ---- | ---- | ----- | ----- | --- |
| BFLOAT16   | ✔    | ✔    | ✔     | ✔     | ✔   |
| FLOAT16    | ✔    | ✔    | ✔     | ✔     | ✔   |
| FLOAT32    | ✔    | ✔    | ✔     | ✔     | ✔   |
| INT32      | ✔    | ✔    | ✔     | ✔     | ✔   |

### 4.2 动态 Shape 与格式交叉

| 场景       | NCHW | NHWC | ND  |
| ---------- | ---- | ---- | --- |
| 静态 Shape | ✔    | ✔    | ✔   |
| 动态 Shape | ✔    | ✔    | ✔   |
| 动态 Rank  | ✔    | ✔    | ✔   |

### 4.3 平台与数据类型交叉

| 平台                  | BFLOAT16 | FLOAT16 | FLOAT32 | INT32 |
| --------------------- | -------- | ------- | ------- | ----- |
| Atlas A2 (ascend910b) | ✔        | ✔       | ✔       | ✔     |

---

## 五、可维可测分析

### 5.1 精度标准/性能标准

**精度标准**：精度不低于 TBE

| 数据类型   | 相对误差 (rtol) | 绝对误差 (atol) |
| ---------- | --------------- | --------------- |
| float32    | 0.0001          | 0.0001          |
| float16    | 0.001           | 0.001           |
| bfloat16   | 0.004           | 0.004           |
| int32      | 0.0001          | 0.0001          |

**性能标准**：性能不低于 TBE

### 5.2 兼容性分析

#### 5.2.1 框架兼容性

| 框架         | 算子            | 兼容性                                   |
| ------------ | --------------- | ---------------------------------------- |
| TensorFlow   | BiasAdd         | 完全兼容，支持相同的 data_format 属性    |
| PyTorch      | add (bias 广播) | 功能等价                                 |

#### 5.2.2 API 兼容性

| 接口类型   | 支持 |
| ---------- | ---- |
| ACLNN 调用 | ✔    |

#### 5.2.3 向后兼容性

- 输出 shape 与输入 x 保持一致，保证下游算子兼容
- 数据类型不做隐式转换，保持精度一致性

