# Round算子设计方案

## 1. 需求背景 (Required)

### 1.1 需求来源

本需求来源于2025昇腾CANN训练营第二期开源贡献任务（Task ID: 27）。

### 1.2 背景介绍

**Round算子实现优化** 本任务旨在昇腾NPU（Atlas A2训练系列产品）上，基于**Ascend C**编程语言重构Round算子，以替换原有的TBE（Python DSL）实现。通过利用Ascend C的显式内存管理和流水线编排能力，在保证功能与基标算子完全一致的前提下，进一步提升算子的执行效率与维护性。

**核心目标**：

1. **功能对齐**：实现对 `float16`, `float32`, `bfloat16`, `int32` 数据类型的支持，计算逻辑需与基标TBE算子保持严格一致（即对输入数据进行四舍五入取整，向最近偶数舍入）。
2. **性能优化**：充分利用AI Core的算力资源，通过多核并行与流水线掩盖技术，确保性能指标不低于原有TBE实现的95%。

### 1.3 算子实现路径与参考

- **TBE Kernel实现**： `/usr/local/Ascend/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/round.py`
- **算子原型定义**： `/usr/local/Ascend/latest/opp/built-in/op_proto/inc/round.h`
- **算子信息库**： `/usr/local/Ascend/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`

### 1.4 Round算子现状分析

#### 1.4.1 算子信息库配置

根据 `aic-ascend910b-ops-info-legacy.json` 中Round算子的定义：

```json
"Round":{
    "attr":{
        "list":"decimals"
    },
    "attr_decimals":{
        "defaultValue":"0",
        "paramType":"optional",
        "type":"int",
        "value":"all"
    },
    "dynamicCompileStatic":{
        "flag":"true"
    },
    "dynamicRankSupport":{
        "flag":"true"
    },
    "dynamicShapeSupport":{
        "flag":"true"
    },
    "input0":{
        "dtype":"bfloat16,float16,float,int32",
        "name":"x",
        "paramType":"required"
    },
    "op":{
        "pattern":"formatAgnostic"
    },
    "output0":{
        "dtype":"bfloat16,float16,float,int32",
        "name":"y",
        "needCompile":"true",
        "paramType":"required",
        "shape":"all"
    },
    "slicePattern":{
        "value":"elemwise"
    }
}
```

**关键配置说明**：

- **支持数据类型**：`bfloat16`, `float16`, `float(float32)`, `int32`
- **属性**：`decimals`（可选，默认值为0，用于指定保留的小数位数）
- **格式无关**：`formatAgnostic` 表示算子与数据格式无关
- **动态特性**：支持动态Shape、动态Rank、动态编译静态

#### 1.4.2 基标TBE算子逻辑分析

经过对基标算子源码 `dynamic/round.py` 的详细分析，Round算子的核心处理逻辑如下：

**TBE源码关键片段**：

```python
# Nano平台专用计算函数
def round_compute_nano_fp16(x, decimals):
    shape = x.shape
    data_pow = tbe.broadcast(tvm.const(10 ** decimals, "float16"), shape, "float16")
    negative_data_pow = tbe.broadcast(tvm.const(10 ** -decimals, "float16"), shape, "float16")
    scale_x = tbe.vmul(x, data_pow)
    round_scale_x = tbe.round(scale_x, "int16")
    round_scale_x = tbe.cast_to(round_scale_x, "float16")
    res = tbe.vmul(round_scale_x, negative_data_pow)
    return res

def round_compute_nano(x, decimals):
    shape = x.shape
    x_abs = tbe.vabs(x)
    limit = tbe.vcmp(x_abs, tbe.broadcast(tvm.const(1024, "float16"), shape, "float16"), "ge", "bit")
    res = tbe.vsel(limit, tbe.cast_to(tbe.round(x, "int16"), "float16"), round_compute_nano_fp16(x, decimals))
    return res

# 主计算函数
@register_operator_compute("Round", op_mode="dynamic", support_fusion=True, support_bfp16=True)
def round_compute(x, y, decimals=0, kernel_name="round"):
    attr_decimals = get_attr_by_cls(decimals, OpAttr(0, "decimals", "Int", 0), "int32")
    dtype_x = x.dtype.lower()
    
    # Int32特殊处理：广播0值后与输入相加，等效于直接返回原值
    if dtype_x == "int32":
        zero = tvm.const(0, dtype_x)
        input_data_one = tbe.broadcast(zero, x.shape, dtype_x)
        result = tbe.vadd(x, input_data_one)
        return result

    # 平台适配：不支持当前dtype则转为float16
    if not tbe_platform.api_check_support("tbe.dsl.round", dtype_x):
        x = tbe.cast_to(x, "float16")

    # decimals非零时的处理（支持指定小数位数）
    if attr_decimals != 0:
        if is_nano():
            res = round_compute_nano(x, decimals)
        else:
            res = tbe.round(x, dtype_x, attr_decimals)
        return res

    # decimals为0时的标准Round处理
    if tbe_platform.api_check_support("tbe.dsl.round", "f322f32"):
        x_f32 = tbe.cast_to(x, "float32")
        res = tbe.round(x_f32, "float32")
    else:
        if is_nano():
            res = tbe.round(x, "int16")
        else:
            res = tbe.round(x)
    res = tbe.cast_to(res, dtype_x)
    return res
```

**TBE实现逻辑流程图**：

```
┌─────────────────────────────────────────────────────────────────┐
│                  TBE Round算子流程 (dynamic/round.py)            │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   输入参数校验           │
                    │   para_check.check_dtype │
                    │   支持: float16/float32/ │
                    │    bfloat16/int32        │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   ELEWISE模式分类        │
                    │   classify([x],         │
                    │     OpPatternMode.ELEWISE)│
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   tbe.compute()上下文    │
                    │   shape_util.variable_  │
                    │     shape获取动态形状    │
                    │   tvm.placeholder创建   │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   调用round_compute      │
                    └─────────────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────┐
                │      判断数据类型              │
                │      dtype == "int32" ?       │
                └────────────────────────────────┘
                       │                    │
                       │ Yes                │ No (浮点类型)
                       ▼                    ▼
        ┌──────────────────────┐  ┌──────────────────────────────┐
        │   Int32直通分支       │  │   浮点计算分支                │
        │                      │  │                              │
        │ tbe.broadcast(0)     │  │ 1. 平台适配检查               │
        │ tbe.vadd(x, 0)       │  │    api_check_support()       │
        │ 等效原值返回          │  │                              │
        └──────────────────────┘  │ 2. decimals != 0 ?           │
                       │          │    ├─ Nano: round_compute_nano│
                       │          │    └─ 其他: tbe.round(x,d,dec)│
                       │          │                              │
                       │          │ 3. decimals == 0 (标准舍入)   │
                       │          │    ├─ f322f32支持: cast->round│
                       │          │    └─ Nano: round(x,"int16") │
                       │          │    └─ 其他: tbe.round(x)     │
                       │          │                              │
                       │          │ 4. tbe.cast_to(res, dtype_x) │
                       │          └──────────────────────────────┘
                       │                    │
                       └────────┬───────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │   自动调度与编译         │
                    │   tbe.auto_schedule     │
                    │   tbe.build             │
                    └─────────────────────────┘
```

**round_compute 详细流程图**：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        round_compute(x, y, decimals, kernel_name)           │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────┐
                    │  attr_decimals = get_attr_by_cls │
                    │  dtype_x = x.dtype.lower()       │
                    └──────────────────────────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────┐
                        │  dtype_x == "int32" ?    │
                        └──────────────────────────┘
                               │            │
                          Yes  │            │ No
                               ▼            ▼
            ┌────────────────────────┐     ┌────────────────────────────────────┐
            │   Int32直通处理         │     │  平台适配检查                       │
            │   zero = tvm.const(0)  │     │  if not api_check_support(dtype_x):│
            │   tbe.broadcast(zero)  │     │      x = tbe.cast_to(x, "float16") │
            │   return tbe.vadd(x,0) │     └────────────────────────────────────┘
            └────────────────────────┘                      │
                       │                                    ▼
                       │                    ┌────────────────────────────┐
                       │                    │  attr_decimals != 0 ?      │
                       │                    └────────────────────────────┘
                       │                           │              │
                       │                      Yes  │              │ No
                       │                           ▼              ▼
                       │     ┌─────────────────────────────┐  ┌─────────────────────────────┐
                       │     │    decimals非0分支          │  │    decimals=0 标准舍入       │
                       │     │                             │  │                             │
                       │     │  if is_nano():              │  │  if api_support("f322f32"): │
                       │     │    res = round_compute_nano │  │    x_f32 = cast_to(x,"f32") │
                       │     │         (x, decimals)       │  │    res = round(x_f32,"f32") │
                       │     │  else:                      │  │  else:                      │
                       │     │    res = tbe.round(x,       │  │    if is_nano():            │
                       │     │      dtype_x, attr_decimals)│  │      res = round(x,"int16") │
                       │     │                             │  │    else:                    │
                       │     │  return res                 │  │      res = tbe.round(x)     │
                       │     └─────────────────────────────┘  │                             │
                       │                    │                 │  res = cast_to(res, dtype_x)│
                       │                    │                 │  return res                 │
                       │                    │                 └─────────────────────────────┘
                       │                    │                              │
                       └────────────────────┴──────────────────────────────┘
```

**round_compute_nano 与 round_compute_nano_fp16 详细流程**：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   round_compute_nano(x, decimals)                           │
│                   Nano平台专用，处理decimals!=0的情况                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  x_abs = tbe.vabs(x)                 │
                    │  计算输入绝对值                        │
                    └──────────────────────────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  limit = tbe.vcmp(x_abs,             │
                    │    tbe.broadcast(1024), "ge", "bit") │
                    │  比较 |x| >= 1024                     │
                    └──────────────────────────────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────┐
                        │      |x| >= 1024 ?       │
                        └──────────────────────────┘
                               │            │
                          Yes  │            │ No
                               ▼            ▼
            ┌────────────────────────┐  ┌──────────────────────────────────┐
            │  大数值直接舍入         │  │  小数值调用fp16精确处理           │
            │  tbe.round(x, "int16") │  │  round_compute_nano_fp16(x, dec) │
            │  tbe.cast_to("float16")│  │                                  │
            └────────────────────────┘  └──────────────────────────────────┘
                       │                              │
                       └────────────┬─────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────────┐
                    │  res = tbe.vsel(limit, 大值结果, 小值结果)│
                    │  根据条件选择对应结果                   │
                    └──────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                   round_compute_nano_fp16(x, decimals)                      │
│                   Nano平台float16精确舍入实现                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
          ┌────────────────────────────┼────────────────────────────┐
          ▼                            ▼                            ▼
┌──────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│ Step 1: 缩放因子  │     │ Step 2: 放大并舍入    │     │ Step 3: 缩小还原   │
│                  │     │                      │     │                    │
│ data_pow =       │     │ scale_x = vmul(x,    │     │ round_scale_x =    │
│  10^decimals     │     │   data_pow)          │     │  cast_to("float16")│
│                  │     │                      │     │                    │
│ neg_data_pow =   │     │ round_scale_x =      │     │ res = vmul(        │
│  10^(-decimals)  │     │  round(scale_x,      │     │  round_scale_x,    │
│                  │     │   "int16")           │     │  neg_data_pow)     │
└──────────────────┘     └──────────────────────┘     └────────────────────┘

算法原理：x.round(decimals) = (x * 10^d).round() * 10^(-d)
示例：3.1415.round(2) = (314.15).round() * 0.01 = 314 * 0.01 = 3.14
```

**核心逻辑说明**：

1. **decimals参数**：算子接口包含 `decimals` 参数，用于指定保留的小数位数。当 `decimals=0` 时执行标准四舍五入到整数；当 `decimals!=0` 时保留指定小数位。默认舍入模式为 Round Half to Even（银行家舍入法）。
2. **Int32特殊处理**：当输入数据类型为 `int32` 时，TBE实现采用 `tbe.broadcast()` 创建全0张量后与输入执行 `tbe.vadd()` 加法操作，结果等价于直接返回原值（整数无需舍入）。
3. **浮点处理**：对于 `float16`, `float32`, `bfloat16` 类型，根据平台能力选择不同路径：
   - 支持 `f322f32` 时：先转float32再round
   - Nano平台：使用 `round_compute_nano` 专用函数处理
   - 其他平台：直接调用 `tbe.round()`
4. **Nano平台适配**：`round_compute_nano` 函数针对Nano平台的int16限制做了特殊处理，当绝对值>=1024时直接round，否则使用缩放技巧保证精度。
5. **bfloat16支持**：动态版TBE源码已通过 `@register_operator_compute(..., support_bfp16=True)` 显式支持bfloat16。

## 2. 需求分析

### 2.1 外部组件依赖

本设计方案不涉及第三方库依赖，完全基于Ascend C原生算子开发库（CANN Toolkit）实现。

### 2.2 内部适配模块

- **Host侧Tiling适配**：需要实现针对不同Shape和数据量的动态切分策略。
- **Aclnn接口适配**：提供标准的 `aclnnRound` 调用接口，确保上层框架（如PyTorch/MindSpore）可无缝调用。

## 3. 需求模块设计

### 3.1 算子原型设计

根据算子信息库配置，支持的数据类型及属性如下表所示：

| 参数名       | 类别 | 数据类型 (dtype)                  | 数据格式      | Shape | 说明                                |
| ------------ | ---- | --------------------------------- | ------------- | ----- | ----------------------------------- |
| **x**        | 输入 | bfloat16, float16, float32, int32 | ND (格式无关) | All   | 待处理的输入张量                    |
| **decimals** | 属性 | int                               | -             | -     | 保留小数位数，默认值0表示舍入到整数 |
| **y**        | 输出 | bfloat16, float16, float32, int32 | ND (格式无关) | 同x   | 输出结果，与输入同类型同Shape       |

**算子约束**：

- 运行平台：Atlas A2 训练系列产品
- 输入输出Shape必须完全一致
- 输入输出数据类型必须一致
- 不支持广播操作
- 不支持int64、double数据类型（按任务要求暂不实现）

### 3.2 需求详细设计

#### 3.2.1 Host侧设计 (Tiling策略)

由于Round算子是逐元素（Element-wise）操作，计算过程不依赖数据的空间维度信息。Host侧采用**一维扁平化切分**策略：

**Tiling参数计算流程图**：

```
┌─────────────────────────────────────────────────────────────────┐
│                    Host侧Tiling计算流程                          │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   获取输入参数           │
                    │   - inputShape          │
                    │   - dtype               │
                    │   - blockDim (核数)     │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   计算总元素数量         │
                    │   totalLength =         │
                    │   ∏(inputShape[i])      │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   计算数据类型大小       │
                    │   typeSize = sizeof(T)  │
                    │   float32: 4 bytes      │
                    │   float16: 2 bytes      │
                    │   bfloat16: 2 bytes     │
                    │   int32: 4 bytes        │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   计算UB可用大小         │
                    │   ubSize = GetUBSize()  │
                    │   - 需预留Double Buffer │
                    │   - 需考虑对齐要求      │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   多核均分计算           │
                    │   avg = totalLength /   │
                    │         blockDim        │
                    │   remainder = totalLen  │
                    │         % blockDim      │
                    └─────────────────────────┘
                                  │
                                  ▼
              ┌──────────────────────────────────────┐
              │  对于每个核 blockIdx:                 │
              │  if (blockIdx < remainder)           │
              │    coreLength = avg + 1              │
              │    coreOffset = blockIdx*(avg+1)     │
              │  else                                │
              │    coreLength = avg                  │
              │    coreOffset = remainder*(avg+1)    │
              │              + (blockIdx-remainder)  │
              │                * avg                 │
              └──────────────────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   UB分块(Tile)计算       │
                    │   maxTileLen = ubSize / │
                    │     (typeSize * 2)      │
                    │   (双缓冲，需除2)        │
                    │                         │
                    │   对齐到32字节边界:      │
                    │   alignNum = 32/typeSize│
                    │   tileLength = maxTileLen│
                    │     / alignNum * alignNum│
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   计算Tile循环参数       │
                    │   tileNum = coreLength /│
                    │             tileLength  │
                    │   lastTileLen = coreLen │
                    │     - tileNum*tileLength│
                    │   if(lastTileLen > 0)   │
                    │     tileNum += 1        │
                    └─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │   填充TilingData结构体   │
                    │   分发到各AI Core        │
                    └─────────────────────────┘
```

**Tiling数据结构定义**：

```cpp
struct RoundTilingData {
    uint32_t totalLength;      // 该核处理的数据总长度
    uint32_t tileNum;          // 循环处理次数（包含尾块）
    uint32_t tileLength;       // 单次搬运的标准长度（对齐后）
    uint32_t lastTileLength;   // 尾块长度（可能小于tileLength）
};
```

#### 3.2.2 Kernel侧设计 (核心实现)

Kernel侧采用 **SPMD (Single Program Multiple Data)** 编程模型，基于Ascend C的矢量编程范式实现。核心通过 `TPipe` 管理流水线。

**1. Ascend C实现逻辑流程图（对标TBE实现）**：

```
┌─────────────────────────────────────────────────────────────────┐
│                  Ascend C Round算子Kernel实现流程                │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Init 阶段                                 │
├─────────────────────────────────────────────────────────────────┤
│  1. 获取TilingData参数                                           │
│     GET_TILING_DATA(tilingData, tiling)                         │
│                                                                 │
│  2. 初始化TPipe流水线管理器                                       │
│     TPipe pipe                                                  │
│                                                                 │
│  3. 初始化输入输出Queue（启用Double Buffer，深度=2）              │
│     TQue<QuePosition::VECIN, 2> inQueue                         │
│     TQue<QuePosition::VECOUT, 2> outQueue                       │
│                                                                 │
│  4. 创建GM全局内存Tensor，设置全局偏移                           │
│     GlobalTensor<T> xGm, yGm                                    │
│     xGm.SetGlobalBuffer(x + coreOffset, coreLength)             │
│     yGm.SetGlobalBuffer(y + coreOffset, coreLength)             │
│                                                                 │
│  5. 分配UB内存给Queue                                            │
│     pipe.InitBuffer(inQueue, 2, tileLength * sizeof(T))         │
│     pipe.InitBuffer(outQueue, 2, tileLength * sizeof(T))        │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                     主循环: for i in [0, tileNum)                │
└─────────────────────────────────────────────────────────────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          │                       │                       │
          ▼                       ▼                       ▼
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│  Stage 1        │   │  Stage 2        │   │  Stage 3        │
│  CopyIn         │   │  Compute        │   │  CopyOut        │
│  (MTE2)         │   │  (Vector)       │   │  (MTE3)         │
└─────────────────┘   └─────────────────┘   └─────────────────┘
          │                       │                       │
          ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ CopyIn 阶段详细流程:                                             │
├─────────────────────────────────────────────────────────────────┤
│  // 计算当前Tile长度（处理尾块）                                  │
│  curTileLen = (i != tileNum-1 || lastTileLen == 0) ?            │
│               tileLength : lastTileLength                       │
│                                                                 │
│  // 从输入Queue分配Local Tensor                                  │
│  LocalTensor<T> xLocal = inQueue.AllocTensor<T>()               │
│                                                                 │
│  // GM -> UB 数据搬运                                            │
│  DataCopy(xLocal, xGm[i * tileLength], curTileLen)              │
│                                                                 │
│  // 将数据入队，触发流水线                                        │
│  inQueue.EnQue(xLocal)                                          │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│ Compute 阶段详细流程:                                            │
├─────────────────────────────────────────────────────────────────┤
│  // 从输入Queue取出数据                                          │
│  LocalTensor<T> xLocal = inQueue.DeQue<T>()                     │
│                                                                 │
│  // 从输出Queue分配Local Tensor                                  │
│  LocalTensor<T> yLocal = outQueue.AllocTensor<T>()              │
│                                                                 │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │            数据类型分支判断 (对标TBE逻辑)                   │ │
│  └────────────────────────────────────────────────────────────┘ │
│           │                                  │                  │
│           │ if (dtype == int32)              │ else (float16/   │
│           │                                  │ float32/bfloat16)│
│           ▼                                  ▼                  │
│  ┌─────────────────────┐       ┌───────────────────────────┐   │
│  │  Int32直通分支       │       │  浮点计算分支              │   │
│  │  (对标TBE: vadd+0)  │       │                           │   │
│  │                     │       │  // 执行Round指令          │   │
│  │  // 方案A: 直接拷贝  │       │  // (Round Half to Even)  │   │
│  │  DataCopy(yLocal,   │       │  AscendC::Round(yLocal,   │   │
│  │    xLocal, curLen)  │       │    xLocal, curTileLen)    │   │
│  │                     │       │                           │   │
│  │  // 或方案B:        │       │  // 注: bfloat16若硬件    │   │
│  │  // 与TBE完全对齐   │       │  // 不直接支持Round，需:  │   │
│  │  Adds(yLocal,xLocal,│       │  // Cast->Round->Cast     │   │
│  │    (int32_t)0,      │       │                           │   │
│  │    curTileLen)      │       │                           │   │
│  └─────────────────────┘       └───────────────────────────┘   │
│           │                                  │                  │
│           └────────────────┬─────────────────┘                  │
│                            ▼                                    │
│  // 将计算结果入队                                               │
│  outQueue.EnQue(yLocal)                                         │
│                                                                 │
│  // 释放输入Tensor                                               │
│  inQueue.FreeTensor(xLocal)                                     │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│ CopyOut 阶段详细流程:                                            │
├─────────────────────────────────────────────────────────────────┤
│  // 从输出Queue取出计算结果                                      │
│  LocalTensor<T> yLocal = outQueue.DeQue<T>()                    │
│                                                                 │
│  // UB -> GM 数据搬运                                            │
│  DataCopy(yGm[i * tileLength], yLocal, curTileLen)              │
│                                                                 │
│  // 释放输出Tensor                                               │
│  outQueue.FreeTensor(yLocal)                                    │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │      Kernel Exit        │
                    └─────────────────────────┘
```

**2. 关键API说明**：

| API                                    | 功能说明                          | 对应TBE操作                  |
| -------------------------------------- | --------------------------------- | ---------------------------- |
| `DataCopy(dst, src, count)`            | 数据搬运（GM↔UB）                 | DMA操作                      |
| `AscendC::Round(dst, src, count)`      | 向量Round指令，Round Half to Even | `tbe.round(x)`               |
| `AscendC::Cast(dst, src, mode, count)` | 数据类型转换                      | `tbe.cast_to(result, dtype)` |
| `Adds(dst, src, scalar, count)`        | 向量加标量                        | `tbe.vadd(x, 0)`             |
| `inQueue.AllocTensor<T>()`             | 从Queue分配Local Tensor           | UB内存分配                   |
| `inQueue.EnQue(tensor)`                | 数据入队                          | 流水线同步                   |
| `inQueue.DeQue<T>()`                   | 数据出队                          | 流水线同步                   |
| `inQueue.FreeTensor(tensor)`           | 释放Tensor                        | UB内存释放                   |

**3. Double Buffer流水线时序图**：

```
时间轴 →
┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ T0 │ T1 │ T2 │ T3 │ T4 │ T5 │ T6 │ T7 │ T8 │ T9 │
├────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤
│CI_0│CI_1│CI_2│CI_3│    │    │    │    │    │    │  CopyIn
│    │CP_0│CP_1│CP_2│CP_3│    │    │    │    │    │  Compute
│    │    │CO_0│CO_1│CO_2│CO_3│    │    │    │    │  CopyOut
└────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘

说明：
- CI_i: 第i个Tile的CopyIn阶段
- CP_i: 第i个Tile的Compute阶段
- CO_i: 第i个Tile的CopyOut阶段
- 流水线并行：当Compute处理第i块时，CopyIn预取第i+1块，CopyOut写回第i-1块
```

**4. 类模板设计**：

```cpp
template <typename T>
class KernelRound {
public:
    __aicore__ inline KernelRound() {}
    
    // 初始化函数
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, RoundTilingData* tiling);
    
    // 主处理函数
    __aicore__ inline void Process();

private:
    // 三阶段流水线函数
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    GlobalTensor<T> xGm, yGm;
    
    uint32_t tileLength;
    uint32_t tileNum;
    uint32_t lastTileLength;
};
```

### 3.3 支持硬件

- **产品型号**：Atlas A2 训练系列产品
- **核心架构**：DaVinci AI Core
- **AI Core数量**：根据具体产品配置，支持多核并行

### 3.4 算子约束与限制

1. **广播限制**：本设计仅支持输入输出Shape完全一致的场景，不支持Broadcasting。
2. **精度模式**：默认采用"向最近偶数舍入"（Round Half to Even）模式，符合IEEE 754标准及TBE基标行为。
3. **数据对齐**：建议输入数据的起始地址满足64字节对齐，否则会有一定的搬运性能损耗。
4. **类型限制**：暂不支持int64、double数据类型（按任务要求）。
5. **decimals属性**：当前实现中该属性固定为0，不支持指定小数位数的舍入。

## 4. 可维可测分析

### 4.1 验收标准

**精度标准**（与基标TBE算子或PyTorch CPU实现进行全量数据比对）：

| 数据类型 | 精度要求                | 说明         |
| -------- | ----------------------- | ------------ |
| float32  | 绝对误差 < 1e-4         | 浮点舍入精度 |
| float16  | 绝对误差 < 1e-3         | 半精度浮点   |
| bfloat16 | 绝对误差 < 1e-3         | BF16精度     |
| int32    | 无误差（Bitwise Exact） | 整数直通     |

**性能标准**：

- 在Atlas A2环境下，算子执行耗时（Duration）不得高于原TBE算子。
- 全核并发场景下，性能需达到TBE算子的95%及以上。

### 4.2 测试用例设计

| 测试场景     | Shape示例        | 数据类型  | 测试目的         |
| ------------ | ---------------- | --------- | ---------------- |
| 小Shape      | [16], [32, 32]   | 全类型    | 边界条件测试     |
| 中等Shape    | [1024, 1024]     | 全类型    | 常规场景测试     |
| 大Shape      | [4096, 4096, 16] | 全类型    | 大数据量性能测试 |
| 非对齐Shape  | [17], [33, 65]   | 全类型    | 非32字节对齐测试 |
| 单核 vs 多核 | [1000000]        | float32   | 多核并行效率测试 |
| 边界值       | 含NaN/Inf        | float类型 | 特殊值处理测试   |

### 4.3 兼容性分析

本算子作为现有库的补充或替换，接口定义保持向下兼容。新加入的Ascend C实现通过算子注册机制接入系统，不影响原有图模式的构图逻辑。

## 5. 附录：TBE与Ascend C实现对照表

| 功能点       | TBE实现 (dynamic/round.py)              | Ascend C实现                           |
| ------------ | --------------------------------------- | -------------------------------------- |
| Int32直通    | `tbe.vadd(x, tbe.broadcast(0))`         | `DataCopy` 或 `Adds(x, 0)`             |
| 浮点Round    | `tbe.round(x)` / `tbe.round(x,d,dec)`   | `AscendC::Round(dst, src, count)`      |
| 类型转换     | `tbe.cast_to(result, dtype)`            | `AscendC::Cast(dst, src, mode, count)` |
| decimals支持 | `attr_decimals` 参数控制小数位          | 需实现缩放+round+缩放逻辑              |
| Nano平台     | `round_compute_nano` 专用函数           | 按需适配（Atlas A2不涉及）             |
| 分类模式     | `classify([x], OpPatternMode.ELEWISE)`  | Host侧Tiling一维扁平化                 |
| 动态Shape    | `shape_util.variable_shape`             | TilingData动态传参                     |
| 内存管理     | 自动（TVM调度）                         | 显式（TPipe + TQue）                   |
| 多核并行     | TBE自动切分                             | Host侧Tiling显式控制                   |
| 构建方式     | `tbe.build(schedules, config)`          | Ascend C编译工具链                     |

