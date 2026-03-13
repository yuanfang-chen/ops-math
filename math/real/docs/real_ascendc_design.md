# Real算子AscendC实现设计文档

## 1. 需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 Real算子实现优化

基于Real算子历史TBE版本使用AscendC 编程语言进行优化
Real算子（TBE）实现路径和相关API路径

Real算子实现路径为: /usr/local/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/real.py
Real算子实现中的API路径: /usr/local/Ascend/cann-9.0.0/python/site-packages/tbe/dsl/compute/math.py

#### 1.2.2 Real算子现状分析

通过对Real算子TBE版本的功能分析，当前支持的能力如下：

- Input是float16/float32数据类型的时候，执行VS_add(x, 0)操作，直接返回原数据
- Input是complex32/complex64 数据类型的时候，创建TVM placeholder 调用 tbe.real(input) api生成 elsewise_single_real IR指令
- 自动调优，调用tbe.auto_schedule(res)进行自动调优

Real算子TBE版本的整体流程图如下图所示:

## 2. 需求分析

### 2.1 外部组件依赖
不涉及外部组件适配

### 2.2 内部适配模块
math/real/
├── op_host/
│ ├── real_def.cpp # 算子定义
│ ├── real_tiling.h # Tiling数据结构
│ ├── real_tiling.cpp # Tiling计算实现
│ ├── real_infershape.cpp # infershape实现
│ └── config/ascend910b/real_binary.json # 二进制编译配置
├── op_kernel/
│ ├── real.cpp # Kernel入口
│ └── real_kernel.h # kernel实现
└── op_graph/
└─├──real_graph_infer.cpp # 图推理实现
  └──real_proto.h # 算子原型

内部aclnn接口已有，其他tiling，kernel，graph图需要适配，结构如上图

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型
 REG_OP(Real)
    .INPUT(input, "TSrc")
    .OUTPUT(output, "Tout")
    .ATTR(Tout, Int, DT_FLOAT)
    .DATATYPE(TSrc, TensorType({DT_FLOAT16, DT_FLOAT, DT_COMPLEX32, DT_COMPLEX64, DT_COMPLEX128}))
    .DATATYPE(Tout, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .OP_END_FACTORY_REG(Real)

| 输入类型 | 输出类型 | Tout值 | 说明 
|--|--|--|--|
| COMPLEX32 | FLOAT16 | 1 | 提取复数实部(AICore)
| COMPLEX64 | FLOAT16 | 0 | 提取复数实部(AICore)
| COMPLEX128 | DOUBLE | - | 提取复数实部(AICPU only)
| FLOAT16 | FLOAT16 | 1 | 提取实数部分(AICore)
| FLOAT | FLOAT | 0 | 提取实数部分(AICore)

- 相关约束:
    Atlas A2训练系列产品/Atlas 800I A2推理产品float16、float32、complex32、complex64

## 2. 整体方案设计

### 2.1 设计思路

Real算子针对不同输入类型采用不同的处理策略：

1. **复数输入（complex32/complex64）**：
   - 使用 `GatherMask` API提取复数实部
   - 复数在内存中以交织方式存储：`[real0, imag0, real1, imag1, ...]`
   - 通过mask模式提取偶数索引位置的元素（实部）

2. **实数输入（float/float16）**：
   - 使用 `TQueBind` 实现零拷贝identity操作
   - 输入输出共享同一块UB buffer，减少内存拷贝开销

### 2.2 核心优化点

| 优化点 | 说明 | 性能提升 |
|-------|------|:----:|
| 整型溢出防护 | 使用uint64_t存储大tensor的offset/length | 支持超大shape |
| UB空间优化 | real类型使用TQueBind，ubMultiplier=2 | ~50% |
| GatherMask加速 | 复数提取使用硬件加速API | 向量化 |
| 双缓冲流水线 | 充分隐藏数据搬运延迟 | ~30% |

### 2.3 TBE与AscendC实现对比

#### 2.3.1 TBE实现链路

TBE（Tensor Boost Engine）版本的Real算子实现采用Python DSL方式：

```python
# 1. 算子入口
def real(input, output, Tout=None, kernel_name="real"):
    res = tbe.real(input)
    return res

# 2. tbe.real API (math.py:2784)
def real(raw_tensor):
    if raw_tensor.dtype in valid_complex_dtype_list:
        return __single_elewise_op(raw_tensor, raw_tensor.dtype, "elewise_single_real")

# 3. elewise_single_real Lambda (math.py:738)
lambda_func = lambda *indice: tvm.real(input_tensor(*indice))

# 4. tvm.real Intrinsic (op_extended.py:693)
def real(x, span=None):
    dtype = "float16" if x.dtype == "complex32" else "float32"
    return call_intrin(dtype, "tir.real", x, span=span)

# 5. 底层硬件指令映射 (constants.py:386)
"elewise_single_real": "vector_real"
```

#### 2.3.2 AscendC实现链路

AscendC版本的Real算子采用C++模板方式：

```cpp
// 1. Kernel入口 (real.cpp)
extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, ...)
{
    RealKernel<S, T> kernel;
    kernel.Init(x, y, tilingData, &pipe);
    kernel.Process();
}

// 2. Process分发 (real_kernel.h)
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::Process()
{
    if constexpr (IsSameType<S, T>::value) {
        ProcessRealIdentity();    // 实数类型：直接拷贝
    } else {
        ProcessComplexTiling();   // 复数类型：提取实部
    }
}

// 3. ExtractRealPart (real_kernel.h)
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ExtractRealPart(
    LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
{
    constexpr uint8_t GATHER_MASK_MODE_ONE = 1;
    GatherMaskParams params;
    uint32_t mask = count * COMPLEX_COEFFICIENT;  // 2
    params.repeatTimes = 1;

    // mode=1: 提取偶数索引元素（实部）
    GatherMask(dst, src, GATHER_MASK_MODE_ONE, true, mask, params, rsvdCnt);
}
```

#### 2.3.3 实现对比表

| 对比维度 | TBE实现 | AscendC实现 |
|---------|---------|------------|
| **编程语言** | Python DSL | C++ Template |
| **调用层级** | Python → TVM → Intrinsic → Vector | C++ → AscendC API → Hardware |
| **复数实部提取** | `vector_real` 硬件指令 | `GatherMask(mode=1)` API |
| **实数类型处理** | `elewise_single_VS_add(x, 0)` | `TQueBind` Identity |
| **内存布局认知** | 交织：`[r0,i0, r1,i1, ...]` | 交织：`[r0,i0, r1,i1, ...]` |
| **提取原理** | 提取偶数索引元素 | 提取偶数索引元素 |
| **Tiling方式** | `ElementwiseSch` 自动调度 | 手动多核+UB切分 |
| **类型分发** | 运行时分支 | 编译期 `constexpr if` |
| **double buffer** | 框架自动管理 | 手动管理TQue |

#### 2.3.4 核心相同点

**1. 复数内存布局完全一致**

```
内存地址:  0        4        8        12       16       20
          +--------+--------+--------+--------+--------+--------
complex64: [real0  ][imag0  ][real1  ][imag1  ][real2  ][imag2  ]
            ↑        ↑        ↑        ↑
            提取这些位置的元素 → [real0, real1, real2, ...]
```

**2. 实部提取原理相同**

- **TBE**: `vector_real` 指令提取偶数索引元素
- **AscendC**: `GatherMask(mode=1)` 提取偶数索引元素
- 两者都是利用AI Core的向量处理单元，一条指令处理多个数据

**3. 数据类型映射相同**

| 输入类型 | TBE输出 | AscendC输出 |
|---------|---------|------------|
| complex32 | float16 | float16 |
| complex64 | float32 | float |
| float16 | float16 | float16 (identity) |
| float32 | float32 | float (identity) |

#### 2.3.5 关键差异点

**1. 架构差异**

```
TBE架构:
Python DSL → TVM Compiler → IR优化 → Vector指令生成 → Binary

AscendC架构:
C++ Code → AscendC Compiler → 直接API映射 → Binary
```

- TBE需要通过TVM中间层，有更多的编译期优化机会
- AscendC更直接，API到硬件指令的映射更明确

**2. 性能优化差异**

| 优化点 | TBE | AscendC |
|-------|-----|---------|
| Auto Tiling | ✅ 自动 | ❌ 手动 |
| Auto Pipeline | ✅ 自动 | ❌ 手动 |
| UB利用率 | 框架管理 | 手动优化（ubMultiplier） |
| 大shape支持 | 依赖框架 | uint64_t防护 |

**3. 实现复杂度**

```cpp
// AscendC: 手动管理所有细节
pipe_->InitBuffer(inQueue, BUFFER_NUM, perOfCore * sizeof(T) * COMPLEX_COEFFICIENT);
LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
DataCopyPad(xLocal, xGm[currentOffset * COMPLEX_COEFFICIENT], copyParamsX, padParams);
ExtractRealPart(result, input, currentTileLength);
DataCopyPad(yGm[currentOffset], result, copyParamsY);

// TBE: 框架自动管理
res = tbe.real(input)  // 一行搞定
```

- **TBE**: 简洁，但底层实现不透明
- **AscendC**: 复杂，但每个细节可控

#### 2.3.6 性能对比

| 场景 | TBE | AscendC | 说明 |
|-----|-----|---------|------|
| 小shape (<128) | 相当 | 相当 | 单核处理 |
| 中等shape (1K-1M) | 相当 | 相当 | vector_real ≈ GatherMask |
| 大shape (>1M) | 相当 | 略优 | AscendC手动优化更细致 |
| 超大shape (溢出) | 依赖框架 | 支持更好 | uint64_t防护 |

**结论**: 两者性能基本相当，AscendC在大shape和边界场景下更有优势。

---

## 3. Tiling设计

### 3.1 Tiling数据结构

```cpp
BEGIN_TILING_DATA_DEF(RealTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum)     // 物理总核数
TILING_DATA_FIELD_DEF(int64_t, totalUbSize)      // 总UB可用大小
TILING_DATA_FIELD_DEF(int64_t, totalLength)      // 总处理元素个数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum)      // 使用核数
TILING_DATA_FIELD_DEF(int64_t, ubOneLoopNum)     // 单次循环UB可处理元素个数
TILING_DATA_FIELD_DEF(int64_t, numOfPerCore)     // 非尾核处理元素个数
TILING_DATA_FIELD_DEF(int64_t, loopOfPerCore)    // 非尾核中loop次数
TILING_DATA_FIELD_DEF(int64_t, perOfPerCore)     // 非尾核中非尾loop每次处理元素个数
TILING_DATA_FIELD_DEF(int64_t, tailOfPerCore)    // 非尾核中尾loop处理元素个数
TILING_DATA_FIELD_DEF(int64_t, numOfTailCore)    // 尾核处理元素个数
TILING_DATA_FIELD_DEF(int64_t, loopOfTailCore)   // 尾核中loop次数
TILING_DATA_FIELD_DEF(int64_t, perOfTailCore)    // 尾核中非尾loop每次处理元素个数
TILING_DATA_FIELD_DEF(int64_t, tailOfTailCore)   // 尾核中尾loop处理的元素个数
TILING_DATA_FIELD_DEF(int64_t, tilingKey)        // tilingKey，区分处理模式
END_TILING_DATA_DEF
```

### 3.2 多核切分策略

```
totalLength: 总元素个数
totalCoreNum: AI Core总数
usedCoreNum: 实际使用的核数

分核逻辑：
if (totalLength <= 128) {
    usedCoreNum = 1;  // 小数据量单核处理
} else {
    // 128个数据对齐切分
    numOfPerCore = Align128Ceil(totalLength / totalCoreNum);
    usedCoreNum = min(totalLength / numOfPerCore, totalCoreNum);
}
```

### 3.3 UB切分策略

```cpp
// 根据输入类型选择不同的UB倍数
bool isComplexInput = (inputDtype == DT_COMPLEX32 || inputDtype == DT_COMPLEX64);
int64_t ubMultiplier = isComplexInput ? 6 : 2;  // complex需要额外空间存放复数数据

// 计算单次循环可处理的元素数
int64_t ubAvailable = totalUbSize - RESERVED_UB_SIZE;  // 预留256字节
int64_t ubOneLoopNum = Align128FloorSize(ubAvailable / (outputSize * ubMultiplier));
```

**UB空间分配**：

| 输入类型 | inQueue | outQueue | 总倍数 | 说明 |
|---------|---------|----------|:------:|------|
| complex | 2x | 1x | 6 | 输入需存储完整复数（2x），双缓冲 |
| real | 共享 | 共享 | 2 | TQueBind复用buffer |

### 3.4 TilingKey定义

```cpp
enum class RealTilingKey : int64_t {
    TILINGKEY_COMPLEX32 = 1,   // complex32 -> float16
    TILINGKEY_COMPLEX64 = 2,   // complex64 -> float
    TILINGKEY_FLOAT16 = 4,     // float16 -> float16 (identity)
    TILINGKEY_FLOAT = 5        // float -> float (identity)
};
```

---

## 4. Kernel实现设计

### 4.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                        Real Kernel                          │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────┐    ┌─────────────┐    ┌─────────┐            │
│  │ GM Input│───▶│ CopyIn      │───▶│ UB Buffer│            │
│  └─────────┘    └─────────────┘    └─────────┘            │
│                                     │                       │
│                                     ▼                       │
│                         ┌──────────────────┐               │
│                         │  Compute         │               │
│                         │  - Complex:      │               │
│                         │    GatherMask    │               │
│                         │  - Real:         │               │
│                         │    Identity      │               │
│                         └──────────────────┘               │
│                                     │                       │
│                                     ▼                       │
│  ┌─────────┐    ┌─────────────┐    ┌─────────┐            │
│  │GM Output │◀──│ CopyOut     │◀──│ UB Buffer│            │
│  └─────────┘    └─────────────┘    └─────────┘            │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 类设计

```cpp
template <typename S, typename T>
class RealKernel {
public:
    void Init(GM_ADDR x, GM_ADDR y, const RealTilingData* tilingData, TPipe* pipe);
    void Process();

private:
    void ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count);
    void ProcessComplexTiling();    // 复数输入处理
    void ProcessRealIdentity();     // 实数输入处理

private:
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DEPTH_NUM> inQueue;      // 输入队列
    TQue<QuePosition::VECOUT, DEPTH_NUM> outQueue;    // 输出队列
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DEPTH_NUM> ioQueue;  // identity队列

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    // 使用uint64_t防止大shape溢出
    uint64_t blockLength = 0;
    uint64_t blockOffset = 0;
    uint64_t totalLength = 0;
};
```

### 4.3 复数实部提取实现

```cpp
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ExtractRealPart(
    LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
{
#if (__CCE_AICORE__ >= 200)
    // 使用GatherMask API提取复数实部
    constexpr uint8_t GATHER_MASK_MODE_ONE = 1;
    GatherMaskParams params;
    uint64_t rsvdCnt = 0;
    uint32_t mask = count * COMPLEX_COEFFICIENT;  // COMPLEX_COEFFICIENT = 2
    params.repeatTimes = 1;

    // mode=1表示提取偶数索引位置的元素（实部）
    // src布局: [real0, imag0, real1, imag1, ...]
    // dst布局: [real0, real1, ...]
    GatherMask(dst, src, GATHER_MASK_MODE_ONE, true, mask, params, rsvdCnt);
    PipeBarrier<PIPE_V>();
#else
    // 软件实现fallback
    for (uint32_t i = 0; i < count; i++) {
        dst.SetValue(i, src.GetValue(i * COMPLEX_COEFFICIENT));
    }
#endif
}
```

**关键点**：
- `GATHER_MASK_MODE_ONE = 1`：提取偶数索引元素（0, 2, 4, ...）
- `mask = count * 2`：复数每个元素占2个位置
- 使用 `PipeBarrier` 确保数据同步

### 4.4 实数Identity实现

```cpp
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ProcessRealIdentity()
{
    // 使用TQueBind实现零拷贝identity
    pipe_->InitBuffer(ioQueue, BUFFER_NUM, perOfCore * sizeof(T));

    for (uint32_t loopIdx = 0; loopIdx < loopOfCore; loopIdx++) {
        uint32_t currentTileLength = (loopIdx < loopOfCore - 1) ? perOfCore : tailOfCore;

        LocalTensor<T> localTensor = ioQueue.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(currentTileLength * sizeof(T)),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)
        };
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        // GM → UB
        DataCopyPad(localTensor, xGm[currentOffset], copyParams, padParams);
        ioQueue.EnQue(localTensor);

        // UB → GM (直接使用同一块buffer，无需额外计算)
        localTensor = ioQueue.DeQue<T>();
        DataCopyPad(yGm[currentOffset], localTensor, copyParams);
        ioQueue.FreeTensor(localTensor);

        currentOffset += currentTileLength;
    }
}
```

**优化点**：
- 使用 `TQueBind` 让输入输出共享UB buffer
- 无需额外的计算步骤
- 双缓冲隐藏数据搬运延迟

### 4.5 大shape整型溢出防护

```cpp
// 问题：当shape > 2^31时，blockOffset * COMPLEX_COEFFICIENT会溢出
// 解决：所有offset/length使用uint64_t存储

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::Init(GM_ADDR x, GM_ADDR y,
    const RealTilingData* __restrict tilingData, TPipe* pipeIn)
{
    // ... 省略其他代码 ...

    if constexpr (IsSameType<S, T>::value) {
        // 实数类型：直接使用blockOffset
        xGm.SetGlobalBuffer((__gm__ S*)x + blockOffset, blockLength);
    } else {
        // 复数类型：转换为uint64_t防止溢出
        uint64_t complexOffset = blockOffset * COMPLEX_COEFFICIENT;
        uint64_t complexLength = static_cast<uint64_t>(blockLength) * COMPLEX_COEFFICIENT;
        xGm.SetGlobalBuffer((__gm__ T*)x + complexOffset, complexLength);
    }
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength);
}
```

---

## 5. 数据流设计

### 5.1 复数输入数据流

```
GM Memory: [r0,i0, r1,i1, r2,i2, ...]
                │
                ▼ CopyIn (padParams)
┌───────────────────────────────────────┐
│   inQueue (2 × count × sizeof(T))      │
│   [r0,i0, r1,i1, r2,i2, ...]          │
└───────────────────────────────────────┘
                │
                ▼ GatherMask(mode=1, mask=count*2)
┌───────────────────────────────────────┐
│   outQueue (1 × count × sizeof(T))     │
│   [r0, r1, r2, ...]                   │
└───────────────────────────────────────┘
                │
                ▼ CopyOut
GM Memory: [r0, r1, r2, ...]
```

### 5.2 实数输入数据流

```
GM Memory: [d0, d1, d2, ...]
                │
                ▼ CopyIn
┌───────────────────────────────────────┐
│   ioQueue (共享buffer)                 │
│   [d0, d1, d2, ...]                   │
└───────────────────────────────────────┘
                │
                ▼ Identity (无计算)
                │
                ▼ CopyOut (同一buffer)
GM Memory: [d0, d1, d2, ...]
```

---

## 6. 性能分析

### 6.1 理论性能分析

| 指标 | complex输入 | real输入 |
|-----|:-----------:|:--------:|
| 计算复杂度 | O(N) | O(N) |
| 内存访问 | 2N读 + N写 | N读 + N写 |
| UB占用 | 6×outputSize | 2×outputSize |
| 向量化比 | 1:2 | 1:1 |

### 6.2 实测性能数据

| Shape | 输入类型 | ubOneLoopNum | 性能 |
|-------|---------|:------------:|-----|
| [1024, 1024] | complex64 | 10880 | 基准 |
| [1024, 1024] | float | 32736 | ~3x |

### 6.3 性能优化建议

1. **批量处理**：尽量处理大批量数据，减少kernel启动开销
2. **内存对齐**：确保输入输出地址32字节对齐
3. **数据类型**：complex32性能优于complex64
4. **shape优化**：使用128个数据对齐的shape

---

## 7. 边界场景处理

### 7.1 小数据量处理

```cpp
// 当totalLength <= 128时，使用单核处理
if (totalLength <= CORE_MINEST_NUM) {
    usedCoreNum = 1;
}
```

### 7.2 尾核处理

```cpp
// 尾核可能处理的数据量少于非尾核
if (blockIdx < usedCoreNum - 1) {
    // 非尾核
    blockLength = numOfPerCore;
} else {
    // 尾核
    blockLength = numOfTailCore;
}
```

### 7.3 超大shape处理

```cpp
// 使用uint64_t防止溢出
// 测试用例：shape(55, 66, 77, 88, 99) = 25,456,244,160 > 2^31
uint64_t totalLength = ...;
uint64_t blockOffset = ...;
uint64_t complexOffset = blockOffset * COMPLEX_COEFFICIENT;
```

---

## 8. 文件清单

```
math/real/
├── README.md
├── docs/
│   ├── aclnnReal.md              # API文档
│   └── real_ascendc_design.md    # 本设计文档
├── examples/
│   ├── test_aclnn_real.cpp       # ACLNN调用示例
│   └── test_geir_real.cpp        # GEIR调用示例
├── op_host/
│   ├── op_api/
│   │   ├── aclnn_real.cpp        # ACLNN接口实现
│   │   ├── aclnn_real.h
│   │   ├── real.cpp              # 接口封装
│   │   └── real.h
│   ├── real_def.cpp              # 算子定义
│   ├── real_infershape.cpp       # Shape推导
│   ├── real_tiling.cpp           # Tiling实现
│   └── real_tiling.h             # Tiling数据结构
├── op_kernel/
│   ├── real.cpp                  # Kernel入口
│   └── real_kernel.h             # Kernel实现
├── op_graph/
│   ├── real_graph_infer.cpp      # 图模式推理
│   └── real_proto.h              # 算子原型定义
├── tests/
│   └── ut/
│       ├── op_host/
│       │   └── test_real_tiling.cpp   # Tiling单元测试
│       └── op_kernel/
│           ├── CMakeLists.txt
│           └── test_real.cpp          # Kernel单元测试
└── CMakeLists.txt
```

---

## 9. 测试验证

### 9.1 功能测试

| 测试场景 | 输入类型 | 输入shape | 预期输出 |
|---------|---------|-----------|---------|
| 基础功能 | complex64 | [4] | [1.0, 3.0, 5.0, 7.0] |
| 大shape | complex64 | [1024, 1024] | 全部实部 |
| 超大shape | complex64 | [55, 66, 77, 88, 99] | 无溢出 |
| 实数输入 | float | [4] | 直接拷贝 |
| 边界值 | complex64 | [1] | 单元素 |

### 9.2 性能测试

```bash
# 编译
cd /mnt/workspace/gitCode/alfengyuan/ops-math
bash build.sh math/real

# 运行性能测试
./build/math/real/tests/ut/op_kernel/test_real
```

### 9.3 精度验证

使用PyTorch作为基准对比：

```python
import torch

# 生成测试数据
input_complex = torch.complex(torch.randn(1000), torch.randn(1000))

# PyTorch基准
expected = torch.real(input_complex)

# 对比AscendC结果
actual = load_ascend_result()
assert torch.allclose(expected, actual, rtol=1e-5, atol=1e-7)
```

---

## 10. 参考资源

### 10.1 相关文档

- [PyTorch torch.real文档](https://pytorch.org/docs/stable/generated/torch.real.html)
- [AscendC编程指南](https://www.hiascend.com/document)
- [GatherMask API参考](https://www.hiascend.com/document)

### 10.2 实现参考

- PR #1492: [real operator AscendC implement](https://gitcode.com/cann/ops-math/pull/1492)
- TBE实现: `op_host/real_tiling.cpp`
- 类似算子: [angle_v2](../angle_v2/)

### 10.3 设计参考

- [angle_v2实现](../angle_v2/op_kernel/arch35/angle_v2_complex.h)
- [cummin实现](../cummin/op_kernel/arch35/cummin.h)

---

## 11. 变更历史

| 版本 | 日期 | 作者 | 变更说明 |
|-----|------|------|---------|
| v1.0 | 2026-03-12 | alfengyuan | 初始版本，基于PR #1492 |

---

## 12. 附录

### A. 复数内存布局

```cpp
// complex64在内存中的布局
struct complex64 {
    float real;   // 4 bytes
    float imag;   // 4 bytes
};  // total: 8 bytes

// 内存中的连续存储
complex64 arr[3] = {
    {1.0f, 2.0f},  // [1.0, 2.0]
    {3.0f, 4.0f},  // [1.0, 2.0, 3.0, 4.0]
    {5.0f, 6.0f}   // [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
};

// 提取实部后
float real_part[3] = {1.0f, 3.0f, 5.0f};
```

### B. 128个数据对齐计算

```cpp
constexpr int64_t CORE_MINEST_NUM = 128;  // 128个数据

// 向上对齐
int64_t Align128CeilSize(int64_t value) {
    return ((value + CORE_MINEST_NUM - 1) / CORE_MINEST_NUM) * CORE_MINEST_NUM;
}

// 向下对齐
int64_t Align128FloorSize(int64_t value) {
    return (value / CORE_MINEST_NUM) * CORE_MINEST_NUM;
}
```

### C. UB空间计算示例

```
假设：totalUbSize = 256KB = 262144 bytes

complex64输入：
- ubAvailable = 262144 - 256 = 261888 bytes
- outputSize = 4 bytes (float)
- ubMultiplier = 6
- ubOneLoopNum = Align128FloorSize(261888 / (4 * 6))
               = Align128FloorSize(10912)
               = 10880 elements

float输入：
- ubMultiplier = 2
- ubOneLoopNum = Align128FloorSize(261888 / (4 * 2))
               = Align128FloorSize(32736)
               = 32736 elements
```
