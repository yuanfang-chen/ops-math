# Atanh 详细设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（事后补档） | 2026-03-28 | CANNBot |

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | Atanh |
| 算子类别 | Elementwise 逐元素一元算子 |
| 支持数据类型 | float32, float16 |
| **目标芯片** | Ascend910B |
| **目标架构** | arch32 (DAV_2201) |

### 1.2 算子功能

逐元素计算输入 tensor 的反双曲正切值（inverse hyperbolic tangent）。输入值域为开区间 (-1, 1)，输出值域为 (-inf, +inf)。对标 PyTorch `torch.atanh` 语义。

### 1.3 数学公式

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

其中 x 为输入元素，y 为对应输出元素，ln 为自然对数。

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露 `aclnnAtanh` 调用接口（由框架自动生成） | `aclnn_atanh.h`, `aclnn_atanh.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `atanh_def.cpp`, `atanh_tiling.cpp`, `atanh_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 上执行的逐元素计算逻辑 | `atanh_arch32.cpp`, `arch32/atanh.h`, `arch32/atanh_tiling_data.h`, `arch32/atanh_tiling_key.h` |

**模块依赖**：

```
op_api (ACLNN接口层，框架自动生成)
├── aclnnAtanhGetWorkspaceSize() ──> op_host (Tiling计算)
└── aclnnAtanh() ──> op_kernel (Kernel执行)

op_host
├── atanh_def.cpp ──> 算子原型注册（输入/输出dtype、format、芯片配置）
├── atanh_infershape.cpp ──> Shape推导（output_shape = input_shape）
└── arch32/atanh_tiling.cpp ──> Tiling参数计算 + TilingKey选择

op_kernel
├── atanh_arch32.cpp ──> Kernel入口函数（模板实例化）
└── arch32/atanh.h ──> Atanh Kernel类（Init/Process/CopyIn/Compute/CopyOut）
```

### 2.2 开发视图

```
atanh/
├── CMakeLists.txt                     # 顶层构建配置
├── op_host/                           # Host侧实现
│   ├── CMakeLists.txt
│   ├── atanh_def.cpp                  # 算子原型注册
│   ├── atanh_infershape.cpp           # Shape推导（输出shape=输入shape）
│   └── arch32/                        # Ascend910B (DAV_2201)
│       └── atanh_tiling.cpp           # Tiling实现
├── op_kernel/                         # Kernel侧实现
│   ├── CMakeLists.txt
│   ├── atanh_arch32.cpp               # Kernel入口（arch32模板实例化）
│   └── arch32/                        # Ascend910B (DAV_2201)
│       ├── atanh.h                    # Kernel类定义（模板类 Atanh<T, BUFFER_MODE>）
│       ├── atanh_tiling_data.h        # TilingData结构体
│       └── atanh_tiling_key.h         # TilingKey模板参数声明
├── docs/                              # 文档
│   ├── REQUIREMENTS.md                # 需求分析文档
│   ├── DESIGN.md                      # 详细设计文档（本文档）
│   └── PLAN.md                        # 迭代执行计划
└── tests/                             # 测试代码
    ├── ut/                            # 单元测试
    └── st/                            # 集成测试
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  |
  | DataCopyPad (GM -> UB)
  v
UB (Unified Buffer)
  |
  | 5步串行计算:
  |   Adds(1+x) -> Muls(-1)+Adds(1-x) -> Div -> Ln -> Muls(0.5)
  v
UB (Unified Buffer)
  |
  | DataCopyPad (UB -> GM)
  v
GM (Global Memory)
```

**执行流程**：

```
aclnnAtanhGetWorkspaceSize()
     |
     |---> op_host/atanh_def.cpp: 获取算子定义（dtype/format校验）
     |---> op_host/arch32/atanh_tiling.cpp:
     |       1. 获取平台信息（核数 coreNum、UB大小 ubSize）
     |       2. 获取Shape/dtype信息
     |       3. 计算Workspace（固定为0）
     |       4. 计算TilingData（totalNum, blockFactor, ubFactor）
     |       5. 选择TilingKey（D_T_X=dtype, BUFFER_MODE=0/1）
     |       6. 设置blockDim（使用核数）
     v
aclnnAtanh()
     |
     |---> 加载 Kernel 二进制（atanh_arch32）
     |---> 传递 TilingData 到 Device
     v
NPU Device 执行（每个AI Core并行）
     |---> 读取 TilingData
     |---> 计算本核负责的数据范围 [blockIdx * blockFactor, ...]
     |---> 按 ubFactor 大小分块循环：
     |       CopyIn (GM -> UB)
     |       Compute (5步计算)
     |       CopyOut (UB -> GM)
     |---> 循环结束
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 `aclnnAtanhGetWorkspaceSize()` + `aclnnAtanh()` 两段式接口调用 |

**典型使用流程**：

```
1. aclnnAtanhGetWorkspaceSize(x, out, &workspaceSize, &executor)
2. 分配workspace（本算子workspaceSize=0，无需分配）
3. aclnnAtanh(workspace, workspaceSize, executor, stream)
4. aclrtSynchronizeStream(stream)
```

---

## 3. 实现方案

### 3.1 模板划分总览

**TilingKey 机制**：使用 `ASCENDC_TPL_ARGS_DECL` 模板编程方式定义模板参数，Host 侧通过 `ASCENDC_TPL_SEL_PARAM` 选择模板实例。

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DataType | {float, half} | 输入数据类型，映射自 `ge::DT_FLOAT` / `ge::DT_FLOAT16` |
| BUFFER_MODE | UINT(8bit) | {0, 1} | 缓冲模式：0=单缓冲，1=双缓冲 |

**模板组合表（4个TilingKey）**：

| TilingKey | D_T_X | BUFFER_MODE | 触发条件 | 适用场景 |
|-----------|-------|-------------|---------|---------|
| TK0 | float | 0 | dtype=float32 且 totalNum <= 1024 | float32 小数据量 |
| TK1 | float | 1 | dtype=float32 且 totalNum > 1024 | float32 大数据量 |
| TK2 | half | 0 | dtype=float16 且 totalNum <= 1024 | float16 小数据量 |
| TK3 | half | 1 | dtype=float16 且 totalNum > 1024 | float16 大数据量 |

**BUFFER_MODE 切换阈值**：`MIN_SPLIT_THRESHOLD = 1024`
- totalNum > 1024 时启用双缓冲（BUFFER_MODE=1），队列深度 BUFFER_NUM=2
- totalNum <= 1024 时使用单缓冲（BUFFER_MODE=0），队列深度 BUFFER_NUM=1

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch32/atanh_tiling_data.h`

```cpp
struct AtanhTilingData {
    int64_t totalNum = 0;     // 总元素数量（展平后）
    int64_t blockFactor = 0;  // 每个AI Core处理的元素数量
    int64_t ubFactor = 0;     // 每次UB循环处理的元素数量
};
```

**字段计算逻辑**：

| 字段 | 计算公式 | 说明 |
|-----|---------|------|
| totalNum | `inputShape.GetShapeSize()` | 输入tensor总元素数（0D标量按1处理） |
| blockFactor | `CeilDiv(totalNum, coreNum)` | 向上取整均分到每个核 |
| ubFactor | `FloorAlign(FloorDiv(ubSize / typeSize, bufferNum), ubBlockSize)` | UB容量除以buffer总数，向下对齐到UB block |

其中：
- `typeSize`：float32=4字节，float16=2字节
- `bufferNum`：双缓冲=6（2*input+2*output+2*temp），单缓冲=4（1*input+1*output+2*temp）
- `ubBlockSize`：通过 `GetUbBlockSize(context)` 动态获取

### 3.3 TilingKey 声明

**文件位置**：`op_kernel/arch32/atanh_tiling_key.h`

```cpp
ASCENDC_TPL_ARGS_DECL(Atanh,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
);
```

**Host侧选择**：
```cpp
uint32_t dTypeX = static_cast<uint32_t>(dataType);
uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT_THRESHOLD) ? 1 : 0;
ASCENDC_TPL_SEL_PARAM(context, dTypeX, useDoubleBuffer);
```

---

### 3.4 模板一：float32 单缓冲 (TK0)

#### 3.4.1 触发条件

```
dtype == ge::DT_FLOAT && totalNum <= 1024
```

#### 3.4.2 Host 侧 Tiling

```cpp
// op_host/arch32/atanh_tiling.cpp
// bufferNum = 4 (1*input + 1*output + 2*temp)
// typeSize = 4
tiling->ubFactor = FloorAlign(FloorDiv(ubSize / 4, 4), ubBlockSize);
ASCENDC_TPL_SEL_PARAM(context, dTypeX, 0);  // BUFFER_MODE=0
```

#### 3.4.3 Kernel 侧模板实例化

```cpp
// op_kernel/atanh_arch32.cpp
template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA_WITH_STRUCT(AtanhTilingData, tilingData, tiling);
    NsAtanh::Atanh<D_T_X, BUFFER_MODE> op;  // D_T_X=float, BUFFER_MODE=0
    op.Init(x, y, &tilingData);
    op.Process();
}
```

Kernel 类中 `BUFFER_NUM = BUFFER_MODE ? 2 : 1 = 1`，队列深度为 1（单缓冲）。

#### 3.4.4 API 映射

| 步骤 | 操作 | Ascend C API | 参数说明 |
|------|------|-------------|---------|
| 搬入 | GM -> UB | `DataCopyPad(xLocal, inputGMX[offset], copyParams, {false,0,0,0})` | blockCount=1, blockLen=currentNum*sizeof(float) |
| Step1 | temp1 = 1 + x | `Adds(temp1, xLocal, 1.0f, currentNum)` | 标量加法 |
| Step2a | temp2 = -x | `Muls(temp2, xLocal, -1.0f, currentNum)` | 标量乘法（取反） |
| Step2b | temp2 = 1 - x | `Adds(temp2, temp2, 1.0f, currentNum)` | 标量加法 |
| Step3 | temp1 = (1+x)/(1-x) | `Div(temp1, temp1, temp2, currentNum)` | 逐元素除法 |
| Step4 | temp1 = ln(ratio) | `Ln(temp1, temp1, currentNum)` | 自然对数 |
| Step5 | y = 0.5 * ln(ratio) | `Muls(yLocal, temp1, 0.5f, currentNum)` | 标量乘法 |
| 搬出 | UB -> GM | `DataCopyPad(outputGMY[offset], yLocal, copyParams)` | blockCount=1, blockLen=currentNum*sizeof(float) |

#### 3.4.5 数据流设计

```
循环 i = 0 to loopCount-1:
  1. CopyIn:  DataCopyPad: GM(x[i*ubFactor]) -> UB(xLocal)
  2. Compute:
     xLocal ─┬─ Adds(+1) ──> temp1 ──┐
             └─ Muls(-1) -> Adds(+1) -> temp2 ──┘
                                         Div(temp1/temp2) -> temp1
                                         Ln(temp1) -> temp1
                                         Muls(0.5) -> yLocal
  3. CopyOut: DataCopyPad: UB(yLocal) -> GM(y[i*ubFactor])
```

#### 3.4.6 内存管理

| 内存区域 | Buffer名称 | 大小计算 | 队列深度 | 说明 |
|---------|-----------|---------|---------|------|
| 输入 UB | inputQueueX | `ubFactor * sizeof(float)` | 1 | 从GM搬入的输入数据 |
| 输出 UB | outputQueueY | `ubFactor * sizeof(float)` | 1 | 计算结果，待搬出到GM |
| 临时缓冲1 | tmpBuf1 (VECCALC) | `ubFactor * sizeof(float)` | N/A | 存放 temp1（中间计算结果） |
| 临时缓冲2 | tmpBuf2 (VECCALC) | `ubFactor * sizeof(float)` | N/A | 存放 temp2（1-x） |
| **总UB占用** | | `4 * ubFactor * sizeof(float)` | | 4个等大buffer |
| Workspace | | 0 | | 不需要workspace |

---

### 3.5 模板二：float32 双缓冲 (TK1)

#### 3.5.1 触发条件

```
dtype == ge::DT_FLOAT && totalNum > 1024
```

#### 3.5.2 Host 侧 Tiling

```cpp
// bufferNum = 6 (2*input + 2*output + 2*temp)
// typeSize = 4
tiling->ubFactor = FloorAlign(FloorDiv(ubSize / 4, 6), ubBlockSize);
ASCENDC_TPL_SEL_PARAM(context, dTypeX, 1);  // BUFFER_MODE=1
```

#### 3.5.3 Kernel 侧模板实例化

Kernel 类中 `BUFFER_NUM = BUFFER_MODE ? 2 : 1 = 2`，队列深度为 2（双缓冲）。
计算逻辑与模板一完全相同，仅队列深度不同，允许 CopyIn 和 Compute 重叠执行。

#### 3.5.4 API 映射

与模板一相同（见 3.4.4），5步计算逻辑不变。

#### 3.5.5 数据流设计

```
双缓冲流水线（队列深度=2）：

时间片  |  CopyIn        |  Compute       |  CopyOut
--------|----------------|----------------|----------------
  T0    |  block[0]      |                |
  T1    |  block[1]      |  block[0]      |
  T2    |  block[2]      |  block[1]      |  block[0]
  T3    |  block[3]      |  block[2]      |  block[1]
  ...   |  ...           |  ...           |  ...
```

#### 3.5.6 内存管理

| 内存区域 | Buffer名称 | 大小计算 | 队列深度 | 说明 |
|---------|-----------|---------|---------|------|
| 输入 UB | inputQueueX | `ubFactor * sizeof(float)` | 2 | 双缓冲输入 |
| 输出 UB | outputQueueY | `ubFactor * sizeof(float)` | 2 | 双缓冲输出 |
| 临时缓冲1 | tmpBuf1 (VECCALC) | `ubFactor * sizeof(float)` | N/A | 存放 temp1 |
| 临时缓冲2 | tmpBuf2 (VECCALC) | `ubFactor * sizeof(float)` | N/A | 存放 temp2 |
| **总UB占用** | | `6 * ubFactor * sizeof(float)` | | 2*input + 2*output + 2*temp |
| Workspace | | 0 | | 不需要workspace |

---

### 3.6 模板三：float16 单缓冲 (TK2)

#### 3.6.1 触发条件

```
dtype == ge::DT_FLOAT16 && totalNum <= 1024
```

#### 3.6.2 Host 侧 Tiling

```cpp
// bufferNum = 4 (1*input + 1*output + 2*temp)
// typeSize = 2
tiling->ubFactor = FloorAlign(FloorDiv(ubSize / 2, 4), ubBlockSize);
ASCENDC_TPL_SEL_PARAM(context, dTypeX, 0);  // BUFFER_MODE=0
```

#### 3.6.3 Kernel 侧模板实例化

Kernel 类模板参数 `D_T_X=half, BUFFER_MODE=0`。
计算逻辑与 float32 版本相同，所有 API 调用使用 `half` 类型，标量常量通过 `static_cast<half>(...)` 转换。

#### 3.6.4 API 映射

与模板一相同（见 3.4.4），API 均支持 float16。

#### 3.6.5 数据流设计

与模板一相同（见 3.4.5），单缓冲串行处理。

#### 3.6.6 内存管理

| 内存区域 | Buffer名称 | 大小计算 | 队列深度 | 说明 |
|---------|-----------|---------|---------|------|
| 输入 UB | inputQueueX | `ubFactor * sizeof(half)` | 1 | 单缓冲输入 |
| 输出 UB | outputQueueY | `ubFactor * sizeof(half)` | 1 | 单缓冲输出 |
| 临时缓冲1 | tmpBuf1 (VECCALC) | `ubFactor * sizeof(half)` | N/A | 存放 temp1 |
| 临时缓冲2 | tmpBuf2 (VECCALC) | `ubFactor * sizeof(half)` | N/A | 存放 temp2 |
| **总UB占用** | | `4 * ubFactor * sizeof(half)` | | 4个等大buffer |
| Workspace | | 0 | | 不需要workspace |

**注意**：float16 的 typeSize=2，相比 float32 的 typeSize=4，同等 UB 容量下 ubFactor 翻倍，单次处理更多元素。

---

### 3.7 模板四：float16 双缓冲 (TK3)

#### 3.7.1 触发条件

```
dtype == ge::DT_FLOAT16 && totalNum > 1024
```

#### 3.7.2 Host 侧 Tiling

```cpp
// bufferNum = 6 (2*input + 2*output + 2*temp)
// typeSize = 2
tiling->ubFactor = FloorAlign(FloorDiv(ubSize / 2, 6), ubBlockSize);
ASCENDC_TPL_SEL_PARAM(context, dTypeX, 1);  // BUFFER_MODE=1
```

#### 3.7.3 Kernel 侧模板实例化

Kernel 类模板参数 `D_T_X=half, BUFFER_MODE=1`。队列深度为 2（双缓冲）。

#### 3.7.4 API 映射

与模板一相同（见 3.4.4）。

#### 3.7.5 数据流设计

与模板二相同（见 3.5.5），双缓冲流水线。

#### 3.7.6 内存管理

| 内存区域 | Buffer名称 | 大小计算 | 队列深度 | 说明 |
|---------|-----------|---------|---------|------|
| 输入 UB | inputQueueX | `ubFactor * sizeof(half)` | 2 | 双缓冲输入 |
| 输出 UB | outputQueueY | `ubFactor * sizeof(half)` | 2 | 双缓冲输出 |
| 临时缓冲1 | tmpBuf1 (VECCALC) | `ubFactor * sizeof(half)` | N/A | 存放 temp1 |
| 临时缓冲2 | tmpBuf2 (VECCALC) | `ubFactor * sizeof(half)` | N/A | 存放 temp2 |
| **总UB占用** | | `6 * ubFactor * sizeof(half)` | | 2*input + 2*output + 2*temp |
| Workspace | | 0 | | 不需要workspace |

---

## 4. 性能优化

### 4.1 并行策略

**多核切分**：
- 将输入 tensor 展平为一维数组，按 `blockFactor = CeilDiv(totalNum, coreNum)` 均分到每个 AI Core
- AI Core 数量通过 `GetCoreNumAiv()` 动态获取，不写死核数
- 最后一个核处理剩余元素（`remainderLength = totalNum - blockFactor * blockIdx`）
- 实际使用核数 `usedCoreNum = CeilDiv(totalNum, blockFactor)`，通过 `context->SetBlockDim()` 设置

**UB 切分**：
- 每个 AI Core 内部按 `ubFactor` 大小分块循环处理
- 循环次数 `loopCount = CeilDiv(blockLength, ubFactor)`
- 最后一次迭代处理尾部剩余元素 `currentNum = blockLength - ubFactor * i`

### 4.2 流水线设计

**单缓冲模式（BUFFER_MODE=0）**：
- 适用于小数据量（totalNum <= 1024）
- 队列深度 BUFFER_NUM=1
- CopyIn -> Compute -> CopyOut 严格串行
- 优点：UB 占用少（4个buffer），简单可靠
- 缺点：无法隐藏数据搬运延迟

**双缓冲模式（BUFFER_MODE=1）**：
- 适用于大数据量（totalNum > 1024）
- 队列深度 BUFFER_NUM=2
- TQue 自动管理双缓冲，CopyIn 与 Compute 可重叠执行
- 优点：通过流水线隐藏搬运延迟，提高吞吐
- 缺点：UB 占用增加 50%（6个buffer vs 4个buffer）

**阈值选择依据**：
- 1024 元素作为阈值，低于此值时数据量太小，双缓冲的调度开销大于搬运隐藏收益
- 高于此值时循环次数足够多，双缓冲流水线效果显著

### 4.3 数据搬运优化

**DataCopyPad 使用**：
- 搬入搬出均使用 `DataCopyPad` 而非基础 `DataCopy`
- 搬入时自动 pad 零值（`{false, 0, 0, 0}`），处理非对齐尾部
- 搬出时自动截断至实际长度，无需手动处理对齐

### 4.4 0D 标量处理

- Host 侧 Tiling 中通过 `EnsureNotScalar()` 将 0D 标量转为 shape=[1]
- 无需 Kernel 侧特殊处理，统一走逐元素计算路径

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| Div/Ln API 精度 | 低 | Ascend910B 原生支持 float32/float16 的 Div 和 Ln 运算 |
| DataCopyPad 兼容性 | 低 | arch32 架构（DAV_2201）已验证支持 |

### 5.2 精度风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| float16 边界精度 | 中 | 当 x 接近 +/-1 时，(1-x) 趋近于 0，Div 结果趋于 inf，Ln(inf)=inf，可能导致精度损失 |
| float16 中间溢出 | 中 | float16 表示范围有限（max=65504），除法中间结果可能溢出至 inf |
| float32 边界行为 | 低 | float32 精度足够，边界行为与数学定义一致 |

### 5.3 应对措施

| 风险 | 应对方案 |
|------|---------|
| float16 边界精度 | 放宽 float16 精度标准（rtol=1e-2, atol=1e-2），对标 PyTorch 相同精度下的表现 |
| float16 中间溢出 | 已启用 PrecisionReduceFlag=true，允许框架在精度可接受范围内优化 |
| 边界值处理 | 不做特殊 clamp，保持与数学定义一致的行为（x=+/-1 -> +/-inf，|x|>1 -> NaN） |

---

## 6. 交付件清单

| 类别 | 文件 | 状态 |
|------|------|------|
| **必需** | | |
| 算子定义 | `op_host/atanh_def.cpp` | 必需 |
| Shape推导 | `op_host/atanh_infershape.cpp` | 必需 |
| Tiling实现 | `op_host/arch32/atanh_tiling.cpp` | 必需 |
| TilingData | `op_kernel/arch32/atanh_tiling_data.h` | 必需 |
| TilingKey | `op_kernel/arch32/atanh_tiling_key.h` | 必需 |
| Kernel类 | `op_kernel/arch32/atanh.h` | 必需 |
| Kernel入口 | `op_kernel/atanh_arch32.cpp` | 必需 |
| CMake配置 | `CMakeLists.txt`, `op_host/CMakeLists.txt`, `op_kernel/CMakeLists.txt` | 必需 |
| UT测试 | `tests/ut/` | 必需 |
| ST测试 | `tests/st/` | 必需 |
| **可选** | | |
| ACLNN接口 | `op_api/aclnn_atanh.*`（框架自动生成） | 自动生成 |
| 图模式适配 | `op_graph/`（框架自动生成） | 自动生成 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架搭建 | 单TilingKey（float16+单缓冲）+ 预埋4个TilingKey骨架 | 核心路径用例（Tiling计算验证） | L0标准用例（基础shape + float16） |
| 迭代二 | 策略完善 | 4个TilingKey全实现（float16/float32 + 单/双缓冲） | Tiling分支覆盖（4个TilingKey） | 多shape用例（float16） |
| 迭代三 | 规格完整 | 全dtype + 边界处理 + 0D标量 | 全覆盖用例 | 全dtype(float32+float16) + 边界 + 标量 |

---

## 8. 需求追溯

| 需求项 | 需求文档章节 | 设计文档章节 | 验证方式 |
|-------|------------|------------|---------|
| 数学公式 `atanh(x) = 0.5*ln((1+x)/(1-x))` | 4.1 | 3.4.4 API映射（5步计算） | UT + ST精度验证 |
| 支持 float32 | 4.3 | 3.4/3.5（TK0/TK1） | ST float32用例 |
| 支持 float16 | 4.3 | 3.6/3.7（TK2/TK3） | ST float16用例 |
| float32精度 rtol=1e-4/atol=1e-4 | 4.4 | 5.2/5.3 | ST精度验证 |
| float16精度 rtol=1e-2/atol=1e-2 | 4.4 | 5.2/5.3 | ST精度验证 |
| ACLNN两段式接口 | 5.1 | 2.3运行视图 | ST集成测试 |
| 目标芯片 Ascend910B | 2 | 1.1 基本信息 | 编译+运行验证 |
| 0D标量支持 | 5.3 | 4.4 0D标量处理 | ST标量用例 |
| 动态核数 | 8.2 | 4.1 并行策略 | 代码检视 |
| 双缓冲阈值1024 | 8.4 | 3.1/4.2 | UT Tiling分支覆盖 |
| workspace=0 | 8.2 | 3.2 TilingData | UT验证 |
