# hard_swish 设计文档

## 1. 概述

### 1.1 算子功能
hard_swish 是 MobileNetV3 中提出的激活函数,是 swish 激活函数的硬件友好近似版本,计算效率更高。

### 1.2 数学公式
hard_swish 的数学定义为:

```
hard_swish(x) = x * hard_sigmoid(x)
```

其中 hard_sigmoid(x) 定义为:

```
hard_sigmoid(x) = clamp(x + 3, 0, 6) / 6
                = min(max(x + 3, 0), 6) / 6
```

等价表达式:

```
hard_swish(x) = x * min(max(x + 3, 0), 6) / 6
```

分段表示:

```
         ⎧ 0               if x ≤ -3
f(x) =   ⎨ x               if x ≥ 3
         ⎩ x * (x + 3) / 6 if -3 < x < 3
```

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                      hard_swish 系统架构                      │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_graph   │    │   op_host   │    │  op_kernel  │     │
│  │ (图模式适配) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • proto.h   │    │ • _def.cpp  │    │ • _apt.cpp  │     │
│  │             │    │ • _tiling   │    │ • _struct.h │     │
│  │             │    │ • _infershape│    │ • arch32/   │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│         │                  │                  │             │
│         └──────────────────┼──────────────────┘             │
│                            ▼                                │
│                   ┌─────────────┐                          │
│                   │   Tiling    │                          │
│                   │    Data     │                          │
│                   └─────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

**模块职责说明**:

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_graph** | 图模式适配,定义算子 IR 原型和类型推导 | `hard_swish_proto.h` |
| **op_host** | Host 侧逻辑:算子定义、Tiling 切分、Shape 推导 | `hard_swish_def.cpp`, `hard_swish_tiling.cpp` |
| **op_kernel** | Kernel 侧实现:NPU 计算逻辑 | `hard_swish_apt.cpp`, `hard_swish_struct.h` |

**模块依赖关系**:

```
op_graph (IR定义)
    │
    ▼
op_host (_def.cpp: 算子信息库)
    │
    ├──▶ _tiling.cpp ──▶ TilingData ──▶ op_kernel
    │                                      │
    └──▶ _infershape.cpp                   ▼
                                    Kernel 计算 (NPU)
```

### 2.2 开发视图（Development View）

```
hard_swish/
├── CMakeLists.txt                        # 构建配置（必需）
├── README.md                             # 算子说明
├── docs/                                 # 文档
│   └── aclnn_hard_swish.md
├── examples/                             # 调用示例
│   └── test_aclnn_hard_swish.cpp
├── op_host/                              # Host侧实现（必需）
│   ├── hard_swish_def.cpp               # 算子信息库（必需）
│   ├── hard_swish_tiling.cpp            # Tiling实现（必需）
│   ├── hard_swish_tiling.h              # Tiling头文件
│   ├── hard_swish_infershape.cpp        # Shape推导（图模式需要）
│   └── arch32/                          # Ascend910B架构Tiling
│       ├── hard_swish_tiling_arch32.cpp
│       └── hard_swish_tiling_arch32.h
├── op_kernel/                            # Kernel侧实现（必需）
│   ├── hard_swish_apt.cpp               # Kernel入口（必需）
│   ├── hard_swish_struct.h              # Kernel结构体（推荐）
│   └── arch32/                          # Ascend910B实现
│       ├── hard_swish_dag.h             # DAG定义
│       └── hard_swish_tiling_struct.h   # Tiling结构体
├── op_api/                               # API接口
│   ├── hard_swish.h
│   ├── hard_swish.cpp
│   ├── aclnn_hard_swish.h
│   └── aclnn_hard_swish.cpp
├── op_graph/                             # 图模式适配
│   └── hard_swish_proto.h               # 算子原型
└── tests/                                # 测试代码
    ├── ut/                               # 单元测试
    │   ├── op_host/
    │   └── op_api/
    └── st/                               # 集成测试
        └── aclnn/
            ├── CMakeLists.txt
            └── test_aclnn_hard_swish.cpp
```

### 2.3 运行视图（Process View）

**运行时数据流**:

```
┌─────────────────────────────────────────────────────────────┐
│                    ACLNN 调用流程                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  用户代码                                                    │
│     │                                                       │
│     ▼                                                       │
│  aclnnHardSwishGetWorkspaceSize()                           │
│     │                                                       │
│     ├──▶ op_host/_def.cpp: 获取算子定义                      │
│     ├──▶ op_host/_tiling.cpp: 计算 Tiling 参数               │
│     │        │                                              │
│     │        └──▶ 生成 TilingData                           │
│     │                                                       │
│     ▼                                                       │
│  aclnnHardSwish()                                           │
│     │                                                       │
│     ├──▶ 加载 Kernel 二进制                                  │
│     ├──▶ 传递 TilingData 到 Device                          │
│     │                                                       │
│     ▼                                                       │
│  ┌─────────────────────────────────────┐                   │
│  │         NPU Device 执行              │                   │
│  │                                     │                   │
│  │  op_kernel/hard_swish_apt.cpp       │                   │
│  │     │                               │                   │
│  │     ├──▶ 读取 TilingData            │                   │
│  │     ├──▶ GM → UB 数据搬运           │                   │
│  │     ├──▶ 执行 hard_swish 计算       │                   │
│  │     │    (1) tmp = x + 3            │                   │
│  │     │    (2) tmp = clamp(tmp, 0, 6) │                   │
│  │     │    (3) tmp = tmp / 6          │                   │
│  │     │    (4) y = x * tmp            │                   │
│  │     └──▶ UB → GM 结果写回           │                   │
│  │                                     │                   │
│  └─────────────────────────────────────┘                   │
│     │                                                       │
│     ▼                                                       │
│  返回计算结果                                                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Kernel 内部执行流程**:

```
GM (Global Memory)
  │
  │ DataCopy (GM → UB)
  ▼
UB (Unified Buffer)
  │
  │ 计算 (hard_swish: Add → Max → Min → Div → Mul)
  ▼
UB (Unified Buffer)
  │
  │ DataCopy (UB → GM)
  ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**部署架构**:

```
┌─────────────────────────────────────────────────────────────┐
│                      服务器部署                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Host CPU (x86/ARM)                      │   │
│  │                                                      │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │   │
│  │  │  应用程序    │  │  CANN ACL   │  │ op_host 库  │ │   │
│  │  │             │──│  Runtime    │──│ (libophost) │ │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘ │   │
│  │                           │                         │   │
│  └───────────────────────────┼─────────────────────────┘   │
│                              │ PCIe/NVLink                  │
│                              ▼                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                  NPU (Ascend910B)                    │   │
│  │                                                      │   │
│  │  ┌─────────────────────────────────────────────┐    │   │
│  │  │              AI Core 阵列 (最多24核)          │    │   │
│  │  │  ┌─────┐ ┌─────┐ ┌─────┐       ┌─────┐     │    │   │
│  │  │  │Core0│ │Core1│ │Core2│ ...   │CoreN│     │    │   │
│  │  │  │     │ │     │ │     │       │     │     │    │   │
│  │  │  │Kernel│ │Kernel│ │Kernel│     │Kernel│     │    │   │
│  │  │  │代码 │ │代码 │ │代码 │       │代码 │     │    │   │
│  │  │  └─────┘ └─────┘ └─────┘       └─────┘     │    │   │
│  │  └─────────────────────────────────────────────┘    │   │
│  │                         │                            │   │
│  │                         ▼                            │   │
│  │  ┌─────────────────────────────────────────────┐    │   │
│  │  │           Global Memory (HBM)                │    │   │
│  │  │     输入数据 | 输出数据 | Workspace            │    │   │
│  │  └─────────────────────────────────────────────┘    │   │
│  │                                                      │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**支持的芯片型号**:

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910B | DAV_2201 | arch32/ | Atlas A2 训练/推理 |

**注意**: 本算子仅支持 ascend910B 芯片，使用 arch32 目录（DAV_2201 架构）。

### 2.5 用户视图（Use Case View）

**调用方式**:

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、在线推理 |

**典型使用流程**:

```
1. ACLNN 调用流程:
   aclnnHardSwishGetWorkspaceSize() → 分配 workspace → aclnnHardSwish()

2. 图模式调用流程:
   定义 IR 图 → 编译优化 → 执行计算图
```

## 3. 实现方案

### 3.0 模板划分总览

**TilingKey 链接机制**:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TilingKey 链接机制                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────┐         ┌─────────────────────────┐          │
│   │   Host 侧 Tiling        │         │   Kernel 侧模板函数     │          │
│   │   (op_host/xxx_tiling)  │         │   (op_kernel/xxx.cpp)   │          │
│   ├─────────────────────────┤         ├─────────────────────────┤          │
│   │                         │         │                         │          │
│   │  #include "tiling_key"  │         │  template<              │          │
│   │                         │         │    uint64_t schMode,    │          │
│   │  根据输入计算模板参数：  │  ────▶  │    uint64_t dType>      │          │
│   │  • schMode (调度模式)   │ TilingKey│  __global__ __aicore__  │          │
│   │  • dType (数据类型)     │ 自动映射 │  void hard_swish()      │          │
│   │                         │         │                         │          │
│   │  ASCENDC_TPL_SEL_PARAM( │         │  if constexpr (...)     │          │
│   │    context,             │         │  编译时分支选择          │          │
│   │    schMode, dType)      │         │                         │          │
│   └─────────────────────────┘         └─────────────────────────┘          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**模板划分表**:

| 模板编号 | TilingKey 值 | 触发条件 | Kernel 侧模板函数 | 适用场景 |
|---------|-------------|---------|-------------------|---------|
| **模板一** | 自动生成 | dtype == float16 | `hard_swish<TPL_SCH_MODE, TPL_FP16>` | float16 数据类型 |
| **模板二** | 自动生成 | dtype == float32 | `hard_swish<TPL_SCH_MODE, TPL_FP32>` | float32 数据类型 |
| **模板三** | 自动生成 | dtype == bfloat16 | `hard_swish<TPL_SCH_MODE, TPL_BF16>` | bfloat16 数据类型 (可选) |

> **说明**: 本算子使用 ElementwiseSch 模板框架,schMode 为调度模式,dType 为数据类型编码。

### 3.1 模板一：float16 数据类型

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 ASCENDC_TPL_SEL_PARAM 自动生成 |
| **触发条件** | input.dtype == ge::DT_FLOAT16 |
| **适用场景** | float16 数据类型的 hard_swish 计算 |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/arch32/hard_swish_tiling_arch32.cpp`

```cpp
#include "tiling_key_hard_swish.h"

**文件**: `op_host/arch32/hard_swish_tiling_arch32.h`

namespace HardSwishNs {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 获取输入数据类型
    auto inputDesc = context->GetInputDesc(0);
    ge::DataType dtype = inputDesc->GetDataType();
    
    // 获取输入 shape
    auto inputShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = inputShape.GetShapeSize();
    
    // 设置模板参数
    uint64_t schMode = TPL_SCH_MODE;  // 默认调度模式
    uint64_t dType = 0;
    
    if (dtype == ge::DT_FLOAT16) {
        dType = TPL_FP16;
    } else if (dtype == ge::DT_FLOAT) {
        dType = TPL_FP32;
    } else if (dtype == ge::DT_BFLOAT16) {
        dType = TPL_BF16;
    }
    
    // 设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, schMode, dType);
    
    // 设置 TilingData
    auto tiling = context->GetTilingData<HardSwishTilingData>();
    // ... 其他 tiling 参数设置
    
    return ge::GRAPH_SUCCESS;
}
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/hard_swish_apt.cpp`

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch32/hard_swish_dag.h"
#include "arch32/hard_swish_tiling_struct.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace HardSwishNs;

template <uint64_t schMode, uint64_t dType>
__global__ __aicore__ void hard_swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);
    TPipe pipe;
    
    if constexpr (dType == TPL_FP16) {
        ElementwiseSch<schMode, HardSwishDAG<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (dType == TPL_FP32) {
        ElementwiseSch<schMode, HardSwishDAG<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (dType == TPL_BF16) {
        ElementwiseSch<schMode, HardSwishDAG<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}
```

#### 3.1.4 API 映射

本算子使用 DAG (Directed Acyclic Graph) 模式实现,通过 ElementwiseSch 调度器执行。DAG 中定义了 hard_swish 的计算图。

**DAG 计算图定义** (`op_kernel/arch32/hard_swish_dag.h`):

```cpp
// hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
// 分解为以下步骤:
// 1. tmp1 = x + 3           (Add)
// 2. tmp2 = max(tmp1, 0)    (Max)
// 3. tmp3 = min(tmp2, 6)    (Min) - 等价于 clamp
// 4. tmp4 = tmp3 / 6        (Div)
// 5. y = x * tmp4           (Mul)
```

| 计算步骤 | Ascend C API | DAG 操作 | 说明 |
|---------|-------------|---------|------|
| 步骤1: 加法 | Add | Add(x, 3) | x + 3 |
| 步骤2: 最大值 | Max | Max(tmp1, 0) | max(x + 3, 0) |
| 步骤3: 最小值 | Min | Min(tmp2, 6) | min(max(x + 3, 0), 6) |
| 步骤4: 除法 | Div | Div(tmp3, 6) | clamp(...) / 6 |
| 步骤5: 乘法 | Mul | Mul(x, tmp4) | x * hard_sigmoid(x) |

#### 3.1.5 数据流设计

```
GM → UB → DAG计算 → UB → GM

具体流程:
1. DataCopy: GM(x) → UB(inputX)
2. DAG Compute:
   - UB(inputX) → UB(tmp1) [Add: x + 3]
   - UB(tmp1) → UB(tmp2)   [Max: max(..., 0)]
   - UB(tmp2) → UB(tmp3)   [Min: min(..., 6)]
   - UB(tmp3) → UB(tmp4)   [Div: / 6]
   - UB(inputX, tmp4) → UB(output) [Mul: x * tmp4]
3. DataCopy: UB(output) → GM(y)
```

#### 3.1.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `tileLength * sizeof(T)` | 单次搬入数据块大小 |
| **输出 UB** | `tileLength * sizeof(T)` | 单次计算结果块大小 |
| **临时缓冲区** | `4 * tileLength * sizeof(T)` | DAG 中间结果 (tmp1-tmp4) |
| **Workspace** | 0 | 本算子不需要额外 workspace |

**UB 空间规划**:
- 输入缓冲区: 1 个
- 输出缓冲区: 1 个
- 临时缓冲区: 4 个 (用于 DAG 中间结果)
- 总计: 6 个 UB 块

---

### 3.2 模板二：float32 数据类型

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 ASCENDC_TPL_SEL_PARAM 自动生成 |
| **触发条件** | input.dtype == ge::DT_FLOAT |
| **适用场景** | float32 数据类型的 hard_swish 计算 |

#### 3.2.2 实现说明

与模板一类似,仅数据类型不同。Kernel 侧通过模板参数 `dType == TPL_FP32` 自动选择 float32 实现路径。

#### 3.2.3 精度考虑

float32 类型精度更高,能够提供更准确的 hard_swish 计算结果。

---

### 3.3 模板三：bfloat16 数据类型（可选）

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 ASCENDC_TPL_SEL_PARAM 自动生成 |
| **触发条件** | input.dtype == ge::DT_BFLOAT16 |
| **适用场景** | bfloat16 数据类型的 hard_swish 计算 |

#### 3.3.2 实现说明

bfloat16 类型在 ascend910B 上支持,可根据需求选择是否实现。

---

## 4. Kernel 模板选择

### 4.1 模板级别判定

| 算子特征 | 推荐模板级别 | 说明 |
|---------|------------|------|
| 单输入单输出,逐元素 | Level 1 | 最简单,使用 ElementwiseSch + DAG 模式 |

### 4.2 推荐模板及理由

**推荐模板**: ElementwiseSch + DAG 模板

**理由**:
1. hard_swish 是单输入单输出的逐元素算子,符合 ElementwiseSch 模板的使用场景
2. 使用 DAG (有向无环图) 可以清晰地表示计算依赖关系
3. ElementwiseSch 调度器自动处理数据搬运、Tiling 切分、流水线优化
4. 代码简洁,易于维护和扩展
5. 与 ops-math 仓库中其他激活函数算子 (abs, tanh 等) 保持一致

### 4.3 实现复杂度

| 复杂度维度 | 评估 | 说明 |
|-----------|------|------|
| **开发难度** | ★★ | 需要理解 DAG 和 ElementwiseSch 框架 |
| **代码量** | 中等 | 约 200-300 行代码 (不含测试) |
| **调试难度** | ★ | 使用成熟框架,问题较少 |
| **开发周期** | 2-3 天 | 包含开发、测试、文档 |

## 5. 性能优化

### 5.1 并行策略

1. **多核并行**: 
   - 使用 `GetBlockDim()` 动态获取 AI Core 数量
   - 将输入数据平均分配到各个 Core
   - ElementwiseSch 自动处理核间负载均衡

2. **数据切分**:
   - UB 容量有限,需要将大数据切分为多个 tile
   - 每个 tile 独立计算,最后合并结果

### 5.2 流水线设计

ElementwiseSch 调度器支持流水线并行:

1. **双缓冲优化** (Phase 3):
   - 使用 Ping-Pong Buffer 机制
   - 计算 tile N 时,同时搬运 tile N+1 的数据
   - 隐藏内存访问延迟

2. **流水线阶段**:
   ```
   Stage 1: DataCopy (GM → UB)
   Stage 2: Compute (DAG 执行)
   Stage 3: DataCopy (UB → GM)
   ```

### 5.3 内存访问优化

1. **内存对齐**:
   - 数据地址 32 字节对齐
   - 数据长度 32 字节对齐 (使用 DataCopyPad)

2. **合并访问**:
   - 连续内存访问,提高带宽利用率

## 6. 构建命令

### 6.1 编译算子

```bash
# 进入算子仓根目录
cd ops-math

# 编译 hard_swish 算子,目标芯片 Ascend910B
bash build.sh --ops=hard_swish --soc=Ascend910B -j8

# 或者编译所有算子
bash build.sh --soc=Ascend910B -j8
```

### 6.2 编译 Host 库

```bash
# 仅编译 op_host 库
bash build.sh --ophost --soc=Ascend910B

# 仅编译 opapi 库
bash build.sh --opapi --soc=Ascend910B
```

### 6.3 编译并运行 UT

```bash
# 编译并执行 UT
bash build.sh -u --ops=hard_swish

# 仅编译 UT,不执行
bash build.sh -u --ops=hard_swish --noexec
```

### 6.4 常用参数说明

| 参数 | 说明 |
|------|------|
| `--ops=hard_swish` | 指定编译的算子名称 |
| `--soc=Ascend910B` | 指定目标芯片型号 |
| `-j8` | 编译线程数,默认 8 |
| `--ophost` | 仅编译 op_host 库 |
| `--opkernel` | 编译 Kernel 二进制 |
| `-u` | 编译并执行 UT |
| `--noexec` | 仅编译 UT,不执行 |
| `--debug` | 调试模式 |
| `--make_clean` | 清理编译产物 |

## 7. 风险评估

### 7.1 API 风险

| 风险项 | 风险等级 | 应对措施 |
|-------|---------|---------|
| ElementwiseSch API 兼容性 | 低 | 参考 ops-math 中已有算子实现,确保 API 用法正确 |
| DAG 操作符支持 | 低 | Add/Max/Min/Mul/Div 都是标准操作,支持完善 |
| 数据类型支持 | 低 | ascend910B 完整支持 fp16/fp32/bf16 |

### 7.2 精度风险

| 风险项 | 风险等级 | 应对措施 |
|-------|---------|---------|
| float16 精度损失 | 中 | 使用高精度中间计算,必要时提升到 float32 计算 |
| 除法精度 | 低 | 常数 6 的除法,精度可控 |
| 边界值处理 | 低 | clamp 操作保证数值范围,减少异常值影响 |

### 7.3 应对措施

1. **精度保证**:
   - float16 类型: 使用双千分之一误差标准
   - float32 类型: 使用双万分之一误差标准
   - 完善的测试用例覆盖各种输入范围

2. **性能优化**:
   - Phase 1: 基础功能实现
   - Phase 2: 功能完善和边界处理
   - Phase 3: 性能优化 (双缓冲、流水线)

3. **代码质量**:
   - 参考 ops-math 中成熟算子的实现
   - 严格遵循 Ascend C 编码规范
   - 完善的单元测试和集成测试

## 8. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/hard_swish_def.cpp` | ✅ | 算子信息库 |
| **Tiling** | `op_host/hard_swish_tiling.cpp` | ✅ | Tiling 入口 |
| **Tiling** | `op_host/hard_swish_tiling.h` | ✅ | Tiling 头文件 |
| **Tiling** | `op_host/arch32/hard_swish_tiling_arch32.cpp` | ✅ | Ascend910B Tiling 实现 |
| **Tiling** | `op_host/arch32/hard_swish_tiling_arch32.h` | ✅ | Ascend910B Tiling 头文件 |
| **Kernel** | `op_kernel/hard_swish_apt.cpp` | ✅ | Kernel 入口函数 |
| **Kernel** | `op_kernel/hard_swish_struct.h` | 推荐 | Kernel 结构体定义 |
| **Kernel** | `op_kernel/arch32/hard_swish_dag.h` | ✅ | DAG 定义 |
| **Kernel** | `op_kernel/arch32/hard_swish_tiling_struct.h` | ✅ | Tiling 结构体 |
| **图模式** | `op_graph/hard_swish_proto.h` | ✅ | IR 定义 |
| **Shape推导** | `op_host/hard_swish_infershape.cpp` | ✅ | Shape 推导 |
| **API** | `op_api/hard_swish.h` | ✅ | 用户 API |
| **API** | `op_api/hard_swish.cpp` | ✅ | 用户 API 实现 |
| **API** | `op_api/aclnn_hard_swish.h` | ✅ | ACLNN API |
| **API** | `op_api/aclnn_hard_swish.cpp` | ✅ | ACLNN API 实现 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
| **文档** | `README.md` | ✅ | 算子说明 |
| **文档** | `docs/aclnn_hard_swish.md` | ✅ | API 文档 |
| **示例** | `examples/test_aclnn_hard_swish.cpp` | ✅ | 调用示例 |
| **测试** | `tests/ut/op_host/` | ✅ | 单元测试 |
| **测试** | `tests/st/aclnn/` | ✅ | 集成测试 |

---

## 9. 开发计划

### Phase 1: 基础功能开发 (1-2 天)
- [ ] 创建算子目录结构
- [ ] 实现算子定义 (_def.cpp)
- [ ] 实现 Tiling 逻辑 (仅支持 float16/float32)
- [ ] 实现 Kernel (使用 ElementwiseSch + DAG)
- [ ] 实现 ACLNN 接口
- [ ] 基础 ST 测试 (验证计算正确性)

### Phase 2: 功能完善 (1-2 天)
- [ ] 完善边界条件处理
- [ ] 支持 bfloat16 (可选)
- [ ] 完善错误处理
- [ ] UT 测试 (Host 侧逻辑验证)
- [ ] 扩展 ST 测试 (各种 shape 和 dtype)

### Phase 3: 性能优化 (可选,1 天)
- [ ] 双缓冲优化
- [ ] 流水线优化
- [ ] 性能测试和调优
- [ ] 精度回归测试

### Phase 4: 文档和上库 (0.5 天)
- [ ] 完善 README
- [ ] 完善 API 文档
- [ ] 代码检视
- [ ] 提交代码

**总计**: 3-5 天
