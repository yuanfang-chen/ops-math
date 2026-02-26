# HardSwish 设计文档

## 1. 概述

### 1.1 算子功能
HardSwish 是 MobileNetV3 中提出的激活函数，是 Swish 激活函数的硬量化版本，在推理时计算速度更快。

### 1.2 数学公式

**标准定义**：
```
y = x * ReLU6(x + 3) / 6
```

**等价表示**：
```
y = x * min(max(x + 3, 0), 6) / 6
```

**分段函数**：
- 当 x ≤ -3 时，y = 0
- 当 -3 < x < 3 时，y = x * (x + 3) / 6
- 当 x ≥ 3 时，y = x

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                      算子系统架构                            │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_graph   │    │   op_host   │    │  op_kernel  │     │
│  │ (图模式适配) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • proto.h   │    │ • _def.cpp  │    │ • _apt.cpp  │     │
│  │ • graph_    │    │ • _tiling   │    │ • _struct.h │     │
│  │   infer.cpp │    │ • _infershape│    │ • arch35/   │     │
│  │             │    │             │    │   - _dag.h  │     │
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

**模块职责说明**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_graph** | 图模式适配，定义算子 IR 原型和类型推导 | `hard_swish_proto.h`, `hard_swish_graph_infer.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `hard_swish_def.cpp`, `hard_swish_tiling.cpp`, `hard_swish_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑（APT 模式） | `hard_swish_apt.cpp`, `hard_swish_struct.h`, `arch35/hard_swish_dag.h` |

### 2.2 开发视图（Development View）

```
hard_swish/
├── CMakeLists.txt              # 构建配置
├── README.md                   # 算子说明
├── docs/                       # 文档
│   ├── hard_swish_design.md
│   └── hard_swish_test_design.md
├── examples/                   # 调用示例
│   └── test_aclnn_hard_swish.cpp
├── op_host/                    # Host侧实现
│   ├── hard_swish_def.cpp     # 算子信息库
│   ├── hard_swish_tiling.cpp  # Tiling实现
│   ├── hard_swish_tiling.h
│   ├── hard_swish_infershape.cpp # Shape推导
│   ├── arch32/                 # Ascend910B架构Tiling
│   └── arch35/                 # Ascend950架构Tiling
├── op_kernel/                  # Kernel侧实现
│   ├── hard_swish_apt.cpp     # Kernel入口（APT模式）
│   ├── hard_swish_struct.h    # TilingData结构体
│   └── arch35/                 # Ascend950实现
│       ├── hard_swish_dag.h   # 计算DAG定义
│       └── hard_swish_struct.h
├── op_graph/                   # 图模式适配
│   ├── hard_swish_proto.h     # 算子原型
│   └── hard_swish_graph_infer.cpp
└── tests/                      # 测试代码
    ├── ut/                     # 单元测试
    └── st/                     # 集成测试
        └── aclnn/
            ├── CMakeLists.txt
            └── test_aclnn_hard_swish.cpp
```

### 2.3 运行视图（Process View）

**运行时数据流**：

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
│  │     ├──▶ 选择对应的 DAG 模板         │                   │
│  │     ├──▶ ElementwiseSch 调度执行     │                   │
│  │     │     │                         │                   │
│  │     │     ├──▶ CopyIn: GM → UB      │                   │
│  │     │     ├──▶ Cast: U → float      │                   │
│  │     │     ├──▶ HardSwish 计算        │                   │
│  │     │     ├──▶ Cast: float → U      │                   │
│  │     │     └──▶ CopyOut: UB → GM     │                   │
│  │     │                               │                   │
│  │     └───────────────────────────────┘                   │
│  └─────────────────────────────────────┘                   │
│     │                                                       │
│     ▼                                                       │
│  返回计算结果                                                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Kernel 内部执行流程（APT 模式）**：

```
1. 数据搬入 (CopyIn)
   GM (Global Memory) → UB (Unified Buffer)
   DataCopy<U>

2. 精度转换 (Cast) - 如果需要
   UB<U> → UB<float>
   Cast<float, U>

3. 核心计算 (HardSwish Compute)
   在 UB 上进行 HardSwish 计算
   - t = x + 3
   - t = min(max(t, 0), 6)  // ReLU6
   - y = x * t / 6

4. 精度转换 (Cast) - 如果需要
   UB<float> → UB<U>
   Cast<U, float>

5. 数据搬出 (CopyOut)
   UB (Unified Buffer) → GM (Global Memory)
   DataCopy<U>
```

### 2.4 物理视图（Physical View）

**支持的芯片型号**：

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910B | DAV_2201 | arch32/ | Atlas A2 训练/推理 |
| Ascend910_93 | DAV_2201 | arch32/ | Atlas A3 推理 |
| Ascend950DT | DAV_3510 | arch35/ | Atlas A5 训练 (Decode) |
| Ascend910PR | DAV_3510 | arch35/ | Atlas A5 推理 (Prefill) |

**注意**：本设计主要针对 **Ascend910B (arch32)**，但实现采用 APT 模式，支持多架构扩展。

### 2.5 用户视图（Use Case View）

**调用方式**：

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、在线推理 |

## 3. 实现方案

### 3.0 模板划分总览

HardSwish 算子使用 **APT (Approximate Programming Template)** 模式，通过 TilingKey 区分不同的数据类型和计算路径。

**TilingKey 规划**：

| TilingKey | 数据类型 | 计算路径 | 说明 |
|-----------|---------|---------|------|
| 101 | bfloat16 | bfloat16 → float → bfloat16 | bf16 需要转 float 计算 |
| 102 | half | half → half (直接计算) | fp16 直接计算 |
| 103 | float | float → float (直接计算) | fp32 直接计算 |

### 3.1 模板一：bfloat16 数据类型

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 101 |
| **触发条件** | input.dtype == bfloat16 |
| **适用场景** | bfloat16 精度计算，需要转换到 float32 进行计算以保证精度 |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/hard_swish_tiling.cpp`

```cpp
#include "kernel_tiling/kernel_tiling.h"

namespace HardSwishNs {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    ge::DataType dtype = inputDesc->GetDataType();
    auto inputShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = inputShape.GetShapeSize();
    
    // 设置 TilingKey
    if (dtype == ge::DT_BF16) {
        context->SetTilingKey(101);
    } else if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(102);
    } else if (dtype == ge::DT_FLOAT) {
        context->SetTilingKey(103);
    }
    
    // 设置 TilingData
    auto tiling = context->GetTilingData<HardSwishTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileLength = CalculateTileLength(totalLength);
    
    return ge::GRAPH_SUCCESS;
}
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/hard_swish_apt.cpp`

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/hard_swish_dag.h"
#include "atvoss/elewise/elewise_sch.h"
#include "hard_swish_struct.h"

using namespace AscendC;
using namespace HardSwishNs;

extern "C" __global__ __aicore__ void hard_swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);

    TPipe pipe;
    
    if (TILING_KEY_IS(101UL)) {
        // bfloat16: bfloat16 → float → bfloat16
        using OpDag = HardSwishDag<bfloat16_t, float>::OpDag;
        ElementwiseSch<0UL, OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if (TILING_KEY_IS(102UL)) {
        // half: half → half (直接计算)
        using OpDag = HardSwishDag<half, half>::OpDag;
        ElementwiseSch<0UL, OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if (TILING_KEY_IS(103UL)) {
        // float: float → float (直接计算)
        using OpDag = HardSwishDag<float, float>::OpDag;
        ElementwiseSch<0UL, OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    
    return;
}
```

#### 3.1.4 DAG 定义

**文件**: `op_kernel/arch35/hard_swish_dag.h`

```cpp
#ifndef CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
#define CANN_CUSTOM_OPS_HARD_SWISH_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace AscendC;
using namespace Ops::Base;

// HardSwish DAG 定义
template <typename U, typename T = float>
struct HardSwishDag {
    // 1. 数据搬入
    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    
    // 2. 精度转换（如果 U != T）
    using OpCastIn = Bind<Vec::Cast<T, U, 0>, OpCopyIn>;
    
    // 3. HardSwish 核心计算
    // HardSwish(x) = x * ReLU6(x + 3) / 6
    using OpAdd3 = Bind<Vec::Adds<T, T>, OpCastIn>;  // x + 3
    using OpReLU6 = Bind<Vec::HardSwish<T>, OpCastIn>;  // 直接使用 HardSwish API
    
    // 4. 精度转换（如果 U != T）
    using OpCastOut = Bind<Vec::Cast<U, T, 1>, OpReLU6>;
    
    // 5. 数据搬出
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpCastOut>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
```

**说明**：
- 如果 Ascend C 提供了 `Vec::HardSwish` API，可以直接使用
- 如果没有提供，需要手动组合计算：`Adds` + `Maxs` + `Mins` + `Mul` + `Muls`

#### 3.1.5 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | `Vec::CopyIn<U>` | GM → UB |
| 精度转换 | `Vec::Cast<T, U, 0>` | U → T (float) |
| HardSwish 计算 | `Vec::HardSwish<T>` | 或组合 API |
| 精度转换 | `Vec::Cast<U, T, 1>` | T (float) → U |
| 数据搬出 | `Vec::CopyOut<U>` | UB → GM |

#### 3.1.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `tileLength * sizeof(U)` | 单次搬入数据块大小 |
| **计算 UB** | `tileLength * sizeof(T)` | 计算中间结果（float） |
| **输出 UB** | `tileLength * sizeof(U)` | 输出数据块大小 |

### 3.2 模板二：half 数据类型

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 102 |
| **触发条件** | input.dtype == float16 |
| **适用场景** | half 精度计算，可以直接在 half 上计算 |

#### 3.2.2 实现差异

与模板一相比，模板二不需要精度转换（U = T = half），可以直接在 half 上进行计算。

### 3.3 模板三：float 数据类型

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 103 |
| **触发条件** | input.dtype == float32 |
| **适用场景** | float32 精度计算，直接在 float 上计算 |

#### 3.3.2 实现差异

与模板一相比，模板三不需要精度转换（U = T = float），直接在 float 上进行计算。

## 4. Kernel 模板选择

### 4.1 模板级别判定

HardSwish 算子特征：
- 单输入单输出
- 逐元素操作
- 无归约、无广播
- 需要组合多个 API

**推荐模板级别**: Level 2

**理由**:
1. 虽然是逐元素操作，但需要组合多个计算步骤
2. 需要处理多种数据类型的精度转换
3. 使用 APT 模式可以简化实现

### 4.2 推荐模板及理由

**推荐模板**: APT (Approximate Programming Template)

**理由**:
1. ops-math 算子仓使用 APT 模式作为标准实现
2. APT 模式自动处理数据搬运、流水线优化
3. 通过 DAG 定义计算图，清晰易维护
4. 支持多架构扩展（arch32/arch35）

## 5. 性能优化

### 5.1 并行策略
- 使用 `GetBlockDim()` 动态获取核数，自动多核并行
- UB 切分：根据 totalLength 动态计算 tileLength
- 避免小shape多核调度开销

### 5.2 流水线设计
- APT 模式自动优化流水线
- Level 2 内存优化（UB 双缓冲）
- 事件同步由调度器自动管理

## 6. 构建命令

### 6.1 编译算子
```bash
cd ops-math

# 编译 HardSwish 算子，目标芯片 Ascend910B
bash build.sh --ops=hard_swish --soc=Ascend910B -j8
```

### 6.2 编译并运行 UT
```bash
# 编译并执行 UT
bash build.sh -u --ops=hard_swish --soc=Ascend910B
```

### 6.3 编译并运行 ST
```bash
# 编译 ST 测试
cd ops-math/math/hard_swish/tests/st/aclnn
mkdir build && cd build
cmake ..
make

# 运行 ST 测试
./test_aclnn_hard_swish
```

## 7. 风险评估

### 7.1 API 风险
- **风险**: `Vec::HardSwish` API 可能不存在
- **应对**: 查阅 API 文档确认，如不存在则使用组合 API 实现
- **组合方案**: `Adds(x, 3)` + `Maxs(x, 0)` + `Mins(x, 6)` + `Mul` + `Muls(x, 1/6)`

### 7.2 精度风险
- **风险**: bfloat16 转 float32 计算可能引入精度误差
- **应对**: 在 float32 上进行计算，保证精度
- **验证**: ST 测试时与 PyTorch CPU 结果比对

### 7.3 性能风险
- **风险**: 小shape 多核调度开销
- **应对**: Tiling 策略中判断 shape 大小，小shape 单核处理

## 8. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/hard_swish_def.cpp` | ✅ | 算子信息库 |
| **Tiling** | `op_host/hard_swish_tiling.cpp` | ✅ | Tiling 切分逻辑 |
| **Tiling** | `op_host/hard_swish_tiling.h` | ✅ | Tiling 头文件 |
| **图模式** | `op_host/hard_swish_infershape.cpp` | 推荐 | Shape 推导 |
| **Kernel** | `op_kernel/hard_swish_apt.cpp` | ✅ | Kernel 入口函数 |
| **Kernel** | `op_kernel/hard_swish_struct.h` | ✅ | TilingData 结构体 |
| **DAG** | `op_kernel/arch35/hard_swish_dag.h` | ✅ | 计算 DAG 定义 |
| **图模式** | `op_graph/hard_swish_proto.h` | 图模式需要 | IR 定义 |
| **图模式** | `op_graph/hard_swish_graph_infer.cpp` | 图模式需要 | 类型推导 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
| **文档** | `README.md` | ✅ | 算子说明 |

---
**文档创建时间**：2026-02-26 23:05
**文档状态**：待用户确认
