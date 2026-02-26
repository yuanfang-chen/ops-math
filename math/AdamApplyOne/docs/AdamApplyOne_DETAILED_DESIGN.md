# AdamApplyOne 设计文档

## 1. 概述

### 1.1 算子功能
AdamApplyOne 是 Adam 优化器的核心计算部分，用于更新一阶矩和二阶矩估计。该算子接收梯度、当前矩估计，输出更新后的矩估计。

### 1.2 数学公式
```
m_out = beta1 * m + (1 - beta1) * grad
v_out = beta2 * v + (1 - beta2) * grad²
```

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图

```
┌─────────────────────────────────────────────────────────────┐
│                      AdamApplyOne 系统架构                    │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────┐   │
│  │                    op_host                          │   │
│  ├─────────────────────────────────────────────────────┤   │
│  │ • adam_apply_one_def.cpp      - 算子信息库定义       │   │
│  │ • adam_apply_one_tiling.cpp   - Tiling切分逻辑      │   │
│  │ • adam_apply_one_infershape.cpp - Shape推导        │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│                           ▼                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                   op_kernel                         │   │
│  ├─────────────────────────────────────────────────────┤   │
│  │ • adam_apply_one.cpp          - Kernel入口          │   │
│  │ • adam_apply_one.h            - Kernel类实现        │   │
│  │ • adam_apply_one_tiling_key.h - TilingKey定义       │   │
│  │ • adam_apply_one_tiling_data.h - TilingData结构     │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 开发视图

```
AdamApplyOne/
├── CMakeLists.txt                    # 构建配置（需新建）
├── op_host/
│   ├── adam_apply_one_def.cpp        # 算子信息库 ✅
│   ├── adam_apply_one_tiling.cpp     # Tiling实现（需新建）
│   ├── adam_apply_one_tiling.h       # Tiling头文件（需新建）
│   └── adam_apply_one_infershape.cpp # Shape推导 ✅
├── op_kernel/
│   ├── adam_apply_one.cpp            # Kernel入口 ✅
│   ├── adam_apply_one.h              # Kernel类 ✅
│   ├── adam_apply_one_tiling_key.h   # TilingKey ✅
│   └── adam_apply_one_tiling_data.h  # TilingData ✅
└── tests/
    ├── ut/                           # 单元测试（需新建）
    └── st/                           # 集成测试（需新建）
```

### 2.3 运行视图

```
┌─────────────────────────────────────────────────────────────┐
│                    ACLNN 调用流程                            │
├─────────────────────────────────────────────────────────────┤
│  用户代码                                                    │
│     │                                                       │
│     ▼                                                       │
│  aclnnAdamApplyOneGetWorkspaceSize()                        │
│     │                                                       │
│     ├──▶ adam_apply_one_def.cpp: 获取算子定义               │
│     ├──▶ adam_apply_one_tiling.cpp: 计算 Tiling 参数        │
│     │        │                                              │
│     │        └──▶ 生成 TilingData                           │
│     │                                                       │
│     ▼                                                       │
│  aclnnAdamApplyOne()                                        │
│     │                                                       │
│     ▼                                                       │
│  ┌─────────────────────────────────────┐                   │
│  │         NPU Device 执行              │                   │
│  │                                     │                   │
│  │  1. DataCopy: GM → UB (m, v, grad)  │                   │
│  │  2. Compute:                        │                   │
│  │     - Mul: grad²                    │                   │
│  │     - Muls: β₁*m, β₂*v             │                   │
│  │     - Muls: (1-β₁)*grad, (1-β₂)*grad²│                  │
│  │     - Add: m_out, v_out             │                   │
│  │  3. DataCopy: UB → GM (m_out, v_out)│                   │
│  │                                     │                   │
│  └─────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

### 2.4 物理视图

**目标芯片**: Ascend910B (arch32)

```
┌─────────────────────────────────────────────────────────────┐
│                    Ascend910B 部署                          │
├─────────────────────────────────────────────────────────────┤
│  AI Core 阵列 (最多24核)                                    │
│  ┌─────┐ ┌─────┐ ┌─────┐       ┌─────┐                    │
│  │Core0│ │Core1│ │Core2│ ...   │CoreN│                    │
│  │     │ │     │ │     │       │     │                    │
│  │Kernel│ │Kernel│ │Kernel│     │Kernel│                    │
│  └─────┘ └─────┘ └─────┘       └─────┘                    │
│                                                             │
│  Global Memory (HBM)                                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ m | v | grad | m_out | v_out | workspace | tiling  │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 2.5 用户视图

**调用方式**: ACLNN 接口

```cpp
// 典型调用流程
aclnnAdamApplyOneGetWorkspaceSize(m, v, grad, beta1, beta2, m_out, v_out, &workspaceSize, &executor);
aclnnAdamApplyOne(workspace, workspaceSize, executor, stream);
```

## 3. 实现方案

### 3.0 模板划分总览

**TilingKey 划分**（基于数据类型）：

| 模板编号 | TilingKey | 触发条件 | 数据类型 |
|---------|-----------|---------|---------|
| 模板一 | 0 | dtype == float32 | float |
| 模板二 | 1 | dtype == float16 | half |

> **说明**：现有实现使用 `TILING_KEY_IS` 宏（已废弃），需要改造为模板化编程。

### 3.1 模板一：FP32 计算路径

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 0 |
| **触发条件** | dtype == DT_FLOAT |
| **适用场景** | float32 精度要求高的训练场景 |

#### 3.1.2 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | DataCopyPad | GM → UB (m, v, grad) |
| 计算 grad² | Mul | grad * grad → grad2 |
| 计算 β₁*m | Muls | m * beta1 → mTmp |
| 计算 (1-β₁)*grad | Muls | grad * oneMinusBeta1 → gradTmp |
| 更新 m_out | Add | mTmp + gradTmp → m_out |
| 计算 β₂*v | Muls | v * beta2 → vTmp |
| 计算 (1-β₂)*grad² | Muls | grad2 * oneMinusBeta2 → grad2Tmp |
| 更新 v_out | Add | vTmp + grad2Tmp → v_out |
| 数据搬出 | DataCopyPad | UB → GM (m_out, v_out) |

#### 3.1.3 数据流设计

```
GM ──────── DataCopy ──────► UB
 │                               │
 │   m, v, grad                  │
 │                               ▼
 │                           ┌─────────────┐
 │                           │   Compute   │
 │                           │             │
 │                           │ grad²       │
 │                           │ β₁*m        │
 │                           │ (1-β₁)*grad │
 │                           │ m_out       │
 │                           │ β₂*v        │
 │                           │ (1-β₂)*grad²│
 │                           │ v_out       │
 │                           └─────────────┘
 │                               │
 │                               ▼
 ◄──────── DataCopy ◄────────── UB
     m_out, v_out
```

#### 3.1.4 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| inputQueueM | ubLength * sizeof(T) | 输入 m 缓冲区 |
| inputQueueV | ubLength * sizeof(T) | 输入 v 缓冲区 |
| inputQueueGrad | ubLength * sizeof(T) | 输入 grad 缓冲区 |
| outputQueueM | ubLength * sizeof(T) | 输出 m_out 缓冲区 |
| outputQueueV | ubLength * sizeof(T) | 输出 v_out 缓冲区 |
| tmpBufGrad2 | ubLength * sizeof(T) | grad² 临时缓冲区 |

**总 UB 消耗**: `6 * ubLength * sizeof(T)`

### 3.2 模板二：FP16 计算路径

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 1 |
| **触发条件** | dtype == DT_FLOAT16 |
| **适用场景** | float16 混合精度训练 |

#### 3.2.2 API 映射

与 FP32 路径相同，使用 `half` 类型实例化。

## 4. Tiling 策略

### 4.1 多核切分策略

```
总数据量: totalNum
核数: GetBlockDim()
单核处理量: blockFactor = (totalNum + GetBlockDim() - 1) / GetBlockDim()
```

### 4.2 UB 切分策略

```
UB 容量限制: 优先满足 6 个缓冲区
ubFactor = min(UB_SIZE / (6 * sizeof(T)), blockFactor)
```

### 4.3 TilingData 结构

```cpp
struct AdamApplyOneTilingData {
    int64_t totalNum;       // 总元素数
    int64_t blockFactor;    // 单核处理元素数
    int64_t ubFactor;       // 单次 UB 处理元素数
    float beta1;            // 一阶矩衰减率
    float beta2;            // 二阶矩衰减率
    float oneMinusBeta1;    // 1 - beta1
    float oneMinusBeta2;    // 1 - beta2
};
```

## 5. Kernel 模板选择

### 5.1 模板级别判定

| 算子特征 | 本算子 | 推荐级别 |
|---------|--------|---------|
| 多输入（3输入） | ✅ | Level 2 |
| 多输出（2输出） | ✅ | Level 2 |
| 逐元素计算 | ✅ | Level 2 |
| 无归约 | ✅ | - |

### 5.2 推荐模板

**推荐级别**: Level 2 - 多输入逐元素模板

**理由**:
1. 三输入两输出结构
2. 逐元素计算，无需复杂归约
3. 双缓冲可提升性能

## 6. 性能优化

### 6.1 并行策略
- 多核并行：按数据维度均匀切分到各 AI Core
- 双缓冲：使用 BUFFER_NUM=2 实现搬运与计算重叠

### 6.2 流水线设计
```
┌─────────────────────────────────────────────────────────────┐
│                        流水线执行                            │
├─────────────────────────────────────────────────────────────┤
│  Cycle 0: CopyIn(0)                                         │
│  Cycle 1: CopyIn(1)  +  Compute(0)                          │
│  Cycle 2: CopyIn(2)  +  Compute(1)  +  CopyOut(0)           │
│  Cycle 3: CopyIn(3)  +  Compute(2)  +  CopyOut(1)           │
│  ...                                                        │
└─────────────────────────────────────────────────────────────┘
```

## 7. 构建命令

### 7.1 编译算子
```bash
cd ops-math
bash build.sh --ops=AdamApplyOne --soc=Ascend910B -j8
```

### 7.2 编译并运行 UT
```bash
bash build.sh -u --ops=AdamApplyOne
```

## 8. 风险评估

### 8.1 API 风险
- **风险**: 现有代码使用废弃的 `TILING_KEY_IS` 宏
- **应对**: 需要改造为模板化编程，使用 `ASCENDC_TPL_ARGS_DECL` 和 `ASCENDC_TPL_SEL`

### 8.2 精度风险
- **风险**: FP16 精度可能不够，特别是小梯度场景
- **应对**: 保持参数（beta1, beta2）使用 float 类型传递

### 8.3 功能缺失
- **风险**: 缺少 Tiling 实现文件（`_tiling.cpp`）
- **应对**: 需要新建 Tiling 实现文件

## 9. 交付件清单

| 模块 | 文件 | 状态 | 说明 |
|------|------|------|------|
| **算子定义** | op_host/adam_apply_one_def.cpp | ✅ 已存在 | 已配置 ascend910b |
| **Tiling** | op_host/adam_apply_one_tiling.cpp | ❌ 需新建 | Tiling切分逻辑 |
| **Tiling** | op_host/adam_apply_one_tiling.h | ❌ 需新建 | Tiling头文件 |
| **Tiling** | op_kernel/adam_apply_one_tiling_key.h | ✅ 已存在 | TilingKey定义 |
| **Tiling** | op_kernel/adam_apply_one_tiling_data.h | ✅ 已存在 | TilingData结构体 |
| **Kernel** | op_kernel/adam_apply_one.cpp | ✅ 已存在 | 需改造为模板化 |
| **Kernel** | op_kernel/adam_apply_one.h | ✅ 已存在 | Kernel类实现 |
| **InferShape** | op_host/adam_apply_one_infershape.cpp | ✅ 已存在 | Shape推导 |
| **构建** | CMakeLists.txt | ❌ 需新建 | 构建配置 |
| **测试** | tests/ut/ | ❌ 需新建 | 单元测试 |
| **测试** | tests/st/ | ❌ 需新建 | 集成测试 |
