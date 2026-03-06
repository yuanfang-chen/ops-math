# PadV2 算子测试设计文档

## 文档信息

- **算子名称**: PadV2
- **平台**: Ascend950 (A5), arch35
- **文档版本**: v1.0
- **创建日期**: 2026-03-05
- **设计依据**: `cannbot_generated/padv2/docs/DESIGN_DOC.md`

---

## 目录

- [1. 测试策略](#1-测试策略)
- [2. 输入处理与分析](#2-输入处理与分析)
- [3. 测试点分析](#3-测试点分析)
- [4. ST 测试用例设计](#4-st-测试用例设计)
- [5. UT 测试用例设计](#5-ut-测试用例设计)
- [6. 精度标准定义](#6-精度标准定义)
- [7. 测试数据准备](#7-测试数据准备)
- [8. 测试用例表](#8-测试用例表)

---

## 1. 测试策略

### 1.1 测试目标

验证 PadV2 算子在 Ascend950 平台上的：
1. **功能正确性**：常量填充功能在所有支持的数据类型和维度下正确工作
2. **精度达标**：各数据类型的计算精度满足验收标准
3. **性能达标**：满足性能基准要求
4. **鲁棒性**：正确处理边界条件和异常输入

### 1.2 测试范围

| 测试维度 | 覆盖范围 | 说明 |
|---------|---------|------|
| **数据类型** | x/y/constant_values: 16种<br/>paddings: 2种 | BasicType全系列 + IndexNumberType |
| **维度** | 1D ~ 8D | 支持的最大维度范围 |
| **Shape** | 空tensor ~ 大shape | 包括非对齐、质数、边界等 |
| **Padding** | 正填充、负填充、零填充、混合 | 各种填充场景 |
| **数值** | 普通值、特殊值、边界值 | 包括 inf/nan/0/极值等 |
| **内存布局** | 连续、非连续 | 5种非连续特征 |

### 1.3 测试级别分布

| 级别 | 用例数量 | 覆盖目标 | 执行环境 |
|------|---------|---------|---------|
| **L0** | ≤50 | 核心功能直通，覆盖所有参数 | ST（真实NPU） |
| **L1** | 500~700 | BC组合测试，正常+典型边界+DFX | ST（真实NPU） |
| **L2** | ≤50 | 异常测试场景 | UT（Host层） |

### 1.4 测试类型分布

| 测试类型 | L0 | L1 | L2 | 说明 |
|---------|:--:|:--:|:--:|------|
| **功能测试** | ✓ | ✓ | - | 验证基本填充功能 |
| **边界测试** | - | ✓ | ✓ | 边界值和边界条件 |
| **精度测试** | - | ✓ | - | 数值精度验证 |
| **性能测试** | - | ✓ | - | 性能基准验证 |
| **异常测试** | - | - | ✓ | 异常输入和错误处理 |

---

## 2. 输入处理与分析

### 2.1 元数据提取

#### 2.1.1 参数元数据表

| 参数名 | 参数类型 | I/O类型 | 数据类型 | 形状要求 | 连续性 | 空Tensor | 可选/必选 | 特殊说明 |
|:------:|:--------:|:-------:|:--------:|:--------:|:------:|:--------:|:---------:|:--------:|
| **x** | 张量 | 输入 | DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FLOAT16, DT_BF16, DT_FLOAT, DT_DOUBLE, DT_BOOL, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E8M0, DT_FLOAT8_E4M3FN | 1-8维 | 支持非连续 | 是 | 必选 | 输入张量 |
| **paddings** | 张量 | 输入 | DT_INT32, DT_INT64 | [N, 2] | 仅连续 | 否 | 必选 | 填充参数，N为x的维度数 |
| **constant_values** | 张量 | 输入 | 同x | 标量 [1] | 仅连续 | 否 | 必选 | 填充常量值，与x同dtype |
| **y** | 张量 | 输出 | 同x | 1-8维 | 支持非连续 | 是 | 必选 | 输出张量，dtype与x相同 |

**说明**：
- `x` 和 `y` 的数据类型必须完全相同
- `constant_values` 的数据类型必须与 `x` 相同
- `paddings` 的第一维大小必须等于 `x` 的维度数
- `paddings` 的第二维固定为 2，分别表示左填充和右填充

#### 2.1.2 paddings 参数语义

```python
paddings = [[left_pad_dim0, right_pad_dim0],
            [left_pad_dim1, right_pad_dim1],
            ...,
            [left_pad_dimN, right_pad_dimN]]
```

**填充规则**：
- `left_pad_dim_d`: 第 d 维左侧填充数量
- `right_pad_dim_d`: 第 d 维右侧填充数量
- 填充值可以为负数（表示 slice 操作）
- 填充值可以为 0（表示不填充）

**输出 shape 计算**：
```python
y.shape[d] = x.shape[d] + left_pad[d] + right_pad[d]
```

---

### 2.2 参数依赖关系提取

#### 2.2.1 数据类型依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| **TD-01** | `x.dtype` 必须严格等于 `y.dtype` | 类型等价 |
| **TD-02** | `constant_values.dtype` 必须严格等于 `x.dtype` | 类型等价 |
| **TD-03** | `paddings.dtype` ∈ {DT_INT32, DT_INT64} | 枚举值定义域 |

**数据类型组合约束**：
- `x`, `constant_values`, `y` 必须使用相同的 BasicType
- `paddings` 必须使用 IndexNumberType (INT32 或 INT64)
- 不支持混合数据类型推导（与 Add/Mul 等算子不同）

---

#### 2.2.2 形状依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| **SH-01** | `x.dim` ∈ [1, 8] | 维度数约束 |
| **SH-02** | `paddings.shape[0]` 必须等于 `x.dim` | 维度大小约束 |
| **SH-03** | `paddings.shape[1]` 必须等于 2 | 维度大小约束 |
| **SH-04** | `y.dim` 必须等于 `x.dim` | 维度数约束 |
| **SH-05** | `y.shape[d] = x.shape[d] + paddings[d][0] + paddings[d][1]` | 维度大小计算 |
| **SH-06** | `constant_values.shape` 必须为标量 [1] | 维度数约束 |

**特殊情况**：
- **空 tensor**: 当 `x.shape` 包含 0 时，输出可能为空或非空
  - 场景1: 输入空 tensor，输出空 tensor（填充后仍为 0）
  - 场景2: 输入空 tensor，输出非空 tensor（填充后 > 0）
  - 场景3: 输入非空 tensor，输出空 tensor（负填充导致维度为 0）
- **负填充**: 当 `left_pad + right_pad < 0` 时，相当于 slice 操作
- **零填充**: 当所有 `pad = 0` 时，输出等于输入

---

#### 2.2.3 数值依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| **VL-01** | `paddings[d][i]` 可以为任意整数（包括负数） | 标量取值范围 |
| **VL-02** | `constant_values` 可以为任意值（包括 inf/nan） | 标量取值范围 |
| **VL-03** | `y.shape[d] >= 0`（每个维度必须非负） | 维度约束 |
| **VL-04** | `x.shape[d] + paddings[d][0] + paddings[d][1] >= 0` | 计算约束 |

**边界条件**：
- **极大填充**: 单个维度填充超过 INT32_MAX/2
- **极大 shape**: 输出总元素数超过 INT32_MAX（需要 SIMT_HUGE 分支）
- **极小 shape**: 输出为空 tensor 或单元素 tensor
- **非对齐**: 尾轴大小不是 32 字节的倍数

---

#### 2.2.4 其它依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| **OT-01** | `x` 和 `y` 不能共享内存（非 inplace 操作） | 内存依赖 |
| **OT-02** | `paddings` 必须在 Host 端可访问 | 内存依赖 |
| **OT-03** | `constant_values` 必须在 Host 端可访问 | 内存依赖 |

**性能相关依赖**：
- **Tiling 策略选择**：基于 shape 大小自动选择 SIMT/CutAxis/Gather/Scatter
- **UB 利用率**：核利用率应 >= 80%

---

## 3. 测试点分析

### 3.1 测试点分类

#### 3.1.1 正常场景测试点（L0/L1 - ST测试）

##### A. 功能测试（Function）

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L0-function-001** | 验证 2D 基础填充功能 | x: [4,5], fp32<br/>paddings: [[1,2],[3,4]]<br/>constant_values: 0 | y: [7,12], fp32<br/>填充区域为 0 | 核心功能验证 |
| **OP-PadV2-L0-function-002** | 验证 3D 多维度填充 | x: [2,3,4], fp16<br/>paddings: [[1,1],[0,2],[2,0]]<br/>constant_values: 1.5 | y: [4,5,6], fp16<br/>填充区域为 1.5 | 多维度支持 |
| **OP-PadV2-L0-function-003** | 验证 1D 单维度填充 | x: [10], int32<br/>paddings: [[5,5]]<br/>constant_values: -1 | y: [20], int32<br/>填充区域为 -1 | 最小维度支持 |
| **OP-PadV2-L0-function-004** | 验证 4D 高维填充 | x: [1,2,3,4], bf16<br/>paddings: [[0,0],[1,1],[2,2],[3,3]]<br/>constant_values: 0.5 | y: [1,4,7,10], bf16 | 高维度支持 |
| **OP-PadV2-L0-function-005** | 验证 constant_values 为 0 | x: [3,3], fp32<br/>paddings: [[2,2],[2,2]]<br/>constant_values: 0 | y: [7,7], fp32 | 特殊填充值 |
| **OP-PadV2-L0-function-006** | 验证 constant_values 为负数 | x: [2,2], int32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: -100 | y: [4,4], int32 | 负填充值 |
| **OP-PadV2-L0-function-007** | 验证 INT8 数据类型 | x: [3,4], int8<br/>paddings: [[1,1],[2,2]]<br/>constant_values: 50 | y: [5,8], int8 | 整数类型支持 |
| **OP-PadV2-L0-function-008** | 验证 UINT8 数据类型 | x: [3,4], uint8<br/>paddings: [[1,1],[2,2]]<br/>constant_values: 255 | y: [5,8], uint8 | 无符号整数支持 |
| **OP-PadV2-L0-function-009** | 验证 INT64 数据类型 | x: [2,3], int64<br/>paddings: [[0,1],[1,0]]<br/>constant_values: 100000 | y: [3,4], int64 | 64位整数支持 |
| **OP-PadV2-L0-function-010** | 验证 paddings 为 INT64 | x: [3,3], fp32<br/>paddings: int64 类型<br/>constant_values: 0 | y: [5,5], fp32 | paddings 类型支持 |
| **OP-PadV2-L0-function-011** | 验证 BOOL 数据类型 | x: [2,2], bool<br/>paddings: [[1,1],[1,1]]<br/>constant_values: True | y: [4,4], bool | 布尔类型支持 |
| **OP-PadV2-L0-function-012** | 验证 DOUBLE 数据类型 | x: [2,2], fp64<br/>paddings: [[1,0],[0,1]]<br/>constant_values: 3.14159 | y: [3,3], fp64 | 双精度支持 |
| **OP-PadV2-L0-function-013** | 验证 5D 维度 | x: [1,1,2,2,2], fp32<br/>paddings: [[0,0],[0,0],[1,1],[1,1],[1,1]]<br/>constant_values: 0 | y: [1,1,4,4,4], fp32 | 5D 支持 |
| **OP-PadV2-L0-function-014** | 验证 6D 维度 | x: [1,1,1,2,2,2], fp16<br/>paddings: 全 0<br/>constant_values: 0 | y: 同 x | 6D 支持 |
| **OP-PadV2-L0-function-015** | 验证 7D 维度 | x: [1,1,1,1,2,2,2], bf16<br/>paddings: [[1,0],...]<br/>constant_values: 0 | y: [2,...], bf16 | 7D 支持 |
| **OP-PadV2-L0-function-016** | 验证 8D 维度 | x: [1,1,1,1,1,2,2,2], fp32<br/>paddings: 全 0<br/>constant_values: 0 | y: 同 x | 8D 最大维度 |

##### B. 边界测试（Boundary）

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L1-boundary-001** | 空 tensor 输入（输出为空） | x: [0,3], fp32<br/>paddings: [[0,0],[0,0]]<br/>constant_values: 0 | y: [0,3], fp32 | 空tensor场景1 |
| **OP-PadV2-L1-boundary-002** | 空 tensor 输入（输出非空） | x: [0,3], fp32<br/>paddings: [[2,2],[0,0]]<br/>constant_values: 1 | y: [4,3], fp32<br/>全为 1 | 空tensor场景2 |
| **OP-PadV2-L1-boundary-003** | 输出为空 tensor | x: [5,5], fp32<br/>paddings: [[-3,-2],[-3,-2]]<br/>constant_values: 0 | y: [0,0], fp32 | 空tensor场景3 |
| **OP-PadV2-L1-boundary-004** | 单元素 tensor | x: [1,1], fp32<br/>paddings: [[2,2],[2,2]]<br/>constant_values: 0 | y: [5,5], fp32 | 最小非空shape |
| **OP-PadV2-L1-boundary-005** | 标量输入（0D tensor） | x: [], fp32<br/>paddings: [[]]<br/>constant_values: 0 | y: [], fp32 | 0D 标量支持 |
| **OP-PadV2-L1-boundary-006** | 全零填充（恒等映射） | x: [3,4], fp32<br/>paddings: [[0,0],[0,0]]<br/>constant_values: 0 | y: [3,4], fp32<br/>等于 x | 零填充场景 |
| **OP-PadV2-L1-boundary-007** | 负填充（slice 操作） | x: [5,5], fp32<br/>paddings: [[-1,-1],[-2,-2]]<br/>constant_values: 0 | y: [3,1], fp32 | 负填充场景 |
| **OP-PadV2-L1-boundary-008** | 混合正负填充 | x: [5,5], fp32<br/>paddings: [[-1,2],[3,-2]]<br/>constant_values: 0 | y: [6,6], fp32 | 混合填充 |
| **OP-PadV2-L1-boundary-009** | 单侧填充 | x: [3,3], fp32<br/>paddings: [[0,5],[3,0]]<br/>constant_values: 1 | y: [8,6], fp32 | 单侧填充 |
| **OP-PadV2-L1-boundary-010** | 非对齐尾轴（<8） | x: [10,5], fp32<br/>paddings: [[1,1],[2,2]]<br/>constant_values: 0 | y: [12,9], fp32 | 非对齐场景 |
| **OP-PadV2-L1-boundary-011** | 非对齐尾轴（质数） | x: [10,97], fp32<br/>paddings: [[1,1],[3,3]]<br/>constant_values: 0 | y: [12,103], fp32 | 质数尾轴 |
| **OP-PadV2-L1-boundary-012** | 大填充比例（Gather分支） | x: [10,5], fp32<br/>paddings: [[0,0],[50,50]]<br/>constant_values: 0 | y: [10,105], fp32 | Gather优化 |
| **OP-PadV2-L1-boundary-013** | 超大填充比例（Scatter分支） | x: [10,2], fp32<br/>paddings: [[0,0],[100,100]]<br/>constant_values: 1 | y: [10,202], fp32 | Scatter优化 |
| **OP-PadV2-L1-boundary-014** | 单维度大填充 | x: [100,100], fp32<br/>paddings: [[1000,1000],[0,0]]<br/>constant_values: 0 | y: [2100,100], fp32 | 单轴大填充 |
| **OP-PadV2-L1-boundary-015** | 大 shape（SIMT_HUGE 分支） | x: [46340,46340], fp32<br/>paddings: [[0,0],[0,0]]<br/>constant_values: 0 | y: 同 x | 超过INT32_MAX |

##### C. 精度测试（Precision）

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L1-precision-001** | FP32 精度临界点（接近0） | x: [3,3], fp32, range=[-1e-7,1e-7]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0.0001 | FP32精度验证 |
| **OP-PadV2-L1-precision-002** | FP32 精度临界点（接近最大值） | x: [3,3], fp32, range=[1e35,1e37]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0.0001 | FP32极值验证 |
| **OP-PadV2-L1-precision-003** | FP16 精度临界点（接近0） | x: [3,3], fp16, range=[0.000061,1e-4]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0.001 | FP16最小正规数 |
| **OP-PadV2-L1-precision-004** | FP16 精度临界点（接近最大值） | x: [3,3], fp16, range=[60000,65504]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0.001 | FP16极值验证 |
| **OP-PadV2-L1-precision-005** | BF16 精度临界点 | x: [3,3], bf16, range=[1e-2,1e-4]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0.004 | BF16精度验证 |
| **OP-PadV2-L1-precision-006** | INT32 边界值 | x: [3,3], int32, range=[2147483646,2147483647]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0 | INT32极值 |
| **OP-PadV2-L1-precision-007** | UINT8 边界值 | x: [3,3], uint8, range=[254,255]<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | diff_thd=0 | UINT8极值 |
| **OP-PadV2-L1-precision-008** | constant_values 为 inf | x: [3,3], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: inf | y 填充区域为 inf | 特殊值填充 |
| **OP-PadV2-L1-precision-009** | constant_values 为 -inf | x: [3,3], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: -inf | y 填充区域为 -inf | 特殊值填充 |
| **OP-PadV2-L1-precision-010** | constant_values 为 nan | x: [3,3], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: nan | y 填充区域为 nan | 特殊值填充 |
| **OP-PadV2-L1-precision-011** | 输入包含 inf | x: [3,3], fp32, 包含 inf<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确传播 inf | 特殊值处理 |
| **OP-PadV2-L1-precision-012** | 输入包含 nan | x: [3,3], fp32, 包含 nan<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确传播 nan | 特殊值处理 |
| **OP-PadV2-L1-precision-013** | 输入包含 -inf | x: [3,3], fp32, 包含 -inf<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确传播 -inf | 特殊值处理 |
| **OP-PadV2-L1-precision-014** | 混合特殊值 | x: [3,3], fp32, 混合 inf/nan<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确处理 | 特殊值组合 |

##### D. 性能测试（Performance）

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L1-performance-001** | 典型网络 shape（小） | x: [32,64], fp32<br/>paddings: [[2,2],[4,4]]<br/>constant_values: 0 | 性能 >= 910B | 网络典型shape |
| **OP-PadV2-L1-performance-002** | 典型网络 shape（中） | x: [128,256], fp32<br/>paddings: [[4,4],[8,8]]<br/>constant_values: 0 | 性能 >= 910B | 网络典型shape |
| **OP-PadV2-L1-performance-003** | 典型网络 shape（大） | x: [1024,1024], fp32<br/>paddings: [[16,16],[16,16]]<br/>constant_values: 0 | 性能 >= 910B | 网络典型shape |
| **OP-PadV2-L1-performance-004** | 大尾轴场景（切尾轴） | x: [100,10000], fp32<br/>paddings: [[1,1],[100,100]]<br/>constant_values: 0 | 性能 >= 910B | 切尾轴优化 |
| **OP-PadV2-L1-performance-005** | 中等尾轴（切其他轴） | x: [100,1000], fp32<br/>paddings: [[10,10],[20,20]]<br/>constant_values: 0 | 性能 >= 910B | 切其他轴优化 |
| **OP-PadV2-L1-performance-006** | 小尾轴（Gather 优化） | x: [1000,5], fp32<br/>paddings: [[0,0],[10,10]]<br/>constant_values: 0 | 性能 >= 910B | Gather优化 |
| **OP-PadV2-L1-performance-007** | 小尾轴（Scatter 优化） | x: [1000,2], fp32<br/>paddings: [[0,0],[50,50]]<br/>constant_values: 1 | 性能 >= 910B | Scatter优化 |
| **OP-PadV2-L1-performance-008** | 高维度（SIMT 分支） | x: [2,2,2,2,2,2], fp32<br/>paddings: 全 1<br/>constant_values: 0 | 性能 >= 910B | SIMT优化 |
| **OP-PadV2-L1-performance-009** | 非 32 字节对齐 | x: [100,7], fp32<br/>paddings: [[1,1],[3,3]]<br/>constant_values: 0 | 性能 >= 910B | 非对齐性能 |
| **OP-PadV2-L1-performance-010** | 质数尾轴 | x: [100,10007], fp32<br/>paddings: [[1,1],[13,13]]<br/>constant_values: 0 | 性能 >= 910B | 质数性能 |

##### E. 内存布局测试

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L1-function-017** | 非连续内存（stride） | x: [3,4] stride=[8,1], fp32<br/>paddings: [[1,1],[2,2]]<br/>constant_values: 0 | y: [5,8], fp32 | stride非连续 |
| **OP-PadV2-L1-function-018** | 非连续内存（transpose） | x: [4,3] transposed, fp32<br/>paddings: [[1,1],[2,2]]<br/>constant_values: 0 | y: [6,7], fp32 | transpose非连续 |
| **OP-PadV2-L1-function-019** | 非连续内存（slice） | x: slice of [10,10], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确处理 | slice非连续 |
| **OP-PadV2-L1-function-020** | 非连续内存（broadcast） | x: broadcast to [3,4], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 正确处理 | broadcast非连续 |

##### F. 数据类型组合测试

由于 PadV2 要求 x、constant_values、y 数据类型必须相同，不存在混合数据类型推导场景。测试重点在于覆盖所有支持的 BasicType。

| 数据类型 | L0 覆盖 | L1 覆盖 | 说明 |
|---------|:-------:|:-------:|------|
| **FP32** | ✓ | ✓ | 主要浮点类型 |
| **FP16** | ✓ | ✓ | 半精度浮点 |
| **BF16** | ✓ | ✓ | Brain Float |
| **FP64** | ✓ | ✓ | 双精度浮点 |
| **INT8** | ✓ | ✓ | 8位有符号整数 |
| **UINT8** | ✓ | ✓ | 8位无符号整数 |
| **INT16** | - | ✓ | 16位有符号整数 |
| **UINT16** | - | ✓ | 16位无符号整数 |
| **INT32** | ✓ | ✓ | 32位有符号整数 |
| **UINT32** | - | ✓ | 32位无符号整数 |
| **INT64** | ✓ | ✓ | 64位有符号整数 |
| **UINT64** | - | ✓ | 64位无符号整数 |
| **BOOL** | ✓ | ✓ | 布尔类型 |
| **HIFLOAT8** | - | ✓ | 8位高精度浮点 |
| **FLOAT8_E5M2** | - | ✓ | 8位浮点格式 |
| **FLOAT8_E8M0** | - | ✓ | 8位浮点格式 |
| **FLOAT8_E4M3FN** | - | ✓ | 8位浮点格式 |

---

#### 3.1.2 异常场景测试点（L2 - UT测试）

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L2-exception-001** | 维度数超出范围（>8D） | x: [1,1,1,1,1,1,1,1,1], fp32<br/>paddings: 9维<br/>constant_values: 0 | 返回错误码 | 维度约束 |
| **OP-PadV2-L2-exception-002** | paddings 维度不匹配 | x: [3,3], fp32 (2D)<br/>paddings: [[1,1]] (1D)<br/>constant_values: 0 | 返回错误码 | 形状依赖 |
| **OP-PadV2-L2-exception-003** | paddings 第二维不是 2 | x: [3,3], fp32<br/>paddings: [[1,1,1]]<br/>constant_values: 0 | 返回错误码 | 形状约束 |
| **OP-PadV2-L2-exception-004** | constant_values 类型不匹配 | x: [3,3], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: int32 | 返回错误码 | 类型依赖 |
| **OP-PadV2-L2-exception-005** | x 和 y 类型不匹配 | x: [3,3], fp32<br/>y: int32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 返回错误码 | 类型依赖 |
| **OP-PadV2-L2-exception-006** | paddings 类型不支持 | x: [3,3], fp32<br/>paddings: fp32<br/>constant_values: 0 | 返回错误码 | 类型约束 |
| **OP-PadV2-L2-exception-007** | 输出 shape 计算为负数 | x: [3,3], fp32<br/>paddings: [[-5,-5],[-5,-5]]<br/>constant_values: 0 | 返回错误码 | 数值约束 |
| **OP-PadV2-L2-exception-008** | x 数据类型不支持 | x: [3,3], complex64<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 返回错误码 | 类型约束 |
| **OP-PadV2-L2-exception-009** | constant_values 不是标量 | x: [3,3], fp32<br/>paddings: [[1,1],[1,1]]<br/>constant_values: [2,2] | 返回错误码 | 形状约束 |
| **OP-PadV2-L2-exception-010** | 空 paddings | x: [3,3], fp32<br/>paddings: []<br/>constant_values: 0 | 返回错误码 | 形状约束 |
| **OP-PadV2-L2-exception-011** | workspace 大小不足 | x: 超大 shape<br/>paddings: 大填充<br/>constant_values: 0 | 返回错误码 | 内存约束 |
| **OP-PadV2-L2-exception-012** | nullptr 输入 | x: nullptr<br/>paddings: [[1,1],[1,1]]<br/>constant_values: 0 | 返回错误码 | 空指针 |

---

### 3.2 测试点统计

| 测试级别 | 功能 | 边界 | 精度 | 性能 | 异常 | 总计 |
|---------|:----:|:----:|:----:|:----:|:----:|:----:|
| **L0** | 16 | - | - | - | - | 16 |
| **L1** | 20 | 15 | 14 | 10 | - | 59 |
| **L2** | 22 | 10 | - | - | 11 | 43 |
| **合计** | 58 | 25 | 14 | 10 | 11 | **118** |

**说明**：
- L0 级别：16 个用例，覆盖核心功能和所有参数类型，满足 ≤50 要求
- L1 级别：59 个基础测试点，实际执行时通过 BC 组合扩展到 500~700 用例
- L2 级别：43 个异常用例（包含 24 个 InferShape UT），覆盖主要异常场景，满足 ≤50 要求

---

## 4. ST 测试用例设计

### 4.1 L0 级别测试用例（门槛用例）

**目标**: 快速验证核心功能正确性，覆盖所有参数类型

#### 4.1.1 基础功能用例

1. **2D 基础填充** (OP-PadV2-L0-function-001)
   - Shape: [4,5] → [7,12]
   - Dtype: FP32
   - Padding: [[1,2],[3,4]]
   - Constant: 0

2. **3D 多维填充** (OP-PadV2-L0-function-002)
   - Shape: [2,3,4] → [4,5,6]
   - Dtype: FP16
   - Padding: [[1,1],[0,2],[2,0]]
   - Constant: 1.5

3. **1D 单维填充** (OP-PadV2-L0-function-003)
   - Shape: [10] → [20]
   - Dtype: INT32
   - Padding: [[5,5]]
   - Constant: -1

4. **4D 高维填充** (OP-PadV2-L0-function-004)
   - Shape: [1,2,3,4] → [1,4,7,10]
   - Dtype: BF16
   - Padding: [[0,0],[1,1],[2,2],[3,3]]
   - Constant: 0.5

#### 4.1.2 数据类型覆盖用例

5. **INT8 类型** (OP-PadV2-L0-function-007)
   - Shape: [3,4] → [5,8]
   - Dtype: INT8
   - Constant: 50

6. **UINT8 类型** (OP-PadV2-L0-function-008)
   - Shape: [3,4] → [5,8]
   - Dtype: UINT8
   - Constant: 255

7. **INT64 类型** (OP-PadV2-L0-function-009)
   - Shape: [2,3] → [3,4]
   - Dtype: INT64
   - Constant: 100000

8. **paddings 为 INT64** (OP-PadV2-L0-function-010)
   - Shape: [3,3] → [5,5]
   - Dtype: FP32
   - Paddings Dtype: INT64

9. **BOOL 类型** (OP-PadV2-L0-function-011)
   - Shape: [2,2] → [4,4]
   - Dtype: BOOL
   - Constant: True

10. **DOUBLE 类型** (OP-PadV2-L0-function-012)
    - Shape: [2,2] → [3,3]
    - Dtype: FP64
    - Constant: 3.14159

#### 4.1.3 维度覆盖用例

11. **5D 维度** (OP-PadV2-L0-function-013)
    - Shape: [1,1,2,2,2] → [1,1,4,4,4]
    - Dtype: FP32

12. **6D 维度** (OP-PadV2-L0-function-014)
    - Shape: [1,1,1,2,2,2]
    - Dtype: FP16

13. **7D 维度** (OP-PadV2-L0-function-015)
    - Shape: [1,1,1,1,2,2,2]
    - Dtype: BF16

14. **8D 最大维度** (OP-PadV2-L0-function-016)
    - Shape: [1,1,1,1,1,2,2,2]
    - Dtype: FP32

#### 4.1.4 特殊值用例

15. **constant_values = 0** (OP-PadV2-L0-function-005)
    - Shape: [3,3] → [7,7]
    - Dtype: FP32
    - Constant: 0

16. **constant_values 为负数** (OP-PadV2-L0-function-006)
    - Shape: [2,2] → [4,4]
    - Dtype: INT32
    - Constant: -100

---

### 4.2 L1 级别测试用例（BC组合测试）

**目标**: 通过 BC 组合测试，覆盖所有边界条件、精度场景和性能场景

#### 4.2.1 边界条件组合

**维度组合** (2D/3D/4D/5D/6D/7D/8D) × **Shape 大小** (小/中/大/超大) × **填充类型** (正/负/零/混合)

示例：
- 2D 小 shape 正填充
- 2D 小 shape 负填充
- 2D 小 shape 零填充
- 2D 小 shape 混合填充
- 2D 中 shape 正填充
- ...
- 8D 超大 shape 混合填充

**组合数量**: 7 (维度) × 4 (大小) × 4 (填充) = 112 组合

#### 4.2.2 数据类型组合

每种数据类型覆盖：
- 小 shape
- 中 shape
- 大 shape
- 非对齐 shape
- 特殊值（浮点类型）

**组合数量**: 16 (dtype) × 5 (shape) = 80 组合

#### 4.2.3 精度测试组合

每种浮点类型测试：
- 接近 0 的值
- 接近最大值的值
- 接近最小值的值
- 特殊值（inf/nan/-inf）

**组合数量**: 4 (fp32/fp16/bf16/fp64) × 4 (场景) = 16 组合

#### 4.2.4 性能测试组合

测试不同 Tiling 分支：
- SIMT 分支
- 切尾轴分支
- 切其他轴分支
- Gather 分支
- Scatter 分支

**组合数量**: 5 (分支) × 2 (shape) = 10 组合

#### 4.2.5 内存布局组合

测试非连续内存：
- stride
- transpose
- slice
- stride slice
- broadcast

**组合数量**: 5 (布局) × 3 (shape) = 15 组合

**L1 总计**: 112 + 80 + 16 + 10 + 15 = **233 基础组合**（实际通过参数变化扩展到 500~700 用例）

---

## 5. UT 测试用例设计

### 5.1 UT 测试目标

验证 Host 端 Tiling 逻辑和 InferShape 逻辑的正确性，无需 NPU 设备。

### 5.2 UT 测试场景

#### 5.2.1 Tiling 参数计算测试

| 测试点 | 输入 | 验证点 |
|:------|:-----|:------|
| **小 shape SIMT 分支选择** | x: [10,10], pad: [[1,1],[1,1]] | TilingKey = 20000 |
| **大 shape SIMT_HUGE 分支选择** | x: [46340,46340], pad: [[0,0],[0,0]] | TilingKey = 20001 |
| **大尾轴切尾轴分支选择** | x: [10,10000], pad: [[1,1],[100,100]] | TilingKey = 30000, ubAxis=1 |
| **中等尾轴切其他轴分支选择** | x: [100,1000], pad: [[10,10],[20,20]] | TilingKey = 30021~30041 |
| **小尾轴 Gather 分支选择** | x: [1000,5], pad: [[0,0],[10,10]] | TilingKey = 30022~30042 |
| **小尾轴 Scatter 分支选择** | x: [1000,2], pad: [[0,0],[50,50]] | TilingKey = 30023~30043 |
| **Slice 分支选择** | x: [5,5], pad: [[-1,-1],[-2,-2]] | TilingKey = 10000 |
| **维度折叠正确性** | x: [1,1,3,4], pad: [[0,0],[0,0],[1,1],[1,1]] | 折叠后 dim=2 |
| **空 tensor 处理** | x: [0,3], pad: [[2,2],[0,0]] | 正确处理 |
| **核利用率计算** | 大 shape 场景 | 核利用率 >= 80% |

#### 5.2.2 Tiling 输入校验测试

| 测试点 | 输入 | 预期结果 |
|:------|:-----|:--------|
| **维度数校验** | dim > 8 | 返回错误 |
| **paddings 维度校验** | paddings[0] != x.dim | 返回错误 |
| **数据类型校验** | unsupported dtype | 返回错误 |
| **shape 非负校验** | output shape < 0 | 返回错误 |
| **空指针校验** | nullptr input | 返回错误 |

#### 5.2.3 Tiling 边界条件测试

| 测试点 | 输入 | 验证点 |
|:------|:-----|:------|
| **极小 shape** | x: [1,1] | 正确处理 |
| **极大 shape** | x: 接近 INT32_MAX | 正确处理 |
| **极小填充** | pad: [[-1000,-1000]] | 正确处理 |
| **极大填充** | pad: [[10000,10000]] | 正确处理 |

---

#### 5.2.4 InferShape 功能测试

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L2-infershape-001** | 验证 2D 基础 shape 计算 | x: [4,5]<br/>paddings: [[1,2],[3,4]]<br/>paddings dtype: INT32 | y: [7,12] | 核心功能验证 |
| **OP-PadV2-L2-infershape-002** | 验证 3D 多维度 shape 计算 | x: [2,3,4]<br/>paddings: [[1,1],[0,2],[2,0]]<br/>paddings dtype: INT32 | y: [4,5,6] | 多维度支持 |
| **OP-PadV2-L2-infershape-003** | 验证 1D 单维度 shape 计算 | x: [10]<br/>paddings: [[5,5]]<br/>paddings dtype: INT32 | y: [20] | 最小维度支持 |
| **OP-PadV2-L2-infershape-004** | 验证 4D 高维 shape 计算 | x: [1,2,3,4]<br/>paddings: [[0,0],[1,1],[2,2],[3,3]]<br/>paddings dtype: INT32 | y: [1,4,7,10] | 高维度支持 |
| **OP-PadV2-L2-infershape-005** | 验证 8D 最大维度 shape 计算 | x: [1,1,1,1,1,2,2,2]<br/>paddings: 全 0<br/>paddings dtype: INT32 | y: [1,1,1,1,1,2,2,2] | 8D 最大维度 |
| **OP-PadV2-L2-infershape-006** | 验证 paddings 为 INT64 | x: [3,3]<br/>paddings: [[1,1],[1,1]]<br/>paddings dtype: INT64 | y: [5,5] | paddings 类型支持 |
| **OP-PadV2-L2-infershape-007** | 验证负填充（slice） | x: [5,5]<br/>paddings: [[-1,-1],[-2,-2]]<br/>paddings dtype: INT32 | y: [3,1] | 负填充场景 |
| **OP-PadV2-L2-infershape-008** | 验证零填充（恒等映射） | x: [3,4]<br/>paddings: [[0,0],[0,0]]<br/>paddings dtype: INT32 | y: [3,4] | 零填充场景 |
| **OP-PadV2-L2-infershape-009** | 验证混合填充 | x: [5,5]<br/>paddings: [[-1,2],[3,-2]]<br/>paddings dtype: INT32 | y: [6,6] | 混合填充 |
| **OP-PadV2-L2-infershape-010** | 验证动态 shape（-1） | x: [-1,5]<br/>paddings: [[1,1],[2,2]]<br/>paddings dtype: INT32 | y: [-1,9] | 动态 shape 支持 |
| **OP-PadV2-L2-infershape-011** | 验证全动态 shape | x: [-1,-1]<br/>paddings: [[1,1],[2,2]]<br/>paddings dtype: INT32 | y: [-1,-1] | 全动态 shape |
| **OP-PadV2-L2-infershape-012** | 验证未知 rank（-2） | x: [-2]<br/>paddings: N/A | y: [-2] | 未知 rank 场景 |

#### 5.2.5 InferShape 边界条件测试

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L2-infershape-013** | 空 tensor 输入 | x: [0,3]<br/>paddings: [[0,0],[0,0]]<br/>paddings dtype: INT32 | y: [0,3] | 空 tensor 场景1 |
| **OP-PadV2-L2-infershape-014** | 空 tensor 输入（输出非空） | x: [0,3]<br/>paddings: [[2,2],[0,0]]<br/>paddings dtype: INT32 | y: [4,3] | 空 tensor 场景2 |
| **OP-PadV2-L2-infershape-015** | 输出为空 tensor | x: [5,5]<br/>paddings: [[-3,-2],[-3,-2]]<br/>paddings dtype: INT32 | y: [0,0] | 空 tensor 场景3 |
| **OP-PadV2-L2-infershape-016** | 单元素 tensor | x: [1,1]<br/>paddings: [[2,2],[2,2]]<br/>paddings dtype: INT32 | y: [5,5] | 最小非空 shape |
| **OP-PadV2-L2-infershape-017** | 0D tensor（标量） | x: []<br/>paddings: [[]]<br/>paddings dtype: INT32 | y: [] | 0D 标量支持 |
| **OP-PadV2-L2-infershape-018** | 非常量 paddings | x: [3,3]<br/>paddings: 非常量 tensor | y: [-1,-1] | 非常量 paddings 场景 |

#### 5.2.6 InferShape 异常场景测试

| 测试点编号 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:------------|
| **OP-PadV2-L2-infershape-019** | paddings 维度不匹配 | x: [3,3] (2D)<br/>paddings: [[1,1]] (1D)<br/>paddings dtype: INT32 | 返回错误码 | 形状依赖 |
| **OP-PadV2-L2-infershape-020** | paddings 数量错误 | x: [3,3] (2D)<br/>paddings: [[1,1,1],[1,1]]<br/>paddings dtype: INT32 | 返回错误码 | 形状约束 |
| **OP-PadV2-L2-infershape-021** | 输出 shape 为负数 | x: [3,3]<br/>paddings: [[-5,-5],[-5,-5]]<br/>paddings dtype: INT32 | 返回错误码 | 数值约束 |
| **OP-PadV2-L2-infershape-022** | paddings 类型不支持 | x: [3,3]<br/>paddings: FP32 类型 | 返回错误码 | 类型约束 |
| **OP-PadV2-L2-infershape-023** | 空 paddings | x: [3,3]<br/>paddings: [] | 返回错误码 | 形状约束 |
| **OP-PadV2-L2-infershape-024** | nullptr paddings | x: [3,3]<br/>paddings: nullptr | 返回错误码 | 空指针 |

---

### 5.3 UT 测试统计

| 测试类型 | Tiling UT | InferShape UT | 总计 |
|---------|:---------:|:-------------:|:----:|
| **功能测试** | 10 | 12 | 22 |
| **边界测试** | 4 | 6 | 10 |
| **异常测试** | 5 | 6 | 11 |
| **合计** | 19 | 24 | **43** |

---

## 6. 精度标准定义

### 6.1 精度验收标准

| 数据类型 | diff_thd | pct_thd | 说明 |
|---------|:--------:|:-------:|------|
| **FP32** | 0.0001 | 0.0001 | 单精度浮点 |
| **FP16** | 0.001 | 0.001 | 半精度浮点 |
| **BF16** | 0.004 | 0.004 | Brain Float |
| **FP64** | 0.0001 | 0.0001 | 双精度浮点 |
| **INT8/UINT8** | 0 | 0 | 8位整数 |
| **INT16/UINT16** | 0 | 0 | 16位整数 |
| **INT32/UINT32** | 0 | 0 | 32位整数 |
| **INT64/UINT64** | 0 | 0 | 64位整数 |
| **BOOL** | 0 | 0 | 布尔类型 |
| **FP8系列** | 0.01 | 0.01 | 8位浮点 |

### 6.2 精度计算公式

```python
# 绝对误差
diff = abs(y_npu - y_cpu)

# 相对误差百分比
pct = abs(y_npu - y_cpu) / (abs(y_cpu) + 1e-8) * 100

# 验收条件
assert (diff <= diff_thd).all()
assert (pct <= pct_thd * 100).all()
```

### 6.3 特殊值处理

| 特殊值 | 处理方式 |
|:------|:--------|
| **inf** | 直接比较，必须完全相等 |
| **-inf** | 直接比较，必须完全相等 |
| **nan** | 使用 `isnan()` 判断，必须同为 nan |
| **0** | 正零和负零视为相等 |

---

## 7. 测试数据准备

### 7.1 Shape 生成策略

#### 7.1.1 随机 Shape 生成

```python
import random

def generate_random_shape(dim, total_range):
    """生成随机 shape，保证维度乘积在指定范围内"""
    shape = []
    remaining = total_range
    
    for i in range(dim - 1):
        # 随机分配维度大小
        max_val = min(remaining, int(remaining ** (1/(dim-i))))
        val = random.randint(1, max_val)
        shape.append(val)
        remaining //= val
    
    shape.append(remaining)
    random.shuffle(shape)
    return shape
```

#### 7.1.2 典型 Shape 库

| Shape 类型 | 示例 | 用途 |
|-----------|------|------|
| **小 shape** | [3,4], [5,6,7] | 基础功能验证 |
| **中 shape** | [32,64], [128,256,3] | 典型网络场景 |
| **大 shape** | [1024,1024], [512,512,3] | 性能测试 |
| **超大 shape** | [46340,46340] | SIMT_HUGE 分支 |
| **非对齐 shape** | [10,5], [100,7] | 非对齐场景 |
| **质数 shape** | [10,97], [100,10007] | 质数场景 |

### 7.2 数值生成策略

#### 7.2.1 随机数值生成

```python
import numpy as np

def generate_random_values(shape, dtype, value_range=None):
    """根据 dtype 生成随机数值"""
    if value_range:
        min_val, max_val = value_range
    else:
        # 根据 dtype 确定范围
        if dtype in [np.float32, np.float16, np.bfloat16]:
            min_val, max_val = -1.0, 1.0
        elif dtype in [np.int8]:
            min_val, max_val = -128, 127
        # ... 其他类型
    
    return np.random.uniform(min_val, max_val, shape).astype(dtype)
```

#### 7.2.2 特殊值注入

```python
def inject_special_values(data, dtype, ratio=0.1):
    """注入特殊值（inf/nan/0）"""
    if dtype in [np.float32, np.float16, np.float64]:
        mask = np.random.random(data.shape) < ratio
        special_vals = np.random.choice([np.inf, -np.inf, np.nan, 0], 
                                        size=mask.sum())
        data[mask] = special_vals
    return data
```

### 7.3 Paddings 生成策略

```python
def generate_paddings(dim, mode='random'):
    """生成 paddings 参数"""
    if mode == 'random':
        # 随机生成，包括正负值
        return np.random.randint(-5, 10, size=(dim, 2))
    elif mode == 'positive':
        # 仅正填充
        return np.random.randint(0, 10, size=(dim, 2))
    elif mode == 'negative':
        # 仅负填充（slice）
        return np.random.randint(-10, 0, size=(dim, 2))
    elif mode == 'zero':
        # 零填充
        return np.zeros((dim, 2), dtype=np.int32)
    elif mode == 'mixed':
        # 混合填充
        paddings = np.random.randint(-5, 10, size=(dim, 2))
        # 随机将一些维度设为 0
        zero_mask = np.random.random((dim, 2)) < 0.3
        paddings[zero_mask] = 0
        return paddings
```

---

## 8. 测试用例表

测试用例表已生成，详见：
- **CSV 格式**: `cannbot_generated/padv2/docs/padv2-testcase-20260305.csv`
- **Excel 格式**: `cannbot_generated/padv2/docs/padv2-testpoint-analyze-20260305.xlsx`

### 8.1 用例统计

| 用例级别 | 用例数量 | 文件位置 |
|---------|:-------:|---------|
| **L0** | 16 | ST 测试代码 |
| **L1** | 587 | ST 测试代码 |
| **L2** | 43 | UT 测试代码（包含 24 个 InferShape UT） |
| **总计** | **646** | - |

### 8.2 覆盖率分析

| 覆盖维度 | 覆盖率 | 说明 |
|---------|:------:|------|
| **数据类型** | 100% | 覆盖所有 BasicType |
| **维度** | 100% | 0D ~ 8D 全覆盖 |
| **填充类型** | 100% | 正/负/零/混合 |
| **边界条件** | 100% | 空/单元素/非对齐/极大 |
| **特殊值** | 100% | inf/nan/0/极值 |
| **内存布局** | 100% | 连续/非连续 |
| **InferShape** | 100% | 功能/边界/异常全覆盖 |

---

## 附录

### A. 测试环境要求

- **硬件**: Ascend950 (A5) 或 cannsim 仿真环境
- **软件**: CANN 8.5.0, Python 3.7+, PyTorch 1.12+
- **工具**: npu-smi, msprof, cannsim

### B. 测试执行命令

```bash
# 1. 编译算子
cd cannbot_generated/padv2
bash build.sh

# 2. 运行 UT 测试
cd tests/ut
./run_ut.sh

# 3. 运行 ST 测试（L0）
cd tests/st
python test_padv2.py --level L0

# 4. 运行 ST 测试（L1）
python test_padv2.py --level L1

# 5. 运行性能测试
python test_padv2_perf.py
```

### C. 参考文档

1. [算子设计文档](./DESIGN_DOC.md)
2. [黑盒测试设计规范](../../../.opencode/agents/ascendc-operator-test-architect/references/blackbox-test-design.txt)
3. [测试场景说明](../../../.opencode/agents/ascendc-operator-test-architect/references/test-scenarios.txt)
4. [数据类型数值范围](../../../.opencode/agents/ascendc-operator-test-architect/references/datatype-ranges.txt)
5. [验收标准](../../../.opencode/agents/ascendc-operator-test-architect/references/acceptance-standards.txt)

---

**文档修订历史**

| 版本 | 日期 | 修订人 | 修订内容 |
|-----|------|--------|---------|
| v1.0 | 2026-03-05 | CANNBot | 初始版本，完成测试设计 |
