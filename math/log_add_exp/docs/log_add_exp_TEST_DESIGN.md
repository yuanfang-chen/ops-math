# LogAddExp 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-18 | CANNBot |

## 1. 概述

### 1.1 测试目标

对 LogAddExp 自定义算子进行功能验证和精度验证，确保算子在 Ascend910B (arch32) 平台上的计算正确性。

### 1.2 算子信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | LogAddExp |
| ACLNN 接口 | aclnnLogAddExp |
| 数学公式 | logaddexp(x, y) = max(x, y) + ln(1 + e^(-\|x - y\|)) |
| 算子类别 | 逐元素二元运算 (Broadcast Elementwise) |
| 支持数据类型 | float16, float32, bfloat16 |
| 目标芯片 | Ascend910B |
| 目标架构 | arch32 |

### 1.3 参考文档

| 文档 | 路径 |
|-----|------|
| 需求分析文档 | ops/log_add_exp/docs/REQUIREMENT_ANALYSIS.md |
| 详细设计文档 | ops/log_add_exp/docs/DETAILED_DESIGN.md |

---

## 2. 测试范围

### 2.1 ACLNN 接口

```cpp
aclnnStatus aclnnLogAddExpGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnLogAddExp(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 2.2 参数规格

| 参数名 | 类型 | IO | 数据类型 | 维度范围 | 格式 | 说明 |
|-------|------|-----|---------|---------|------|------|
| x | aclTensor | input | float16, float32, bfloat16 | 1~8 维 | ND | 第一个输入 tensor |
| y | aclTensor | input | float16, float32, bfloat16 | 1~8 维 | ND | 第二个输入 tensor，与 x 满足广播关系 |
| out | aclTensor | output | float16, float32, bfloat16 | 1~8 维 | ND | 输出 tensor，shape = broadcast(x.shape, y.shape) |

### 2.3 参数约束

| 约束编号 | 约束类型 | 描述 |
|---------|---------|------|
| C-TYPE-001 | 类型推导 | y.dtype 需与 x.dtype 兼容（PromoteType 推导） |
| C-TYPE-002 | 类型推导 | out.dtype = PromoteType(x.dtype, y.dtype) |
| C-BCAST-001 | 广播约束 | x.shape 和 y.shape 满足 NumPy 双向广播规则 |
| C-DIM-001 | 维度计算 | out.dimensions = max(x.dimensions, y.dimensions) |

---

## 3. 测试场景

### 3.1 正常场景

#### 3.1.1 数据类型场景

| 场景编号 | x.dtype | y.dtype | out.dtype | 计算精度 | 说明 |
|---------|---------|---------|-----------|---------|------|
| DT-001 | float32 | float32 | float32 | fp32 | 同类型 fp32 |
| DT-002 | float16 | float16 | float16 | fp32 (内部提升) | 同类型 fp16 |
| DT-003 | bfloat16 | bfloat16 | bfloat16 | fp32 (内部提升) | 同类型 bf16 |
| DT-004 | float16 | float32 | float32 | fp32 | 混合类型，提升到 fp32 |
| DT-005 | float32 | float16 | float32 | fp32 | 混合类型，提升到 fp32 |
| DT-006 | float16 | bfloat16 | float32 | fp32 | 混合类型，提升到 fp32 |
| DT-007 | bfloat16 | float16 | float32 | fp32 | 混合类型，提升到 fp32 |
| DT-008 | float32 | bfloat16 | float32 | fp32 | 混合类型，提升到 fp32 |
| DT-009 | bfloat16 | float32 | float32 | fp32 | 混合类型，提升到 fp32 |

#### 3.1.2 Shape 场景

| 场景编号 | x.shape | y.shape | out.shape | 说明 |
|---------|---------|---------|-----------|------|
| SH-001 | [N] | [N] | [N] | 1维，无广播 |
| SH-002 | [M, N] | [M, N] | [M, N] | 2维，无广播 |
| SH-003 | [B, M, N] | [B, M, N] | [B, M, N] | 3维，无广播 |
| SH-004 | [M, N] | [1, N] | [M, N] | 2维，y 第0维广播 |
| SH-005 | [1, N] | [M, N] | [M, N] | 2维，x 第0维广播 |
| SH-006 | [M, 1] | [1, N] | [M, N] | 2维，双向广播 |
| SH-007 | [N] | [M, N] | [M, N] | 维度不同，x 扩展 |
| SH-008 | [M, N] | [N] | [M, N] | 维度不同，y 扩展 |
| SH-009 | [B, M, N] | [1, 1, N] | [B, M, N] | 3维，多维广播 |
| SH-010 | 1~8 维 | 1~8 维 | 1~8 维 | 各维度数组合 |

#### 3.1.3 取值范围场景

| 场景编号 | 取值范围 | 说明 |
|---------|---------|------|
| VR-001 | [0, 0.001] | 接近零的小正数 |
| VR-002 | [-0.001, 0] | 接近零的小负数 |
| VR-003 | [1, 2] | 普通正数 |
| VR-004 | [-2, -1] | 普通负数 |
| VR-005 | [10, 1000] | 较大正数 |
| VR-006 | [-1000, -10] | 较大负数 |
| VR-007 | [-100, 100] | 混合正负数 |
| VR-008 | [0, 0] | 零值 |

### 3.2 边界场景

#### 3.2.1 特殊值场景

| 场景编号 | x 值 | y 值 | 预期输出 | 说明 |
|---------|------|------|---------|------|
| SV-001 | inf | inf | inf | 正无穷 + 正无穷 |
| SV-002 | -inf | -inf | -inf + ln(2) | 负无穷 + 负无穷 |
| SV-003 | inf | -inf | inf | 正无穷 + 负无穷 |
| SV-004 | nan | any | nan | NaN 传播 |
| SV-005 | any | nan | nan | NaN 传播 |
| SV-006 | nan | nan | nan | 双 NaN |
| SV-007 | inf | any_finite | inf | 正无穷 + 有限值 |
| SV-008 | -inf | any_finite | any_finite | 负无穷 + 有限值 |

#### 3.2.2 数值边界场景

| 场景编号 | 取值范围 | 说明 |
|---------|---------|------|
| NB-001 | [65504.0, 65504.0] | fp16 最大值 |
| NB-002 | [-65504.0, -65504.0] | fp16 最小值 |
| NB-003 | [6.103515625e-05, 6.103515625e-05] | fp16 最小正规格化数 |
| NB-004 | [-6.103515625e-05, -6.103515625e-05] | fp16 最小负规格化数 |
| NB-005 | [3.4028235e+38, 3.4028235e+38] | fp32 最大值 |
| NB-006 | [-3.4028235e+38, -3.4028235e+38] | fp32 最小值 |
| NB-007 | [1.1754943508e-38, 1.1754943508e-38] | fp32 最小正规格化数 |
| NB-008 | [-1.1754943508e-38, -1.1754943508e-38] | fp32 最小负规格化数 |
| NB-009 | [3.3895313892515355e+38, 3.3895313892515355e+38] | bf16 最大值 |
| NB-010 | [-3.3895313892515355e+38, -3.3895313892515355e+38] | bf16 最小值 |

---

## 4. 精度验收标准

### 4.1 精度标准定义

| 数据类型 | 精度标准 | 相对误差阈值 | 通过率要求 |
|---------|---------|------------|----------|
| float32 | 双万分之一 | 0.0001 | >= 99.99% |
| float16 | 双千分之一 | 0.001 | >= 99.9% |
| bfloat16 | 双千分之一 | 0.001 | >= 99.9% |

### 4.2 精度比对方法

使用 CPU Golden 计算参考值，与 NPU 计算结果进行逐元素精度比对。

**CPU Golden 计算公式**：
```
golden(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
```

**比对公式**：
```
relative_error = |npu_result - golden_result| / max(|golden_result|, epsilon)
```

其中 `epsilon` 为避免除零的小量。

### 4.3 特殊值精度处理

| 情况 | 精度比对方式 |
|-----|------------|
| golden = inf, npu = inf | 通过 |
| golden = -inf, npu = -inf | 通过 |
| golden = nan, npu = nan | 通过 |
| golden = 0, npu = 0 | 通过 |
| golden = 0, npu != 0 | 按绝对误差判断 |

---

## 5. 测试用例设计

### 5.1 用例分级

| 级别 | 策略 | 用例数 | 覆盖目标 | 用途 |
|-----|------|--------|---------|------|
| L0 | 单因子值覆盖 | 38 | 覆盖每个因子的所有取值至少一次 | 门禁测试，快速验证基本功能 |
| L1 | 两两组合覆盖 | 500 | 覆盖因子值的两两组合 | 功能测试，验证因子交互 |

### 5.2 测试因子

| 因子名 | 因子类型 | 取值数量 | 说明 |
|-------|---------|---------|------|
| x.dtype | 离散 | 3 | float16, float32, bfloat16 |
| y.dtype | 离散 | 3 | float16, float32, bfloat16 |
| out.dtype | 离散 | 3 | float16, float32, bfloat16 |
| x.dimensions | 离散 | 8 | 1~8 维 |
| y.dimensions | 离散 | 8 | 1~8 维 |
| out.dimensions | 离散 | 8 | 1~8 维 |
| x.value_range | 连续 | 25 (fp16), 26 (fp32), 26 (bf16) | 含特殊值 inf/-inf/nan |
| y.value_range | 连续 | 25 (fp16), 26 (fp32), 26 (bf16) | 含特殊值 inf/-inf/nan |
| x.format | 固定 | 1 | ND |
| y.format | 固定 | 1 | ND |
| out.format | 固定 | 1 | ND |

### 5.3 L0 用例覆盖度

| 指标 | 数值 |
|-----|------|
| 总因子数 | 14 |
| 总因子值数 | 107 |
| 已覆盖因子值数 | 107 |
| 覆盖率 | 100.00% |
| 最终用例数 | 38 |

### 5.4 L1 用例覆盖度

| 指标 | 数值 |
|-----|------|
| 离散因子数 | 6 |
| 两两组合总数 | 435 |
| 已覆盖组合数 | 379 |
| 覆盖率 | 87.13% |
| 最终用例数 | 500 |

---

## 6. 迭代测试规划

### 6.1 迭代与用例对应关系

| 迭代 | ST 用例范围 | 数据类型 | Shape 类型 | 说明 |
|------|-----------|---------|-----------|------|
| 迭代一 | L0 子集 | float32 | 基础 shape（同 shape，无广播） | 骨架验证 |
| 迭代二 | L0 子集 | float32 | 多 shape（不同维度，无广播） | 策略验证 |
| 迭代三 | L0 全量 + L1 | float16, float32, bfloat16 | 全 shape + 广播 + 边界 | 规格完整验证 |

### 6.2 迭代一用例筛选条件

- x.dtype = float32 且 y.dtype = float32
- x.dimensions = y.dimensions (无广播)
- 基础 shape：[2,3], [4,5,6] 等简单 shape

### 6.3 迭代二用例筛选条件

- x.dtype = float32 且 y.dtype = float32
- 多维度 shape：1维~8维，x.dimensions != y.dimensions 也包含
- 仍以非广播为主

### 6.4 迭代三用例筛选条件

- 全部数据类型：float16, float32, bfloat16 及混合类型
- 广播场景：x.shape 和 y.shape 维度不同或含维度为 1 的情况
- 边界值：inf, -inf, nan, 极大/极小值
- L0 全量 + L1 全量

---

## 7. 测试工程结构

```
log_add_exp/tests/st/
├── CMakeLists.txt              # CMake 构建配置
├── run.sh                      # 编译并执行测试脚本
├── test_aclnn_log_add_exp.cpp  # 测试主程序
└── testcases/                  # 测试用例数据
    ├── L0_test_cases.csv       # L0 测试用例（38条）
    ├── L1_test_cases.csv       # L1 测试用例（500条）
    ├── L0_coverage_report.yaml # L0 覆盖度报告
    └── L1_coverage_report.yaml # L1 覆盖度报告
```

---

## 8. 测试设计过程

### 8.1 参数定义

基于 ACLNN 接口定义，提取 3 个参数（x, y, out），定义数据类型（float16/float32/bfloat16）、维度范围（1~8）、取值范围（含特殊值 inf/-inf/nan）。

输出文件：`result/log_add_exp/03_参数定义.yaml`

### 8.2 测试因子提取

从参数定义中自动提取 18 个测试因子，涵盖存在性、格式、维度、数据类型、取值范围等维度。

输出文件：`result/log_add_exp/04_测试因子.yaml`

### 8.3 约束关系定义

定义 4 个显式约束和 5 个隐式约束，共 9 个约束：

| 约束编号 | 类型 | 描述 |
|---------|------|------|
| C-TYPE-001 | inferable_filter | y.dtype 需与 x.dtype 兼容 |
| C-TYPE-002 | inferable_filter | out.dtype = PromoteType(x.dtype, y.dtype) |
| C-BCAST-001 | broadcast_shape | x.shape 和 y.shape 双向广播 |
| C-DIM-001 | calculate | out.dimensions = max(x.dimensions, y.dimensions) |
| IMPLICIT-SHAPE-x | calculate | x.shape 由 x.dimensions 推导 |
| IMPLICIT-RANGE-x | calculate | x.value_range 由 x.dtype 推导 |
| IMPLICIT-SHAPE-y | calculate | y.shape 由 y.dimensions 推导 |
| IMPLICIT-RANGE-y | calculate | y.value_range 由 y.dtype 推导 |
| IMPLICIT-SHAPE-out | calculate | out.shape 由 out.dimensions 推导 |

输出文件：`result/log_add_exp/05_约束定义.yaml`

### 8.4 求解配置

通过拓扑排序构建因子依赖图，确定 3 层求解层级：

- Level 0（锚点因子，9个）：x.dtype, x.dimensions, y.dimensions, out.exist, out.format 等
- Level 1（4个）：y.dtype, out.dimensions, x.value_range, y.shape
- Level 2（4个）：out.dtype, out.shape, x.shape, y.value_range

输出文件：`result/log_add_exp/06_求解配置.yaml`

### 8.5 因子值生成

基于约束求解生成 10000 组满足所有约束的因子值组合。

输出文件：`result/log_add_exp/07_因子值.csv`

### 8.6 测试用例生成

从 10000 组因子值中，通过贪心算法选择最小覆盖集：

- L0：38 条用例，单因子值覆盖率 100%
- L1：500 条用例（67 条贪心选择 + 433 条随机补齐），两两组合覆盖率 87.13%

输出文件：
- `ops/log_add_exp/tests/st/testcases/L0_test_cases.csv`
- `ops/log_add_exp/tests/st/testcases/L1_test_cases.csv`

---

## 9. 风险与注意事项

### 9.1 精度风险

| 风险 | 影响 | 缓解措施 |
|-----|------|---------|
| fp16/bf16 中间计算精度损失 | 可能导致精度不达标 | 内部提升至 fp32 计算 |
| 特殊值 (inf/nan) 传播 | 可能产生非预期结果 | 测试用例覆盖所有特殊值场景 |
| 极大/极小值溢出 | 中间结果溢出 | 数值稳定公式保证 e^(-\|x-y\|) 不溢出 |

### 9.2 测试约束

| 约束 | 说明 |
|-----|------|
| 维度数限制 | 最大 8 维 |
| 广播兼容性 | x 和 y 的 shape 必须满足 NumPy 广播规则 |
| 数据类型兼容 | x 和 y 的 dtype 必须可通过 PromoteType 推导 |
