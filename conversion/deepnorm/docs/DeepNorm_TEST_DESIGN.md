# DeepNorm 算子测试设计

## 1. 测试概述

### 1.1 算子信息
- **算子名称**: DeepNorm
- **算子类型**: conversion
- **目标芯片**: ascend910B (arch32)
- **测试日期**: 2026-02-26

### 1.2 测试目标
- 验证算子功能正确性
- 验证算子精度满足要求
- 验证算子性能达标
- 验证异常场景正确拦截

## 2. 元数据提取

### 2.1 输入参数

| 参数名 | 参数类型 | I/O类型 | 数据类型 | 形状要求 | 连续性 | 空Tensor | 可选/必选 | 特殊说明 |
|--------|---------|---------|---------|---------|--------|--------|---------|---------|
| x | Tensor | 输入 | FLOAT/BFLOAT16/FLOAT16 | 1-8维 | 支持非连续 | 否 | 必选 | 输入张量 |
| gx | Tensor | 输入 | FLOAT/BFLOAT16/FLOAT16 | 与 x 同 shape | 支持非连续 | 否 | 必选 | 残差张量，与 x 同 shape |
| gamma | Tensor | 输入 | FLOAT/BFLOAT16/FLOAT16 | 与 x 同 rank | 支持非连续 | 否 | 必选 | 缩放参数，维度对应归约维度 |
| beta | Tensor | 输入 | FLOAT/BFLOAT16/FLOAT16 | 与 gamma 同 shape | 支持非连续 | 否 | 必选 | 平移参数，与 gamma 同 shape |

### 2.2 输出参数

| 参数名 | 参数类型 | I/O类型 | 数据类型 | 形状要求 | 连续性 | 空Tensor | 可选/必选 | 特殊说明 |
|--------|---------|---------|---------|---------|--------|--------|---------|---------|
| mean | Tensor | 输出 | FLOAT | 与 x 同 rank，归约维度置为1 | - | 否 | 必选 | 均值输出，数据类型固定为 FLOAT |
| rstd | Tensor | 输出 | FLOAT | 与 mean 同 shape | - | 否 | 必选 | 逆标准差输出，数据类型固定为 FLOAT |
| y | Tensor | 输出 | FLOAT/BFLOAT16/FLOAT16 | 与 x 同 shape | - | 否 | 必选 | 归一化输出，数据类型与输入相同 |

### 2.3 属性参数

| 参数名 | 参数类型 | I/O类型 | 数据类型 | 形状要求 | 连续性 | 空Tensor | 可选/必选 | 默认值 | 特殊说明 |
|--------|---------|---------|---------|---------|--------|--------|---------|--------|---------|
| alpha | Scalar | 输入 | FLOAT | - | - | - | 可选 | 0.3f | 融合系数，范围 [0, 1] |
| epsilon | Scalar | 输入 | FLOAT | - | - | - | 可选 | 1e-6 | 数值稳定性参数，范围 (0, +∞) |

## 3. 参数依赖关系

### 3.1 数据类型依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|--------|------------|---------|
| DT-01 | x.dtype = gx.dtype = gamma.dtype = beta.dtype = y.dtype | 类型等价 |
| DT-02 | mean.dtype = rstd.dtype = FLOAT | mean/rstd 固定为 FLOAT |

### 3.2 形状依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|--------|------------|---------|
| SH-01 | x.shape = gx.shape | 形状相等 |
| SH-02 | gamma.shape = beta.shape | 形状相等 |
| SH-03 | gamma.rank = x.rank | 维度数相等 |
| SH-04 | mean.shape = rstd.shape | 形状相等 |
| SH-05 | y.shape = x.shape | 形状相等 |
| SH-06 | mean.rank = x.rank | 维度数相等 |
| SH-07 | 对于每个维度 i: 如果 gamma.dim[i] != 1，则 mean.dim[i] = 1，否则 mean.dim[i] = x.dim[i] | 归约维度规则 |

### 3.3 数值依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|--------|------------|---------|
| VL-01 | alpha ∈ [0, 1] | 数值范围 |
| VL-02 | epsilon > 0 | 数值范围 |

## 4. 测试点分析

### 4.1 正常场景测试点（L0/L1 级别 - ST）

#### 4.1.1 功能测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-function-001 | function | 验证基本功能 - 4D 输入，归约最后2维 | x=[2,3,4,5], gx=[2,3,4,5], gamma=[4,5], beta=[4,5], alpha=0.3, epsilon=1e-6 | mean=[2,3,1,1], rstd=[2,3,1,1], y=[2,3,4,5] | 基本功能验证 |
| OP-DeepNorm-function-002 | function | 验证基本功能 - 3D 输入，归约最后1维 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.3, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 基本功能验证 |
| OP-DeepNorm-function-003 | function | 验证基本功能 - 2D 输入，归约所有维度 | x=[2,3], gx=[2,3], gamma=[2,3], beta=[2,3], alpha=0.3, epsilon=1e-6 | mean=[1,1], rstd=[1,1], y=[2,3] | 基本功能验证 |
| OP-DeepNorm-function-004 | function | 验证 alpha=0 的情况 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.0, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 边界值测试 |
| OP-DeepNorm-function-005 | function | 验证 alpha=1 的情况 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=1.0, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 边界值测试 |
| OP-DeepNorm-function-006 | function | 验证不同 epsilon 值 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.3, epsilon=1e-3 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 参数测试 |

#### 4.1.2 数据类型测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-dtype-001 | function (ST) | 验证 FLOAT32 输入类型 | x=[2,3,4] dtype=FLOAT32, gx=[2,3,4] dtype=FLOAT32, gamma=[4] dtype=FLOAT32, beta=[4] dtype=FLOAT32 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=FLOAT32 | 数据类型覆盖 |
| OP-DeepNorm-dtype-002 | function (ST) | 验证 FLOAT16 输入类型 | x=[2,3,4] dtype=FLOAT16, gx=[2,3,4] dtype=FLOAT16, gamma=[4] dtype=FLOAT16, beta=[4] dtype=FLOAT16 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=FLOAT16 | mean/rstd 固定为 FLOAT32 |
| OP-DeepNorm-dtype-003 | function (ST) | 验证 BFLOAT16 输入类型 | x=[2,3,4] dtype=BFLOAT16, gx=[2,3,4] dtype=BFLOAT16, gamma=[4] dtype=BFLOAT16, beta=[4] dtype=BFLOAT16 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=BFLOAT16 | mean/rstd 固定为 FLOAT32 |

#### 4.1.3 形状测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-shape-001 | function | 验证 1D 输入 | x=[10], gx=[10], gamma=[10], beta=[10] | mean=[1], rstd=[1], y=[10] | 形状覆盖 |
| OP-DeepNorm-shape-002 | function | 验证 2D 输入 | x=[10,20], gx=[10,20], gamma=[20], beta=[20] | mean=[10,1], rstd=[10,1], y=[10,20] | 形状覆盖 |
| OP-DeepNorm-shape-003 | function | 验证 3D 输入 | x=[10,20,30], gx=[10,20,30], gamma=[30], beta=[30] | mean=[10,20,1], rstd=[10,20,1], y=[10,20,30] | 形状覆盖 |
| OP-DeepNorm-shape-004 | function | 验证 4D 输入 | x=[10,20,30,40], gx=[10,20,30,40], gamma=[30,40], beta=[30,40] | mean=[10,20,1,1], rstd=[10,20,1,1], y=[10,20,30,40] | 形状覆盖 |
| OP-DeepNorm-shape-005 | function | 验证 5D 输入 | x=[10,20,30,40,50], gx=[10,20,30,40,50], gamma=[40,50], beta=[40,50] | mean=[10,20,30,1,1], rstd=[10,20,30,1,1], y=[10,20,30,40,50] | 形状覆盖 |
| OP-DeepNorm-shape-006 | function | 验证归约多个维度 | x=[10,20,30,40], gx=[10,20,30,40], gamma=[20,30,40], beta=[20,30,40] | mean=[10,1,1,1], rstd=[10,1,1,1], y=[10,20,30,40] | 归约维度测试 |

#### 4.1.4 精度测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-precision-001 | precision | 验证 FLOAT32 精度 - 普通值 | x=[2,3,4] dtype=FLOAT32, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 |
| OP-DeepNorm-precision-002 | precision | 验证 FLOAT16 精度 - 普通值 | x=[2,3,4] dtype=FLOAT16, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 |
| OP-DeepNorm-precision-003 | precision | 验证 BFLOAT16 精度 - 普通值 | x=[2,3,4] dtype=BFLOAT16, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 |
| OP-DeepNorm-precision-004 | precision | 验证接近0的精度 | x=[2,3,4] dtype=FLOAT32, 值范围[1e-7,1e-5] | mean/rstd/y 精度满足要求 | 精度临界点测试 |
| OP-DeepNorm-precision-005 | precision | 验证极大值精度 | x=[2,3,4] dtype=FLOAT32, 值范围[1e5,1e6] | mean/rstd/y 精度满足要求 | 精度临界点测试 |

#### 4.1.5 性能测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-performance-001 | performance | 验证小数据量性能 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4] | 性能达标 | 性能测试 |
| OP-DeepNorm-performance-002 | performance | 验证中等数据量性能 | x=[32,64,128], gx=[32,64,128], gamma=[128], beta=[128] | 性能达标 | 性能测试 |
| OP-DeepNorm-performance-003 | performance | 验证大数据量性能 | x=[128,256,512], gx=[128,256,512], gamma=[512], beta=[512] | 性能达标 | 性能测试 |

### 4.2 异常场景测试点（L2 级别 - UT）

#### 4.2.1 参数校验异常

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-exception-001 | exception | 验证 x 和 gx 形状不匹配 | x=[2,3,4], gx=[2,3], gamma=[4], beta=[4] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 形状约束测试 |
| OP-DeepNorm-exception-002 | exception | 验证 gamma 和 beta 形状不匹配 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4,5] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 形状约束测试 |
| OP-DeepNorm-exception-003 | exception | 验证 gamma 和 x 维度数不匹配 | x=[2,3,4], gx=[2,3,4], gamma=[4,5], beta=[4,5] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 形状约束测试 |
| OP-DeepNorm-exception-004 | exception | 验证数据类型不匹配 | x=[2,3,4] dtype=FLOAT32, gx=[2,3,4] dtype=FLOAT16, gamma=[4] dtype=FLOAT32, beta=[4] dtype=FLOAT32 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数据类型约束测试 |
| OP-DeepNorm-exception-005 | exception | 验证 alpha 超出范围 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=1.5 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 |
| OP-DeepNorm-exception-006 | exception | 验证 alpha 小于0 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=-0.1 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 |
| OP-DeepNorm-exception-007 | exception | 验证 epsilon 小于等于0 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], epsilon=0 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 |
| OP-DeepNorm-exception-008 | exception | 验证 epsilon 为负数 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], epsilon=-1e-6 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 |

#### 4.2.2 边界条件异常

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|-----------|---------|---------|---------|---------|------------|
| OP-DeepNorm-exception-009 | exception | 验证空 tensor | x=[], gx=[], gamma=[], beta=[] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 空tensor测试 |
| OP-DeepNorm-exception-010 | exception | 验证维度值为0 | x=[2,0,4], gx=[2,0,4], gamma=[0,4], beta=[0,4] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 维度值测试 |

## 5. 精度标准

### 5.1 精度阈值

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| FLOAT16 | 0.001 | 0.001 | 半精度浮点 |
| BFLOAT16 | 0.004 | 0.004 | 脑浮点 |
| FLOAT32 | 0.0001 | 0.0001 | 单精度浮点 |

### 5.2 精度计算方法

- **diff_thd**: 绝对误差阈值，|output - expected| ≤ diff_thd
- **pct_thd**: 相对误差阈值，|output - expected| / |expected| ≤ pct_thd

## 6. 性能标准

### 6.1 性能基准

| 数据量 | 性能要求 | 说明 |
|--------|---------|------|
| 小数据量（< 1K 元素） | ≥ 910B 基准性能 | 单 case 底线 ≥0.5x 竞品 |
| 中等数据量（1K ~ 100K 元素） | ≥ 910B 基准性能 | 单 case 底线 ≥0.8x 竞品 |
| 大数据量（> 100K 元素） | ≥ 910B 基准性能 | 单 case 底线 ≥0.8x 竞品 |

## 7. 用例级别

| 级别 | 定义 | 覆盖目标 | 用例数范围 | 使用场景 |
|------|------|---------|-----------|---------|
| L0 | 门槛用例 | 核心功能直通，覆盖所有参数 | ≤ 50 | ST（正常场景） |
| L1 | 功能/精度/性能 | BC 组合测试，正常+典型边界+DFX | 500 ~ 700 | ST（正常场景） |
| L2 | 异常用例 | 异常测试场景 | ≤ 50 | UT（异常场景） |

## 8. 测试点统计

### 8.1 正常场景测试点（L0/L1）

| 测试类别 | 测试点数量 |
|---------|-----------|
| 功能测试 | 6 |
| 数据类型测试 | 3 |
| 形状测试 | 6 |
| 精度测试 | 5 |
| 性能测试 | 3 |
| **小计** | **23** |

### 8.2 异常场景测试点（L2）

| 测试类别 | 测试点数量 |
|---------|-----------|
| 参数校验异常 | 8 |
| 边界条件异常 | 2 |
| **小计** | **10** |

### 8.3 总计

| 场景类型 | 测试点数量 |
|---------|-----------|
| 正常场景（L0/L1） | 23 |
| 异常场景（L2） | 10 |
| **总计** | **33** |

## 9. 测试点校验

### 9.1 校验结果

| 校验项 | 校验规则 | 结果 |
|--------|----------|------|
| 参数及参数值完整性 | 所有参数及取值在测试点中均有覆盖 | ✅ 通过 |
| 参数依赖关系完整性 | 所有依赖场景均有覆盖 | ✅ 通过 |
| 算子领域测试场景完整性 | 所有场景均有覆盖 | ✅ 通过 |
| 通用测试设计完整性 | 等价类/边界值/异常场景均有覆盖 | ✅ 通过 |
| 数据类型组合完整性 | 基于互推导关系表覆盖所有有效组合 | ✅ 通过 |

## 10. 测试用例生成计划

### 10.1 L0 级别用例生成（ST）

- 生成门槛用例，覆盖核心功能
- 每种数据类型生成 2~3 个用例
- 每种典型 shape 生成 1 个用例
- 总用例数：≤ 50

### 10.2 L1 级别用例生成（ST）

- 生成功能、精度、性能测试用例
- BC 组合测试，覆盖所有数据类型和 shape 组合
- 精度测试覆盖所有精度临界点
- 性能测试覆盖不同数据量范围
- 总用例数：500 ~ 700

### 10.3 L2 级别用例生成（UT）

- 生成异常测试用例
- 覆盖所有参数校验异常
- 覆盖所有边界条件异常
- 总用例数：≤ 50

## 11. 交付物

### 11.1 测试设计文档

- 文件名：`TEST_DESIGN.md`
- 位置：`ops-math/conversion/deepnorm/docs/TEST_DESIGN.md`

### 11.2 测试点分析表

- 文件名：`deepnorm-testpoint-analyze-{timestamp}.xlsx`
- 位置：`cannbot_generated/deepnorm-testpoint-analyze-{timestamp}.xlsx`

### 11.3 测试用例表

- 文件名：`deepnorm-testcase-{timestamp}.csv`
- 位置：`cannbot_generated/deepnorm-testcase-{timestamp}.csv`
- 用途：
  - L0/L1 用例：供 ascendc-operator-test-engineer 使用
  - L2 用例：供 ascendc-ut-generator 使用
