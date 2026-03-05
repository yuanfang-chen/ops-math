# ReduceSumWithoutNone 测试设计文档

## 文档信息

| 项目 | 内容 |
|------|------|
| 算子名称 | ReduceSumWithoutNone |
| 对标函数 | torch.nansum |
| 目标平台 | Ascend910B (arch32) |
| 测试设计日期 | 2026-03-04 |
| 测试架构师 | CANNBot |

---

## 1. 输入处理与分析

### 1.1 元数据表

| 参数名 | 参数类型 | I/O类型 | 数据类型 | 形状要求 | 连续性 | 空Tensor | 可选/必选 | 特殊说明 |
|:------:|:-------:|:-------:|:--------:|:--------:|:------:|:--------:|:---------:|:--------:|
| x | 张量 | 输入 | DT_FLOAT16, DT_FLOAT, DT_BF16 | 1D ~ 3D | 支持非连续 | 是 | 必选 | 输入张量，可能包含 NaN, Inf |
| axes | 张量 | 输入 | DT_INT32, DT_INT64 | 1D | 支持非连续 | 是（空axes对所有轴归约） | 必选 | 归约轴，支持负索引，值不能重复 |
| y | 张量 | 输出 | 与 x 相同 | 根据 axes 和 keep_dims 计算 | 支持非连续 | 是 | 必选 | 输出张量，不含 NaN（除非输入全为 NaN） |
| keep_dims | 标量 | 输入 | Bool | - | - | - | 可选（默认 false） | 控制归约后的维度是否保持 |

### 1.2 参数依赖关系表

#### 1.2.1 数据类型依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| TD-01 | `y.dtype` 必须严格等于 `x.dtype` | 类型等价 |
| TD-02 | `axes.dtype` ∈ {DT_INT32, DT_INT64}，独立于 `x.dtype` | 独立类型 |
| TD-03 | `x.dtype` ∈ {DT_FLOAT16, DT_FLOAT, DT_BF16} | 类型约束 |

#### 1.2.2 形状依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| SH-01 | `x.rank` ∈ [1, 3]（仅支持 1D ~ 3D） | 维度数约束 |
| SH-02 | `axes.rank` = 1（必须为 1D 张量） | 维度数约束 |
| SH-03 | `axes[i]` ∈ [-rank(x), rank(x)-1]（支持负索引） | 维度值约束 |
| SH-04 | `axes` 中的值不能重复 | 语义约束 |
| SH-05 | `y.shape` 根据 `x.shape`, `axes`, `keep_dims` 计算 | 形状计算 |
| SH-06 | 当 `keep_dims=false` 时，`y.rank` = `x.rank` - `len(axes)` | 形状计算 |
| SH-07 | 当 `keep_dims=true` 时，`y.rank` = `x.rank`，归约轴维度为 1 | 形状计算 |

**Shape 计算示例**：

| x.shape | axes | keep_dims | y.shape | 说明 |
|---------|------|-----------|---------|------|
| (3,) | [0] | false | () | 1D 归约为标量 |
| (3,) | [0] | true | (1,) | 1D 归约保持维度 |
| (2, 3) | [0] | false | (3,) | 沿第0维归约 |
| (2, 3) | [1] | false | (2,) | 沿第1维归约 |
| (2, 3) | [0, 1] | false | () | 全归约 |
| (2, 3, 4) | [1, 2] | false | (2,) | 多轴归约 |
| (2, 3, 4) | [-1] | false | (2, 3) | 负索引 |
| (2, 3, 4) | [] | false | () | 空 axes，对所有轴归约 |

#### 1.2.3 数值依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| VL-01 | `x` 可包含 NaN, Inf, -Inf 等特殊值 | 特殊数值语义 |
| VL-02 | `x` 中的 NaN 值被跳过，不参与计算 | 特殊数值语义 |
| VL-03 | 若归约维度上所有值都是 NaN，`y` 对应位置为 0 | 特殊数值语义 |
| VL-04 | `axes` 支持负索引（-1 表示最后一维） | 特殊数值语义 |
| VL-05 | `axes` 为空时，对所有轴做归约，返回标量或 keep_dims 形状 | 特殊数值语义 |
| VL-06 | `keep_dims` 默认值为 false | 默认值语义 |
| VL-07 | Inf 和 -Inf 不视为 NaN，正常参与计算 | 特殊数值语义 |

#### 1.2.4 其它依赖

| 规则ID | 依赖关系描述 | 规则类型 |
|:------:|:------------|:--------:|
| OT-01 | UB 容量限制：192KB | 内存依赖 |
| OT-02 | 归约维度 R 的大小影响模板选择（全载/分载） | 性能依赖 |
| OT-03 | 归约轴 A0 的数量影响模板选择（AR/ARA） | 性能依赖 |

---

## 2. 测试点分析

### 2.1 L0 级别测试点（门槛用例，≤50个）

**目标**: 核心功能直通，覆盖所有参数及参数取值

#### 2.1.1 数据类型基础测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-001 | function | 验证 FP16 数据类型基本功能 | x: shape=(10,), dtype=FP16, 数值=[1,2,3,...,10]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP16, 值=55<br>精度: diff_thd=0.001, pct_thd=0.001 | 覆盖 FP16 数据类型 |
| OP-ReduceSumWithoutNone-L0-function-002 | function | 验证 FP32 数据类型基本功能 | x: shape=(10,), dtype=FP32, 数值=[1,2,3,...,10]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=55<br>精度: diff_thd=0.0001, pct_thd=0.0001 | 覆盖 FP32 数据类型 |
| OP-ReduceSumWithoutNone-L0-function-003 | function | 验证 BF16 数据类型基本功能 | x: shape=(10,), dtype=BF16, 数值=[1,2,3,...,10]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=BF16, 值=55<br>精度: diff_thd=0.001, pct_thd=0.001 | 覆盖 BF16 数据类型 |

#### 2.1.2 维度基础测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-004 | function | 验证 1D 张量归约 | x: shape=(20,), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32 | 覆盖 1D 输入 |
| OP-ReduceSumWithoutNone-L0-function-005 | function | 验证 2D 张量归约 | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[1]<br>keep_dims: false | y: shape=(10,), dtype=FP32 | 覆盖 2D 输入 |
| OP-ReduceSumWithoutNone-L0-function-006 | function | 验证 3D 张量归约 | x: shape=(5, 10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[2]<br>keep_dims: false | y: shape=(5, 10), dtype=FP32 | 覆盖 3D 输入 |

#### 2.1.3 axes 参数测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-007 | function | 验证单轴归约（轴0） | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(20,), dtype=FP32 | 覆盖单轴归约 |
| OP-ReduceSumWithoutNone-L0-function-008 | function | 验证多轴归约（轴0和轴1） | x: shape=(10, 20, 30), dtype=FP32<br>axes: shape=(2,), dtype=INT32, 值=[0, 1]<br>keep_dims: false | y: shape=(30,), dtype=FP32 | 覆盖多轴归约 |
| OP-ReduceSumWithoutNone-L0-function-009 | function | 验证负索引（轴-1） | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[-1]<br>keep_dims: false | y: shape=(10,), dtype=FP32 | 覆盖负索引 |
| OP-ReduceSumWithoutNone-L0-function-010 | function | 验证空 axes（不归约） | x: shape=(10, 20), dtype=FP32<br>axes: shape=(0,), dtype=INT32, 值=[]<br>keep_dims: false | y: shape=(10, 20), dtype=FP32<br>y == x（拷贝） | 覆盖空 axes 场景 |
| OP-ReduceSumWithoutNone-L0-function-011 | function | 验证 INT64 类型 axes | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT64, 值=[1]<br>keep_dims: false | y: shape=(10,), dtype=FP32 | 覆盖 INT64 axes |

#### 2.1.4 keep_dims 参数测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-012 | function | 验证 keep_dims=false | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[1]<br>keep_dims: false | y: shape=(10,), dtype=FP32 | 覆盖 keep_dims=false |
| OP-ReduceSumWithoutNone-L0-function-013 | function | 验证 keep_dims=true | x: shape=(10, 20), dtype=FP32<br>axes: shape=(1,), dtype=INT32, 值=[1]<br>keep_dims: true | y: shape=(10, 1), dtype=FP32 | 覆盖 keep_dims=true |

#### 2.1.5 NaN 处理测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-014 | function | 验证包含 NaN 的输入 | x: shape=(10,), dtype=FP32, 数值=[1, NaN, 3, NaN, 5, ...]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32<br>跳过 NaN 求和 | 覆盖 NaN 场景 |
| OP-ReduceSumWithoutNone-L0-function-015 | function | 验证全 NaN 输入 | x: shape=(10,), dtype=FP32, 数值=[NaN, NaN, ...]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=0 | 覆盖全 NaN 场景 |
| OP-ReduceSumWithoutNone-L0-function-016 | function | 验证无 NaN 输入 | x: shape=(10,), dtype=FP32, 数值=[1, 2, 3, ..., 10]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=55 | 覆盖无 NaN 场景 |

#### 2.1.6 特殊值测试

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L0-function-017 | function | 验证包含 Inf 的输入 | x: shape=(10,), dtype=FP32, 数值=[1, Inf, 3, ...]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=Inf | 覆盖 Inf 场景 |
| OP-ReduceSumWithoutNone-L0-function-018 | function | 验证包含 -Inf 的输入 | x: shape=(10,), dtype=FP32, 数值=[1, -Inf, 3, ...]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=-Inf | 覆盖 -Inf 场景 |
| OP-ReduceSumWithoutNone-L0-function-019 | function | 验证包含 NaN 和 Inf 的输入 | x: shape=(10,), dtype=FP32, 数值=[1, NaN, Inf, ...]<br>axes: shape=(1,), dtype=INT32, 值=[0]<br>keep_dims: false | y: shape=(), dtype=FP32, 值=Inf<br>跳过 NaN，保留 Inf | 覆盖 NaN + Inf 场景 |

**L0 级别测试点数量**: 19 个（≤50，符合要求）

---

### 2.2 L1 级别测试点（BC组合测试，500~700个）

**目标**: 参数及参数取值 BC 组合测试，正常+典型边界+DFX

#### 2.2.1 数据类型组合测试（~90个用例）

**设计策略**: 
- x.dtype × axes.dtype × keep_dims BC 组合
- x.dtype: 3 种（FP16, FP32, BF16）
- axes.dtype: 2 种（INT32, INT64）
- keep_dims: 2 种（true, false）
- Shape 变化: 每种组合 5~8 个不同 shape

**用例数量估算**: 3 × 2 × 2 × 8 = 96 个

#### 2.2.2 维度组合测试（~100个用例）

**设计策略**:
- x.rank: 3 种（1D, 2D, 3D）
- 每个 rank 测试多种 shape（小、中、大、非对齐、质数）
- axes 组合（单轴、多轴、负索引）

**用例数量估算**: ~100 个

#### 2.2.3 axes 参数组合测试（~120个用例）

**设计策略**:
- 单轴归约（每个轴各测）
- 多轴归约（2轴、3轴组合）
- 负索引组合
- 空 axes

**用例数量估算**: ~120 个

#### 2.2.4 keep_dims 参数测试（~80个用例）

**设计策略**:
- keep_dims=true 与各种 axes 组合
- keep_dims=false 与各种 axes 组合
- 验证 shape 正确性

**用例数量估算**: ~80 个

#### 2.2.5 NaN 处理组合测试（~100个用例）

**设计策略**:
- 包含单个 NaN
- 包含多个 NaN
- 全 NaN
- 无 NaN
- NaN 分布在不同位置

**用例数量估算**: ~100 个

#### 2.2.6 特殊值组合测试（~60个用例）

**设计策略**:
- 包含 Inf
- 包含 -Inf
- 包含 Inf 和 -Inf
- 包含 NaN + Inf
- 包含 NaN + -Inf
- 大数值（接近溢出）
- 小数值（精度临界点）

**用例数量估算**: ~60 个

#### 2.2.7 边界条件测试（~80个用例）

**设计策略**:
- 大质数维度（>10w）
- 非对齐维度（<8）
- 小 shape（全1）
- 大 shape（乘积接近 2G）
- 空 Tensor

**用例数量估算**: ~80 个

#### 2.2.8 精度测试（~50个用例）

**设计策略**:
- FP16 精度临界点
- FP32 精度临界点
- BF16 精度临界点
- 大量累加场景

**用例数量估算**: ~50 个

#### 2.2.9 归约模式测试（~50个用例）

**设计策略**:
- AR 全载模式
- AR 分载模式
- ARA 全载模式
- ARA 分载模式

**用例数量估算**: ~50 个

**L1 级别测试点总数**: ~736 个（目标 500~700，需优化）

**优化策略**: 将部分边界场景合并，最终目标 600~650 个

---

### 2.3 L2 级别测试点（异常用例，≤50个）

**目标**: 异常测试场景，参数类型错误、取值越界等

#### 2.3.1 数据类型异常（~15个用例）

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L2-exception-001 | exception | 验证不支持的数据类型（x为INT8） | x: dtype=INT8<br>axes: dtype=INT32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "Unsupported data type for x" | 覆盖异常数据类型 |
| OP-ReduceSumWithoutNone-L2-exception-002 | exception | 验证不支持的数据类型（x为UINT8） | x: dtype=UINT8<br>axes: dtype=INT32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID | 覆盖异常数据类型 |
| OP-ReduceSumWithoutNone-L2-exception-003 | exception | 验证不支持的数据类型（x为INT32） | x: dtype=INT32<br>axes: dtype=INT32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID | 覆盖异常数据类型 |
| OP-ReduceSumWithoutNone-L2-exception-004 | exception | 验证不支持的数据类型（x为INT64） | x: dtype=INT64<br>axes: dtype=INT32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID | 覆盖异常数据类型 |
| OP-ReduceSumWithoutNone-L2-exception-005 | exception | 验证不支持的数据类型（axes为FP32） | x: dtype=FP32<br>axes: dtype=FP32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID | 覆盖异常数据类型 |

#### 2.3.2 维度异常（~10个用例）

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L2-exception-006 | exception | 验证不支持 0D 张量 | x: shape=(), dtype=FP32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "Input rank must be in [1, 3]" | 覆盖维度下边界异常 |
| OP-ReduceSumWithoutNone-L2-exception-007 | exception | 验证不支持 4D 张量 | x: shape=(2,3,4,5), dtype=FP32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "Input rank must be in [1, 3]" | 覆盖维度上边界异常 |
| OP-ReduceSumWithoutNone-L2-exception-008 | exception | 验证不支持 5D 张量 | x: shape=(2,3,4,5,6), dtype=FP32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID | 覆盖维度上边界异常 |
| OP-ReduceSumWithoutNone-L2-exception-009 | exception | 验证 axes 不是 1D | axes: shape=(2,2), dtype=INT32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "axes must be 1D tensor" | 覆盖 axes 维度异常 |

#### 2.3.3 axes 值异常（~15个用例）

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L2-exception-010 | exception | 验证 axes 值越界（正索引） | x: shape=(10, 20), dtype=FP32<br>axes: 值=[2] | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "axis value out of range" | 覆盖 axes 上边界异常 |
| OP-ReduceSumWithoutNone-L2-exception-011 | exception | 验证 axes 值越界（负索引） | x: shape=(10, 20), dtype=FP32<br>axes: 值=[-3] | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "axis value out of range" | 覆盖 axes 下边界异常 |
| OP-ReduceSumWithoutNone-L2-exception-012 | exception | 验证 axes 值重复 | x: shape=(10, 20, 30), dtype=FP32<br>axes: 值=[0, 0] | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "axes values must be unique" | 覆盖 axes 重复异常 |
| OP-ReduceSumWithoutNone-L2-exception-013 | exception | 验证 axes 值重复（负索引） | x: shape=(10, 20, 30), dtype=FP32<br>axes: 值=[0, -3] | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "axes values must be unique" | 覆盖 axes 重复异常（负索引） |

#### 2.3.4 其他异常（~10个用例）

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 |
|:----------|:--------|:--------|:--------|:--------|:------------|
| OP-ReduceSumWithoutNone-L2-exception-014 | exception | 验证 x 和 y 数据类型不匹配 | x: dtype=FP16<br>y: dtype=FP32 | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "x and y must have same dtype" | 覆盖类型依赖异常 |
| OP-ReduceSumWithoutNone-L2-exception-015 | exception | 验证 y shape 错误（keep_dims=false） | x: shape=(10, 20)<br>axes: 值=[1]<br>keep_dims: false<br>y: shape=(10, 1) | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "output shape mismatch" | 覆盖 shape 依赖异常 |
| OP-ReduceSumWithoutNone-L2-exception-016 | exception | 验证 y shape 错误（keep_dims=true） | x: shape=(10, 20)<br>axes: 值=[1]<br>keep_dims: true<br>y: shape=(10,) | 错误码: 161xxx<br>异常类型: PARAM_INVALID<br>提示: "output shape mismatch" | 覆盖 shape 依赖异常 |

**L2 级别测试点数量**: 16 个（≤50，符合要求）

---

## 3. 精度标准定义

### 3.1 精度阈值

| 数据类型 | diff_thd | pct_thd | 说明 |
|:--------:|:--------:|:-------:|:----:|
| FP16 (DT_FLOAT16) | 0.001 | 0.001 | 双千分之一 |
| BF16 (DT_BF16) | 0.004 | 0.004 | 双千分之四 |
| FP32 (DT_FLOAT) | 0.0001 | 0.0001 | 双万分之一 |

### 3.2 精度计算方法

**相对误差**:
```
diff = |y_npu - y_cpu| / max(|y_cpu|, epsilon)
pct = count(diff > diff_thd) / total_count
```

**精度判定标准**:
- diff_thd: 单个元素的相对误差阈值
- pct_thd: 超过阈值的元素比例阈值
- 通过条件: pct < pct_thd

### 3.3 特殊场景精度要求

| 场景 | 精度要求 | 说明 |
|------|---------|------|
| 全 NaN | y = 0（精确） | 必须返回精确的 0 |
| 空 Tensor | y = 0（精确） | 必须返回精确的 0 |
| 包含 Inf | y = Inf（精确） | Inf 不视为 NaN，必须保留 |
| 包含 -Inf | y = -Inf（精确） | -Inf 不视为 NaN，必须保留 |
| NaN + Inf | y = Inf（精确） | 跳过 NaN，保留 Inf |
| 大量累加 | 满足精度阈值 | 使用 FP32 中间计算保证精度 |

---

## 4. 测试场景覆盖分析

### 4.1 正常场景（ST测试）

| 场景分类 | 测试场景 | 覆盖情况 | 用例数量 |
|---------|---------|:--------:|:--------:|
| **数据类型** | FP16 | ✓ | ~200 |
| | FP32 | ✓ | ~200 |
| | BF16 | ✓ | ~200 |
| **维度** | 1D | ✓ | ~150 |
| | 2D | ✓ | ~200 |
| | 3D | ✓ | ~200 |
| **axes** | 单轴 | ✓ | ~200 |
| | 多轴 | ✓ | ~150 |
| | 负索引 | ✓ | ~100 |
| | 空 axes | ✓ | ~50 |
| **keep_dims** | true | ✓ | ~300 |
| | false | ✓ | ~300 |
| **NaN处理** | 包含NaN | ✓ | ~100 |
| | 全NaN | ✓ | ~50 |
| | 无NaN | ✓ | ~50 |
| **特殊值** | Inf | ✓ | ~30 |
| | -Inf | ✓ | ~30 |
| | NaN+Inf | ✓ | ~20 |
| **边界** | 大质数 | ✓ | ~40 |
| | 非对齐 | ✓ | ~40 |
| | 空Tensor | ✓ | ~20 |
| **归约模式** | AR全载 | ✓ | ~150 |
| | AR分载 | ✓ | ~150 |
| | ARA全载 | ✓ | ~150 |
| | ARA分载 | ✓ | ~150 |

### 4.2 异常场景（UT测试）

| 场景分类 | 测试场景 | 覆盖情况 | 用例数量 |
|---------|---------|:--------:|:--------:|
| **数据类型异常** | x类型不支持 | ✓ | ~5 |
| | axes类型不支持 | ✓ | ~2 |
| **维度异常** | 0D张量 | ✓ | ~1 |
| | 4D及以上 | ✓ | ~2 |
| | axes非1D | ✓ | ~1 |
| **axes值异常** | 正索引越界 | ✓ | ~3 |
| | 负索引越界 | ✓ | ~3 |
| | 值重复 | ✓ | ~2 |
| **其他异常** | 类型不匹配 | ✓ | ~2 |
| | shape错误 | ✓ | ~2 |

---

## 5. 测试用例生成策略

### 5.1 L0 级别用例生成

**策略**: 手工设计，覆盖核心功能

**用例数量**: 19 个

**生成方法**: 直接从 L0 测试点转换

### 5.2 L1 级别用例生成

**策略**: 基于模板 + 随机生成

**用例数量**: 600~650 个

**生成方法**:
1. 定义测试模板（数据类型、维度、axes、keep_dims 组合）
2. 每个模板随机生成 5~10 个用例
3. Shape 随机生成，确保唯一性
4. 数值随机生成，覆盖特殊值场景

**Shape 生成规则**:
- 1D: [10~1000]
- 2D: [10~100, 10~100]
- 3D: [5~20, 10~100, 10~100]
- 大质数: 最后一维为质数 >100000
- 非对齐: 最后一维 <8

### 5.3 L2 级别用例生成

**策略**: 手工设计，覆盖异常场景

**用例数量**: 16 个

**生成方法**: 直接从 L2 测试点转换

---

## 6. 测试执行策略

### 6.1 ST 测试执行（L0/L1）

**执行环境**: NPU / 仿真环境

**执行顺序**:
1. L0 级别（快速验证）
2. L1 级别（全面验证）

**验证方法**:
- 调用 PyTorch torch.nansum 生成标杆结果
- 比对 NPU 结果与标杆结果
- 验证精度是否达标

### 6.2 UT 测试执行（L2）

**执行环境**: Host（无需 NPU）

**执行顺序**:
- L2 级别（异常拦截）

**验证方法**:
- 验证错误码是否正确
- 验证异常类型是否正确
- 验证错误提示信息是否合理

---

## 7. 测试覆盖总结

### 7.1 测试点统计

| 级别 | 用例数量 | 覆盖目标 |
|:----:|:--------:|:--------:|
| L0 | 19 | 核心功能直通 |
| L1 | 600~650 | BC 组合测试 |
| L2 | 16 | 异常测试 |
| **总计** | **635~685** | **全面覆盖** |

### 7.2 覆盖维度

| 维度 | 覆盖情况 |
|------|:--------:|
| 数据类型 | ✓ (FP16, FP32, BF16) |
| 维度范围 | ✓ (1D~3D) |
| axes 参数 | ✓ (单轴、多轴、负索引、空) |
| keep_dims 参数 | ✓ (true, false) |
| NaN 处理 | ✓ (包含、全、无) |
| 特殊值 | ✓ (Inf, -Inf, NaN+Inf) |
| 边界条件 | ✓ (大质数、非对齐、空) |
| 异常场景 | ✓ (类型、维度、值、依赖) |

---

## 8. 附录

### 8.1 测试数据类型数值范围

| 数据类型 | 最小值 | 最大值 | 精度临界点 |
|---------|--------|--------|-----------|
| FP16 | -65504 | 65504 | 1e-3 |
| FP32 | -3.4e38 | 3.4e38 | 1e-7 |
| BF16 | -3.4e38 | 3.4e38 | 1e-2 |

### 8.2 特殊值定义

| 特殊值 | 定义 | 处理方式 |
|--------|------|---------|
| NaN | Not a Number | 跳过，不参与计算 |
| Inf | 正无穷 | 保留，正常参与计算 |
| -Inf | 负无穷 | 保留，正常参与计算 |

### 8.3 Shape 生成示例

| 场景 | Shape 示例 |
|------|-----------|
| 小 shape | (10,), (5, 10), (3, 5, 10) |
| 中 shape | (100,), (50, 100), (10, 50, 100) |
| 大 shape | (1000,), (500, 1000), (50, 100, 500) |
| 大质数 | (10007,), (10, 10007), (5, 10, 10007) |
| 非对齐 | (7,), (5, 7), (3, 5, 7) |
| 空 Tensor | (0,), (0, 10), (10, 0) |

---

## 9. 变更记录

| 日期 | 版本 | 变更内容 | 变更人 |
|------|------|---------|--------|
| 2026-03-04 | v1.0 | 初始版本 | CANNBot |

---

**文档结束**
