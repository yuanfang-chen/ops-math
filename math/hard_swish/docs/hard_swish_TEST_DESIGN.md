# hard_swish 测试设计文档

## 1. 测试概述

### 1.1 算子信息
- **算子名称**: hard_swish
- **算子类型**: 单输入单输出，逐元素计算
- **数学公式**: `hard_swish(x) = x * clamp(x + 3, 0, 6) / 6`
- **支持数据类型**: float16, float32, (bfloat16 可选)
- **目标芯片**: ascend910B

### 1.2 测试目标
1. **功能正确性**: 验证 hard_swish 计算结果正确
2. **精度达标**: fp16 双千分之一，fp32 双万分之一
3. **边界处理**: 验证各种边界条件处理正确
4. **异常拦截**: 验证非法输入被正确拦截

### 1.3 测试级别规划

| 级别 | 用例数 | 覆盖目标 | 使用场景 |
|------|--------|---------|---------|
| **L0** | ≤30 | 核心功能直通，覆盖所有 dtype | ST（正常场景） |
| **L1** | 200-300 | BC 组合测试，正常+典型边界+DFX | ST（正常场景） |
| **L2** | ≤30 | 异常测试场景 | UT（异常场景） |

---

## 2. 测试场景分析

### 2.1 正常场景测试设计（L0/L1 - ST）

#### 2.1.1 输入参数分析

**元数据表**:

| 参数名 | 类型 | 数据类型 | 形状要求 | 必选/可选 | 说明 |
|--------|------|---------|---------|----------|------|
| x | Tensor | float16, float32 | 任意维度，元素数 > 0 | 必选 | 输入张量 |
| y | Tensor | 与 x 相同 | 与 x 相同 | 输出 | 输出张量 |

**参数依赖关系表**:

| 依赖维度 | 依赖关系 | 说明 |
|---------|---------|------|
| **数据类型** | y.dtype == x.dtype | 输出类型与输入类型相同 |
| **形状** | y.shape == x.shape | 输出形状与输入形状相同 |

#### 2.1.2 L0 级别测试用例（核心功能）

**目标**: 覆盖核心功能，验证所有支持的数据类型

| 编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|------|---------|---------|---------|---------|
| OP-hard_swish-L0-function-001 | function | 验证 fp16 基础计算 | x: (1024,), fp16 | PASS, 精度达标 |
| OP-hard_swish-L0-function-002 | function | 验证 fp32 基础计算 | x: (1024,), fp32 | PASS, 精度达标 |
| OP-hard_swish-L0-function-003 | function | 验证多维 shape (fp16) | x: (2,3,4,5), fp16 | PASS, 精度达标 |
| OP-hard_swish-L0-function-004 | function | 验证多维 shape (fp32) | x: (2,3,4,5), fp32 | PASS, 精度达标 |
| OP-hard_swish-L0-function-005 | function | 验证大 shape (fp16) | x: (1024,1024), fp16 | PASS, 精度达标 |
| OP-hard_swish-L0-function-006 | function | 验证大 shape (fp32) | x: (1024,1024), fp32 | PASS, 精度达标 |
| OP-hard_swish-L0-boundary-001 | boundary | 验证边界值 x=-3 (fp16) | x: (100,), fp16, [-3.0] | PASS, 输出≈0 |
| OP-hard_swish-L0-boundary-002 | boundary | 验证边界值 x=3 (fp16) | x: (100,), fp16, [3.0] | PASS, 输出=x |
| OP-hard_swish-L0-boundary-003 | boundary | 验证边界值 x=-3 (fp32) | x: (100,), fp32, [-3.0] | PASS, 输出≈0 |
| OP-hard_swish-L0-boundary-004 | boundary | 验证边界值 x=3 (fp32) | x: (100,), fp32, [3.0] | PASS, 输出=x |

**L0 用例总数**: ~10-15 个

#### 2.1.3 L1 级别测试用例（BC 组合测试）

**目标**: BC 组合测试，覆盖各种 shape、dtype、边界条件、DFX

**功能测试（Function）**:

| 编号 | 测试目的 | 输入规格 |
|------|---------|---------|
| OP-hard_swish-L1-function-* | 验证各种 shape 和 dtype 组合 | 覆盖 1D-8D shape，fp16/fp32 |

**Shape 测试维度**:
- **维度**: 1D, 2D, 3D, 4D, 5D, 6D, 7D, 8D
- **取值范围**: 小 shape (元素数 < 1024), 中等 shape (1024-65536), 大 shape (>65536)
- **典型值**: (32,), (128, 128), (16, 64, 64), (2, 4, 8, 16), (1, 1, 1, 1, 1, 1, 1, 1024)
- **边界值**: (1,), (2,), (32,), (2048,) 等 32 字节对齐相关的 shape
- **非对齐**: (33,), (65,), (129,) 等

**边界测试（Boundary）**:

| 编号 | 测试目的 | 输入规格 |
|------|---------|---------|
| OP-hard_swish-L1-boundary-* | 验证数值边界和特殊值 | - |

**数值边界测试**:
- x = -3.0 (下界, 输出≈0)
- x = 3.0 (上界, 输出=x)
- x = -4.0 (低于下界, 输出=0)
- x = 4.0 (高于上界, 输出=x)
- x = 0.0 (中点)
- x = -1.5 (区间内)
- x = 1.5 (区间内)

**特殊值测试**:
- x = inf, -inf
- x = nan (如支持)
- x = 0.0 (大量)

**DFX 测试**:

| 编号 | 测试目的 | 输入规格 |
|------|---------|---------|
| OP-hard_swish-L1-dfx-* | 验证 DFX 场景 | - |

**DFX 场景**:
- **精度测试**: 使用精度临界点附近的数值
  - fp16: 使用接近 fp16 精度极限的数值 (±65504)
  - fp32: 使用接近 fp32 精度极限的数值 (±3.4e38)
- **性能测试**: 大 shape 测试，验证性能表现
  - (1024, 1024), (2048, 2048), (4096, 4096) 等

**L1 用例总数**: ~200-300 个

---

### 2.2 异常场景测试设计（L2 - UT）

**目标**: 验证非法输入被正确拦截

#### 2.2.1 异常场景分类

| 编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|------|---------|---------|---------|---------|
| OP-hard_swish-L2-exception-001 | exception | 不支持的数据类型 (int32) | x: (1024,), int32 | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-002 | exception | 不支持的数据类型 (int8) | x: (1024,), int8 | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-003 | exception | 空 tensor (shape=[]) | x: [], fp32 | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-004 | exception | 空 tensor (元素数=0) | x: (0,), fp32 | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-005 | exception | 输入为空指针 | x: nullptr | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-006 | exception | 输出为空指针 | y: nullptr | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-007 | exception | 数据类型不匹配 | x: fp16, y: fp32 | FAIL, 返回错误码 |
| OP-hard_swish-L2-exception-008 | exception | Shape 不匹配 | x: (1024,), y: (2048,) | FAIL, 返回错误码 |

**L2 用例总数**: ~20-30 个

---

## 3. 精度标准

### 3.1 精度阈值

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| float16 | 0.001 | 0.001 | 双千分之一 |
| float32 | 0.0001 | 0.0001 | 双万分之一 |
| bfloat16 (可选) | 0.004 | 0.004 | 双千分之四 |

### 3.2 精度测试方法

1. **对比计算**: 使用 PyTorch 或 NumPy 计算 golden 值
   ```python
   def hard_swish_golden(x):
       return x * torch.clamp(x + 3, 0, 6) / 6
   ```

2. **精度比对**:
   - 计算绝对误差: `diff = |y_npu - y_golden|`
   - 计算相对误差: `rel_diff = |y_npu - y_golden| / |y_golden|`
   - 统计误差超过阈值的比例: `pct = count(diff > threshold) / total`

3. **通过标准**:
   - `max(diff) <= diff_thd` 且 `pct <= pct_thd`

### 3.3 特殊值处理

| 特殊值 | 预期行为 |
|--------|---------|
| x = inf | 输出 = inf |
| x = -inf | 输出 = 0 (因为 -inf + 3 < 0) |
| x = nan | 输出 = nan |

---

## 4. 测试数据生成

### 4.1 随机 Shape 生成策略

**原则**: 确保每条用例的 shape 唯一，避免重复

**方法**:
```python
def generate_random_shape(min_dims=1, max_dims=8, min_size=1, max_size=4096):
    dims = random.randint(min_dims, max_dims)
    shape = tuple(random.randint(min_size, max_size) for _ in range(dims))
    # 确保元素数在合理范围内
    while np.prod(shape) > 10**7:  # 限制最大元素数
        shape = tuple(random.randint(min_size, max_size) for _ in range(dims))
    return shape
```

### 4.2 随机数值生成策略

**原则**: 均匀覆盖数据类型的数值范围

**方法**:
```python
def generate_random_values(shape, dtype, range_type='normal'):
    if dtype == 'float16':
        min_val, max_val = -65504, 65504
    elif dtype == 'float32':
        min_val, max_val = -3.4e38, 3.4e38
    
    if range_type == 'normal':
        # 正常范围: [-10, 10]
        return np.random.uniform(-10, 10, shape).astype(dtype)
    elif range_type == 'full':
        # 完整范围: [min, max]
        return np.random.uniform(min_val * 0.9, max_val * 0.9, shape).astype(dtype)
    elif range_type == 'critical':
        # 精度临界点附近
        return np.random.uniform(-10, 10, shape).astype(dtype)
```

### 4.3 边界值生成策略

**关键边界值**:
- x = -3.0, 3.0 (hard_swish 的分段点)
- x = -4.0, 4.0 (分段点之外)
- x = 0.0
- x = ±inf, nan

---

## 5. 测试用例 CSV 格式

### 5.1 CSV 表头

```csv
aclnn_name,case_name,input_tensor_0_shape,input_tensor_0_dtype,input_tensor_0_format,input_tensor_0_type,output_tensor_0_shape,output_tensor_0_dtype,output_tensor_0_format,output_tensor_0_type,expected_result,attr_names,attr_types,attr_dtypes,attr_values
```

### 5.2 示例用例

```csv
hard_swish,OP-hard_swish-L0-function-001,"(1024,)",float16,ND,tensor,"(1024,)",float16,ND,tensor,PASS,,,
hard_swish,OP-hard_swish-L0-function-002,"(1024,)",float32,ND,tensor,"(1024,)",float32,ND,tensor,PASS,,,
hard_swish,OP-hard_swish-L0-function-003,"(2,3,4,5)",float16,ND,tensor,"(2,3,4,5)",float16,ND,tensor,PASS,,,
hard_swish,OP-hard_swish-L0-boundary-001,"(100,)",float16,ND,tensor,"(100,)",float16,ND,tensor,PASS,,,
hard_swish,OP-hard_swish-L2-exception-001,"(1024,)",int32,ND,tensor,"(1024,)",int32,ND,tensor,FAIL,,,
```

---

## 6. 测试执行计划

### 6.1 Phase 1: 基础功能测试（ST）

**目标**: 验证基础功能正确性

**测试范围**:
- L0 级别全部用例
- L1 级别部分核心用例（fp16/fp32 基础 shape）

**通过标准**:
- 所有 L0 用例通过
- 精度达标

**执行环境**: NPU 或仿真环境

### 6.2 Phase 2: 功能完善测试（ST）

**目标**: 全面验证各种场景

**测试范围**:
- L1 级别全部用例
- 边界条件测试
- DFX 测试

**通过标准**:
- 所有 L1 用例通过
- 精度无回归

**执行环境**: NPU 或仿真环境

### 6.3 Phase 3: 性能测试（ST，可选）

**目标**: 验证性能达标

**测试范围**:
- 大 shape 性能测试
- 性能基准对比

**通过标准**:
- 性能符合预期

**执行环境**: NPU

### 6.4 异常场景测试（UT）

**目标**: 验证异常拦截

**测试范围**:
- L2 级别全部用例

**通过标准**:
- 所有 L2 用例返回预期的错误码

**执行环境**: Host 侧（无需 NPU）

---

## 7. 测试工具

### 7.1 ST 测试工具

**golden_generator.py**:
- 功能: 生成 golden 数据
- 输入: shape, dtype, 测试场景
- 输出: input_x.npy, golden_y.npy

**test_aclnn_hard_swish.cpp**:
- 功能: 执行 ST 测试
- 流程: 加载数据 → 调用 aclnn 接口 → 结果比对

### 7.2 UT 测试工具

**test_ut_hard_swish.cpp**:
- 功能: 执行 UT 测试
- 覆盖: tiling 逻辑、参数校验、异常拦截

---

## 8. 验收标准

### 8.1 功能验收

- [ ] 所有 L0 用例通过
- [ ] 所有 L1 用例通过
- [ ] 所有 L2 用例通过

### 8.2 精度验收

- [ ] fp16 精度达标（双千分之一）
- [ ] fp32 精度达标（双万分之一）

### 8.3 性能验收（可选）

- [ ] 大 shape 性能符合预期
- [ ] 无性能回归

### 8.4 代码质量

- [ ] 代码符合 Ascend C 编码规范
- [ ] 代码检视通过
- [ ] 文档完整

---

## 9. 附录

### 9.1 测试用例总数估算

| 级别 | 用例数 | 说明 |
|------|--------|------|
| L0 | ~10-15 | 核心功能 |
| L1 | ~200-300 | BC 组合测试 |
| L2 | ~20-30 | 异常场景 |
| **总计** | ~230-345 | - |

### 9.2 测试覆盖率目标

| 覆盖维度 | 目标覆盖率 |
|---------|-----------|
| **数据类型** | 100% (fp16, fp32, bf16可选) |
| **Shape 维度** | 100% (1D-8D) |
| **Shape 大小** | 100% (小、中、大) |
| **数值范围** | 100% (边界、特殊值、正常值) |
| **异常场景** | 100% (所有定义的异常场景) |
| **代码覆盖率** | ≥80% (UT) |

### 9.3 关键参考文档

- [验收标准详情](references/acceptance-standards.md)
- [用例级别标准详情](references/test-levels.md)
- [黑盒测试设计完整规则](references/blackbox-test-design.md)
- [测试场景详细说明](references/test-scenarios.md)
- [数据类型数值范围映射](references/datatype-ranges.md)
