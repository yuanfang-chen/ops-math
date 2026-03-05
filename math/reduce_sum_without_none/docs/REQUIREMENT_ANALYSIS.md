# ReduceSumWithoutNone 需求文档

## 基本信息

| 项目　　　　 | 内容　　　　　　　　　　　　　　　|
| --------------| -----------------------------------|
| **算子名称** | ReduceSumWithoutNone　　　　　　　|
| **对标函数** | torch.nansum　　　　　　　　　　　|
| **数学公式** | `y = sum(x[i] where x[i] != NaN)` |
| **目标平台** | Ascend910B　　　　　　　　　　　　|
| **仓规划**　 | ops-math/math/reduce_sum_without_none/ |

---

## 1. 功能描述

### 1.1 核心功能

ReduceSumWithoutNone 算子实现沿指定轴的张量求和操作，**跳过 NaN 值**。对标 PyTorch 的 `torch.nansum` 函数。

**关键特性**：
- **NaN 过滤**：求和时自动跳过 NaN 值，NaN 不参与计算
- **归约维度**：支持沿任意轴或多个轴进行归约
- **维度保持**：支持 keep_dims 参数控制输出形状
- **全 NaN 处理**：如果归约维度上所有值都是 NaN，则返回 0

### 1.2 与标准 ReduceSum 的区别

| 特性 | ReduceSum | ReduceSumWithoutNone |
|-----|-----------|---------------------|
| NaN 处理 | NaN 传播（结果为 NaN） | 跳过 NaN，继续计算 |
| 全 NaN 情况 | 返回 NaN | 返回 0 |
| 计算逻辑 | 直接求和 | 过滤 NaN 后求和 |

---

## 2. 输入输出规格

### 2.1 输入

#### 输入 x

| 属性 | 说明 |
|-----|------|
| **数据类型** | DT_FLOAT16, DT_FLOAT, DT_BF16 |
| **Shape** | 任意维度，支持 1D ~ 3D |
| **数值范围** | 任意浮点数，包括 NaN, Inf |
| **内存布局** | 连续存储 |

#### 输入 axes

| 属性 | 说明 |
|-----|------|
| **数据类型** | DT_INT32, DT_INT64 |
| **Shape** | 1D Tensor，长度 ≥ 1 |
| **数值范围** | [-rank(x), rank(x)-1]，支持负索引 |
| **约束** | axes 值不能重复 |

### 2.2 输出

#### 输出 y

| 属性 | 说明 |
|-----|------|
| **数据类型** | 与输入 x 相同 |
| **Shape** | 根据 axes 和 keep_dims 计算得出 |
| **数值范围** | 浮点数，不包括 NaN（除非输入全为 NaN） |

### 2.3 属性

#### keep_dims

| 属性 | 说明 |
|-----|------|
| **类型** | Bool |
| **默认值** | false |
| **作用** | 控制归约后的维度是否保持 |

**Shape 计算示例**：

假设输入 x.shape = (2, 3, 4, 5)

| axes | keep_dims | 输出 shape |
|------|-----------|-----------|
| [0] | false | (3, 4, 5) |
| [0] | true | (1, 3, 4, 5) |
| [0, 2] | false | (3, 5) |
| [0, 2] | true | (1, 3, 1, 5) |
| [-1] | false | (2, 3, 4) |
| [-1] | true | (2, 3, 4, 1) |

---

## 3. 数据类型支持

### 3.1 支持的数据类型

- [x] **float16** (DT_FLOAT16)
- [x] **float32** (DT_FLOAT)
- [x] **bfloat16** (DT_BF16)

### 3.2 精度要求

| 数据类型 | 精度要求 | 说明 |
|---------|---------|------|
| float16 | 双千分之一（相对误差 ≤ 1e-3） | 需注意累加精度 |
| float32 | 双万分之一（相对误差 ≤ 1e-4） | 参考精度 |
| bfloat16 | 双千分之一（相对误差 ≤ 1e-3） | 与 FP16 同等精度 |

**精度注意事项**：
1. **累加精度**：大量元素累加时，FP16 可能精度不足，建议使用 FP32 中间计算
2. **NaN 检测**：必须准确识别所有 NaN 值（包括 NaN, -NaN, signaling NaN, quiet NaN）
3. **数值稳定性**：避免数值溢出导致的精度损失

---

## 4. 目标环境

### 4.1 硬件环境

| 项目 | 规格 |
|-----|------|
| **服务器类型** | A2 服务器（Atlas A2 训练/推理系列） |
| **芯片型号** | Ascend910B |
| **架构代际** | NpuArch::DAV_2201 (arch32) |
| **AI Core 数量** | 24 核（建议核数不高于 24） |
| **UB 容量** | 192KB |

### 4.2 软件环境

| 项目 | 版本 |
|-----|------|
| **CANN 版本** | 8.5.0 |
| **Ascend C 版本** | 与 CANN 8.5.0 对应 |

### 4.3 架构特性

**Ascend910B (arch32) 特性**：
- ✅ 支持 ReduceSum API（Pattern::RA/AR）
- ✅ 支持 IsNan API（NaN 检测）
- ✅ 支持 Cast API（数据类型转换）
- ✅ 支持 DataCopyPad API（非对齐数据拷贝）
- ❌ 不支持 arch35 特有特性（Regbase, SIMT, FP8）

---

## 5. 约束条件

### 5.1 输入约束

| 约束项 | 限制 | 说明 |
|-------|------|------|
| **输入维度** | 1D ~ 3D | 简化实现范围 |
| **Shape 大小** | 每维 ≥ 1 | 空张量需特殊处理 |
| **axes 值范围** | [-rank(x), rank(x)-1] | 支持负索引 |
| **axes 重复性** | 不允许重复 | 多轴归约时需去重 |

### 5.2 对齐约束

**Ascend910B (arch32) 对齐要求**：
- 使用带 Pattern 的 ReduceSum API 时，shape 最后一维必须 **32 字节对齐**
- 非对齐场景使用 DataCopyPad 进行填充

**对齐计算**：
```cpp
// FP16 (2 bytes)
aligned_cols = ((cols * 2 + 31) / 32) * 32 / 2;

// FP32 (4 bytes)
aligned_cols = ((cols * 4 + 31) / 32) * 32 / 4;

// BF16 (2 bytes)
aligned_cols = ((cols * 2 + 31) / 32) * 32 / 2;
```

### 5.3 特殊场景处理

| 场景 | 处理方式 |
|-----|---------|
| **空张量** | 返回 0 |
| **全 NaN** | 返回 0 |
| **包含 Inf** | 正常计算（Inf 不视为 NaN） |
| **axes 为空** | 对所有轴做归约，返回标量或 keep_dims 形状 |

---

## 6. 边界条件与特殊场景

### 6.1 NaN 值处理

**NaN 类型**：
- Quiet NaN (qNaN)
- Signaling NaN (sNaN)
- Positive NaN
- Negative NaN

**处理策略**：
1. 使用 `AscendC::IsNan` API 检测所有类型的 NaN
2. 使用掩码操作过滤 NaN 值
3. 仅对非 NaN 值进行累加

### 6.2 数值稳定性

**潜在问题**：
1. **累加溢出**：大量元素累加可能导致溢出
2. **精度损失**：FP16 累加精度不足
3. **数值下溢**：极小值累加可能丢失精度

**解决方案**：
1. **混合精度**：使用 FP32 进行累加，最后转换回目标类型
2. **分块累加**：大张量分块处理，减少单次累加元素数
3. **Kahan 累加**：可选的高精度累加算法（性能开销）

### 6.3 边界测试用例

| 测试场景 | 输入示例 | 预期输出 |
|---------|---------|---------|
| 无 NaN | [1, 2, 3] | 6 |
| 包含 NaN | [1, NaN, 3] | 4 |
| 全 NaN | [NaN, NaN] | 0 |
| 空 Tensor | [] | 0 |
| 大小为 1 | [5] | 5 |
| 包含 Inf | [1, Inf, 3] | Inf |
| 包含 -Inf | [1, -Inf, 3] | -Inf |
| NaN + Inf | [NaN, Inf] | Inf |
| 多轴归约 | [[1,NaN],[NaN,3]] | 4 |

---

## 7. 性能预期

### 7.1 性能指标

**性能目标**：无硬性性能指标要求，按照常规优化标准执行。

### 7.2 性能优化方向

1. **Double Buffer**：使用 depth=2 的双缓冲优化数据搬运
2. **混合精度**：FP32 累加保证精度，减少精度损失
3. **多核并行**：充分利用 24 核进行并行计算
4. **内存访问优化**：减少 GM↔UB 拷贝次数

---

## 8. 算子原型

```cpp
REG_OP(ReduceSumWithoutNone)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(axes, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(keep_dims, Bool, false)
    .OP_END_FACTORY_REG(ReduceSumWithoutNone)
```

---

## 9. 实现关键点

### 9.1 核心算法

```
算法流程：
1. 解析 axes 参数，确定归约维度
2. 对每个归约块：
   a. 加载数据到 UB
   b. 使用 IsNan 检测 NaN
   c. 创建掩码（NaN → 0, 非 NaN → 1）
   d. 应用掩码：x_filtered = x * mask
   e. 使用 ReduceSum 归约
3. 写出结果到 GM
```

### 9.2 API 使用

**推荐 API**：
```cpp
// NaN 检测
AscendC::IsNan<T>(dst, src, count);

// 掩码乘法（过滤 NaN）
AscendC::Mul<T>(dst, src, mask, count);

// 归约求和
AscendC::ReduceSum<T, Pattern::Reduce::AR>(dst, src, tmp, srcShape, isInit);
AscendC::ReduceSum<T, Pattern::Reduce::RA>(dst, src, tmp, srcShape, isInit);
```

### 9.3 设计分支

根据 Reduce 类算子设计方法论，需支持以下分支：

| 分支 | 条件 | 难度 |
|-----|------|------|
| **AR-全载** | A0=1, R ≤ threshold | ★★ |
| **AR-Col-Split** | A0=1, R > threshold | ★★★ |
| **ARA-全载** | A0>1, R ≤ R_max | ★★★ |
| **ARA-Row-Split** | A0>1, R > R_max | ★★★★ |

---

## 10. 验收标准

### 10.1 功能验收

- [ ] 支持所有声明数据类型（FP16/FP32/BF16）
- [ ] 正确处理 NaN 值（跳过不参与计算）
- [ ] 全 NaN 情况返回 0
- [ ] 支持任意轴归约
- [ ] 支持 keep_dims 参数
- [ ] 支持负索引 axes

### 10.2 精度验收

- [ ] FP16 精度达标（相对误差 ≤ 1e-3）
- [ ] FP32 精度达标（相对误差 ≤ 1e-4）
- [ ] BF16 精度达标（相对误差 ≤ 1e-3）
- [ ] 边界场景精度正确（全 NaN、空 Tensor 等）

### 10.3 性能验收（可选）

- [ ] 理论算力利用率 ≥ 70%
- [ ] 内存带宽利用率 ≥ 60%
- [ ] 无性能回归

---

## 11. 风险与依赖

### 11.1 技术风险

| 风险项 | 影响 | 缓解措施 |
|-------|------|---------|
| **累加精度** | FP16 累加可能精度不足 | 使用 FP32 中间计算 |
| **NaN 检测性能** | 额外的检测开销 | 优化检测逻辑，减少分支 |
| **内存占用** | 需要额外掩码 buffer | 优化 buffer 复用 |

### 11.2 外部依赖

| 依赖项 | 版本要求 | 说明 |
|-------|---------|------|
| CANN | 8.5.0 | 基础框架 |
| Ascend C API | 8.5.0 | ReduceSum, IsNan, Mul 等 |
| ops-math 仓 | 最新 | 算子仓基础设施 |

---

## 12. 参考资料

### 12.1 对标文档

- [PyTorch torch.nansum 官方文档](https://pytorch.org/docs/stable/generated/torch.nansum.html)

### 12.2 设计参考

- [Reduce 类算子快速参考](../../.opencode/skills/ascendc-operator-kernel-design/references/reduction-ops-guide.md)
- [Reduce 类算子开发方法论](../../.opencode/skills/ascendc-operator-kernel-design/references/reduction-ops-methodology.md)
- [NPU 架构代际说明](../../.opencode/skills/ascendc-npu-arch/references/npu-arch-guide.md)

### 12.3 API 参考

- [Ascend C API 最佳实践 - 归约操作](../../.opencode/skills/ascendc-api-best-practices/references/api-reduce.md)
- [Ascend C API 最佳实践 - 算术运算](../../.opencode/skills/ascendc-api-best-practices/references/api-arithmetic.md)

---

## 附录：问题记录

### 已确认设计决策

1. **性能指标**：无硬性性能指标要求，按照常规优化标准执行
2. **空 axes 支持**：支持空 axes，表示对所有轴做归约（对标 torch.nansum）
3. **累加精度策略**：不使用 Kahan 累加，采用 FP32 中间计算保证精度
4. **输入维度范围**：仅支持 1D ~ 3D（0-2维），简化实现范围

### 设计决策记录

（开发过程中记录重要设计决策）
