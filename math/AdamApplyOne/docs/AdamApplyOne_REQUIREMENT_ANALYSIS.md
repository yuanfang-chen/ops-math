# AdamApplyOne 需求文档

## 基本信息
- **算子名称**：AdamApplyOne
- **仓规划**：ops-math/math/AdamApplyOne
- **目标芯片**：ascend910b

## 数学公式

AdamApplyOne 是 Adam 优化器的核心计算部分，更新一阶矩和二阶矩估计：

```
m_out = beta1 * m + (1 - beta1) * grad
v_out = beta2 * v + (1 - beta2) * grad²
```

其中：
- `m`: 一阶矩估计（梯度移动平均）
- `v`: 二阶矩估计（梯度平方移动平均）
- `grad`: 当前梯度
- `beta1`: 一阶矩衰减率（默认 0.9）
- `beta2`: 二阶矩衰减率（默认 0.999）

## 输入输出规格

### 输入
| 名称 | Shape | Dtype | 说明 |
|------|-------|-------|------|
| m | [任意维度] | float16, float32 | 一阶矩估计 |
| v | [任意维度] | float16, float32 | 二阶矩估计 |
| grad | [任意维度] | float16, float32 | 梯度张量 |

### 输出
| 名称 | Shape | Dtype | 说明 |
|------|-------|-------|------|
| m_out | 与 m 相同 | 与 m 相同 | 更新后的一阶矩 |
| v_out | 与 v 相同 | 与 v 相同 | 更新后的二阶矩 |

### 属性
| 名称 | 类型 | 默认值 | 说明 |
|------|------|-------|------|
| beta1 | float | 0.9 | 一阶矩衰减率 |
| beta2 | float | 0.999 | 二阶矩衰减率 |

## 数据类型支持
- [x] float16
- [x] float32

## 精度要求
- fp16: 双千分之一（相对误差 ≤ 0.001）
- fp32: 双万分之一（相对误差 ≤ 0.0001）

## 目标环境
- **服务器类型**：Ascend910B
- **AI Core 数量**：不高于 24 核

## 现有实现状态

算子已有基础实现，包括：
- ✅ Kernel 实现（`op_kernel/adam_apply_one.h`, `adam_apply_one.cpp`）
- ✅ Tiling 数据结构（`op_kernel/adam_apply_one_tiling_data.h`）
- ✅ Tiling Key 定义（`op_kernel/adam_apply_one_tiling_key.h`）
- ✅ OpDef 定义（`op_host/adam_apply_one_def.cpp`）- 已配置 ascend910b
- ✅ InferShape 实现（`op_host/adam_apply_one_infershape.cpp`）

缺失内容：
- ❌ CMakeLists.txt（构建配置）
- ❌ tests/（UT/ST 测试用例）
- ❌ docs/（文档）
- ❌ ascendc_config.json 中缺少 ascend910b 配置

## 约束条件
- 输入 m、v、grad 的 shape 必须相同
- 所有输入的数据类型必须一致
- 支持 ND 格式，支持动态 shape

## 性能预期
- 需进行性能测试验证
