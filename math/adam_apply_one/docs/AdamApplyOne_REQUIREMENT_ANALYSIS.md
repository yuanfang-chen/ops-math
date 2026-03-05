# AdamApplyOne 算子需求分析文档

## 1. 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | AdamApplyOne |
| 算子仓 | ops-math |
| 子类别 | math |
| 开发日期 | 2026-02-28 |
| 目标芯片 | Ascend 910B |

## 2. 功能描述

AdamApplyOne 算子实现 Adam 优化算法的单步计算和更新，用于对模型中的一个参数（如权重）完成 Adam 优化器的核心计算。

## 3. 数学公式

```
output_0 = input_0^2 × mul_3_x + input_1 × mul_2_x

output_1 = input_2 × mul_0_x + input_0 × mul_1_x

output_2 = input_3 - (output_1 / sqrt(output_0) + add_2_y) × input_4
```

## 4. 输入输出规格

### 4.1 输入参数（10个）

| 参数名 | 类型 | 描述 | 数据类型 | 数据格式 |
|--------|------|------|----------|----------|
| input0 | 输入 | 待进行adam_apply_one计算的入参，公式中的input0 | BFLOAT16、FLOAT16、FLOAT | ND |
| input1 | 输入 | 待进行adam_apply_one计算的入参，公式中的input1 | BFLOAT16、FLOAT16、FLOAT | ND |
| input2 | 输入 | 待进行adam_apply_one计算的入参，公式中的input2 | BFLOAT16、FLOAT16、FLOAT | ND |
| input3 | 输入 | 待进行adam_apply_one计算的入参，公式中的input3 | BFLOAT16、FLOAT16、FLOAT | ND |
| input4 | 输入 | 待进行adam_apply_one计算的入参，公式中的input4 | BFLOAT16、FLOAT16、FLOAT | ND |
| mul0_x | 输入 | 待进行adam_apply_one计算的入参，公式中的mul0_x | BFLOAT16、FLOAT16、FLOAT | ND |
| mul1_x | 输入 | 待进行adam_apply_one计算的入参，公式中的mul1_x | BFLOAT16、FLOAT16、FLOAT | ND |
| mul2_x | 输入 | 待进行adam_apply_one计算的入参，公式中的mul2_x | BFLOAT16、FLOAT16、FLOAT | ND |
| mul3_x | 输入 | 待进行adam_apply_one计算的入参，公式中的mul3_x | BFLOAT16、FLOAT16、FLOAT | ND |
| add2_y | 输入 | 待进行adam_apply_one计算的入参，公式中的add2_y | BFLOAT16、FLOAT16、FLOAT | ND |

### 4.2 输出参数（3个）

| 参数名 | 类型 | 描述 | 数据类型 | 数据格式 |
|--------|------|------|----------|----------|
| output0 | 输出 | 待进行adam_apply_one计算的出参，公式中的output0 | BFLOAT16、FLOAT16、FLOAT | ND |
| output1 | 输出 | 待进行adam_apply_one计算的出参，公式中的output1 | BFLOAT16、FLOAT16、FLOAT | ND |
| output2 | 输出 | 待进行adam_apply_one计算的出参，公式中的output2 | BFLOAT16、FLOAT16、FLOAT | ND |

### 4.3 Shape 约束

- 所有输入和输出的 shape 支持广播
- output0 的 shape 由 input0 和 input1 广播得到
- output1 的 shape 由 input0 和 input2 广播得到
- output2 的 shape 由 input2 和 input3 广播得到
- 支持动态 shape 和动态 rank

### 4.4 广播规则

参考 ops-nn/optim/adam_apply_one 的广播实现：

**Infershape 广播规则**：
- 使用 `BroadcastShape` 函数进行广播计算
- output0 = broadcast(input0, input1)
- output1 = broadcast(input0, input2)
- output2 = broadcast(input2, input3)

**Tiling 广播策略**：
- 使用 `BroadcastBaseTiling` 模板进行 Tiling
- 广播类型：`BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA`
- 支持多核并行切分

**Kernel 广播实现**：
- 使用 `Vec::CopyInBrc` 进行广播输入
- 使用 DAG `DAGSch` 模板进行计算
- 支持多输入多输出广播场景

## 5. 支持的数据类型

| 数据类型 | 说明 |
|----------|------|
| BFLOAT16 | bfloat16 格式 |
| FLOAT16 | half/float16 格式 |
| FLOAT | float32 格式 |

## 6. 精度要求

| 数据类型 | 差异阈值（diff_thd） | 百分比阈值（pct_thd） |
|----------|---------------------|---------------------|
| BFLOAT16 | 0.004 | 0.004 |
| FLOAT16 | 0.001 | 0.001 |
| FLOAT | 0.0001 | 0.0001 |

## 7. 目标芯片

| 芯片型号 | 支持情况 |
|----------|----------|
| Ascend 910B | 支持（目标芯片） |
| Ascend 950PR/Ascend 950DT | 支持 |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 支持 |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | 支持 |

## 8. 仓规划

| 项目 | 路径 |
|------|------|
| 算子仓 | ops-math |
| 子类别 | math |
| 算子目录 | ops-math/math/adam_apply_one |

## 9. 可行性评估

### 9.1 技术可行性

| 评估项 | 评估结果 | 说明 |
|--------|----------|------|
| API 支持 | ✅ 可行 | Ascend C API 支持平方、乘法、加法、除法、开方等基础运算 |
| 数据类型支持 | ✅ 可行 | BFLOAT16、FLOAT16、FLOAT 均在 ops-math 支持范围内 |
| 动态 shape 支持 | ✅ 可行 | ops-math 支持动态 shape 和动态 rank |
| 目标芯片支持 | | ⚠️ 需确认 Ascend 910B 支持（ops-nn 文档未明确列出，但 A2 系列支持，910B 为 A2 系列芯片） |

### 9.2 架构可行性

| 评估项 | 评估结果 | 说明 |
|--------|----------|------|
| 子类别选择 | ✅ 可行 | ops-math 无 optim 子目录，将算子放在 math 子类别下符合项目规范 |
| 参考实现 | ✅ 可用 | ops-nn/optim/adam_apply_one 提供了完整的参考实现 |

### 9.3 风险评估

| 风险项 | 风险等级 | 缓解措施 |
|--------|----------|----------|
| Ascend 910B 兼容性 | 低 | ops-nn 文档显示 A2 系列支持，910B 为 A2 系列芯片，预计兼容 |
| 精度问题 | 中 | BFLOAT16 和 FLOAT16 精度较低，需使用 ascendc-precision-debug 技能进行调试 |
| 性能优化 | 中 | 需合理设计 Tiling 策略，使用双缓冲和流水线优化 |

## 10. 开发范围

| 阶段 | 内容 |
|------|------|
| Phase 1 | 基础功能实现（单 TilingKey，固定参数） |
| Phase 2 | 功能完善（多 TilingKey，多 dtype，边界处理） |
| Phase 3 | 性能优化（双缓冲，流水线，内存优化） |

## 11. 参考资料

| 资源类型 | 路径 |
|----------|------|
| ops-nn 参考实现 | ops-nn/optim/adam_apply_one/ |
| ops-nn 文档 | ops-nn/optim/adam_apply_one/README.md |
| ops-math 开发指南 | ops-math/docs/zh/develop/aicore_develop_guide.md |

## 12. 附录

### 12.1 用户原始需求

```
帮我在ops-math路径开发一个AdamApplyOne算子
```

### 12.2 用户确认的需求

1. 数学公式：使用 ops-nn 公式
   - output_0 = input_0^2 × mul_3_x + input_1 × mul_2_x
   - output_1 = input_2 × mul_0_x + input_0 × mul_1_x
   - output_2 = input_3 - (output_1 / sqrt(output_0) + add_2_y) × input_4

2. 输入输出规格：与 ops-nn 相同
   - 输入：10个（input0-4, mul0_x-mul3_x, add2_y）
   - 输出：3个（output0-2）

3. 支持数据类型：与 ops-nn 相同（BFLOAT16、FLOAT16、FLOAT）

4. 目标芯片：Ascend 910B
