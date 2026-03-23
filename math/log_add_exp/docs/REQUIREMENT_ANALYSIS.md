# LogAddExp 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-18 | CANNBot |

## 1. 需求背景

- **需求来源**: 用户业务需求，实现 LogAddExp 算子用于数值稳定的对数概率加法计算。在统计学和概率计算中，事件概率可能极小，超出浮点数表示范围，因此常以对数形式存储概率值。LogAddExp 提供了对以对数形式存储的概率进行加法运算的数值稳定方法。
- **基线对齐**:
  - [x] 框架 API(PyTorch, 版本: 2.x, `torch.logaddexp`)
  - [ ] 论文公式
  - [x] 用户给定公式: `logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))`

**基线说明**:

PyTorch `torch.logaddexp` 定义为: `logaddexp(x, y) = ln(e^x + e^y)`

用户给定的等价公式 `logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))` 是数值稳定的等价变换，推导如下:

```
ln(e^x + e^y)
= ln(e^max(x,y) * (e^(x - max(x,y)) + e^(y - max(x,y))))
= max(x,y) + ln(e^(x - max(x,y)) + e^(y - max(x,y)))
= max(x,y) + ln(1 + e^(-|x - y|))
```

该变换保证了 `e^(-|x-y|)` 的指数始终 <= 0，避免了直接计算 `e^x` 或 `e^y` 时可能产生的上溢出问题。

## 2. 运行环境

- **服务器型号**: Atlas A2 训练/推理系列
- **芯片号**: Ascend910B (Ascend 910B3)
- **编译宏架构**: DAV_2201
- **目录标识**: arch32
- **CANN 版本**: 9.0.0

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| torch_npu 单算子 | [ ] |
| torch.compile 入图 | [ ] |
| GE 图模式-静态 shape | [ ] |
| GE 图模式-动态 shape | [ ] |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: LogAddExp
- **数学公式**: `logaddexp(x, y) = ln(e^x + e^y) = max(x, y) + ln(1 + e^(-|x - y|))`
- **功能描述**: 逐元素计算两个输入 tensor 的 log-add-exp 值，支持广播
- **算子类别**: 逐元素二元运算(Broadcast Elementwise)

### 4.2 输入输出规格

#### 输入

| 参数名 | 类型 | Shape | 数据类型 | 说明 |
|-------|------|-------|---------|------|
| x | Tensor | 任意 shape，最大维度 8 | float16, float32, bfloat16 | 第一个输入 tensor |
| y | Tensor | 任意 shape，最大维度 8 | float16, float32, bfloat16 | 第二个输入 tensor，与 x 满足广播关系 |

#### 输出

| 参数名 | 类型 | Shape | 数据类型 | 说明 |
|-------|------|-------|---------|------|
| out | Tensor | broadcast(x.shape, y.shape) | 与输入类型推导后一致 | 输出 tensor |

**Shape 推导规则**: 输出 shape 为 x 和 y 广播后的 shape，遵循 NumPy 广播规则。

### 4.3 数据类型支持

| 数据类型 | 是否支持 | 计算精度 | 说明 |
|---------|---------|---------|------|
| float16 (fp16) | [x] | 内部提升至 float32 计算 | 避免中间结果精度损失 |
| float32 (fp32) | [x] | float32 | 原生精度计算 |
| bfloat16 (bf16) | [x] | 内部提升至 float32 计算 | 避免中间结果精度损失 |

**类型推导规则**:
- 当 x 和 y 数据类型相同时，输出类型与输入相同
- 当 x 和 y 数据类型不同时，按 PyTorch 类型提升规则(PromoteType)决定输出类型
- fp16/bf16 内部计算时提升至 fp32，输出时再转回目标类型

### 4.4 精度要求

| 数据类型 | 精度标准 | 说明 |
|---------|---------|------|
| float16 | 双千分之一 | 相对误差 < 0.001 的比例 > 99.9% |
| float32 | 双万分之一 | 相对误差 < 0.0001 的比例 > 99.99% |
| bfloat16 | 双千分之一 | 相对误差 < 0.001 的比例 > 99.9% |

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段: 计算 workspace 大小
aclnnStatus aclnnLogAddExpGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段: 执行计算
aclnnStatus aclnnLogAddExp(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明

**aclnnLogAddExpGetWorkspaceSize 参数**:

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|---------|------|
| x | const aclTensor* | 输入 | 第一个输入 tensor，支持 float16/float32/bfloat16 |
| y | const aclTensor* | 输入 | 第二个输入 tensor，与 x 满足广播关系，支持 float16/float32/bfloat16 |
| out | aclTensor* | 输出 | 输出 tensor，shape 为 broadcast(x.shape, y.shape) |
| workspaceSize | uint64_t* | 输出 | 返回所需 workspace 大小(字节) |
| executor | aclOpExecutor** | 输出 | 返回算子执行器 |

**aclnnLogAddExp 参数**:

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|---------|------|
| workspace | void* | 输入 | workspace 内存指针 |
| workspaceSize | uint64_t | 输入 | workspace 大小(字节) |
| executor | aclOpExecutor* | 输入 | 算子执行器 |
| stream | aclrtStream | 输入 | AscendCL stream |

### 5.3 约束与限制

**类型推导规则**:
- x 和 y 的数据类型需均为浮点类型(float16/float32/bfloat16)
- 输出类型由 `PromoteType(x.dtype, y.dtype)` 决定
- 输出 tensor 的 dtype 必须能从推导类型转换得到

**Shape 约束**:
- x 和 y 的维度数最大为 8
- x 和 y 的 shape 必须满足 NumPy 广播规则
- out 的 shape 必须等于 broadcast(x.shape, y.shape)

**广播规则**:
- 右对齐比较各维度
- 每个维度要么相等，要么其中一个为 1
- 维度为 1 的 tensor 沿该维度广播

**边界情况处理**:
- 空 tensor: 当 x 或 y 为空 tensor 时，返回空 tensor，workspaceSize = 0
- 0 元素 tensor: 与空 tensor 处理方式相同
- 特殊值:
  - `logaddexp(-inf, -inf) = -inf`
  - `logaddexp(inf, inf) = inf`
  - `logaddexp(nan, y) = nan`
  - `logaddexp(x, nan) = nan`

## 6. 图模式 IR 定义(可选)

本版本不支持图模式，暂不定义。

## 7. 性能要求(可选)

用户需求中未指定明确的性能指标，暂不设定性能要求。后续可根据实际使用场景补充。

## 8. 约束与要求

### 8.1 计算约束

- **数值稳定性**: 必须使用数值稳定公式 `max(x, y) + ln(1 + e^(-|x - y|))` 实现，禁止直接计算 `ln(e^x + e^y)` 以避免上溢出
- **中间结果精度**: fp16/bf16 输入需提升至 fp32 进行中间计算，避免中间结果精度损失或溢出
- **特殊值处理**: 需正确处理 inf、-inf、nan 等特殊浮点值

### 8.2 资源约束

- **内存对齐**: 32 字节对齐
- **AI Core 数量**: 不固定，使用 `GetBlockDim()` 动态获取
- **UB 容量**: Ascend910B UB 大小为 192KB，需合理规划 buffer 使用

### 8.3 确定性计算

- **适用性**: LogAddExp 为逐元素运算，不涉及 Reduce 操作或矩阵运算
- **确定性**: 天然支持确定性计算，相同输入必然产生相同输出

### 8.4 特殊约束

- **不使用 ATVOSS 框架**: 使用 Ascend C 原生实现
- **广播处理**: Kernel 侧需处理广播逻辑，或在 Tiling 阶段完成广播后的地址计算

## 9. 可行性评估

### 9.1 技术可行性

| 评估项 | 结论 | 说明 |
|-------|------|------|
| API 支持 | 可行 | Ascend C 提供 Max、Sub、Abs、Exp、Ln(Log)、Add 等基础向量运算 API，可组合实现 |
| 数据类型支持 | 可行 | Ascend910B 支持 fp16/fp32/bf16 的向量运算 |
| 广播支持 | 可行 | 可通过 BroadCast API 或 Tiling 阶段展开实现 |
| 精度要求 | 可行 | 使用数值稳定公式 + fp32 中间计算可满足精度要求 |

### 9.2 计算流程分解

LogAddExp 的计算可分解为以下 Ascend C 基础操作:

```
步骤1: diff = Sub(x, y)           // 计算 x - y
步骤2: abs_diff = Abs(diff)        // 计算 |x - y|
步骤3: neg_abs = Muls(abs_diff, -1) // 计算 -|x - y|  (或使用 Neg)
步骤4: exp_val = Exp(neg_abs)      // 计算 e^(-|x - y|)
步骤5: log1p = Log(Add(exp_val, 1)) // 计算 ln(1 + e^(-|x - y|))
步骤6: max_val = Max(x, y)         // 计算 max(x, y)
步骤7: result = Add(max_val, log1p) // 计算 max(x, y) + ln(1 + e^(-|x - y|))
```

### 9.3 难度评估

| 评估维度 | 级别 | 说明 |
|---------|------|------|
| 算子复杂度 | Level 2 | 多输入逐元素运算，涉及广播处理 |
| 计算复杂度 | 中等 | 7 步基础运算组合，需关注数值稳定性 |
| 广播复杂度 | 中等 | 需处理任意 shape 的广播对齐 |
| 预估开发周期 | 3-5 天 | 含广播处理和多 dtype 支持 |

### 9.4 风险项

| 风险 | 等级 | 缓解措施 |
|-----|------|---------|
| fp16 精度损失 | 中 | 内部提升至 fp32 计算 |
| 广播场景下性能下降 | 低 | Tiling 阶段优化广播数据搬运策略 |
| 特殊值(inf/nan)处理 | 低 | 数值稳定公式天然处理大部分特殊值场景 |
