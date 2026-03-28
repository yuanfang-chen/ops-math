# Atanh 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（事后补档） | 2026-03-28 | CANNBot |

## 1. 需求背景

- **需求来源**: 用户自定义算子开发需求。需要在 Ascend910B 芯片上实现反双曲正切函数 atanh，用于数学计算场景。
- **基线对齐**:
  - [x] 框架 API（PyTorch `torch.atanh`，对标语义和精度）
  - [ ] 论文公式
  - [x] 用户给定公式：`atanh(x) = 0.5 * ln((1 + x) / (1 - x))`

## 2. 运行环境

- **服务器型号**: Atlas A2 训练系列
- **芯片号**: Ascend910B（910B3）
- **编译宏架构**: DAV_2201（arch32）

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

- **算子名称**: Atanh
- **数学公式**: `y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))`
- **算子类别**: Elementwise 逐元素一元算子
- **功能描述**: 逐元素计算输入 tensor 的反双曲正切值。输入值域为开区间 (-1, 1)，输出值域为 (-inf, +inf)。

### 4.2 输入输出规格

#### 输入

| 参数名 | shape | dtype | 说明 |
|-------|-------|-------|------|
| x | 任意 shape（支持 0D 标量到 ND） | float32, float16 | 输入 tensor，元素值域为 (-1, 1) |

#### 输出

| 参数名 | shape | dtype | 说明 |
|-------|-------|-------|------|
| y | 与输入 x 相同 | 与输入 x 相同 | 输出 tensor，逐元素反双曲正切结果 |

### 4.3 数据类型支持

- [x] float16
- [x] float32
- [ ] bfloat16
- [ ] int8

### 4.4 精度要求

| 数据类型 | 精度标准 | rtol | atol |
|---------|---------|------|------|
| float32 | 双万分之一 | 1e-4 | 1e-4 |
| float16 | 双百分之一 | 1e-2 | 1e-2 |

**说明**: float16 由于数据表示精度有限，精度要求相较 float32 放宽。精度对标 PyTorch `torch.atanh` 在对应精度下的输出。

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnAtanhGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnAtanh(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明

| 参数名 | 类型 | 方向 | 说明 |
|-------|------|------|------|
| x | const aclTensor* | 输入 | 输入 tensor，数据类型为 float32 或 float16，format 为 ND |
| out | const aclTensor* | 输出 | 输出 tensor，shape 和 dtype 与 x 一致 |
| workspaceSize | uint64_t* | 输出 | 计算所需的 workspace 大小（字节） |
| executor | aclOpExecutor** | 输出 | 算子执行上下文 |
| workspace | void* | 输入 | workspace 内存地址 |
| stream | aclrtStream | 输入 | ACL stream |

### 5.3 约束与限制

- **类型约束**: 输入 x 和输出 out 的 dtype 必须相同，仅支持 float32 和 float16
- **shape 约束**: 输出 out 的 shape 必须与输入 x 的 shape 一致（InferShape：output_shape = input_shape）
- **广播规则**: 不涉及广播（单输入单输出一元算子）
- **format 约束**: 仅支持 ND format
- **值域约束**: 输入元素值应在开区间 (-1, 1) 内；当 x = +/-1 时，数学结果为 +/-inf；当 |x| > 1 时，数学结果为 NaN
- **0D 标量处理**: 支持标量输入（0 维 tensor），内部自动转为 shape=[1] 处理
- **空 tensor**: 当输入元素数量为 0 时，输出为空 tensor，无实际计算

## 6. 图模式 IR 定义

- **IR 算子名称**: Atanh
- **输入**: x - TensorType({DT_FLOAT, DT_FLOAT16})
- **输出**: y - TensorType({DT_FLOAT, DT_FLOAT16})
- **属性定义**: 无额外属性
- **动态 shape 支持**: 是（DynamicShapeSupportFlag = true，DynamicRankSupportFlag = true）

## 7. 性能要求

无明确性能指标要求。

## 8. 约束与要求

### 8.1 计算约束

- 计算流程为 5 步串行计算：`1+x` -> `1-x` -> 除法 -> 对数 -> 乘 0.5
- 中间结果（除法结果、对数结果）使用与输入相同的数据类型，float16 场景下需注意中间结果的精度损失
- 当输入 x 接近 +/-1 时，`1 - x` 趋近于 0，除法结果趋近于 +/-inf，对数结果趋近于 +/-inf。该行为与数学定义一致，属于正常边界行为

### 8.2 资源约束

- **workspace**: 当前实现不需要额外 workspace（workspaceSize = 0）
- **AI Core 数量**: 动态获取平台核数（通过 `GetCoreNumAiv()` 获取），不写死核数
- **UB 内存**: 运行时动态获取 UB 大小，分配 4 个 buffer（单缓冲）或 6 个 buffer（双缓冲），包括输入 buffer、输出 buffer 和 2 个临时计算 buffer
- **内存对齐**: 按平台 UB block 大小对齐（通过 `GetUbBlockSize()` 获取）

### 8.3 确定性计算

不涉及。Atanh 为逐元素一元算子，不包含 Reduce 操作或矩阵运算，天然满足确定性计算要求。

### 8.4 特殊约束

- **双缓冲切换**: 当总元素数量 > 1024 时启用双缓冲（BUFFER_MODE=1），否则使用单缓冲（BUFFER_MODE=0），通过 TilingKey 模板参数控制
- **数据格式**: 仅支持 ND format，不支持其他数据排布格式（如 NHWC、NCHW、5HD 等）
- **PrecisionReduce**: 已启用（PrecisionReduceFlag = true），允许框架在精度可接受范围内进行优化

## 9. 可行性评估

### 9.1 API 可行性

| 计算步骤 | 使用 API | Ascend910B 支持 | 说明 |
|---------|---------|----------------|------|
| temp1 = 1 + x | AscendC::Adds | 支持 | 标量加法，支持 float32/float16 |
| temp2 = 1 - x | AscendC::Muls + AscendC::Adds | 支持 | 先取反再加 1 |
| temp1 = temp1 / temp2 | AscendC::Div | 支持 | 逐元素除法，支持 float32/float16 |
| temp1 = ln(temp1) | AscendC::Ln | 支持 | 自然对数，支持 float32/float16 |
| y = 0.5 * temp1 | AscendC::Muls | 支持 | 标量乘法，支持 float32/float16 |

### 9.2 难度评估

| 维度 | 评估 |
|------|------|
| 算子类型 | 逐元素一元算子（Elementwise Unary） |
| 推荐级别 | Level 1 |
| 复杂度 | 低 - 单输入单输出，计算逻辑直接，无归约/广播 |
| 预估开发周期 | 1-2 天 |
| 关键风险 | float16 在边界值附近（|x| 接近 1）精度损失较大 |

### 9.3 测试覆盖要求

| 测试维度 | 覆盖内容 |
|---------|---------|
| shape 维度 | 1D~5D，标量，小/中/大 shape（1~8192 元素） |
| 数据类型 | float32, float16 |
| 值域分布 | 近零、中等、近边界（|x| 接近 1） |
| 特殊模式 | 全零、常数、交替符号、单调递增/递减、随机混合 |
| 精度验证 | float32: rtol=1e-4/atol=1e-4；float16: rtol=1e-2/atol=1e-2 |
