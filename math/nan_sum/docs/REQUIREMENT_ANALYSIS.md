# NanSum 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-17 | [gitId] |

## 1. 需求背景

- **需求来源**: 性能优化需求。在数据统计和机器学习训练中，输入数据可能包含 NaN 值，传统的 ReduceSum 算子在遇到 NaN 时会传播 NaN，导致整个计算结果无效。NanSum 算子通过将 NaN 替换为 0，确保计算结果的精度和可用性，提高模型训练的稳定性。

- **基线对齐**:
  - [x] 框架 API(如 PyTorch, 版本: 2.0+)
  - [ ] 论文公式(论文标题:)
  - [ ] 用户给定公式(公式:)

**PyTorch 参考接口**:
```python
torch.nansum(input, dim=None, keepdim=False, dtype=None)
```

### 模型结构分析(可选)

**适用场景**: 融合算子场景(涉及多个算子组合)
- **模型结构分析**: 不适用
- **设计演进趋势**: 不适用

## 2. 运行环境

- **服务器型号**: Atlas A2 训练/推理系列
- **芯片号**: Ascend910B
- **编译宏架构**: DAV_2201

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
- **算子名称**: nan_sum
- **数学公式**:
  ```
  设输入张量为 x，输出张量为 y，归约轴为 axes

  步骤1：NaN 替换
  x'[i] = { 0, if x[i] is NaN
          { x[i], otherwise

  步骤2：ReduceSum
  y = Σ(x')
  ```

- **仓规划**: math

### 4.2 输入输出规格

#### 输入
- x: [任意 shape]，支持 float16、float32 类型

#### 输出
- y: [reduced shape]，dtype 与输入相同或指定 dtype

**Shape 变化规则**:
- 不指定 dim：输出为标量 [1]
- 指定 dim：输出为缩减后的 shape
- keepdim=True：保留被缩减的维度（大小为1）

### 4.3 数据类型支持
- [x] fp16
- [x] fp32
- [ ] bfloat16
- [ ] int8

### 4.4 精度要求
- fp16: 双千分之一
- fp32: 双万分之一

## 5. ACLNN API 接口定义

### 5.1 接口声明
```cpp
// GetWorkspaceSize
aclnnStatus aclnnNansumGetWorkspaceSize(
    const aclTensor* input,
    int64_t* dim,
    int64_t dimSize,
    bool keepDim,
    aclTensor* output,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 执行接口
aclnnStatus aclnnNansum(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明
| 参数名 | 类型 | 说明 |
|-------|------|------|
| input | const aclTensor* | 输入张量，支持 float16、float32 |
| dim | int64_t* | 归约轴数组，可为 NULL（表示全轴归约） |
| dimSize | int64_t | 归约轴数量，dim 为 NULL 时为 0 |
| keepDim | bool | 是否保留被缩减的维度 |
| output | aclTensor* | 输出张量 |
| workspaceSize | uint64_t* | [输出] workspace 大小 |
| executor | aclOpExecutor** | [输出] 算子执行器 |
| workspace | void* | workspace 内存地址 |
| stream | aclrtStream | ACL 流 |

### 5.3 约束与限制
- **类型推导规则**:
  - 输入 dtype 必须为 float16 或 float32
  - 输出 dtype 默认与输入相同，可通过 output 参数指定

- **shape 约束**:
  - 输入 shape 任意（支持 0D、1D、2D、3D、4D、5D 等）
  - dim 数组中的值必须在 [0, input_rank) 范围内
  - dim 数组中不能有重复值
  - dimSize 不能超过 input_rank

- **广播规则**: 不适用（Reduce 类算子）

- **边界情况处理**:
  - **空 tensor**: 支持，输入元素数量为 0 时输出为 0
  - **全 NaN 输入**: 输出为 0（所有 NaN 被替换为 0 后求和）
  - **部分元素为 NaN**: 仅将 NaN 替换为 0，其他元素正常累加
  - **0 元素输入**: 输出为 0
  - **dim 为 NULL**: 对所有轴进行归约，输出为标量

## 6. 图模式 IR 定义(可选)

- **IR 算子名称**: Nansum
- **输入输出规格**: 与 ACLNN API 一致
- **属性定义**:
  - dim: int64_t[] (归约轴)
  - keep_dim: bool (是否保留维度)
- **动态 shape 支持**: 是

## 7. 性能要求(可选)

- **利用率**: AI Core 利用率 > 70%
- **带宽**: 内存带宽利用率 > 60%
- **延迟**: 1000 us/op (针对典型 shape: [1024, 1024])
- **性能基线**: 对标 PyTorch CPU 实现，性能提升 > 5x

## 8. 约束与要求

### 8.1 计算约束
- **NaN 替换**: 必须在累加前将 NaN 替换为 0，不能在累加过程中处理
- **中间结果**: 累加过程中可能产生中间溢出，需要使用更高精度累加（如 fp32 累加 fp16）
- **数值稳定性**: 累加顺序应保证数值稳定性，避免大数吃小数

### 8.2 资源约束(可选)
- **内存使用限制**: workspace 不超过 16MB
- **AI Core 数量限制**: Ascend910B 核数不高于 24（使用 GetBlockDim() 动态获取）
- **内存对齐要求**: 32 字节对齐
- **其他资源限制**: UB 缓冲区大小限制（每个 AI Core 约 256KB）

### 8.3 确定性计算(可选)
**适用场景**: 含 Reduce 操作或矩阵运算时需要考虑
- **默认支持**: 是
- **累加顺序**: 需要保证并行累加顺序一致
- **数值精度**: 确定性计算可能略微降低精度，但确保可重复性
- **性能影响**: 确定性计算可能降低 5-10% 性能，但在训练场景中可接受
- **实现策略**:
  - 使用固定的并行策略（多核切分 + UB 切分）
  - 保证相同输入的切分方案一致
  - 累加时使用固定顺序（如从左到右）

### 8.4 特殊约束(可选)
- **完整实现要求**: 必须实现完整的 Tiling 和 Kernel 逻辑，禁止调用现有的 ReduceSum 算子
- **多轴归约**: 必须支持对多个轴同时归约
- **NaN 检测**: 必须正确识别 IEEE 754 标准的 NaN 值
- **性能优化**: 需要采用双缓冲、流水线等优化策略，确保高性能

> **注意**: 输入 shape、dtype、广播规则、边界情况等约束已在 ACLNN API 接口定义中说明，此处不重复
