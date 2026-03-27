# asin_v3 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-26 | Claude |

## 1. 需求背景

- **需求来源**: 基于 910b 的 asin 算子扩展，适配 Ascend950 (95型号) 芯片架构
- **基线对齐**:
  - [x] 框架 API (PyTorch asin 算子语义)
  - [x] 参考实现 (910b asin 算子: `/mnt/workspace/gitCode/cann/ops-math/math/asin`)
  - [ ] 论文公式
  - [ ] 用户给定公式

### 算子扩展场景

- **源算子信息**: 910b asin 算子，支持 float16/float32/bfloat16 数据类型
- **扩展内容**: 适配 Ascend950 (arch35) 芯片架构，保持与 910b 相同的输入输出类型和功能
- **扩展原因**: 支持 Ascend950 新硬件平台，利用 arch35 架构特性（Regbase 编程）

## 2. 运行环境

- **服务器型号**: Atlas A5 训练/推理系列
- **芯片号**: Ascend950DT / Ascend950PR
- **编译宏架构**: DAV_3510 (arch35)

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | ✅ |
| torch_npu 单算子 | ❌ |
| torch.compile 入图 | ❌ |
| GE 图模式-静态 shape | ❌ |
| GE 图模式-动态 shape | ❌ |

## 4. 算子规格

### 4.1 基本信息
- **算子名称**: asin_v3
- **数学公式**: `out = arcsin(input)` 或 `out = sin⁻¹(input)`
- **功能描述**: 计算输入张量每个元素的反正弦值
- **仓规划**: ops-math/math/asin_v3

### 4.2 输入输出规格

#### 输入
- **input**: 任意 shape 的张量，dtype 支持 float16/float32/bfloat16

#### 输出
- **output**: 与输入相同 shape 的张量，dtype 与输入保持一致

### 4.3 数据类型支持
- [x] fp16 (float16)
- [x] fp32 (float32)
- [x] bfloat16
- [ ] int8
- [ ] fp8 (Ascend950 支持，但本算子暂不实现)

### 4.4 精度要求
- fp16: 双千分之一 (0.001)
- fp32: 双万分之一 (0.0001)
- bfloat16: 双万分之一 (0.0001)

## 5. ACLNN API 接口定义

### 5.1 接口声明
```cpp
// GetWorkspaceSize
aclnnStatus aclnnAsinGetWorkspaceSize(
    const aclTensor* self,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 执行接口
aclnnStatus aclnnAsin(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明
| 参数名 | 类型 | 说明 |
|-------|------|------|
| self | const aclTensor* | 输入张量，支持 float16/float32/bfloat16 |
| out | aclTensor* | 输出张量，dtype 与输入一致 |
| workspaceSize | uint64_t* | 返回所需 workspace 大小 |
| executor | aclOpExecutor** | 返回算子执行器 |
| workspace | void* | workspace 内存地址 |
| stream | aclrtStream | ACL stream |

### 5.3 约束与限制
- **类型推导规则**: 输出 dtype 与输入 dtype 保持一致
- **shape 约束**: 输出 shape 与输入 shape 完全相同
- **广播规则**: 不涉及广播（单输入单输出）
- **边界情况处理**:
  - 输入在区间 [-1, 1] 返回正常值
  - 输入 < -1 或 > 1 返回 NaN
  - 输入 NaN 返回 NaN
  - 输入 0 返回 0，输入 -0 返回 -0

## 6. 图模式 IR 定义(可选)

本算子暂不支持图模式。

## 7. 性能要求(可选)

- **性能基线**: 对标 910b asin 算子性能
- **目标**: 利用 Ascend950 Regbase 编程特性，性能不低于 910b 实现

## 8. 约束与要求

### 8.1 计算约束
- 输入值域在 [-1, 1] 时，输出为有效的反正弦值（范围 [-π/2, π/2]）
- 输入超出 [-1, 1] 范围时，必须返回 NaN
- 必须正确处理特殊值：0、-0、NaN

### 8.2 资源约束
- workspace 大小：根据实际计算需求动态分配
- 内存对齐：32 字节对齐
- AI Core 数量：根据芯片配置自动适配

### 8.3 确定性计算
**适用场景**: 不涉及 Reduce 操作，逐元素计算
- **默认支持**: 是
- **说明**: 逐元素计算，相同输入必然产生相同输出

### 8.4 特殊约束
- 必须支持非连续 Tensor（通过 Contiguous 转换）
- 必须支持 ND 格式
- 输入输出数据类型必须一致（不支持类型转换）

## 9. 可行性评估

### 9.1 技术可行性
- ✅ 910b 已有成熟实现，可作为参考
- ✅ Ascend950 支持 Regbase 编程，可实现高效计算
- ✅ 数学函数库支持反正弦计算

### 9.2 架构适配要点
- **arch35 特性**: 使用 Regbase 编程模式
- **代际隔离**: 需要独立实现 arch35 版本的 Tiling 和 Kernel
- **API 兼容性**: 复用 910b 的 ACLNN 接口定义

### 9.3 风险评估
- **低风险**: 算子逻辑简单，逐元素计算
- **中风险**: 边界条件处理（NaN、±0）需要仔细验证
- **低风险**: 精度要求明确，有参考实现可对标

## 10. 参考资料

- 910b asin 算子实现: `/mnt/workspace/gitCode/cann/ops-math/math/asin`
- PyTorch asin 文档: https://pytorch.org/docs/stable/generated/torch.asin.html
- Ascend950 架构特性: arch35 (DAV_3510)
