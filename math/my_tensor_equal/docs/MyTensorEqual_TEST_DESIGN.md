# MyTensorEqual 测试设计文档

## 1. 测试概述

### 1.1 算子信息

| 项目 | 内容 |
|------|------|
| 算子名称 | MyTensorEqual |
| 数学公式 | `out = (self == other) ? True : False` |
| 功能描述 | 比较两个Tensor是否完全相等（shape和元素值） |
| 对标算子 | Torch torch.equal |

### 1.2 输入输出规格

| 参数 | 类型 | Shape | 数据类型 | 说明 |
|------|------|-------|---------|------|
| self | Tensor | 任意(≤8维) | FP16/FP32/BF16/INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64/BOOL | 第一个输入 |
| other | Tensor | 任意(≤8维) | 同self | 第二个输入 |
| out | Tensor | [1] | BOOL | 比较结果 |

### 1.3 精度要求

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| BOOL | 0 | 0 | 完全匹配 |
| 所有输入类型 | N/A | N/A | 输出为BOOL，无精度误差 |

## 2. 测试点分析

### 2.1 测试点分类

| 测试类别 | 用例级别 | 测试目的 | 数量估计 |
|---------|---------|---------|---------|
| function | L0/L1 | 功能正确性 | ~30 |
| boundary | L0/L1 | 边界条件 | ~20 |
| exception | L2 | 异常拦截 | ~15 |
| precision | L1 | 精度验证 | ~10 |
| performance | L1 | 性能测试 | ~5 |

### 2.2 功能测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|-----------|---------|---------|---------|---------|
| OP-MyTensorEqual-L0-function-001 | function | 基础功能-相等 | self=[8], other=[8], dtype=FP32, 值相同 | out=[True] |
| OP-MyTensorEqual-L0-function-002 | function | 基础功能-不相等 | self=[8], other=[8], dtype=FP32, 值不同 | out=[False] |
| OP-MyTensorEqual-L0-function-003 | function | 基础功能-多维相等 | self=[2,3,4], other=[2,3,4], dtype=FP16, 值相同 | out=[True] |
| OP-MyTensorEqual-L0-function-004 | function | 基础功能-shape不同 | self=[8], other=[4,2], dtype=FP32 | out=[False] |
| OP-MyTensorEqual-L0-function-005 | function | 基础功能-空Tensor | self=[], other=[], dtype=FP32 | out=[True] |
| OP-MyTensorEqual-L0-function-006 | function | 基础功能-INT8类型 | self=[16], other=[16], dtype=INT8, 值相同 | out=[True] |
| OP-MyTensorEqual-L0-function-007 | function | 基础功能-BOOL类型 | self=[8], other=[8], dtype=BOOL, 值相同 | out=[True] |
| OP-MyTensorEqual-L0-function-008 | function | 基础功能-BF16类型 | self=[32], other=[32], dtype=BF16, 值相同 | out=[True] |

### 2.3 边界测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|-----------|---------|---------|---------|---------|
| OP-MyTensorEqual-L1-boundary-001 | boundary | 边界-单元素相等 | self=[1], other=[1], dtype=FP32, 值相同 | out=[True] |
| OP-MyTensorEqual-L1-boundary-002 | boundary | 边界-单元素不等 | self=[1], other=[1], dtype=FP32, 值不同 | out=[False] |
| OP-MyTensorEqual-L1-boundary-003 | boundary | 边界-8维Tensor | self=[1,1,1,1,1,1,1,1], other同, dtype=FP32 | out=[True] |
| OP-MyTensorEqual-L1-boundary-004 | boundary | 边界-大Tensor | self=[1024,1024], other同, dtype=FP16 | out=[True] |
| OP-MyTensorEqual-L1-boundary-005 | boundary | 边界-仅最后一个元素不等 | self=[1000], other=[1000], 仅最后一个元素不同 | out=[False] |
| OP-MyTensorEqual-L1-boundary-006 | boundary | 边界-INT64最大最小值 | self=[4], other=[4], dtype=INT64, 极值比较 | out=[True] |
| OP-MyTensorEqual-L1-boundary-007 | boundary | 边界-FP32精度临界 | self=[8], other=[8], dtype=FP32, 精度临界值 | out=[True] |
| OP-MyTensorEqual-L1-boundary-008 | boundary | 边界-非连续Tensor | self=[4,4]转置, other=[4,4]转置, dtype=FP32 | out=[True] |

### 2.4 异常测试点（L2 - UT用例）

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|-----------|---------|---------|---------|---------|
| OP-MyTensorEqual-L2-exception-001 | exception | 异常-空指针self | self=nullptr, other=[8] | ACLNN_ERR_PARAM_NULLPTR |
| OP-MyTensorEqual-L2-exception-002 | exception | 异常-空指针other | self=[8], other=nullptr | ACLNN_ERR_PARAM_NULLPTR |
| OP-MyTensorEqual-L2-exception-003 | exception | 异常-维度超限 | self=[1]*9, other=[1]*9 | ACLNN_ERR_PARAM_INVALID |
| OP-MyTensorEqual-L2-exception-004 | exception | 异常-输出shape错误 | self=[8], other=[8], out=[2] | ACLNN_ERR_PARAM_INVALID |
| OP-MyTensorEqual-L2-exception-005 | exception | 异常-输出类型错误 | self=[8], other=[8], out dtype=FP32 | ACLNN_ERR_PARAM_INVALID |
| OP-MyTensorEqual-L2-exception-006 | exception | 异常-输入类型不匹配 | self dtype=FP32, other dtype=INT32 | ACLNN_ERR_PARAM_INVALID |
| OP-MyTensorEqual-L2-exception-007 | exception | 异常-不支持的数据类型 | self dtype=DOUBLE(A2不支持) | ACLNN_ERR_PARAM_INVALID |

### 2.5 精度测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|-----------|---------|---------|---------|---------|
| OP-MyTensorEqual-L1-precision-001 | precision | 精度-FP16全0 | self=[64]全0, other=[64]全0, dtype=FP16 | out=[True] |
| OP-MyTensorEqual-L1-precision-002 | precision | 精度-FP16全1 | self=[64]全1, other=[64]全1, dtype=FP16 | out=[True] |
| OP-MyTensorEqual-L1-precision-003 | precision | 精度-FP32范围边界 | self=[8]极值, other=[8]极值, dtype=FP32 | out=[True] |
| OP-MyTensorEqual-L1-precision-004 | precision | 精度-INT8范围 | self=[16]INT8全范围, other同, dtype=INT8 | out=[True] |

### 2.6 性能测试点

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|-----------|---------|---------|---------|---------|
| OP-MyTensorEqual-L1-performance-001 | performance | 性能-1M元素 | self=[1024,1024], other同, dtype=FP16 | out=[True], 性能达标 |
| OP-MyTensorEqual-L1-performance-002 | performance | 性能-16M元素 | self=[4096,4096], other同, dtype=FP16 | out=[True], 性能达标 |
| OP-MyTensorEqual-L1-performance-003 | performance | 性能-FP32大shape | self=[2048,2048], other同, dtype=FP32 | out=[True], 性能达标 |

## 3. 数据类型覆盖

### 3.1 支持的数据类型

| 数据类型 | 测试覆盖 | 说明 |
|---------|---------|------|
| FP16 | ✅ | 核心测试 |
| FP32 | ✅ | 核心测试 |
| BF16 | ✅ | L1覆盖 |
| INT8 | ✅ | L1覆盖 |
| UINT8 | ✅ | L1覆盖 |
| INT16 | ✅ | L1覆盖 |
| UINT16 | ✅ | L1覆盖 |
| INT32 | ✅ | L0覆盖 |
| UINT32 | ✅ | L1覆盖 |
| INT64 | ✅ | L1覆盖 |
| UINT64 | ✅ | L1覆盖 |
| BOOL | ✅ | L0覆盖 |

### 3.2 数据类型组合规则

- self和other的数据类型必须相同
- 输出类型固定为BOOL

## 4. Phase规划

### 4.1 Phase 1：基础功能验证

**目标**：验证核心功能正确性

**ST用例（轨道B）**：
- L0级别：基础功能-001到008（8个用例）
- 覆盖：相等/不等、多维、shape不同、空Tensor、多dtype

**UT用例（轨道A）**：
- L2级别：异常-001到003（3个用例）
- 覆盖：空指针、维度超限

**验证标准**：UT通过 + ST基础用例通过

### 4.2 Phase 2：功能完善验证

**目标**：覆盖所有边界和数据类型

**ST用例（轨道B）**：
- L1级别：边界001到008、精度001到004（12个用例）
- 覆盖：边界条件、非连续Tensor、精度临界值

**UT用例（轨道A）**：
- L2级别：异常-004到007（4个用例）
- 覆盖：输出shape错误、类型错误、不支持的dtype

**验证标准**：UT覆盖率达标 + ST精度测试全部通过

### 4.3 Phase 3：性能优化验证

**目标**：验证性能达标

**ST用例（轨道B）**：
- L1级别：性能001到003（3个用例）
- 覆盖：大shape性能测试

**UT用例（轨道A）**：
- 回归验证：运行全部UT用例

**验证标准**：UT保持通过 + ST无回归 + 性能达标

## 5. 测试数据设计

### 5.1 Shape设计原则

- 随机生成，确保唯一性
- 覆盖1维到8维
- 覆盖小shape（<64）和大shape（>1M）
- 覆盖非对齐shape

### 5.2 数值设计原则

- 覆盖数据类型范围边界
- 覆盖特殊值（0、1、-1）
- 覆盖精度临界值
- 随机值确保唯一性

## 6. 用例汇总

| 级别 | 测试类别 | 用例数 | 使用场景 |
|------|---------|--------|---------|
| L0 | function | 8 | ST（正常场景） |
| L1 | boundary | 8 | ST（正常场景） |
| L1 | precision | 4 | ST（正常场景） |
| L1 | performance | 3 | ST（正常场景） |
| L2 | exception | 7 | UT（异常场景） |
| **总计** | - | **30** | - |

## 7. 验收标准

### 7.1 功能验收

- 所有L0/L1正常场景用例通过
- NPU结果与golden数据比对一致

### 7.2 精度验收

- BOOL输出完全正确（无误差容忍）
- 所有数据类型组合验证通过

### 7.3 异常验收

- 所有L2异常场景正确拦截
- 返回正确的错误码

### 7.4 性能验收（可选）

- 大shape场景性能达标
- 无明显性能回归
