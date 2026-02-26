# AdamApplyOne 测试设计文档

## 1. 测试概述

### 1.1 算子信息
- **算子名称**: AdamApplyOne
- **算子功能**: Adam 优化器的一阶矩和二阶矩更新
- **数学公式**:
  ```
  m_out = beta1 * m + (1 - beta1) * grad
  v_out = beta2 * v + (1 - beta2) * grad²
  ```

### 1.2 接口定义

**输入参数**:
| 参数名 | 类型 | 数据类型 | 形状 | 说明 |
|--------|------|----------|------|------|
| m | Tensor | float16, float32 | [任意维度] | 一阶矩估计 |
| v | Tensor | float16, float32 | [任意维度] | 二阶矩估计 |
| grad | Tensor | float16, float32 | [任意维度] | 梯度 |

**输出参数**:
| 参数名 | 类型 | 数据类型 | 形状 | 说明 |
|--------|------|----------|------|------|
| m_out | Tensor | 与 m 相同 | 与 m 相同 | 更新后的一阶矩 |
| v_out | Tensor | 与 v 相同 | 与 v 相同 | 更新后的二阶矩 |

**属性参数**:
| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| beta1 | float | 0.9 | 一阶矩衰减率 |
| beta2 | float | 0.999 | 二阶矩衰减率 |

### 1.3 约束条件
1. m, v, grad 的 shape 必须相同
2. m, v, grad 的数据类型必须相同
3. 支持 ND 格式

## 2. 测试用例分级

### 2.1 L0 级别（门槛用例）- ST

| 用例编号 | 测试目的 | 输入规格 | 属性 | 预期结果 |
|----------|----------|----------|------|----------|
| AdamApplyOne-L0-FUNC-001 | FP32基础功能 | m,v,grad: [1024], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-002 | FP16基础功能 | m,v,grad: [1024], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-003 | 多维度FP32 | m,v,grad: [2,3,4,5], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-004 | 多维度FP16 | m,v,grad: [2,3,4,5], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-005 | 自定义beta1 | m,v,grad: [1024], fp32 | beta1=0.85, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-006 | 自定义beta2 | m,v,grad: [1024], fp32 | beta1=0.9, beta2=0.99 | PASS |
| AdamApplyOne-L0-FUNC-007 | 大shape | m,v,grad: [1024,1024], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L0-FUNC-008 | 小shape | m,v,grad: [16], fp32 | beta1=0.9, beta2=0.999 | PASS |

### 2.2 L1 级别（功能/精度/性能）- ST

#### 2.2.1 功能测试

| 用例编号 | 测试目的 | 输入规格 | 属性 | 预期结果 |
|----------|----------|----------|------|----------|
| AdamApplyOne-L1-FUNC-001 | 1维FP32 | m,v,grad: [2048], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-002 | 1维FP16 | m,v,grad: [2048], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-003 | 2维FP32 | m,v,grad: [128,256], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-004 | 2维FP16 | m,v,grad: [128,256], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-005 | 3维FP32 | m,v,grad: [32,64,128], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-006 | 3维FP16 | m,v,grad: [32,64,128], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-007 | 4维FP32 | m,v,grad: [4,8,16,32], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-008 | 4维FP16 | m,v,grad: [4,8,16,32], fp16 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-009 | 5维FP32 | m,v,grad: [2,4,8,16,32], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-FUNC-010 | 5维FP16 | m,v,grad: [2,4,8,16,32], fp16 | beta1=0.9, beta2=0.999 | PASS |

#### 2.2.2 边界测试

| 用例编号 | 测试目的 | 输入规格 | 属性 | 预期结果 |
|----------|----------|----------|------|----------|
| AdamApplyOne-L1-BOUND-001 | 最小shape | m,v,grad: [1], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-BOUND-002 | 非对齐shape | m,v,grad: [17], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-BOUND-003 | 32字节对齐边界 | m,v,grad: [8], fp32 | beta1=0.9, beta2=0.999 | PASS |
| AdamApplyOne-L1-BOUND-004 | beta1边界0 | m,v,grad: [1024], fp32 | beta1=0.0, beta2=0.999 | PASS |
| AdamApplyOne-L1-BOUND-005 | beta1边界1 | m,v,grad: [1024], fp32 | beta1=1.0, beta2=0.999 | PASS |
| AdamApplyOne-L1-BOUND-006 | beta2边界0 | m,v,grad: [1024], fp32 | beta1=0.9, beta2=0.0 | PASS |
| AdamApplyOne-L1-BOUND-007 | beta2边界1 | m,v,grad: [1024], fp32 | beta1=0.9, beta2=1.0 | PASS |

#### 2.2.3 精度测试

| 用例编号 | 测试目的 | 输入规格 | 属性 | 精度标准 |
|----------|----------|----------|------|----------|
| AdamApplyOne-L1-PREC-001 | FP32精度-随机值 | m,v,grad: [1024], fp32, 随机[-1,1] | beta1=0.9, beta2=0.999 | diff≤0.0001 |
| AdamApplyOne-L1-PREC-002 | FP16精度-随机值 | m,v,grad: [1024], fp16, 随机[-1,1] | beta1=0.9, beta2=0.999 | diff≤0.001 |
| AdamApplyOne-L1-PREC-003 | 含零值 | m,v,grad: [1024], fp32, 含0 | beta1=0.9, beta2=0.999 | diff≤0.0001 |
| AdamApplyOne-L1-PREC-004 | 小梯度 | m,v,grad: [1024], fp32, [-1e-5,1e-5] | beta1=0.9, beta2=0.999 | diff≤0.0001 |
| AdamApplyOne-L1-PREC-005 | 大梯度 | m,v,grad: [1024], fp32, [-100,100] | beta1=0.9, beta2=0.999 | diff≤0.0001 |

### 2.3 L2 级别（异常场景）- UT

| 用例编号 | 测试目的 | 输入规格 | 预期结果 |
|----------|----------|----------|----------|
| AdamApplyOne-L2-EXCP-001 | dtype不匹配 | m:fp32, v:fp16, grad:fp32 | 抛出异常 |
| AdamApplyOne-L2-EXCP-002 | shape不匹配 | m:[1024], v:[512], grad:[1024] | 抛出异常 |
| AdamApplyOne-L2-EXCP-003 | 不支持的dtype | m,v,grad: int32 | 抛出异常 |
| AdamApplyOne-L2-EXCP-004 | beta1超范围 | m,v,grad: [1024], fp32, beta1=2.0 | 抛出异常 |
| AdamApplyOne-L2-EXCP-005 | beta2超范围 | m,v,grad: [1024], fp32, beta2=-0.1 | 抛出异常 |
| AdamApplyOne-L2-EXCP-006 | 空tensor | m,v,grad: [0], fp32 | 抛出异常 |
| AdamApplyOne-L2-EXCP-007 | 空指针 | m=nullptr | 抛出异常 |
| AdamApplyOne-L2-EXCP-008 | 维度不一致 | m:[1024], v:[1024,1], grad:[1024] | 抛出异常 |

## 3. Phase 规划

### Phase 1：基础功能验证
**目标**: 验证基础计算功能正确性

**算子开发（轨道A）**:
- 完成现有代码改造（Tiling 文件新建）
- 创建 CMakeLists.txt
- 单 TilingKey（FP32=0, FP16=1）
- 基础 Tiling 策略

**ST用例（轨道B）**:
- L0-FUNC-001 ~ L0-FUNC-004（4个基础用例）

**验证标准**: UT 通过 + ST 基础用例通过

### Phase 2：功能完善
**目标**: 完整功能覆盖

**算子开发（轨道A）**:
- 完善边界处理
- 优化 Tiling 策略

**ST用例（轨道B）**:
- L0 全部用例（8个）
- L1-FUNC 全部用例（10个）
- L1-BOUND 全部用例（7个）

**验证标准**: UT 覆盖率达标 + ST 精度达标

### Phase 3：性能优化（可选）
**目标**: 性能达标

**算子开发（轨道A）**:
- 双缓冲优化
- 流水线优化

**ST用例（轨道B）**:
- L1-PREC 全部用例（5个）
- 性能测试用例

**验证标准**: UT 保持通过 + ST 无回归 + 性能达标

## 4. 精度验收标准

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| float32 | 0.0001 | 0.0001 | 双万分之一 |
| float16 | 0.001 | 0.001 | 双千分之一 |

## 5. 测试用例分发

### 5.1 ST 测试（ascendc-operator-test-engineer）
- L0 级别用例（8个）- 门槛验证
- L1 级别用例（22个）- 功能、边界、精度验证

### 5.2 UT 测试（ascendc-ut-generator）
- L2 级别用例（8个）- 异常场景验证

## 6. 测试数据生成规则

### 6.1 Shape 生成
- 随机生成 1-5 维 shape
- 维度大小范围: [1, 4096]
- 确保每条用例使用唯一 shape

### 6.2 数值生成
- FP32: 随机生成 [-10, 10] 范围内的浮点数
- FP16: 随机生成 [-1, 1] 范围内的浮点数（避免溢出）
- 特殊值: 包含 0、小值、大值的组合

### 6.3 属性值生成
- beta1: 默认 0.9，测试范围 [0.0, 1.0]
- beta2: 默认 0.999，测试范围 [0.0, 1.0]

## 7. 交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| 测试设计文档 | `cannbot_generated/AdamApplyOne_TEST_DESIGN_TMP.md` | 本文档 |
| ST 测试用例 | `ops-math/math/AdamApplyOne/tests/st/` | 由 ascendc-operator-test-engineer 生成 |
| UT 测试用例 | `ops-math/math/AdamApplyOne/tests/ut/` | 由 ascendc-ut-generator 生成 |
