# MyRmsNorm 算子测试设计文档

## 1. 概述

### 1.1 文档信息

| 项目 | 内容 |
|------|------|
| **算子名称** | MyRmsNorm |
| **算子类型** | 归一化算子 |
| **目标芯片** | ascend910 (Atlas 训练系列) |
| **CANN版本** | 8.5.0 |
| **创建日期** | 2026-02-26 |
| **文档版本** | v1.0 |

### 1.2 测试目标

验证 MyRmsNorm 算子在 ascend910 芯片上的功能正确性、精度达标性和性能满足要求，确保算子能够支持 LLM（Large Language Model）训练和推理场景。

### 1.3 测试范围

**功能范围**：
- Phase 1: FP16/FP32 输入输出，基础功能验证
- Phase 2: BF16 支持，大shape H轴切分
- Phase 3: 性能优化，多核并行

**测试类型**：
- L0: 核心功能验证（ST，≤50用例）
- L1: 完整功能/精度/性能验证（ST，500~700用例）
- L2: 异常场景拦截（UT，≤50用例）

---

## 2. 测试点分析

### 2.1 参数规格

#### 2.1.1 输入参数

| 参数名 | 类型 | 数据类型 | Shape | 说明 |
|--------|------|---------|-------|------|
| x | Tensor | FLOAT16, FLOAT, BFLOAT16 | [*, H] | 输入张量，H为归一化维度，维度≤8 |
| weight | Tensor | FLOAT16, FLOAT, BFLOAT16 | [H] | 缩放权重，1维张量 |
| epsilon | Scalar | FLOAT | - | 防止除零的小常数，默认1e-6 |

#### 2.1.2 输出参数

| 参数名 | 类型 | 数据类型 | Shape | 说明 |
|--------|------|---------|-------|------|
| y | Tensor | FLOAT16, FLOAT, BFLOAT16 | [*, H] | 输出张量，与x形状相同 |
| rstd (可选) | Tensor | FLOAT | [*] | 用于反向传播的中间结果 |

#### 2.1.3 参数依赖关系

| 依赖类型 | 参数关系 | 约束说明 |
|---------|---------|---------|
| **数据类型一致性** | x.dtype == weight.dtype == y.dtype | 输入、权重、输出数据类型必须一致 |
| **Shape约束** | weight.shape[0] == x.shape[-1] | 权重的H维度必须等于x的最后一维 |
| **维度约束** | x.dim() <= 8 | 输入张量维度不超过8 |
| **归一化维度** | H > 0 | 归一化维度必须大于0 |
| **epsilon范围** | epsilon > 0 | 防除零参数必须大于0 |

### 2.2 测试场景分类

#### 2.2.1 正常场景（L0/L1 - ST）

**功能测试场景**：
- 基础功能：各种shape组合、数据类型组合
- Shape泛化：[H], [B,H], [B,S,H], [B,S,N,H] 等典型维度
- 数据类型：FP16/FP32（Phase 1），BF16（Phase 2）
- 参数测试：不同epsilon值

**精度测试场景**：
- 数值范围：正常值、边界值、特殊值
- 精度验证：与标杆（PyTorch/CPU）对比
- 数据类型精度：FP16/FP32/BF16 精度差异

**性能测试场景**：
- 大shape性能：H维度较大时的性能
- 多核并行：batch维度较大时的多核性能
- 内存效率：workspace使用情况

**DFX测试场景**：
- 边界值：H维度边界值（1, 2, 32K, 64K）
- 典型值：LLM典型shape（如4096, 5120）
- 质数shape：非对齐shape测试

#### 2.2.2 异常场景（L2 - UT）

**参数校验异常**：
- 空tensor：x为空、weight为空
- 维度不匹配：weight.shape != x.shape[-1]
- 维度超限：x.dim() > 8
- 数据类型不支持：INT8, INT32等不支持的类型
- dtype不一致：x和weight数据类型不同

**边界条件异常**：
- H=0：归一化维度为0
- epsilon=0：防除零参数为0
- epsilon<0：防除零参数为负数

**数值溢出场景**：
- 输入值过大：导致中间计算溢出
- 输入值过小：与epsilon接近导致精度问题

### 2.3 数据类型组合分析

#### 2.3.1 Phase 1 支持的数据类型

| 组合编号 | x.dtype | weight.dtype | y.dtype | 推导关系 |
|---------|---------|--------------|---------|---------|
| 1 | FLOAT16 | FLOAT16 | FLOAT16 | 同类型 |
| 2 | FLOAT | FLOAT | FLOAT | 同类型 |

#### 2.3.2 Phase 2 支持的数据类型（扩展）

| 组合编号 | x.dtype | weight.dtype | y.dtype | 推导关系 |
|---------|---------|--------------|---------|---------|
| 3 | BFLOAT16 | BFLOAT16 | BFLOAT16 | 同类型（仅A2+芯片） |

#### 2.3.3 不支持的数据类型组合（L2异常用例）

- INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64
- FLOAT16 + FLOAT（混合类型）
- FLOAT + BFLOAT16（混合类型）

### 2.4 Shape组合分析

#### 2.4.1 维度组合

| 维度 | Shape模板 | 说明 | 应用场景 |
|------|-----------|------|---------|
| 1D | [H] | 单层维度 | 简单场景 |
| 2D | [B, H] | 两层维度 | 批处理场景 |
| 3D | [B, S, H] | 三层维度 | LLM典型场景 |
| 4D | [B, S, N, H] | 四层维度 | 多头注意力 |

#### 2.4.2 H维度取值范围

| 类别 | H值范围 | 测试目的 |
|------|---------|---------|
| 最小值 | 1, 2, 4, 8 | 边界值测试 |
| 小值 | 16, 32, 64 | 小shape性能 |
| 典型值 | 512, 768, 1024, 2048, 4096, 5120 | LLM典型shape |
| 大值 | 8192, 16384, 32768, 65536 | 大shape性能 |
| 质数 | 7, 13, 31, 97, 1021 | 非对齐测试 |

#### 2.4.3 B/S维度取值范围

| 参数 | 取值范围 | 说明 |
|------|---------|------|
| B (Batch) | 1, 2, 4, 8, 16, 32, 64, 128 | 批处理维度 |
| S (Sequence) | 1, 16, 32, 64, 128, 256, 512, 1024, 2048 | 序列长度 |

---

## 3. 测试用例规划

### 3.1 L0级别测试用例（核心功能，ST，≤50用例）

**目标**：验证算子基本功能，覆盖所有参数和核心数据类型

**设计原则**：
- 每种数据类型至少1个用例
- 覆盖主要shape组合
- 参数默认值和典型值

| 用例编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| OP-MyRmsNorm-L0-function-001 | 功能 | FP16基础功能 | x:[2,1024], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-002 | 功能 | FP32基础功能 | x:[2,1024], dtype=FP32, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-003 | 功能 | 1D shape | x:[1024], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-004 | 功能 | 3D shape（LLM场景） | x:[2,512,1024], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-005 | 功能 | 4D shape | x:[1,4,8,512], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-006 | 功能 | epsilon=1e-5 | x:[2,1024], dtype=FP16, epsilon=1e-5 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-007 | 功能 | epsilon=1e-12 | x:[2,1024], dtype=FP16, epsilon=1e-12 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-008 | 功能 | 大H值 | x:[1,8192], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-009 | 功能 | 小H值 | x:[1,16], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |
| OP-MyRmsNorm-L0-function-010 | 功能 | 大batch | x:[128,1024], dtype=FP16, epsilon=1e-6 | PASS，精度达标 |

**数据类型覆盖**：
- FP16: 7个用例
- FP32: 1个用例
- 总计: 10个用例（示例，实际≤50）

**Shape覆盖**：
- 1D: 1个用例
- 2D: 5个用例
- 3D: 1个用例
- 4D: 1个用例
- 不同H值: 8个用例

### 3.2 L1级别测试用例（完整功能/精度/性能，ST，500~700用例）

**目标**：BC组合测试，覆盖正常场景、典型边界、DFX测试

**设计原则**：
- BC组合：边界值 + 等价类
- Shape泛化：随机生成，确保唯一性
- 数据类型组合全覆盖
- 精度测试：不同数值范围
- 性能测试：不同shape规模

#### 3.2.1 功能测试用例（约200个）

**Shape组合测试**：
- 维度组合：1D, 2D, 3D, 4D 各50个用例
- H维度：覆盖1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 2048, 4096, 5120, 8192, 16384, 32768, 65536
- B维度：覆盖1, 2, 4, 8, 16, 32, 64, 128
- S维度：覆盖1, 16, 32, 64, 128, 256, 512, 1024, 2048

**数据类型组合测试**：
- FP16: 100个用例
- FP32: 100个用例
- BF16（Phase 2）: 50个用例

**参数组合测试**：
- epsilon: 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2

#### 3.2.2 精度测试用例（约300个）

**数值范围测试**：
- 正常范围：[-10, 10] - 100个用例
- 边界范围：[-100, 100] - 50个用例
- 小值范围：[-0.1, 0.1] - 50个用例
- 精度临界点：接近FP16/BF16精度极限 - 50个用例

**特殊值测试**：
- 全0输入：10个用例
- 全1输入：10个用例
- 对称输入：10个用例
- 随机分布：50个用例

**数据类型精度测试**：
- FP16精度：100个用例
- FP32精度：100个用例
- BF16精度：50个用例

#### 3.2.3 性能测试用例（约100个）

**大shape性能**：
- H=4096, B=1~128 - 20个用例
- H=8192, B=1~64 - 20个用例
- H=16384, B=1~32 - 20个用例

**多核并行性能**：
- B*S维度较大：20个用例
- H维度切分：20个用例

#### 3.2.4 DFX测试用例（约100个）

**边界值测试**：
- H=1, 2, 4, 8, 16, 32, 64 - 20个用例
- 质数shape：H=7, 13, 31, 97, 1021 - 10个用例
- 非对齐shape：H=33, 65, 129 - 10个用例

**可靠性测试**：
- 连续运行稳定性：10个用例
- 大batch稳定性：10个用例

**典型场景测试**：
- LLM典型shape：H=4096, 5120 - 20个用例
- Transformer典型shape：H=768, 1024 - 20个用例

### 3.3 L2级别测试用例（异常场景，UT，≤50用例）

**目标**：异常场景拦截，参数校验，边界条件异常

**设计原则**：
- 参数校验：dtype、shape、范围
- 依赖约束：参数间关系
- 边界异常：参数边界值附近的异常

#### 3.3.1 参数校验异常（约30个用例）

| 用例编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| OP-MyRmsNorm-L2-exception-001 | 异常 | x为空tensor | x:[], weight:[1024] | FAIL，错误码: ACLNN_ERR_PARAM_NULLPTR |
| OP-MyRmsNorm-L2-exception-002 | 异常 | weight为空tensor | x:[2,1024], weight:[] | FAIL，错误码: ACLNN_ERR_PARAM_NULLPTR |
| OP-MyRmsNorm-L2-exception-003 | 异常 | x维度不匹配 | x:[2,512], weight:[1024] | FAIL，错误码: ACLNN_ERR_PARAM_SHAPE |
| OP-MyRmsNorm-L2-exception-004 | 异常 | x维度超限 | x:[1,1,1,1,1,1,1,1,1], weight:[1] | FAIL，错误码: ACLNN_ERR_PARAM_SHAPE |
| OP-MyRmsNorm-L2-exception-005 | 异常 | x不支持INT8类型 | x:[2,1024], dtype=INT8 | FAIL，错误码: ACLNN_ERR_PARAM_DTYPE |
| OP-MyRmsNorm-L2-exception-006 | 异常 | x不支持INT32类型 | x:[2,1024], dtype=INT32 | FAIL，错误码: ACLNN_ERR_PARAM_DTYPE |
| OP-MyRmsNorm-L2-exception-007 | 异常 | x和weight类型不一致 | x:[2,1024], dtype=FP16, weight:FP32 | FAIL，错误码: ACLNN_ERR_PARAM_DTYPE |
| OP-MyRmsNorm-L2-exception-008 | 异常 | y和x类型不一致 | x:[2,1024], dtype=FP16, y:FP32 | FAIL，错误码: ACLNN_ERR_PARAM_DTYPE |

#### 3.3.2 边界条件异常（约10个用例）

| 用例编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| OP-MyRmsNorm-L2-exception-009 | 异常 | H=0 | x:[2,0], weight:[0] | FAIL，错误码: ACLNN_ERR_PARAM_SHAPE |
| OP-MyRmsNorm-L2-exception-010 | 异常 | epsilon=0 | x:[2,1024], epsilon=0 | FAIL，错误码: ACLNN_ERR_PARAM_VALUE |
| OP-MyRmsNorm-L2-exception-011 | 异常 | epsilon<0 | x:[2,1024], epsilon=-1e-6 | FAIL，错误码: ACLNN_ERR_PARAM_VALUE |
| OP-MyRmsNorm-L2-exception-012 | 异常 | x包含NaN | x:[2,1024], 包含NaN值 | FAIL，错误码: ACLNN_ERR_PARAM_VALUE |
| OP-MyRmsNorm-L2-exception-013 | 异常 | x包含Inf | x:[2,1024], 包含Inf值 | FAIL，错误码: ACLNN_ERR_PARAM_VALUE |

#### 3.3.3 数值溢出场景（约10个用例）

| 用例编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| OP-MyRmsNorm-L2-exception-014 | 异常 | x值过大导致溢出 | x:[2,1024], x值接近FP16最大值 | 可能FAIL或返回异常值 |
| OP-MyRmsNorm-L2-exception-015 | 异常 | x值过小与epsilon接近 | x:[2,1024], x值极小 | 可能精度不达标 |

**总计**：约30个异常用例（实际≤50）

---

## 4. 精度标准定义

### 4.1 精度阈值

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| FLOAT16 | 0.001 | 0.001 | 双千分之一标准 |
| FLOAT | 0.0001 | 0.0001 | 双万分之一标准 |
| BFLOAT16 | 0.004 | 0.004 | Phase 2 支持 |

### 4.2 精度验证方法

**标杆实现**：
- PyTorch CPU实现作为标杆
- 计算公式：`y = x * rsqrt(mean(x^2, axis=-1, keepdims=True) + epsilon) * weight`

**比对指标**：
1. **最大绝对误差**：`max(|y_npu - y_ref|)`
2. **最大相对误差**：`max(|y_npu - y_ref| / |y_ref|)`
3. **误差比例**：`count(|y_npu - y_ref| > threshold) / total_elements`

**验收标准**：
- 最大绝对误差 < diff_thd
- 最大相对误差 < pct_thd
- 误差比例 < 0.01（1%以内元素允许超标）

### 4.3 精度测试数据生成

**数据生成方法**：
- **正常范围**：均匀分布 [-10, 10]
- **边界范围**：均匀分布 [-100, 100]
- **小值范围**：均匀分布 [-0.1, 0.1]
- **特殊值**：全0、全1、对称值
- **随机分布**：高斯分布 N(0, 1)

**weight生成方法**：
- 均匀分布 [-1, 1] 或 [0, 1]
- 高斯分布 N(0, 1)

**epsilon取值**：
- 默认值：1e-6
- 典型值：1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2

---

## 5. Phase对应测试场景

### 5.1 Phase 1: 基础功能验证

**开发目标**：FP16/FP32输入输出，小shape（H<=32K）

**测试重点**：
- L0用例：10个核心功能用例
- L1用例：300个功能+精度用例
- L2用例：30个异常用例

**测试范围**：
- 数据类型：FP16, FP32
- Shape范围：
  - H: 1 ~ 32768
  - B: 1 ~ 128
  - S: 1 ~ 2048
  - 维度：1D, 2D, 3D, 4D

**验收标准**：
- 所有L0用例通过
- L1用例通过率 ≥ 99%
- 精度达标：FP16双千分之一，FP32双万分之一

### 5.2 Phase 2: 完善功能验证

**开发目标**：BF16支持，大shape H轴切分

**新增测试**：
- BF16数据类型：50个L1用例
- 大shape场景：H > 32768
- H轴切分测试：验证切分逻辑正确性

**测试范围**：
- 数据类型：FP16, FP32, BF16
- Shape范围：
  - H: 1 ~ 65536
  - 大H值切分场景

**验收标准**：
- BF16精度达标：双万分之四
- 大shape功能正确
- H轴切分精度无损

### 5.3 Phase 3: 性能优化验证

**开发目标**：多核并行、双缓冲、流水线优化

**新增测试**：
- 多核性能测试：50个L1性能用例
- 双缓冲功能测试：验证优化正确性
- 性能对比：与Phase 2性能对比

**测试范围**：
- 性能场景：大batch、大H值
- 性能指标：
  - 相比A100/H800: 平均≥1.2x, 单case底线≥0.8x
  - 无竞品: 单case≥910B

**验收标准**：
- 性能达标
- 精度无损
- 功能稳定

---

## 6. Golden数据生成方法

### 6.1 PyTorch标杆实现

```python
import torch
import numpy as np

def my_rms_norm_golden(x, weight, epsilon=1e-6):
    """
    MyRmsNorm标杆实现
    
    Args:
        x: torch.Tensor, shape [*, H]
        weight: torch.Tensor, shape [H]
        epsilon: float, 防除零参数
    
    Returns:
        y: torch.Tensor, shape [*, H]
    """
    # 计算均方值
    variance = x.pow(2).mean(-1, keepdim=True)
    # 计算RMS的倒数
    inv_rms = torch.rsqrt(variance + epsilon)
    # 归一化并缩放
    y = x * inv_rms * weight
    return y

def generate_test_data(shape, dtype, epsilon=1e-6, value_range=(-1, 1)):
    """
    生成测试数据
    
    Args:
        shape: list, 输入shape
        dtype: torch.dtype, 数据类型
        epsilon: float, epsilon参数
        value_range: tuple, 数值范围
    
    Returns:
        x: torch.Tensor
        weight: torch.Tensor
        y: torch.Tensor
        epsilon: float
    """
    H = shape[-1]
    
    # 生成输入数据
    x = torch.empty(shape, dtype=dtype).uniform_(*value_range)
    weight = torch.empty([H], dtype=dtype).uniform_(*value_range)
    
    # 计算golden输出
    y = my_rms_norm_golden(x.float(), weight.float(), epsilon).to(dtype)
    
    return x, weight, y, epsilon
```

### 6.2 测试数据存储格式

**CSV格式**（L0/L1/L2通用）：
```csv
case_name,input_shape_x,input_dtype_x,input_shape_weight,input_dtype_weight,epsilon,output_shape_y,output_dtype_y,expected_result
OP-MyRmsNorm-L0-function-001,"[2,1024]",FLOAT16,"[1024]",FLOAT16,1e-6,"[2,1024]",FLOAT16,PASS
```

**Binary格式**（ST测试使用）：
- 输入数据：x.bin, weight.bin, epsilon.txt
- 输出数据：y.bin
- 元数据：meta.json

---

## 7. 测试执行策略

### 7.1 ST测试执行流程（ascendc-operator-test-engineer）

**执行步骤**：
1. 读取L0/L1测试用例表
2. 生成golden数据（PyTorch CPU）
3. 在NPU/仿真环境执行算子
4. 比对NPU输出与golden数据
5. 生成测试报告

**测试环境**：
- 真实NPU：ascend910
- 仿真环境：cannsim

**并行执行**：
- 多case并行执行（10~20个case）
- 结果汇总和统计

### 7.2 UT测试执行流程（ascendc-ut-generator）

**执行步骤**：
1. 读取L2测试用例表
2. 生成UT测试代码
3. 编译UT测试
4. 在Host侧执行测试
5. 验证错误码和异常信息

**测试环境**：
- Host环境（无需NPU）
- 编译工具链

**覆盖率要求**：
- Host代码覆盖率 ≥ 80%
- 分支覆盖率 ≥ 70%

---

## 8. 测试报告

### 8.1 ST测试报告

**报告内容**：
- 测试用例总数
- 通过率统计
- 失败用例详情
- 精度统计（最大误差、平均误差）
- 性能统计（平均耗时、吞吐量）

**报告格式**：
- HTML报告：可视化展示
- JSON报告：机器可读
- CSV报告：详细数据

### 8.2 UT测试报告

**报告内容**：
- 测试用例总数
- 通过率统计
- 覆盖率统计
- 失败用例详情

**报告格式**：
- XML报告：Jenkins集成
- HTML报告：可视化展示

---

## 9. 风险与应对

### 9.1 测试风险

| 风险 | 级别 | 影响 | 应对措施 |
|------|------|------|---------|
| 精度不达标 | 高 | 功能不可用 | 中间计算使用FP32，优化数值精度 |
| 大shape性能差 | 中 | 性能不达标 | Phase 3实现H轴切分和多核并行 |
| BF16精度问题 | 中 | Phase 2延期 | 优化BF16计算路径 |
| 异常场景遗漏 | 低 | 稳定性问题 | 完善L2异常用例覆盖 |

### 9.2 测试资源需求

| 资源 | 需求 | 说明 |
|------|------|------|
| NPU设备 | ascend910 | ST测试必需 |
| CPU资源 | 多核CPU | Golden数据生成 |
| 存储空间 | ~100GB | 测试数据和结果存储 |
| 测试时间 | Phase 1: 2~3天<br>Phase 2: 1~2天<br>Phase 3: 2~3天 | 完整测试周期 |

---

## 10. 附录

### 10.1 测试用例详细清单

**L0用例**（示例，实际≤50）：
- 详见 `cannbot_generated/MyRmsNorm-testcase-L0.csv`

**L1用例**（示例，实际500~700）：
- 详见 `cannbot_generated/MyRmsNorm-testcase-L1.csv`

**L2用例**（示例，实际≤50）：
- 详见 `cannbot_generated/MyRmsNorm-testcase-L2.csv`

### 10.2 测试数据生成脚本

**Golden生成脚本**：
- 详见 `cannbot_generated/generate_my_rms_norm_golden.py`

**测试数据生成脚本**：
- 详见 `cannbot_generated/generate_my_rms_norm_testdata.py`

### 10.3 参考资料

- [MyRmsNorm需求分析文档](MyRmsNorm_REQUIREMENT_ANALYSIS_TMP.md)
- [MyRmsNorm详细设计文档](MyRmsNorm_DETAILED_DESIGN_TMP.md)
- [Ascend C算子测试架构师技能](../.opencode/skills/ascendc-operator-test-architect/SKILL.md)
- [算子验收标准](../.opencode/skills/ascendc-operator-test-architect/references/acceptance-standards.md)
- [用例级别标准](../.opencode/skills/ascendc-operator-test-architect/references/test-levels.md)

---

## 11. 交付物清单

| 交付物 | 路径 | 说明 | 负责技能 |
|--------|------|------|---------|
| **TEST_DESIGN.md** | `cannbot_generated/MyRmsNorm_TEST_DESIGN_TMP.md` | 测试设计文档 | ascendc-operator-test-architect |
| **测试点分析表** | `cannbot_generated/MyRmsNorm-testpoint-analyze-{timestamp}.xlsx` | 详细测试点分析 | ascendc-operator-test-architect |
| **L0/L1测试用例表** | `cannbot_generated/MyRmsNorm-testcase-L0L1-{timestamp}.csv` | 正常场景用例（供ST） | ascendc-operator-test-architect |
| **L2测试用例表** | `cannbot_generated/MyRmsNorm-testcase-L2-{timestamp}.csv` | 异常场景用例（供UT） | ascendc-operator-test-architect |
| **ST测试代码** | `ops-math_8504/norm/MyRmsNorm/tests/st/` | ST测试实现 | ascendc-operator-test-engineer |
| **UT测试代码** | `ops-math_8504/norm/MyRmsNorm/tests/ut/` | UT测试实现 | ascendc-ut-generator |
| **Golden生成脚本** | `cannbot_generated/generate_my_rms_norm_golden.py` | PyTorch标杆实现 | ascendc-operator-test-engineer |

---

**文档版本**: v1.0  
**最后更新**: 2026-02-26  
**审核状态**: 待审核  
**下一步**: ascendc-operator-test-engineer 基于 L0/L1 用例开发 ST 测试，ascendc-ut-generator 基于 L2 用例开发 UT 测试
