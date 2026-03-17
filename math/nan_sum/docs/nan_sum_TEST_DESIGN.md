# NanSum 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-17 | [gitId] |

---

## 1. 概述

### 1.1 基本信息

| 项目 | 说明 |
|-----|------|
| 算子名称 | nan_sum |
| 算子类别 | Reduction 归约类 |
| 目标芯片 | Ascend910B (arch32) |
| 测试框架 | ACLNN ST 测试框架 |

### 1.2 测试目标

- **功能完整性**：验证 NaN 替换为 0 的逻辑、多轴归约、keepdim 参数
- **精度验证**：验证 fp16 和 fp32 的精度标准
- **边界覆盖**：验证空 tensor、全 NaN、部分 NaN、0 元素输入等场景
- **性能验证**：验证 AI Core 利用率和带宽利用率

---

## 2. 测试因子分析

### 2.1 参数定义

| 参数名 | 类型 | 必需 | 说明 |
|-------|------|------|------|
| input | aclTensor | 是 | 输入张量，支持 float16、float32 |
| output | aclTensor | 是 | 输出张量 |
| dim | int64_t* | 是 | 归约轴数组 |
| dimSize | int64_t | 是 | 归约轴数量 |
| keepDim | bool | 是 | 是否保留被缩减的维度 |

### 2.2 测试因子

| 因子 | 说明 | 取值 |
|-----|------|------|
| input.dtype | 输入数据类型 | float16, float32 |
| input.shape | 输入形状 | 0D ~ 8D |
| input.value_range | 输入取值范围 | 正常值、特殊值（inf, -inf, nan, 0） |
| output.dtype | 输出数据类型 | float16, float32 |
| output.shape | 输出形状 | 由 input.shape、dim、keepDim 决定 |
| dim.value | 归约轴值 | 正值、负值、0 多值 |
| dimSize.value | 归约轴数量 | 0 ~ 8 |
| keepDim.value | 是否保留维度 | 0 (false), 1 (true) |

### 2.3 参数约束关系

| 约束ID | 类型 | 说明 |
|-------|------|------|
| TYPE-001 | calculate | output.dtype = input.dtype |
| SHAPE-001 | calculate | output.shape 由 input.shape、dim、keepDim 计算 |
| CONSTRAINT-001 | calculate | dimSize = len(dim) |

---

## 3. 测试用例设计

### 3.1 用例分级

| 级别 | 目标 | 用例数 | 覆盖度 |
|-----|------|-------|--------|
| L0 | 单因子覆盖 | 24 | 100% |
| L1 | 两两组合覆盖 | 500 | 95% |

### 3.2 L0 用例特点

- 覆盖所有单个因子值
- 重点关注边界情况：
  - 空 tensor（shape 为 0）
  - 全 NaN 输入
`  - 部分 NaN 输入
  - 0 元素输入
  - 特殊值（inf, -inf, nan）
  - 多维度输入（0D ~ 8D）
  - keepDim 参数（true/false）
  - 多轴归约

### 3.3 L1 用例特点

- 覆盖所有因子值的两两组合
- 重点关注参数组合：
  - dtype × shape 组合
  - dtype × value_range 组合
  - shape × dim 组合
  - dim × keepDim 组合

---

## 4. 测试场景设计

### 4.1 正常场景

| 场景ID | 场景描述 | 测试要点 |
|-------|---------|---------|
| S001 | 基础归约功能 | 验证基本的归约求和功能 |
| S002 | 多轴归约 | 验证同时对多个轴进行归约 |
| S003 | keepDim=true | 验证保留被缩减的维度 |
| S004 | keepDim=false | 验证不保留被缩减的维度 |
| S005 | 负轴索引 | 验证负轴索引的正确性 |

### 4.2 NaN 处理场景

| 场景ID | 场景描述 | 测试要点 |
|-------|---------|---------|
| S101 | 全 NaN 输入 | 验证所有 NaN 被替换为 0，输出为 0 |
| S102 | 部分 NaN 输入 | 验证仅 NaN 被替换为 0，其他元素正常累加 |
| S103 | 单个 NaN | 验证单个 NaN 被正确替换 |
| S104 | NaN + 特殊值 | 验证 NaN 与 inf/-inf 混合时的处理 |

### 4.3 边界场景

| 场景ID | 场景描述 | 测试要点 |
|-------|---------|---------|
| S201 | 空 tensor | 验证输入元素数量为 0 时输出为 0 |
| S202 | 0 元素输入 | 验证所有元素为 0 时输出为 0 |
| S203 | 单元素 tensor | 验证单元素 tensor 的归约 |
| S204 | 大 shape tensor | 验证大 shape 的性能和正确性 |
| S205 | 最大维度 tensor | 验证 8D tensor 的处理 |

### 4.4 精度场景

| 场景ID | 场景描述 | 测试要点 |
|-------|---------|---------|
| S301 | FP16 精度 | 验证 FP16 精度标准（双千分之一） |
| S302 | FP32 精度 | 验证 FP32 精度标准（双万分之一） |
| S303 | FP16 累加精度 | 验证 FP16 累加时的精度损失 |
| S304 | 数值稳定性 | 验证大数小数累加时的数值稳定性 |

### 4.5 性能场景

| 场景ID | 场景描述 | 测试要点 |
|-------|---------|---------|
| S401 | AI Core 利用率 | 验证 AI Core 利用率 > 70% |
| S402 | 带宽利用率 | 验证带宽利用率 > 60% |
| S403 | 延迟测试 | 验证典型 shape 的延迟 < 1000 us |

---

## 5. 精度验收标准

### 5.1 精度要求

| 数据类型 | 精度标准 | 说明 |
|---------|---------|------|
| fp16 | 双千分之一 | `rtol=0.001, atol=0.001` |
| fp32 | 双万分之一 | `rtol=0.0001, atol=0.0001` |

### 5.2 Golden 计算

使用 CPU 实现 Golden 计算：

```python
import numpy as np

def nansum_golden(input_data, dim=None, keepdim=False):
    # 步骤1：NaN 替换
    input_data = np.where(np.isnan(input_data), 0, input_data)
    
    # 步骤2：ReduceSum
    if dim is None:
        output = np.sum(input_data)
    else:
        output = np.sum(input_data, axis=dim, keepdims=keepdim)
    
    return output
```

### 5.3 精度比对

```python
def compare_precision(output, golden, dtype):
    if dtype == 'fp16':
        rtol, atol = 0.001, 0.001
    else:  # fp32
        rtol, atol = 0.0001, 0.0001
    
    return np.allclose(output, golden, rtol=rtol, atol=atol)
```

---

## 6. 性能验收标准

### 6.1 性能指标

| 指标 | 目标值 | 测试方法 |
|-----|-------|---------|
| AI Core 利用率 | > 70% | msprof 工具分析 |
| 带宽利用率 | > 60% | msprof 工具分析 |
| 延迟 | < 1000 us | 典型 shape: [1024, 1024] |
| 性能提升 | > 5x | 对标 PyTorch CPU 实现 |

### 6.2 性能测试方法

使用 msprof 工具进行性能分析：

```bash
# 设置环境变量
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0

# 运行性能测试
msprof --application="python test_performance.py" --output="perf_output"

# 分析结果
msprof --analysis=perf_output
```

---

## 7. 测试用例覆盖度

### 7.1 L0 覆盖度报告

```
总因子数: 18
因子值总数: 70
覆盖因子值: 70 (100%)
用例数: 24
```

### 7.2 L1 覆盖度报告

```
总因子数: 18
两两组合数: 40
覆盖组合数: 38 (95%)
用例数: 500
```

---

## 8. 测试执行计划

### 8.1 测试环境

| 组件 | 版本 |
|-----|------|
| CANN Toolkit | 8.5.0 |
| Ascend910B | arch32 |
| Python | 3.8+ |
| NumPy | 1.19+ |

### 8.2 测试步骤

1. **环境准备**
   - 安装 CANN Toolkit
   - 配置环境变量
   - 安装自定义算子包

2. **Mock 模式测试**
   - 编译 Mock 模式测试
   - 运行 CPU Golden 自测
   - 验证测试用例完整性

3. **Real 模式测试**
   - 编译 Real 模式测试
   - 在真实 NPU 上运行测试
   - 验证精度和性能

4. **结果分析**
   - 生成测试报告
   - 分析失败用例
   - 输出验收报告

---

## 9. 风险评估

| 风险项 | 风险等级 | 影响 | 应对措施 |
|-------|---------|------|---------|
| NaN 检测性能 | 中 | NaN 检测可能成为性能瓶颈 | 使用向量化操作，减少逐元素判断 |
| FP16 精度损失 | 中 | FP16 累加可能溢出 | 使用 FP32 中间计算 |
| 多核负载不均 | 低 | 尾核处理数据少 | 使用 tilesPerCore 均衡分配 |
| UB 容量不足 | 低 | 大 shape 可能超出 UB | 使用分载模式 |

---

## 10. 附录

### 10.1 测试用例文件

| 文件 | 说明 |
|-----|------|
| `L0_test_cases.csv` | L0 用例（24 条） |
| `L1_test_cases.csv` | L1 用例（500 条） |
| `L0_coverage_report.yaml` | L0 覆盖度报告 |
| `L1_coverage_report.yaml` | L1 覆盖度报告 |

### 10.2 参考资料

| 资源 | 路径 |
|-----|------|
| 需求分析文档 | `ops-math/math/nan_sum/docs/REQUIREMENT_ANALYSIS.md` |
| 详细设计文档 | `ops-math/math/nan_sum/docs/DETAILED_DESIGN.md` |
| Reduction 算子设计指南 | `.opencode/skills/ascendc-operator-kernel-design/references/reduction/` |
