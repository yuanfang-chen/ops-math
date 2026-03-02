# MyApplyAdamW Phase 3 ST 测试说明

## 概述

本目录包含 MyApplyAdamW 算子 Phase 3 的系统测试 (System Test, ST) 代码，重点在于**性能回归测试**和**精度回归测试**，确保算子在优化后仍能保持正确的功能和可接受的性能。

## 测试覆盖范围

### 1. 性能回归测试 (Performance Regression Tests)

验证优化后的算子性能是否满足要求，主要测试内容包括：

- **大规模数据处理**：测试1M到16M元素的不同数据规模
- **不同形状数据**：多种矩阵形状以验证内存访问优化效果
- **数据类型性能**：测试fp16、fp32、bf16不同类型下的性能表现
- **参数敏感度**：测试不同AdamW参数对性能的影响

### 2. 精度回归测试 (Precision Regression Tests)

验证优化后算子的精度与基准(CPU/黄金标准)保持一致：

- **多数据类型精度验证**：涵盖fp16、fp32、bf16数据类型
- **大尺寸张量精度测试**：确保大数据量下仍保持精度标准
- **边界条件精度**：测试特殊数值条件下精度保持情况

### 3. 内存带宽敏感度测试 (Memory Bandwidth Sensitivity Tests)

评估算子在不同内存访问模式下的性能：

- **不同数据布局**：测试不同矩阵形状对内存带宽的利用
- **带宽利用率**：衡量理论带宽和实际使用带宽之间的差距
- **访存效率优化验证**：验证流水线和双缓冲优化效果

## 测试执行文件

| 文件 | 功能描述 |
|------|---------|
| `test_my_apply_adam_w_phase3.py` | Phase 3 的核心测试用例 |
| `phase3_runner.py` | Phase 3 测试执行器，支持多项测试 |
| `performance_benchmark.py` | 详细的性能基准测试工具 |
| `test_st_integration.py` | 完整的集成测试程序 |
| `golden_generator.py` | 生成CPU侧Golden数据 |
| `comparator.py` | NPU输出与CPU Golden的精度比较器 |

## 测试通过标准

### 精度标准
- **fp32**: diff_thd ≤ 0.0001, pct_thd ≤ 0.0001 (万分之一)
- **fp16**: diff_thd ≤ 0.001, pct_thd ≤ 0.001 (千分之一)  
- **bf16**: diff_thd ≤ 0.004, pct_thd ≤ 0.004 (千分之四)

### 性能标准
- **吞吐量**: 平均吞吐量应 ≥ 0.1 GB/s
- **处理时间**: 不同规模数据的处理时间应在可接受范围内提升
- **资源利用率**: 验证优化后的AI Core利用率和内存带宽利用率达标

## 执行方式

### 运行所有 Phase 3 测试
```bash
cd ops-math/math/MyApplyAdamW/tests/st
python test_st_integration.py
```

### 运行性能基准测试
```bash
python performance_benchmark.py
```

### 使用 Phase 3 专用执行器
```bash
python phase3_runner.py --run-all
```

### 运行特定测试类别
```bash
# 仅运行性能回归测试
python phase3_runner.py --run-performance

# 仅运行精度回归测试  
python phase3_runner.py --run-precision

# 运行内存带宽测试
python phase3_runner.py --run-memory-bw
```

## 输出报告

测试完成后，会自动输出以下格式的报告：
1. 控制台实时报告（包含通过/失败状态）
2. JSON格式的详细报告（包含各项指标）- `phase3_integration_report.json`

报告内容包括：
- 各测试模块的通过状态
- 性能指标汇总
- 精度指标汇总
- 内存利用效率统计
- 综合评价结果

## 重点验证项

1. **Kernel计算正确性**：所有AdamW核心计算在NPU端正确执行
2. **端到端精度验证**：与CPU/Golden参考的误差不超过阈值  
3. **性能提升验证**：相比较之前的版本有显著改进
4. **资源利用率验证**：内存带宽和计算资源合理使用
5. **稳定性测试**：多次运行下结果一致性

## 与UT的区别

- **UT (Unit Test)**: 负责异常场景拦截、Host代码逻辑验证(如tiling, infershape)
- **ST (System Test)**: 负责端到端验证、Kernel正确性验证、精度验证和性能验证

Phase 3的ST测试重点关注优化后的端到端性能表现和精度保持。

## NPU环境要求

- 需要在具备NPU环境机器上进行测试
- 算子包需正确安装，能够正常使用acl.nn接口
- CANN环境需要完整配置