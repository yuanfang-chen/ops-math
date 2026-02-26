# RmsNorm 算子测试设计

## 1. 测试概述

### 1.1 测试目标
- 验证RmsNorm算子功能正确性
- 确保精度满足要求
- 验证性能达标
- 覆盖各种边界和异常场景

### 1.2 测试范围
- 功能测试：正向功能验证
- 精度测试：与参考实现对齐
- 性能测试：性能指标验证
- 稳定性测试：压力和长时间运行
- 兼容性测试：多平台、多数据类型

### 1.3 测试策略
- **分层测试**: UT → ST → IT
- **自动化测试**: CI/CD集成
- **回归测试**: 版本发布前全量测试

## 2. 测试环境

### 2.1 硬件环境

| 环境 | 规格 | 用途 |
|-----|------|------|
| Ascend 910B | A3服务器 | 主要测试环境 |
| Ascend 910B | A2服务器 | 兼容性测试 |
| Simulator | CANN Simulator | 无硬件验证 |

### 2.2 软件环境

| 软件 | 版本 | 说明 |
|-----|------|------|
| CANN | 8.5.0 | 软件栈版本 |
| GCC | 7.3+ | 编译器 |
| CMake | 3.16+ | 构建工具 |
| pytest | - | 测试框架 |

## 3. 功能测试

### 3.1 基础功能测试

#### 3.1.1 正向功能测试

| 用例ID | 用例名称 | 输入Shape | 数据类型 | epsilon | normalized_shape | 验证点 |
|--------|---------|----------|---------|---------|-----------------|--------|
| FT-001 | 基础FP32 | [2, 1024] | FLOAT32 | 1e-6 | [1024] | 基本功能 |
| FT-002 | 基础FP16 | [2, 1024] | FLOAT16 | 1e-6 | [1024] | FP16支持 |
| FT-003 | 基础BF16 | [2, 1024] | BFLOAT16 | 1e-6 | [1024] | BF16支持 |
| FT-004 | 小batch | [1, 512] | FLOAT32 | 1e-6 | [512] | batch=1 |
| FT-005 | 大batch | [128, 1024] | FLOAT32 | 1e-6 | [1024] | 大batch处理 |
| FT-006 | 3D输入 | [2, 64, 1024] | FLOAT32 | 1e-6 | [1024] | 多维输入 |
| FT-007 | 4D输入 | [2, 16, 64, 1024] | FLOAT32 | 1e-6 | [1024] | 4D输入 |
| FT-008 | 自定义epsilon | [2, 1024] | FLOAT32 | 1e-5 | [1024] | 不同epsilon |

#### 3.1.2 典型场景测试

| 用例ID | 用例名称 | 场景描述 | 输入Shape | 验证点 |
|--------|---------|---------|----------|--------|
| FT-101 | LLaMA推理 | LLaMA-7B归一化 | [1, 4096] | 大hidden_size |
| FT-102 | Qwen推理 | Qwen归一化 | [1, 8192] | 超大hidden_size |
| FT-103 | 批量推理 | 批量LLM推理 | [32, 4096] | 批处理 |
| FT-104 | 长序列 | 长上下文处理 | [1, 8192, 4096] | 超长序列 |

### 3.2 边界值测试

#### 3.2.1 Shape边界

| 用例ID | 用例名称 | 输入Shape | normalized_shape | 验证点 |
|--------|---------|----------|-----------------|--------|
| BV-001 | 最小norm_size | [1, 1] | [1] | 最小维度 |
| BV-002 | 小norm_size | [1, 16] | [16] | 小维度 |
| BV-003 | 最大norm_size(单次UB) | [1, 65535] | [65535] | UB极限 |
| BV-004 | 超大norm_size(需切分) | [1, 131072] | [131072] | 列切分 |
| BV-005 | 1D输入 | [1024] | [1024] | 最小维度 |
| BV-006 | 8D输入 | [2,2,2,2,2,2,2,1024] | [1024] | 最大维度 |

#### 3.2.2 数值边界

| 用例ID | 用例名称 | 输入值 | 验证点 |
|--------|---------|-------|--------|
| BV-101 | 零输入 | x = 0 | 输出为0 |
| BV-102 | 极小值 | x = 1e-10 | 精度保持 |
| BV-103 | 极大值 | x = 1e10 | 数值稳定 |
| BV-104 | 负值 | x = -100 | 负值处理 |
| BV-105 | epsilon边界 | epsilon = 1e-12 | 最小epsilon |
| BV-106 | epsilon边界 | epsilon = 1e-3 | 最大epsilon |

### 3.3 特殊值测试

| 用例ID | 用例名称 | 特殊值 | 预期输出 | 验证点 |
|--------|---------|-------|---------|--------|
| SV-001 | 输入包含NaN | x[i] = NaN | y[i] = NaN | NaN传播 |
| SV-002 | 输入包含+Inf | x[i] = +Inf | y[i] = NaN或Inf | Inf处理 |
| SV-003 | 输入包含-Inf | x[i] = -Inf | y[i] = NaN或Inf | Inf处理 |
| SV-004 | gamma包含NaN | gamma[i] = NaN | y[i] = NaN | gamma NaN传播 |
| SV-005 | gamma为0 | gamma[i] = 0 | y[i] = 0 | gamma=0处理 |

## 4. 异常测试

### 4.1 参数异常

| 用例ID | 用例名称 | 异常场景 | 预期结果 |
|--------|---------|---------|---------|
| EX-001 | epsilon为0 | epsilon=0 | 返回错误码 |
| EX-002 | epsilon为负 | epsilon=-1e-6 | 返回错误码 |
| EX-003 | epsilon为NaN | epsilon=NaN | 返回错误码 |
| EX-004 | gamma shape不匹配 | gamma.size ≠ norm_size | 返回错误码 |
| EX-005 | normalized_shape为空 | normalized_shape=[] | 返回错误码 |
| EX-006 | normalized_shape过大 | norm_size > 1e8 | 返回错误码 |

### 4.2 类型异常

| 用例ID | 用例名称 | 异常场景 | 预期结果 |
|--------|---------|---------|---------|
| EX-101 | 不支持的输入类型 | x=INT32 | 返回错误码 |
| EX-102 | 类型不匹配 | x=FP16, gamma=FP32 | 返回错误码 |
| EX-103 | gamma类型错误 | gamma=INT8 | 返回错误码 |

### 4.3 内存异常

| 用例ID | 用例名称 | 异常场景 | 预期结果 |
|--------|---------|---------|---------|
| EX-201 | 空指针 | x=nullptr | 返回错误码 |
| EX-202 | 空指针 | gamma=nullptr | 返回错误码 |
| EX-203 | 空指针 | y=nullptr | 返回错误码 |
| EX-204 | workspace不足 | workspace过小 | 返回错误码 |

### 4.4 Shape异常

| 用例ID | 用例名称 | 异常场景 | 预期结果 |
|--------|---------|---------|---------|
| EX-301 | 输入为空tensor | x.shape=[] | 返回错误码 |
| EX-302 | rank超限 | x.rank=9 | 返回错误码 |
| EX-303 | dimension=0 | x.shape=[2, 0, 1024] | 返回错误码 |
| EX-304 | normalized_shape超出输入范围 | normalized_shape不匹配 | 返回错误码 |

## 5. 精度测试

### 5.1 精度标准

| 数据类型 | 相对误差阈值 | 绝对误差阈值 |
|---------|-------------|-------------|
| FLOAT32 | 1e-5 | 1e-6 |
| FLOAT16 | 1e-3 | 1e-4 |
| BFLOAT16 | 1e-2 | 1e-3 |

### 5.2 精度测试用例

| 用例ID | 用例名称 | 数据类型 | 输入Shape | 验证方法 |
|--------|---------|---------|----------|---------|
| AC-001 | FP32标准精度 | FLOAT32 | [16, 4096] | PyTorch对比 |
| AC-002 | FP16标准精度 | FLOAT16 | [16, 4096] | PyTorch对比 |
| AC-003 | BF16标准精度 | BFLOAT16 | [16, 4096] | PyTorch对比 |
| AC-004 | FP32大范围数值 | FLOAT32 | [16, 4096] | 大范围输入 |
| AC-005 | FP16大范围数值 | FLOAT16 | [16, 4096] | 大范围输入 |
| AC-006 | 小norm_size精度 | FLOAT32 | [16, 64] | 小维度精度 |
| AC-007 | 大norm_size精度 | FLOAT32 | [16, 65536] | 大维度精度 |

### 5.3 参考实现

```python
import torch
import torch_npu  # 如果需要

def rms_norm_reference(x, gamma, epsilon=1e-6):
    """
    PyTorch参考实现
    """
    variance = x.pow(2).mean(-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + epsilon)
    return x_normed * gamma

def compare_results(output_npu, output_ref, dtype):
    """
    精度对比
    """
    if dtype == torch.float32:
        rtol, atol = 1e-5, 1e-6
    elif dtype == torch.float16:
        rtol, atol = 1e-3, 1e-4
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-3
    
    return torch.allclose(output_npu, output_ref, rtol=rtol, atol=atol)
```

## 6. 性能测试

### 6.1 性能指标

| 指标 | 目标值 | 测量方法 |
|-----|-------|---------|
| 延迟 | 参考需求文档 | 多次平均 |
| 带宽利用率 | > 80% | prof工具 |
| AI Core利用率 | > 70% | prof工具 |
| 内存带宽 | > 80%理论带宽 | prof工具 |

### 6.2 性能测试用例

| 用例ID | 用例名称 | 输入Shape | 数据类型 | 验证指标 |
|--------|---------|----------|---------|---------|
| PF-001 | 小Shape性能 | [1, 1024] | FLOAT32 | 延迟 < 0.1ms |
| PF-002 | 中Shape性能 | [16, 4096] | FLOAT32 | 延迟 < 0.5ms |
| PF-003 | 大Shape性能 | [128, 8192] | FLOAT32 | 延迟 < 2ms |
| PF-004 | FP16性能 | [128, 4096] | FLOAT16 | 延迟对比 |
| PF-005 | BF16性能 | [128, 4096] | BFLOAT16 | 延迟对比 |
| PF-006 | 带宽利用率 | [128, 4096] | FLOAT32 | 带宽 > 80% |
| PF-007 | AI Core利用率 | [128, 4096] | FLOAT32 | 利用率 > 70% |
| PF-008 | 多核扩展性 | [1024, 4096] | FLOAT32 | 核数线性扩展 |

### 6.3 性能对比基准

| Shape | 数据类型 | 理论时间(ms) | 目标时间(ms) | 参考实现时间(ms) |
|-------|---------|-------------|-------------|-----------------|
| [1, 1024] | FP32 | 0.01 | < 0.1 | - |
| [16, 4096] | FP32 | 0.1 | < 0.5 | - |
| [128, 4096] | FP32 | 0.8 | < 1.0 | - |
| [1, 65536] | FP32 | 0.2 | < 0.5 | - |

## 7. 稳定性测试

### 7.1 压力测试

| 用例ID | 用例名称 | 测试方法 | 通过标准 |
|--------|---------|---------|---------|
| ST-001 | 长时间运行 | 连续运行24小时 | 无内存泄漏，无crash |
| ST-002 | 大量迭代 | 连续调用100万次 | 无性能下降 |
| ST-003 | 并发调用 | 16线程并发调用 | 无死锁，结果正确 |
| ST-004 | 大batch测试 | batch=1024 | 正常处理 |

### 7.2 内存泄漏测试

```bash
# 使用valgrind检测内存泄漏
valgrind --leak-check=full ./test_rms_norm

# 使用系统监控
while true; do
    ps -o pid,rss,vsz,comm -p <pid>
    sleep 1
done
```

## 8. 兼容性测试

### 8.1 平台兼容性

| 用例ID | 平台 | CANN版本 | 测试内容 |
|--------|-----|---------|---------|
| CP-001 | Ascend 910B (A3) | 8.5.0 | 全量测试 |
| CP-002 | Ascend 910B (A2) | 8.5.0 | 基础测试 |
| CP-003 | Simulator | 8.5.0 | 精度验证 |

### 8.2 数据类型兼容性

| 数据类型 | 测试覆盖 |
|---------|---------|
| FLOAT32 | 全量测试 |
| FLOAT16 | 全量测试 |
| BFLOAT16 | 全量测试 |

## 9. 单元测试 (UT)

### 9.1 UT测试目录结构

```
tests/ut/
├── op_api/
│   └── test_aclnn_rms_norm.cpp      # API层测试
├── op_host/
│   ├── test_rms_norm_infershape.cpp # InferShape测试
│   └── arch35/
│       └── test_rms_norm_tiling.cpp # Tiling测试
└── op_kernel/
    └── test_rms_norm.cpp            # Kernel测试
```

### 9.2 UT测试用例清单

#### 9.2.1 InferShape测试

```cpp
// test_rms_norm_infershape.cpp

TEST_F(RmsNormInferShapeTest, TestBasicShape) {
    // 测试基本shape推导
    ge::Shape x_shape({2, 1024});
    ge::Shape gamma_shape({1024});
    // ... 调用InferShape
    EXPECT_EQ(output_shape, x_shape);
}

TEST_F(RmsNormInferShapeTest, TestMultiDimShape) {
    // 测试多维shape推导
    ge::Shape x_shape({2, 64, 1024});
    // ...
}

TEST_F(RmsNormInferShapeTest, TestInvalidGammaShape) {
    // 测试gamma shape不匹配
    ge::Shape x_shape({2, 1024});
    ge::Shape gamma_shape({512});  // 不匹配
    // 期望返回错误
}
```

#### 9.2.2 Tiling测试

```cpp
// test_rms_norm_tiling.cpp

TEST_F(RmsNormTilingTest, TestBasicTiling) {
    // 测试基本tiling计算
    int64_t total_rows = 16;
    int64_t col_num = 1024;
    uint32_t core_num = 8;
    
    RmsNormTilingData tiling = CalculateTiling(...);
    
    EXPECT_EQ(tiling.totalRowNum, 16);
    EXPECT_EQ(tiling.colNum, 1024);
    EXPECT_GE(tiling.rowBlockFactor, 2);
}

TEST_F(RmsNormTilingTest, TestLargeShapeTiling) {
    // 测试大shape tiling
    int64_t col_num = 65536;
    RmsNormTilingData tiling = CalculateTiling(...);
    
    // 验证列切分
    EXPECT_LT(tiling.colUbFactor, col_num);
}

TEST_F(RmsNormTilingTest, TestUBCapacity) {
    // 测试UB容量限制
    // ...
}
```

## 10. 集成测试 (IT)

### 10.1 IT测试用例

| 用例ID | 测试场景 | 测试方法 | 验证点 |
|--------|---------|---------|--------|
| IT-001 | aclnn调用 | 调用aclnnRmsNorm | 结果正确 |
| IT-002 | Graph模式 | 构建计算图 | 结果正确 |
| IT-003 | 端到端 | 完整模型集成 | 集成成功 |

### 10.2 端到端测试脚本

```python
# test_rms_norm_e2e.py

import torch
import torch_npu

def test_rms_norm_e2e():
    # 1. 准备数据
    x = torch.randn(16, 4096, device='npu', dtype=torch.float32)
    gamma = torch.randn(4096, device='npu', dtype=torch.float32)
    
    # 2. 调用算子
    output = torch_npu.npu_rms_norm(x, gamma, epsilon=1e-6)
    
    # 3. 对比结果
    output_ref = rms_norm_reference(x.cpu(), gamma.cpu())
    
    assert torch.allclose(output.cpu(), output_ref, rtol=1e-5, atol=1e-6)
```

## 11. 测试数据

### 11.1 标准测试数据集

| 数据集名称 | Shape | 数据类型 | 用途 |
|-----------|-------|---------|------|
| small_random | [2, 1024] | FP32 | 快速功能验证 |
| medium_random | [16, 4096] | FP32 | 标准测试 |
| large_random | [128, 8192] | FP32 | 性能测试 |
| fp16_data | [16, 4096] | FP16 | FP16精度测试 |
| bf16_data | [16, 4096] | BF16 | BF16精度测试 |
| special_values | [16, 4096] | FP32 | 特殊值测试 |

### 11.2 数据生成

```python
def generate_test_data(shape, dtype, seed=42):
    """生成测试数据"""
    torch.manual_seed(seed)
    
    if dtype == torch.float32:
        x = torch.randn(shape, dtype=torch.float32)
        gamma = torch.randn(shape[-1], dtype=torch.float32)
    elif dtype == torch.float16:
        x = torch.randn(shape, dtype=torch.float16)
        gamma = torch.randn(shape[-1], dtype=torch.float16)
    elif dtype == torch.bfloat16:
        x = torch.randn(shape, dtype=torch.bfloat16)
        gamma = torch.randn(shape[-1], dtype=torch.bfloat16)
    
    return x, gamma

def inject_special_values(x, positions):
    """注入特殊值"""
    for pos in positions:
        if pos['value'] == 'nan':
            x[pos['idx']] = float('nan')
        elif pos['value'] == 'inf':
            x[pos['idx']] = float('inf')
        elif pos['value'] == 'ninf':
            x[pos['idx']] = float('-inf')
    return x
```

## 12. 测试执行

### 12.1 测试命令

```bash
# UT测试
cd ops-math/math/rms_norm
./tests/ut/run_ut.sh

# IT测试
./tests/it/run_it.sh

# 性能测试
python tests/perf/test_rms_norm_perf.py

# 全量测试
python tests/run_all_tests.py
```

### 12.2 测试报告

测试完成后生成报告：
- HTML格式：测试结果总览
- JSON格式：详细测试数据
- CSV格式：性能数据

## 13. 测试通过标准

### 13.1 功能测试
- [ ] 所有正向用例通过
- [ ] 所有边界用例通过
- [ ] 所有异常用例正确处理

### 13.2 精度测试
- [ ] FP32精度达标
- [ ] FP16精度达标
- [ ] BF16精度达标

### 13.3 性能测试
- [ ] 延迟满足要求
- [ ] 带宽利用率 > 80%
- [ ] AI Core利用率 > 70%

### 13.4 稳定性测试
- [ ] 24小时无crash
- [ ] 无内存泄漏
- [ ] 并发测试通过

## 14. 缺陷管理

### 14.1 缺陷分级

| 等级 | 描述 | 处理时限 |
|-----|------|---------|
| P0 | 阻塞问题，无法使用 | 立即修复 |
| P1 | 功能错误，精度严重偏差 | 24小时内 |
| P2 | 性能不达标 | 3天内 |
| P3 | 轻微问题，不影响使用 | 版本迭代 |

### 14.2 缺陷跟踪
- 使用Git Issues跟踪
- 每个缺陷关联测试用例
- 定期Review缺陷状态

## 15. CI/CD集成

### 15.1 测试流水线

```yaml
# .gitlab-ci.yml

stages:
  - build
  - ut_test
  - it_test
  - perf_test

build:
  stage: build
  script:
    - cd ops-math/math/rms_norm
    - mkdir build && cd build
    - cmake ..
    - make -j8

ut_test:
  stage: ut_test
  script:
    - ./tests/ut/run_ut.sh
  artifacts:
    reports:
      junit: test_results/ut_report.xml

it_test:
  stage: it_test
  script:
    - python tests/it/run_it.py
  artifacts:
    reports:
      junit: test_results/it_report.xml

perf_test:
  stage: perf_test
  script:
    - python tests/perf/run_perf.py
  artifacts:
    paths:
      - test_results/perf_report.csv
```

## 附录

### A. 测试用例Excel模板

| 用例ID | 模块 | 用例名称 | 前置条件 | 输入 | 预期输出 | 实际输出 | 结果 |
|-------|------|---------|---------|------|---------|---------|------|

### B. 性能数据记录模板

| Shape | 数据类型 | 运行时间(ms) | 带宽(GB/s) | AI Core利用率(%) | 备注 |
|-------|---------|-------------|-----------|-----------------|------|

### C. 测试环境检查清单

- [ ] CANN版本正确
- [ ] 驱动版本正确
- [ ] NPU设备正常
- [ ] 测试数据准备完成
- [ ] 测试工具安装完成
