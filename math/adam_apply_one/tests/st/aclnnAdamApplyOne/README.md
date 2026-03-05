# AdamApplyOne 算子 ST 测试说明

## 测试概述

本目录包含 AdamApplyOne 算子的 Phase 1 ST（System Test）测试用例，用于验证算子的基础功能正确性。

## 测试内容

Phase 1 ST 测试覆盖以下场景：

### 1. 基础功能测试
- 所有输入为相同 shape 的 1D/2D/3D 张量
- 验证基本计算逻辑正确性

### 2. 标量广播测试
- 每个输入参数（input0~input4, mul0_x~mul3_x, add2_y）的标量广播场景
- 验证广播机制正确性

### 3. 数据类型测试
- BFLOAT16、FLOAT16、FLOAT 三种数据类型
- 验证不同数据类型的精度

### 4. Shape 测试
- 1D、2D、3D 张量
- 验证不同维度 shape 的处理

## 测试用例数量

- **L0 级别用例**: 25 个（Phase 1 基础功能测试）
- **L1 级别用例**: 待 Phase 2 开发
- **L2 级别用例**: 待 UT 测试开发

## 文件说明

| 文件 | 说明 |
|------|------|
| `all_aclnnAdamApplyOne.json` | 测试用例定义文件（JSON 格式） |
| `generate_golden_data.py` | Golden 数据生成脚本（基于 numpy 实现） |
| `run_st_test.py` | ST 测试执行脚本（在 NPU 上执行） |
| `golden_data/` | Golden 数据目录（自动生成） |
| `README.md` | 本说明文档 |

## 使用方法

### 1. 生成 Golden 数据

```bash
cd ops-math/math/adam_apply_one/tests/st/aclnnAdamApplyOne
python3 generate_golden_data.py
```

该脚本会：
- 读取 `all_aclnnAdamApplyOne.json` 中的测试用例定义
`- 使用 numpy 实现 AdamApplyOne 算子计算 golden 数据
- 将输入和 golden 输出数据保存到 `golden_data/case_XXXX/` 目录

### 2. 执行 ST 测试

```bash
# 确保 CANN 环境已设置
source <CANN_PATH>/set_env.sh

# 执行测试
cd ops-math/math/adam_apply_one/tests/st/aclnnAdamApplyOne
python3 run_st_test.py
```

该脚本会：
- 加载 golden 数据
- 在 NPU 上执行 AdamApplyOne 算子
- 将算子输出与 golden 数据进行精度比对
- 输出测试结果报告

## 精度标准

| 数据类型 | 差异阈值（diff_thd） | 百分比阈值（pct_thd） |
|----------|---------------------|---------------------|
| BFLOAT16 | 0.004 | 0.004 |
| FLOAT16 | 0.001 | 0.001 |
| FLOAT | 0.0001 | 0.0001 |

## 测试结果

测试结果会保存在 `golden_data/test_results.json` 文件中，包含每个测试用例的：
- 绝对差异（max/mean）
- 相对差异（max/mean）
- 通过/失败状态

## Golden 数据实现

Golden 数据使用 numpy 实现，公式如下：

```python
output0 = input0**2 * mul3_x + input1 * mul2_x
output1 = input2 * mul0_x + input0 * mul1_x
output2 = input3 - (output1 / np.sqrt(output0) + add2_y) * input4
```

## 注意事项

1. **CANN 环境**: 执行 ST 测试前必须设置 CANN 环境变量
2. **NPU 设备**: 测试需要在 NPU 设备上执行
3. **算子实现**: 测试执行前需要完成算子的 Kernel 实现
4. **数据范围**: 随机生成的数据范围为 [-10.0, 10.0]，避免生成 0 值

## 后续开发

- **Phase 2**: 扩展测试用例，覆盖更多广播场景、边界条件、性能测试
- **Phase 3**: 性能优化测试，验证双缓冲、流水线等优化效果

## 参考资料

- 测试设计文档: `docs/AdamApplyOne_TEST_DESIGN.md`
- 测试用例表: `docs/AdamApplyOne-testcase-1772245530.csv`
- 详细设计文档: `docs/AdamApplyOne_DETAILED_DESIGN.md`
