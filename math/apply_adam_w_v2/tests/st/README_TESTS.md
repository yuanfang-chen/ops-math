# ApplyAdamWV2 测试文档索引

本目录包含 ApplyAdamWV2 算子的所有测试相关文档和代码。

## 📋 测试文档

### 测试报告
- **[TEST_REPORT_20260305.md](./TEST_REPORT_20260305.md)** - 详细测试报告
  - 包含完整的测试结果分析
  - 精度验证详情
  - 测试覆盖范围
  - 问题和改进建议

- **[TEST_SUMMARY_20260305.md](./TEST_SUMMARY_20260305.md)** - 测试摘要
  - 快速查看测试结果
  - 关键指标一览

- **[PHASE1_TEST_COMPLETION_REPORT.md](./PHASE1_TEST_COMPLETION_REPORT.md)** - Phase 1 完成报告
  - Phase 1 验收情况
  - 下一步计划

### 测试设计文档
- **[test_summary.md](./test_summary.md)** - 测试框架说明
- **[PHASE1_COMPLETION_REPORT.md](./PHASE1_COMPLETION_REPORT.md)** - Phase 1 开发完成报告
- **[README.md](./README.md)** - 测试框架使用指南

## 🧪 测试代码

### 主要测试文件
- **[test_apply_adam_w_v2_st.py](./test_apply_adam_w_v2_st.py)** - 主测试文件
  - L0 功能测试 (30 个用例)
  - Golden 正确性测试
  - 手工测试用例

### 支持文件
- **[golden_adam_w_v2.py](./golden_adam_w_v2.py)** - Golden 参考实现
- **[precision_utils.py](./precision_utils.py)** - 精度验证工具
- **[testcase_generator.py](./testcase_generator.py)** - 测试用例生成器
- **[test_statistics.py](./test_statistics.py)** - 统计报告生成器

### 测试脚本
- **[run_tests.sh](./run_tests.sh)** - 自动化测试脚本

## 📊 测试数据

- **[apply_adam_w_v2_l0_testcases.csv](./apply_adam_w_v2_l0_testcases.csv)** - L0 测试用例列表
- **[test_results_l0_full.log](./test_results_l0_full.log)** - L0 测试执行日志

## 🚀 快速开始

### 运行测试

```bash
# 方法 1: 使用 pytest
python3 -m pytest test_apply_adam_w_v2_st.py -v

# 方法 2: 使用测试脚本
bash run_tests.sh

# 方法 3: 运行特定测试
python3 -m pytest test_apply_adam_w_v2_st.py::TestApplyAdamWV2::test_l0_function -v
```

### 查看测试结果

```bash
# 查看测试摘要
cat TEST_SUMMARY_20260305.md

# 查看详细报告
cat TEST_REPORT_20260305.md

# 查看测试日志
cat test_results_l0_full.log

# 生成统计报告
python3 test_statistics.py
```

## 📈 测试结果

**最新测试结果** (2026-03-05 10:41):
- ✅ **通过率**: 100% (32/32)
- ⏱️ **执行时间**: 8.43 秒
- 🎯 **覆盖范围**: FP32/FP16/BF16, 1D-4D, 完整参数组合

## 📖 测试框架架构

```
tests/st/
├── test_apply_adam_w_v2_st.py  # 主测试文件
├── golden_adam_w_v2.py         # Golden 参考
├── precision_utils.py          # 精度工具
├── testcase_generator.py       # 用例生成
├── run_tests.sh                # 测试脚本
└── README_TESTS.md             # 本文档
```

## 🔗 相关链接

- [算子详细设计文档](../../docs/apply_adam_w_v2_DESIGN.md)
- [算子测试设计文档](../../docs/apply_adam_w_v2_TEST_DESIGN.md)
- [Phase 1 完成报告](./PHASE1_COMPLETION_REPORT.md)

---

**最后更新**: 2026-03-05 10:41  
**维护者**: CANNBot (Ascend C 算子开发助手)
