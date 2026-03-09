# my_apply_adam_w_v2 ST 测试

## 概述

本目录包含 `my_apply_adam_w_v2` 算子的系统测试（ST）代码，用于端到端验证算子功能正确性和精度。

## 测试框架

- **测试工具**: pytest + numpy + torch
- **参考实现**: PyTorch `torch.optim.AdamW`
- **精度标准**: 根据测试设计文档 4.1

## 目录结构

```
tests/st/
├── conftest.py                 # pytest 配置
├── pytorch_reference.py        # PyTorch 参考实现
├── generate_test_data.py       # 测试数据生成脚本
├── test_my_apply_adam_w_v2_st.py  # ST 测试主文件
├── test_data/                  # 测试数据（自动生成）
│   ├── test_cases_phase1.pkl   # Phase 1 测试用例
│   ├── L0-FUNC-001_basic_adam_w_fp32_1d/
│   ├── L0-FUNC-005_maximize_fp32/
│   ├── L0-FUNC-006_amsgrad_fp32/
│   └── L0-FUNC-007_maximize_amsgrad_fp32/
└── README.md                   # 本文件
```

## Phase 1 测试范围

### 测试用例

| 用例编号 | 测试场景 | Shape | 数据类型 | 参数 | 优先级 |
|---------|---------|-------|---------|------|--------|
| L0-FUNC-001 | 基础 AdamW 更新 | (1024,) | float32 | 标准 | P0 |
| L0-FUNC-005 | maximize 模式 | (1024,) | float32 | maximize=true | P0 |
| L0-FUNC-006 | AMSGrad 模式 | (1024,) | float32 | amsgrad=true | P0 |
| L0-FUNC-007 | maximize + AMSGrad | (1024,) | float32 | 两者 true | P1 |

### 精度标准

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) |
|---------|----------------|----------------|
| float32 | 1e-5 | 1e-8 |
| float16 | 1e-3 | 1e-5 |
| bfloat16 | 1e-2 | 1e-4 |

## 使用方法

### 1. 生成测试数据

```bash
cd tests/st
python generate_test_data.py
```

这将生成以下内容：
- `test_data/test_cases_phase1.pkl`: 所有测试用例（Python 格式）
- `test_data/<case_name>/*.npy`: 每个测试用例的输入和参考输出数据

### 2. 运行测试

#### Mock 模式（无需 NPU）

```bash
# 运行所有 Phase 1 测试
pytest test_my_apply_adam_w_v2_st.py -v -s --mock

# 运行特定测试用例
pytest test_my_apply_adam_w_v2_st.py::TestMyApplyAdamWV2ST::test_basic_adam_w_fp32_1d -v -s --mock
```

#### NPU 模式（需要算子代码已实现）

```bash
# 运行所有测试
pytest test_my_apply_adam_w_v2_st.py -v -s --device=0

# 运行特定标记的测试
pytest test_my_apply_adam_w_v2_st.py -v -s -m phase1
```

### 3. 查看测试结果

```bash
# 生成 HTML 报告
pytest test_my_apply_adam_w_v2_st.py --html=report.html --self-contained-html

# 生成覆盖率报告
pytest test_my_apply_adam_w_v2_st.py --cov=pytorch_reference --cov-report=html
```

## 测试验证流程

### 步骤一：测试代码开发（当前阶段）

1. ✅ 开发 PyTorch 参考实现
2. ✅ 开发测试数据生成脚本
3. ✅ 开发 pytest 测试框架
4. ⏳ Mock 模式编译验证
5. ⏳ CPU golden 比对验证

**验收标准**：
- Mock 模式编译通过
- CPU golden 比对执行通过

### 步骤二：测试执行（算子代码就绪后）

1. 设置 `USE_MOCK=OFF`，重新编译
2. 环境准备（安装算子包）
3. 用 1-2 个典型用例验证测试代码正确性
4. 执行全部测试用例
5. 结果验证（NPU 输出 vs CPU golden 精度比对）
6. 问题调试（如需要）

**验收标准**：
- ST 所有测试用例通过
- 精度测试符合标准（float32: rtol<1e-5, atol<1e-8）

## 注意事项

### 1. Mock 模式说明

Mock 模式下，测试代码将使用 PyTorch 参考实现代替 NPU 算子调用，用于验证：
- 测试框架流程正确性
- 数据加载和精度比对逻辑
- 测试用例覆盖范围

### 2. 精度验证

精度验证使用 `numpy.allclose` 函数，参数设置：
- `rtol`: 相对误差容忍度
- `atol`: 绝对误差容忍度

### 3. 测试数据生成

测试数据使用固定随机种子生成，确保：
- 测试可重复性
- 不同测试环境结果一致
- 便于问题定位和调试

## 下一步计划

### Phase 2 测试开发

- [ ] 多数据类型测试（float16, bfloat16）
- [ ] 多维 shape 测试（2D, 3D, 4D, 8D）
- [ ] 边界条件测试
- [ ] 参数组合测试

### Phase 3 测试开发

- [ ] 大 shape 性能测试
- [ ] 多核并行性能测试
- [ ] 内存带宽利用率测试
- [ ] AI Core 利用率测试

## 参考资料

- 测试设计文档: `docs/my_apply_adam_w_v2_TEST_DESIGN.md`
- 详细设计文档: `docs/my_apply_adam_w_v2_DETAILED_DESIGN.md`
- PyTorch AdamW: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
