# ApplyAdamWV2 ST 测试框架

## 概述

本测试框架用于 ApplyAdamWV2 算子的系统集成测试（ST），验证算子在 NPU 上的正确性和精度。

**Phase 1 目标**：L0 基础用例测试（30-40 个用例）

## 目录结构

```
tests/st/
├── README.md                        # 本文件
├── pytest.ini                       # pytest 配置
├── requirements.txt                 # Python 依赖
├── run_tests.sh                     # 测试运行脚本
├── golden_adam_w_v2.py              # Golden 参考实现（PyTorch）
├── precision_utils.py               # 精度验证工具
├── testcase_generator.py            # 测试用例生成器
├── test_apply_adam_w_v2_st.py       # pytest 测试文件
└── apply_adam_w_v2_l0_testcases.csv # 生成的测试用例（运行后生成）
```

## 测试策略

### Phase 1: L0 基础用例（当前阶段）

**测试范围**：
- 数据类型：FP32（重点）、FP16、BF16
- 形状：1D-4D 典型对齐 shape
- 参数：典型参数组合

**用例数量**：30-40 个

**验收标准**：
- ✅ L0 门槛用例全部实现
- ✅ Golden 数据生成正确（PyTorch 参考）
- ✅ 精度验证通过（FP32: rtol=1e-4, atol=1e-6）

### 后续阶段（待规划）

- Phase 2: L1 BC 组合测试（300 个用例）
- Phase 3: L1 边界条件测试（200 个用例）
- Phase 4: L1 DFX 测试（100 个用例）
- Phase 5: L1 性能测试（50 个用例）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行所有测试

```bash
bash run_tests.sh
```

### 3. 运行单个测试

```bash
# 运行所有 L0 测试
python3 -m pytest test_apply_adam_w_v2_st.py::TestApplyAdamWV2::test_l0_function -v -s

# 运行特定测试用例
python3 -m pytest test_apply_adam_w_v2_st.py::TestApplyAdamWV2::test_l0_function \
    -k "OP-ApplyAdamWV2-L0-function-001" -v -s

# 运行手工调试测试
python3 -m pytest test_apply_adam_w_v2_st.py::TestApplyAdamWV2Manual::test_single_case -v -s
```

## 测试框架设计

### Golden 参考实现

使用 PyTorch CPU 实现 AdamW 算法，作为 NPU 实现的参考标准。

**核心公式**：
```
m_t = β1 * m_{t-1} + (1 - β1) * g_t
v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
m̂_t = m_t / (1 - β1^t)
v̂_t = v_t / (1 - β2^t)
θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
```

**实现文件**：`golden_adam_w_v2.py`

### 精度验证

根据数据类型设置不同的精度阈值：

| 数据类型 | rtol | atol | 比对函数 |
|----------|------|------|----------|
| FP16 | 1e-3 | 1e-5 | `torch.allclose(rtol=1e-3, atol=1e-5)` |
| BF16 | 1e-2 | 1e-4 | `torch.allclose(rtol=1e-2, atol=1e-4)` |
| FP32 | 1e-4 | 1e-6 | `torch.allclose(rtol=1e-4, atol=1e-6)` |

**实现文件**：`precision_utils.py`

### 测试用例生成

自动生成 L0 级别测试用例，覆盖：
1. 基础形状测试（1D-4D）
2. 不同数据类型测试
3. 参数组合测试（lr, beta1, beta2, eps, weight_decay）
4. 不同 step 测试
5. 多维度组合测试

**实现文件**：`testcase_generator.py`

## 测试流程

```
┌─────────────────────────────────────────────────────────┐
│  1. 生成测试用例                                         │
│     ├─ 基础 shape 组合                                  │
│     ├─ 数据类型覆盖                                     │
│     └─ 参数组合                                         │
├─────────────────────────────────────────────────────────┤
│  2. 执行测试（对每个用例）                                │
│     ├─ 生成 Golden 数据                                 │
│     ├─ 计算 Golden 结果（PyTorch CPU）                  │
│     ├─ 调用 NPU 算子（当前为 Mock 模式）                │
│     └─ 精度比对                                         │
├─────────────────────────────────────────────────────────┤
│  3. 生成测试报告                                         │
│     ├─ 通过/失败统计                                    │
│     ├─ 精度误差统计                                     │
│     └─ 失败用例详情                                     │
└─────────────────────────────────────────────────────────┘
```

## Mock 模式说明

**当前状态**：Mock 模式（验证测试框架流程）

在 Mock 模式下：
- NPU 输出 = Golden 输出（直接复制）
- 用于验证测试框架的完整性和正确性
- 确保数据准备、Golden 计算、精度比对流程正确

**真实模式**（待算子代码就绪后）：
- 调用真实的 NPU 算子
- NPU 输出 vs CPU Golden 比对
- 进行端到端精度验证

## 测试输出示例

```
================================================================================
Running: OP-ApplyAdamWV2-L0-function-001
Shape: [1024], Dtype: float32
Params: lr=0.001, beta1=0.9, beta2=0.999, eps=1e-08, weight_decay=0.01, step=1
================================================================================

Input data generated:
  var: shape=torch.Size([1024]), dtype=torch.float32, range=[-3.2081, 3.0465]
  m: shape=torch.Size([1024]), dtype=torch.float32, range=[-0.3073, 0.3265]
  v: shape=torch.Size([1024]), dtype=torch.float32, range=[0.0000, 0.0339]
  grad: shape=torch.Size([1024]), dtype=torch.float32, range=[-0.3265, 0.3073]

Golden results:
  golden_var: range=[-3.209379, 3.047503]
  golden_m: range=[-0.307343, 0.326528]
  golden_v: range=[0.000000, 0.033875]

Precision check results:
  var: ✓ PASS - Precision check passed!
  m: ✓ PASS - Precision check passed!
  v: ✓ PASS - Precision check passed!

var Comparison (first 5 elements):
Index    NPU             Golden          Diff
------------------------------------------------------------
0        -0.328037       -0.328037       0.00e+00
1        -0.662542       -0.662542       0.00e+00
2        -0.044679       -0.044679       0.00e+00
3        -0.042318       -0.042318       0.00e+00
4        0.602901        0.602901        0.00e+00

✓ Test passed: OP-ApplyAdamWV2-L0-function-001
```

## 开发计划

### Phase 1（当前）
- [x] 创建测试框架结构
- [x] 实现 Golden 参考计算
- [x] 实现精度验证工具
- [x] 生成 L0 测试用例（30-40 个）
- [ ] 运行 Mock 模式测试，验证框架流程
- [ ] 确认测试代码开发完成

### Phase 2（待算子代码就绪）
- [ ] 切换到真实模式（调用 NPU 算子）
- [ ] 执行 L0 测试用例
- [ ] 精度验证和问题调试
- [ ] 开发 L1 测试用例

## 参考资料

- [ApplyAdamWV2 测试设计文档](../../docs/apply_adam_w_v2_TEST_DESIGN.md)
- [PyTorch AdamW 文档](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [ops-math 测试框架](../../../tests/README.md)

## 联系方式

如有问题，请联系算子开发团队。
