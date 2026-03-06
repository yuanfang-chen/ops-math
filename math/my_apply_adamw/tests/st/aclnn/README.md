# MyApplyAdamw ST测试

## 概述

本目录包含 MyApplyAdamw 算子的 ST（System Test）测试代码，用于端到端验证算子的正确性和精度。

## 测试架构

```
tests/st/aclnn/
├── test_aclnn_my_apply_adamw.cpp  # 主测试代码（含CPU golden计算和精度比对）
├── CMakeLists.txt                 # 编译配置（支持Mock/真实模式）
├── run.sh                         # 编译和运行脚本
├── README.md                      # 本文件
└── build/                         # 编译输出目录
    └── bin/
        └── test_aclnn_my_apply_adamw  # 可执行文件
```

## 核心特性

### 1. CPU Golden计算

测试代码内置了完整的 AdamW 算法实现，用于生成 CPU golden 参考结果：

```cpp
ComputeAdamWGolden(
    var_input, grad_input, exp_avg_input, exp_avg_sq_input,
    var_output, exp_avg_output, exp_avg_sq_output,
    size, learning_rate, beta1, beta2, epsilon, weight_decay, step
);
```

### 2. 精度比对

支持三种数据类型的精度验证：

| 数据类型 | 相对误差阈值 | 绝对误差阈值 |
|---------|------------|------------|
| float32 | 1e-5       | 1e-6       |
| float16 | 1e-3       | 1e-4       |
| bfloat16| 1e-2       | 1e-3       |

### 3. Mock/真实模式

- **Mock模式（默认）**：使用 CPU 模拟 NPU 输出，无需真实硬件，用于验证测试框架流程
- **真实模式**：调用真实 NPU 算子，进行端到端精度验证

## 快速开始

### 方式1：Mock模式测试（无需NPU）

```bash
cd tests/st/aclnn
bash run.sh
```

这将：
1. 使用 Mock 模式编译测试代码
2. 运行内置的 demo 测试

### 方式2：运行CSV测试用例

```bash
cd tests/st/aclnn
bash run.sh --test --csv ../cases/MyApplyAdamw-testcase-20260304.csv
```

### 方式3：一键测试（包含装包）

```bash
cd tests/st
bash test.sh
```

## 详细用法

### 编译选项

```bash
# Mock模式（默认）
cmake .. -DUSE_MOCK=ON

# 真实NPU模式
cmake .. -DUSE_MOCK=OFF
```

### 运行选项

```bash
# 运行内置demo测试
./test_aclnn_my_apply_adamw

# 运行CSV中的所有L0用例
./test_aclnn_my_apply_adamw --csv ../cases/MyApplyAdamw-testcase-20260304.csv --all

# 运行特定测试用例
./test_aclnn_my_apply_adamw --csv ../cases/MyApplyAdamw-testcase-20260304.csv --case OP-MyApplyAdamw-L0-001

# 查看帮助
./test_aclnn_my_apply_adamw --help
```

### Python批量测试脚本

```bash
# 运行L0级别测试
python3 ../aclnn_test.py --csv ../cases/MyApplyAdamw-testcase-20260304.csv --level L0

# 运行特定用例
python3 ../aclnn_test.py --csv ../cases/MyApplyAdamw-testcase-20260304.csv --case OP-MyApplyAdamw-L0-001

# 指定超时时间
python3 ../aclnn_test.py --csv ../cases/MyApplyAdamw-testcase-20260304.csv --level L0 --timeout 60
```

## 测试用例

### Phase 1：基础功能验证（L0级别）

- **基础功能测试（10个）**：FP32/FP16/BF16、不同Shape
- **核心参数组合（10个）**：不同learning_rate、beta1、beta2等
- **边界条件（10个）**：grad全零、var全零、step=1等

### 测试用例文件

测试用例定义在CSV文件中：`../cases/MyApplyAdamw-testcase-20260304.csv`

## 输出示例

### Mock模式输出

```
========================================
  MyApplyAdamw ST Test (Built-in Demo)
========================================
No CSV file specified, running built-in demo test.

========================================
TestCase: DEMO-001 - demo_test
========================================
Shape: [32, 128], Total elements: 4096
Dtype: float32
Hyperparams: lr=1.000000e-03, beta1=0.900000, beta2=0.999000, 
             eps=1.000000e-08, wd=0.010000, step=100

✓ CPU Golden computation completed
Using MOCK mode - simulating NPU with CPU

--- Accuracy Comparison Results ---
var:
  Max Relative Error: 0.000000e+00 (threshold: 1.000000e-05)
  Max Absolute Error: 0.000000e+00
  Error Percentage: 0.000000%
  Status: PASS ✓
exp_avg:
  Max Relative Error: 0.000000e+00
  Max Absolute Error: 0.000000e+00
  Error Percentage: 0.000000%
  Status: PASS ✓
exp_avg_sq:
  Max Relative Error: 0.000000e+00
  Max Absolute Error: 0.000000e+00
  Error Percentage: 0.000000%
  Status: PASS ✓

✓ Test Case PASSED: DEMO-001
```

### 真实NPU模式输出

（需要真实NPU环境）

## 开发指南

### 添加新的测试用例

1. 在CSV文件中添加测试用例定义
2. 测试代码会自动读取并执行

### 修改精度阈值

在 `CompareResults` 函数中修改阈值：

```cpp
if (dtype == "float32") {
    rel_threshold = 1e-5f;
    abs_threshold = 1e-6f;
}
```

### 自定义数据生成

在 `ExecuteTestCase` 函数中修改数据生成逻辑：

```cpp
// 使用固定随机种子生成数据
std::mt19937 gen(42);
std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
```

## 验收标准

### Phase 1验收标准

- [x] Mock模式编译通过
- [x] CPU Golden计算正确
- [x] 精度比对逻辑正确
- [x] 测试框架流程验证通过

### Phase 2验收标准（待算子就绪）

- [ ] 真实NPU模式编译通过
- [ ] L0用例全部通过
- [ ] FP32精度达标（相对误差 < 1e-5）
- [ ] FP16精度达标（相对误差 < 1e-3）
- [ ] BF16精度达标（相对误差 < 1e-2）

## 常见问题

### Q1: 编译失败，找不到aclnn_my_apply_adamw.h

**A**: 这是正常的，说明你使用的是Mock模式。Mock模式不需要真实算子头文件。

### Q2: 如何切换到真实NPU模式？

**A**: 设置环境变量或修改编译选项：

```bash
# 方式1：环境变量
export USE_MOCK=OFF

# 方式2：CMake选项
cmake .. -DUSE_MOCK=OFF
```

注意：真实模式需要先安装算子包。

### Q3: 测试超时怎么办？

**A**: 增加超时时间：

```bash
python3 ../aclnn_test.py --csv ../cases/MyApplyAdamw-testcase-20260304.csv --timeout 300
```

## 参考资料

- [测试设计文档](../../../docs/MyApplyAdamw_TEST_DESIGN.md)
- [测试用例表](../cases/MyApplyAdamw-testcase-20260304.csv)
- [算子调用文档](../../../docs/zh/invocation/op_invocation.md)
