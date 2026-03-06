# MyApplyAdamw 算子测试快速复验指南

本文档提供快速复验 Examples、UT、ST 测试的完整命令和流程。

---

## 一、环境检查（必做）

```bash
# 1. 检查 NPU 设备
npu-smi info

# 2. 检查 CANN 版本
cat $ASCEND_HOME_PATH/opp/version.info

# 3. 检查算子安装
ls $ASCEND_HOME_PATH/opp/vendors/custom_math/op_api/include/aclnn_my_apply_adamw.h
```

---

## 二、Examples 测试

### 快速命令

```bash
# 进入 ops-math 根目录
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math

# 一键编译并运行 examples
bash build.sh --run_example my_apply_adamw eager cust --vendor_name=custom_math
```

### 手动执行（如需）

```bash
# 1. 编译算子包（如未安装）
bash build.sh --pkg --soc=ascend910b --ops=my_apply_adamw -j8

# 2. 安装算子包
./build_out/cann-ops-math-*.run

# 3. 设置环境变量
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_math/op_api/lib:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

# 4. 编译并运行 examples
bash build.sh --run_example my_apply_adamw eager cust --vendor_name=custom_math

# 5. 直接运行测试二进制
cd build
./test_aclnn_my_apply_adamw
```

### 测试文件

- **源码**: `math/my_apply_adamw/examples/test_aclnn_my_apply_adamw.cpp`
- **二进制**: `build/test_aclnn_my_apply_adamw`

### 预期输出

```
=== MyApplyAdamw Execution Results ===
Input shape: [32, 4, 4, 4], total elements: 2048
Hyperparameters: lr=0.001000, beta1=0.900000, beta2=0.999000, ...

var (updated parameter) output (first 10 elements):
  var[0] = 0.489950
  ...

✅ MyApplyAdamw operator executed successfully!
```

---

## 三、UT 测试

### 快速命令

```bash
# 进入 ops-math 根目录
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math

# 编译 UT（不执行）
bash build.sh --ops=my_apply_adamw -u --noexec

# 执行 op_api UT
cd build
./tests/ut/op_api/math_op_api_ut --gtest_filter="*my_apply_adamw*"

# 执行 op_host UT
./tests/ut/op_host/math_op_host_ut --gtest_filter="*MyApplyAdamw*"

# 执行 op_kernel UT（需要 pem_davinci 库）
./tests/ut/op_kernel/math_op_kernel_ut_ascend910B1 --gtest_filter="*my_apply_adamw*"
```

### 单独编译各层 UT

```bash
# op_api UT
cd math/my_apply_adamw/tests/ut/op_api
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8

# op_host UT
cd math/my_apply_adamw/tests/ut/op_host
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8

# op_kernel UT
cd math/my_apply_adamw/tests/ut/op_kernel
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8
```

### 测试用例数量

| UT 层级 | 用例数 | 文件位置 |
|--------|--------|---------|
| op_api | 11 | `tests/ut/op_api/test_aclnn_my_apply_adamw.cpp` |
| op_host | 21 | `tests/ut/op_host/test_my_apply_adamw_*.cpp` |
| op_kernel | 3 | `tests/ut/op_kernel/test_my_apply_adamw.cpp` |

### 预期输出

```
[==========] Running 11 tests from 1 test suite.
[----------] 11 tests from l2_my_apply_adamw_test
[  PASSED  ] 11 tests.
```

### 已知问题

- **Kernel UT**: 需要 `libpem_davinci` 库，部分环境缺失
- **解决方案**: 使用 ST 测试替代验证

---

## 四、ST 测试

### 快速命令

```bash
# 进入 ST 测试目录
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn

# Mock 模式（无需 NPU，快速验证）
bash run.sh

# 真实模式（需要 NPU）
export USE_MOCK=OFF
bash run.sh

# 执行测试
cd build/bin
./test_aclnn_my_apply_adamw
```

### 批量测试（CSV 用例）

```bash
# 进入 ST 测试目录
cd tests/st

# 运行 L0 级别测试
python3 aclnn_test.py --csv cases/MyApplyAdamw-testcase-20260304.csv --level L0

# 运行指定用例
python3 aclnn_test.py --csv cases/MyApplyAdamw-testcase-20260304.csv --case OP-MyApplyAdamw-L0-001

# 指定超时时间
python3 aclnn_test.py --csv cases/MyApplyAdamw-testcase-20260304.csv --level L0 --timeout 60
```

### 测试用例文件

- **CSV**: `cases/MyApplyAdamw-testcase-20260304.csv`（30 个用例）
- **源码**: `tests/st/aclnn/test_aclnn_my_apply_adamw.cpp`

### 精度标准

| 数据类型 | 相对误差阈值 | 绝对误差阈值 |
|---------|------------|------------|
| float32 | 1e-5 | 1e-6 |
| float16 | 1e-3 | 1e-4 |
| bfloat16 | 1e-2 | 1e-3 |

### 预期输出

```
========================================
  MyApplyAdamw ST Test (Built-in Demo)
========================================

--- Accuracy Comparison Results ---
var:
  Max Relative Error: 0.000000e+00 (threshold: 1.000000e-05)
  Status: PASS ✓

✓ Test Case PASSED: DEMO-001
```

---

## 五、一键全量测试

### 完整测试脚本

```bash
#!/bin/bash
# 文件: tests/run_all_tests.sh

set -e

echo "=========================================="
echo "MyApplyAdamw 算子全量测试"
echo "=========================================="

# 环境检查
echo "[1/4] 检查环境..."
npu-smi info

# Examples 测试
echo "[2/4] 运行 Examples 测试..."
cd /path/to/ops-math
bash build.sh --run_example my_apply_adamw eager cust --vendor_name=custom_math

# UT 测试
echo "[3/4] 运行 UT 测试..."
bash build.sh --ops=my_apply_adamw -u --noexec
cd build
./tests/ut/op_api/math_op_api_ut --gtest_filter="*my_apply_adamw*"
./tests/ut/op_host/math_op_host_ut --gtest_filter="*MyApplyAdamw*"

# ST 测试
echo "[4/4] 运行 ST 测试..."
cd ../math/my_apply_adamw/tests/st/aclnn
bash run.sh

echo "=========================================="
echo "全量测试完成"
echo "=========================================="
```

### 执行

```bash
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests
bash run_all_tests.sh
```

---

## 六、常见问题

### Q1: 找不到算子头文件

**错误**: `fatal error: aclnn_my_apply_adamw.h: No such file or directory`

**解决**:
```bash
# 安装算子包
cd ops-math
bash build.sh --pkg --soc=ascend910b --ops=my_apply_adamw -j8
./build_out/cann-ops-math-*.run

# 设置环境变量
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH
```

### Q2: NPU 设备未挂载

**错误**: `aclrtSetDevice failed`

**解决**:
```bash
# 检查 NPU
npu-smi info

# 设置设备
export ASCEND_DEVICE_ID=0
```

### Q3: UT Kernel 链接失败

**错误**: `cannot find -lpem_davinci`

**解决**:
- Kernel UT 需要 CPU 仿真器库
- 临时方案：使用 ST 测试替代验证
- 长期方案：安装完整 CANN 包（含 Ascend910B1 仿真器）

### Q4: ST 测试 CSV 解析失败

**错误**: `stoll` 异常

**解决**:
- 使用内置 demo 测试（不加载 CSV）
- 或修复 CSV 解析逻辑

---

## 七、测试目录结构

```
ops-math/math/my_apply_adamw/
├── examples/
│   └── test_aclnn_my_apply_adamw.cpp      # Examples 测试代码
├── tests/
│   ├── ut/
│   │   ├── op_api/
│   │   │   └── test_aclnn_my_apply_adamw.cpp  # op_api UT
│   │   ├── op_host/
│   │   │   ├── test_my_apply_adamw_tiling.cpp
│   │   │   └── test_my_apply_adamw_infershape.cpp
│   │   └── op_kernel/
│   │       └── test_my_apply_adamw.cpp
│   ├── st/
│   │   ├── aclnn/
│   │   │   ├── test_aclnn_my_apply_adamw.cpp
│   │   │   ├── run.sh
│   │   │   └── aclnn_test.py
│   │   └── test.sh
│   └── TEST_QUICKSTART.md                 # 本文件
└── docs/
    └── MyApplyAdamw-testcase-*.csv        # 测试用例表
```

---

## 八、快速参考

### 关键命令速查

| 测试类型 | 命令 | 预计时间 |
|---------|------|---------|
| Examples | `bash build.sh --run_example my_apply_adamw eager cust --vendor_name=custom_math` | 1-2 分钟 |
| UT (api) | `./tests/ut/op_api/math_op_api_ut --gtest_filter="*my_apply_adamw*"` | 10-30 秒 |
| UT (host) | `./tests/ut/op_host/math_op_host_ut --gtest_filter="*MyApplyAdamw*"` | 10-30 秒 |
| ST (mock) | `cd tests/st/aclnn && bash run.sh` | 1-2 分钟 |
| ST (real) | `USE_MOCK=OFF bash run.sh` | 1-2 分钟 |

### 关键路径

| 项目 | 路径 |
|-----|------|
| 算子源码 | `ops-math/math/my_apply_adamw/` |
| 测试代码 | `ops-math/math/my_apply_adamw/tests/` |
| 测试用例 | `ops-math/math/my_apply_adamw/tests/st/cases/MyApplyAdamw-testcase-*.csv` |
| 测试报告 | `ops-math/math/my_apply_adamw/*_TEST_REPORT.md` |
| 开发日志 | `ops-math/math/my_apply_adamw/docs/MyApplyAdamw_DEVELOPMENT_LOG.md` |

---

*最后更新: 2026-03-05*