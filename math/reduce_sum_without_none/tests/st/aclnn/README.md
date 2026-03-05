# ReduceSumWithoutNone ST 测试

## 概述

本目录包含 ReduceSumWithoutNone 算子的 ST（系统测试）代码，用于端到端验证算子的正确性和精度。

## 测试模式

### Mock 模式（默认）

- **用途**：验证测试框架流程，无需 NPU 环境
- **原理**：使用 CPU 计算 golden，模拟 NPU 输出
- **验证**：CPU golden 计算和精度比对流程

### 真实模式

- **用途**：端到端精度验证，需要 NPU 环境
- **原理**：调用真实 NPU 算子，与 CPU golden 比对
- **验证**：NPU 输出 vs CPU golden 精度比对

## 目录结构

```
tests/st/aclnn/
├── CMakeLists.txt                        # 构建配置（支持 Mock/真实模式切换）
├── test_aclnn_reduce_sum_without_none.cpp # C++ 测试代码（含 CPU golden 和精度比对）
├── golden_generator.py                   # Python golden 生成器（torch.nansum）
├── aclnn_test.py                         # Python 测试执行脚本
├── run.sh                                # Shell 测试运行脚本
└── README.md                             # 本文件
```

## 编译与运行

### 方式 1：使用 run.sh（推荐）

```bash
# Mock 模式（默认）
bash run.sh

# 真实模式（需要修改 run.sh 中的 USE_MOCK=OFF）
# 编辑 run.sh，将 -DUSE_MOCK=ON 改为 -DUSE_MOCK=OFF
bash run.sh
```

### 方式 2：使用 aclnn_test.py

```bash
# Mock 模式（默认）
python aclnn_test.py --mock

# 真实模式（需要 NPU 环境）
python aclnn_test.py --real
```

### 方式 3：手动编译

```bash
# 1. 创建构建目录
mkdir -p build && cd build

# 2. CMake 配置（Mock 模式）
cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE -DUSE_MOCK=ON

# 3. 编译
make

# 4. 运行
./bin/test_aclnn_reduce_sum_without_none
```

## 测试用例覆盖（Phase 1 - L0 级别）

### 数据类型测试
- ✅ FP32 数据类型基础功能
- ✅ FP16 数据类型基础功能
- ✅ BF16 数据类型基础功能

### 维度测试
- ✅ 1D 张量归约
- ✅ 2D 张量归约
- ✅ 3D 张量归约

### axes 参数测试
- ✅ 单轴归约（轴0）
- ✅ 多轴归约（轴0和轴1）
- ✅ 负索引（轴-1）
- ✅ 空 axes（不归约）

### keep_dims 参数测试
- ✅ keep_dims=false
- ✅ keep_dims=true

### NaN 处理测试
- ✅ 包含 NaN 的输入
- ✅ 全 NaN 输入
- ✅ 无 NaN 输入

### 特殊值测试
- ✅ 包含 Inf 的输入

**总计**：16 个测试用例

## 精度标准

| 数据类型 | diff_thd | pct_thd |
|----------|----------|---------|
| FP16     | 0.001    | 0.001   |
| BF16     | 0.004    | 0.004   |
| FP32     | 0.0001   | 0.0001  |

## 测试输出

测试执行后会输出：

1. **测试用例详情**：每个测试用例的输入 shape、axes、keep_dims、输出 shape 等
2. **精度比对结果**：最大绝对误差、最大相对误差、超阈值元素数、超阈值比例
3. **测试结果统计**：总测试用例数、通过数、失败数、通过率

## Golden 生成器

`golden_generator.py` 提供了使用 PyTorch 的 `torch.nansum` 生成标杆结果的功能：

```bash
# 生成 golden 测试用例
python golden_generator.py

# 输出：golden_test_cases.json
```

## 环境要求

### Mock 模式
- CANN 软件包（仅需要 ACL 基础库）
- C++11 或更高版本
- CMake 3.14 或更高版本

### 真实模式
- CANN 软件包（完整安装）
- NPU 设备（Ascend910B）
- C++11 或更高版本
- CMake 3.14 或更高版本

## 下一步

- [ ] Phase 2：L1 级别用例（边界条件、广播、完整 dtype）
- [ ] Phase 3：性能用例 + 精度回归用例

## 参考文档

- [测试设计文档](../../docs/TEST_DESIGN.md)
- [测试用例表](../../docs/test_cases.csv)
- [算子调用文档](../../../docs/zh/invocation/op_invocation.md)
