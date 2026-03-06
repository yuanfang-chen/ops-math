# MyTensorEqual 算子

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

---

## 功能说明

- **接口功能**：计算两个 Tensor 是否有相同的大小和元素，返回一个 Bool 类型
- **计算表达式**：`out = (self == other) ? True : False`

---

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
|--------|-----------|------|----------|----------|-------------|
| self | 输入 | 第一个输入 Tensor | FLOAT16、FLOAT、BFLOAT16、INT8、INT16、INT32 | ND | - |
| other | 输入 | 第二个输入 Tensor | 同 self | ND | - |
| out | 输出 | 比较结果 | BOOL | ND | [1] |

---

## 支持的数据类型

| 数据类型 | 精度保证 | 实现方案 |
|---------|---------|---------|
| **half (FP16)** | 浮点精度 | Sub → Abs → ReduceMax |
| **float (FP32)** | 浮点精度 | Sub → Abs → ReduceMax |
| **bfloat16_t (BF16)** | 完全无损 | Cast → float → Sub → Abs → ReduceMax |
| **int8_t** | 完全无损 | Cast → half → Sub → Abs → ReduceMax |
| **int16_t** | 完全无损 | Sub(int) → Cast → float → Abs → ReduceMax |
| **int32_t** | 几乎无损 | Sub(int) → Cast → float → Abs → ReduceMax |

---

## 约束说明

- 输入 Tensor 维度不超过 8 维
- 输出 Tensor 的 shape 必须为 [1]
- self 和 other 的数据类型必须相同

---

## 编译说明

```bash
# 进入 ops-math 目录
cd /mnt/workspace/gitCode/cann/ascendc-agent/examples/operator-develop-agents/ops-math

# 加载 CANN 环境
source /home/developer/Ascend/ascend-toolkit/set_env.sh

# 编译算子（包含 kernel binary）
bash build.sh --ops=my_tensor_equal --soc=ascend910b --pkg -j8

# 安装算子（使用默认路径）
./build_out/cann-ops-math-custom_linux-aarch64.run --quiet
```

---

## 测试说明

### UT 测试

```bash
# 编译 UT 测试
bash build.sh -u --ops=my_tensor_equal --noexec -j4

# 运行 op_host UT 测试
./build/tests/ut/op_host/math_op_host_ut --gtest_filter="*my_tensor_equal*"

# 运行 op_api UT 测试
./build/tests/ut/op_api/math_op_api_ut --gtest_filter="*my_tensor_equal*"
```

### ST 测试

```bash
# 加载算子环境
source /tmp/custom_ops_my_tensor_equal/vendors/custom_math/bin/set_env.bash

# 编译 ST 测试
cd /mnt/workspace/gitCode/cann/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_tensor_equal/tests/st/aclnn/build
rm -rf * && cmake .. && make -j4

# 运行 ST 测试
./test_aclnn_my_tensor_equal

# 运行 Python 批量测试
cd /mnt/workspace/gitCode/cann/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_tensor_equal/tests/st
python3 aclnn_test.py
```

---

## 性能信息

### 流水线优化

本算子实现了 **流水线并行优化**（Phase 3 优化），CopyIn 和 Compute 可并行执行。

**优化效果**（实测）：
- 128³ FLOAT: +14.9%
- 2048² FLOAT: +12.1%
- 2048² FLOAT16: +2.3%

### 性能数据（Ascend910B msprof实测）

| Shape | Dtype | Task(μs) | Vector(μs) | MTE2(μs) | MTE2% |
|-------|-------|----------|------------|----------|-------|
| 4096×4096 | FLOAT | 114.00 | 44.33 | 97.64 | 85.7% |
| 4096×4096 | FLOAT16 | 70.00 | 26.07 | 54.95 | 78.5% |
| 2048×2048 | FLOAT | 39.84 | 11.19 | 27.84 | 69.9% |
| 2048×2048 | FLOAT16 | 25.70 | - | - | 63.0% |
| 128×128×128 | FLOAT | 29.56 | 5.65 | 17.43 | 58.9% |

### 精度保证

| 数据类型 | 方案 | 精度 |
|---------|------|------|
| FP16/FLOAT | Sub→Abs→ReduceMax | ✅ 无损 |
| int8_t | Cast→Sub→Abs→ReduceMax | ✅ 无损 |
| int16_t/int32_t | Sub→Cast | ✅ 无损 |

---

## 文档索引

| 文档 | 说明 |
|------|------|
| [DEVELOPMENT_LOG.md](./DEVELOPMENT_LOG.md) | 开发日志 |
| [docs/MyTensorEqual_REQUIREMENT_ANALYSIS.md](./docs/MyTensorEqual_REQUIREMENT_ANALYSIS.md) | 需求分析 |
| [docs/MyTensorEqual_DETAILED_DESIGN.md](./docs/MyTensorEqual_DETAILED_DESIGN.md) | 详细设计 |
| [docs/MyTensorEqual_TEST_DESIGN.md](./docs/MyTensorEqual_TEST_DESIGN.md) | 测试设计 |
| [docs/MyTensorEqual_PRECISION_ACCEPTANCE_REPORT.md](./docs/MyTensorEqual_PRECISION_ACCEPTANCE_REPORT.md) | 精度验收报告 |
| [docs/MyTensorEqual_PERFORMANCE_REPORT.md](./docs/MyTensorEqual_PERFORMANCE_REPORT.md) | 性能报告 |
| [docs/DATA_TYPE_PRECISION_ANALYSIS.md](./docs/DATA_TYPE_PRECISION_ANALYSIS.md) | 数据类型精度分析 |

---

## 版本信息

| 版本 | 日期 | 说明 |
|------|------|------|
| v1.1 | 2026-03-06 | Phase 3 性能优化版（流水线并行） |
| v1.0 | 2026-03-05 | 基础功能版 |

---

## 核心创新点

1. **无损精度方案**：先 Sub 再 Cast，充分利用整数运算的精确性，避免 Cast 带来的精度损失
2. **流水线并行优化**：CopyIn 和 Compute 并行执行，显著提升 AI Core 利用率
3. **多核负载均衡**：支持多核并行，尾块处理优化

---

## 调用示例

```cpp
#include "aclnn_my_tensor_equal.h"

int main() {
    // 初始化 ACL
    aclInit(nullptr);
    
    // 创建输入 Tensor
    std::vector<int64_t> shape = {1024, 1024};
    aclDataType dtype = ACL_FLOAT;
    
    // 调用算子
    aclnnMyTensorEqual(x, y, out);
    
    // 销毁资源
    aclFinalize();
    return 0;
}
```

---

**版本**: v1.1  
**日期**: 2026-03-06  
**状态**: ✅ 上库准备完成