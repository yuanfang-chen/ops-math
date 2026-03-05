---
name: ascendc-test
description: AscendC算子白盒测试设计与执行，使用aclnnTools框架测试。覆盖执行路径、边界条件、数据类型、形状组合等。触发场景：用户提到"白盒测试"、"测试用例"、"边界测试"、"测试验证"、"帮我测试"等，或在算子开发完成后需要验证功能正确性。
---

# AscendC 算子白盒测试

## 测试框架

测试在 `aclnnTools/` 目录下进行，使用 `aclnnTools` 类调用算子，用 `data_compare()` 验证结果。

**核心组件**：
- `aclnn_tools.py`: `aclnnTools` 类，封装算子调用
- `compare.py`: `data_compare()` 函数，对比张量
- `example.py`: 测试脚本模板

## 执行流程

### Step 1: 分析算子实现

#### 1.1 读取设计文档
- 读取 `DESIGN.md`（如有），理解 tilingKey 设计
- 从 `op_host/*_tiling.cpp` 提取边界阈值和分块参数

#### 1.2 提取关键信息
```cpp
// 从常量定义提取阈值
constexpr uint64_t MAX_* = ...;
constexpr uint64_t *_BLOCK_LENGTH = ...;

// 从条件判断提取边界
if (param <= threshold) { ... }
```

### Step 2: 设计测试用例

#### 2.1 tilingKey 覆盖
为每个 tilingKey 至少生成 1 个测试用例

#### 2.2 边界条件测试
- `threshold - 1`：刚好不触发
- `threshold`：边界值
- `threshold + 1`：刚好触发

#### 2.3 数据类型组合
从 README 提取支持的 dtype，进行组合测试

#### 2.4 分块逻辑测试
- 无尾块（total % blockLength == 0）
- 有尾块（total % blockLength != 0）
- 只有尾块（total < blockLength）

### Step 3: 编写测试脚本

在 `aclnnTools/` 目录下创建测试脚本：

```python
# aclnnTools/test_<op_name>.py
import torch
import torch_npu
from aclnn_tools import aclnnTools
from compare import data_compare

def run_npu():
    """调用NPU算子"""
    # 构造输入数据
    var = torch.randn(shape, dtype=torch.float16).npu()
    indices = torch.randint(0, dim, indices_shape, dtype=torch.int64).npu()

    # 调用算子
    aclnn_tools = aclnnTools(op_name="OpName", device_id=0).inplace()
    aclnn_tools.init_data(
        inputs=[var, indices, ...],
        output_shapes=[output_shape],
        output_dtypes=[torch.float16]
    )
    return aclnn_tools.call()

def run_golden():
    """计算参考结果（可用TensorFlow/PyTorch）"""
    # 实现参考计算逻辑
    ...

if __name__ == "__main__":
    npu_result = run_npu()
    golden_result = run_golden()
    data_compare(golden_result, npu_result, rel_thresh=0.001)
```

### Step 4: 执行测试

```bash
# 1. 编译安装
source /home/developer/Ascend/cann-9.0.0/set_env.sh
bash build.sh --pkg --soc=ascend910b --ops=<算子名>
bash ./build_out/cann-ops-nn-custom-linux.aarch64.run

# 2. 清理旧进程（重要！）
pgrep -f "test_" && pkill -f -9 "test_"

# 3. 运行测试
cd aclnnTools
python3 test_<op_name>.py
```

## aclnnTools 使用说明

### 基本用法
```python
from aclnn_tools import aclnnTools
from compare import data_compare

# 创建实例并调用算子
tool = aclnnTools(op_name="OpName", device_id=0)
tool.init_data(inputs=[...], output_shapes=[...], output_dtypes=[...])
result = tool.call()

# 对比结果
data_compare(expected, actual, rel_thresh=0.001)
```

### inplace 模式
```python
# 对于原地修改的算子
tool = aclnnTools(op_name="OpName", device_id=0).inplace()
```

## 测试检查清单

```
□ 1. 代码分析
    □ tilingKey 映射表
    □ 边界阈值列表
    □ 分块参数

□ 2. 测试用例覆盖
    □ 每个 tilingKey 至少 1 个用例
    □ 边界值测试
    □ 数据类型组合

□ 3. 测试执行
    □ 编译安装完成
    □ 清理旧进程
    □ 测试通过
```

## 边界值提取规则

| 模式 | 类型 | 示例 |
|------|------|------|
| `constexpr uint64_t MAX_*` | 常量阈值 | `MAX_LENGTH = 1024` |
| `<= [0-9]+` | 比较阈值 | `if (size <= 4096)` |
| `blockLength/ALIGN_NUM` | 对齐参数 | `BLOCK_LENGTH = 4096` |

## Skill 配合

- `/code-review`: 测试前检视代码
- `/doc-update`: 测试后更新文档
- `/git-commit`: 测试通过后提交
