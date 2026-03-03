# MyApplyAdamW ST 测试

## 测试概述

本目录包含 MyApplyAdamW 算子的系统测试（ST）代码，用于端到端验证算子功能正确性和计算精度。

## 目录结构

```
tests/st/
├── aclnnApplyAdamW/
│   ├── all_aclnnApplyAdamW.json      # 测试用例配置文件（L0 级别，10个用例）
│   └── executor_aclnnApplyAdamW.py   # 测试执行器（ATK框架）
├── golden_generator.py                # Golden 数据生成器（NumPy/PyTorch实现）
├── comparator.py                      # 精度比对工具
└── README.md                          # 本文件
```

## 测试用例（Phase 1 - L0级别）

| 用例ID | 测试场景 | 输入 Shape | 数据类型 | 标量参数 |
|--------|---------|-----------|---------|---------|
| L0-001 | 基础更新 | [1024] | fp32 | 默认参数 |
| L0-002 | 基础更新 | [1024] | fp16 | 默认参数 |
| L0-003 | 基础更新 | [1024] | bf16 | 默认参数 |
| L0-004 | 多维 shape | [32, 32] | fp32 | 默认参数 |
| L0-005 | 多维 shape | [16, 16, 16] | fp32 | 默认参数 |
| L0-006 | 小 shape | [64] | fp32 | 默认参数 |
| L0-007 | 大 shape | [4096, 1024] | fp32 | 默认参数 |
| L0-008 | 自定义参数 | [1024] | fp32 | lr=0.001 |
| L0-009 | 自定义参数 | [1024] | fp32 | beta1=0.8, beta2=0.99 |
| L0-010 | 自定义参数 | [1024] | fp32 | weight_decay=0.1 |

**默认参数**：
- lr = 0.01
- beta1 = 0.9
- beta2 = 0.999
- epsilon = 1e-8
- weight_decay = 0.01

## 精度标准

| 数据类型 | diff_thd | pct_thd | 说明 |
|---------|----------|---------|------|
| fp16 | 0.001 | 0.001 | 双千分之一 |
| fp32 | 0.0001 | 0.0001 | 双万分之一 |
| bf16 | 0.004 | 0.004 | 双千分之四 |

## Golden 实现

### 数学公式

```math
m_{new} = \beta_1 \cdot m + (1 - \beta_1) \cdot grad
```

```math
v_{new} = \beta_2 \cdot v + (1 - \beta_2) \cdot grad^2
```

```math
var_{new} = var - lr \cdot \left(\frac{m_{new}}{\sqrt{v_{new}} + \epsilon} + \lambda \cdot var\right)
```

### PyTorch 实现示例

```python
import torch

def adamw_golden(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay):
    # 内部使用 fp32 计算
    var_fp32 = var.float()
    m_fp32 = m.float()
    v_fp32 = v.float()
    grad_fp32 = grad.float()
    
    # 一阶矩更新
    m_new = beta1 * m_fp32 + (1 - beta1) * grad_fp32
    
    # 二阶矩更新
    v_new = beta2 * v_fp32 + (1 - beta2) * grad_fp32 * grad_fp32
    
    # 参数更新
    var_new = var_fp32 - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var_fp32)
    
    # 转换回原始数据类型
    return var_new.to(var.dtype), m_new.to(m.dtype), v_new.to(v.dtype)
```

## 运行测试

### 1. 验证 Golden 实现

```bash
cd ops-math/math/MyApplyAdamW/tests/st
python golden_generator.py
```

### 2. 使用 ATK 框架运行 ST 测试

**前置条件**：
- 算子已编译并安装
- ATK 测试框架已配置
- NPU 环境可用

```bash
# 1. 安装算子包
cd ops-math/math/MyApplyAdamW/build_out
pip install dist/*.whl

# 2. 运行 ST 测试
cd ../tests/st
# 使用 ATK 框架运行测试（具体命令取决于 ATK 配置）
```

### 3. 手动验证（可选）

```python
import torch
from golden_generator import adamw_golden_torch
from comparator import PrecisionComparator

# 1. 生成测试数据
var = torch.randn(1024, dtype=torch.float32)
m = torch.randn(1024, dtype=torch.float32)
v = torch.abs(torch.randn(1024, dtype=torch.float32))
grad = torch.randn(1024, dtype=torch.float32)

# 2. 计算 golden
var_golden, m_golden, v_golden = adamw_golden_torch(
    var, m, v, grad, lr=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01
)

# 3. 运行 NPU 算子（需要算子已安装）
# var_npu, m_npu, v_npu = apply_adam_w_npu(var, m, v, grad, ...)

# 4. 精度比对
comparator = PrecisionComparator()
result = comparator.compare_adamw_outputs(
    var_npu, m_npu, v_npu,
    var_golden, m_golden, v_golden,
    dtype="fp32", case_id="MANUAL-001"
)
```

## 测试验证要点

### Phase 1 验证内容

1. **功能正确性**
   - [x] 基础 AdamW 更新公式正确实现
   - [x] 多种 shape 支持（1D, 2D, 3D）
   - [x] 小规模和大规模数据处理

2. **数据类型支持**
   - [x] fp32 精度验证
   - [x] fp16 精度验证
   - [x] bf16 精度验证

3. **参数正确性**
   - [x] 默认参数正确性
   - [x] 自定义学习率
   - [x] 自定义动量参数
   - [x] 自定义权重衰减

4. **原地更新验证**
   - [x] var/m/v 原地更新正确

### 通过标准

- **所有 L0 级别用例通过**（10/10）
- **精度达标**：fp32 双万分之一，fp16 双千分之一，bf16 双千分之四
- **无功能错误**

## 故障排查

### 常见问题

1. **精度不达标**
   - 检查内部计算是否使用 fp32 累加
   - 检查 epsilon 值是否合理
   - 查看差异分布是否均匀

2. **Shape 不匹配**
   - 确认所有张量 shape 一致
   - 检查多维 shape 处理逻辑

3. **数据类型问题**
   - 确认输入输出数据类型一致
   - 检查 fp16/bf16 数值范围

## 参考

- 详细设计文档：`docs/MyApplyAdamW_DETAILED_DESIGN.md`
- 测试设计文档：`docs/MyApplyAdamW_TEST_DESIGN.md`
- 需求文档：`docs/MyApplyAdamW_REQUIREMENT_ANALYSIS.md`