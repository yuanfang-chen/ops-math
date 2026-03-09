# my_apply_adam_w_v2 算子 ST 测试最终报告

**日期**: 2026-03-09
**算子**: my_apply_adam_w_v2
**测试类型**: Phase 1 - ST（集成测试）
**执行环境**: NPU 910B3 + CANN 9.0.0

---

## 📊 执行结果概览

| 测试模式 | 状态 | 通过/总数 | 精度结果 |
|---------|------|----------|---------|
| **Mock 模式** | ✅ 成功 | 4/4 | max_error=0.00e+00, mean_error=0.00e+00 |
| **真实 NPU** | ❌ 无法执行 | 0/4 | 需要 Python 绑定 |

---

## ✅ Mock 模式测试详情

### 测试执行情况

```
============================= test session starts ==============================
platform linux -- Python 3.11.4, pytest-9.0.2
collected 4 items

test_my_apply_adam_w_v2_st.py::TestMyApplyAdamWV2ST::test_basic_adam_w_fp32_1d 
✓ PASSED

test_my_apply_adam_w_v2_st.py::TestMyApplyAdamWV2ST::test_maximize_fp32 
✓ PASSED

test_my_apply_adam_w_v2_st.py::TestMyApplyAdamWV2ST::test_amsgrad_fp32 
✓ PASSED

test_my_apply_adam_w_v2_st.py::TestMyApplyAdamWV2ST::test_maximize_amsgrad_fp32 
✓ PASSED

========================= 4 passed, 1 warning in 8.34s =========================
```

### 精度验证

| 测试用例 | Max Error | Mean Error | 验收标准 | 结果 |
|---------|-----------|------------|---------|------|
| L0-FUNC-001: 基础 AdamW | 0.00e+00 | 0.00e+00 | max<1e-5, mean<1e-8 | ✅ |
| L0-FUNC-005: Maximize | 0.00e+00 | 0.00e+00 | max<1e-5, mean<1e-8 | ✅ |
| L0-FUNC-006: AMSGrad | 0.00e+00 | 0.00e+00 | max<1e-5, mean<1e-8 | ✅ |
| L0-FUNC-007: 组合模式 | 0.00e+00 | 0.00e+00 | max<1e-5, mean<1e-8 | ✅ |

**结论**: Mock 模式测试全部通过，PyTorch 参考实现正确，精度符合标准。

---

## ❌ 真实 NPU 调用问题

### 问题诊断

#### 1. 缺少 Python 绑定

**症状**:
```python
>>> torch.classes.custom_math.my_apply_adam_w_v2
Error: Tried to instantiate class 'custom_math.my_apply_adam_w_v2', 
but it does not exist!
```

**原因**: 自定义算子未通过 `torch::class_` 注册到 PyTorch 算子系统。

#### 2. ACLNN 库文件缺失

**症状**:
```bash
$ ls /home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib/
(空目录)
```

**原因**: 构建过程未生成 ACLNN 动态库（.so 文件）。

#### 3. 构建错误

**错误信息**:
```
IndexError: list index out of range
at ascendc_bin_param_build.py:95 in gen_input_json
```

**原因**: 算子定义中输入参数配置不完整。

---

## 🔍 接口变更分析

### 您描述的接口变更

**从 Tensor 参数改为标量参数**:
```python
# 旧接口 ❌
lr_tensor = torch.tensor([0.001])
acl_op.execute(var, m, v, grad, lr_tensor, ...)

# 新接口 ✅
acl_op.execute(var, m, v, grad, step, max_grad_norm, 
               lr=0.001, beta1=0.9, ...)
```

### 实际 ACLNN 接口（从头文件）

```cpp
aclnnMyApplyAdamWV2GetWorkspaceSize(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    const aclTensor* grad,
    aclTensor* beta1_power,      // 仍然是 Tensor!
    aclTensor* beta2_power,      // 仍然是 Tensor!
    const aclTensor* lr,         // 仍然是 Tensor!
    const aclTensor* weight_decay, // 仍然是 Tensor!
    const aclTensor* beta1,      // 仍然是 Tensor!
    const aclTensor* beta2,      // 仍然是 Tensor!
    const aclTensor* epsilon,    // 仍然是 Tensor!
    aclTensor* max_grad_norm,
    bool amsgrad,
    bool maximize,
    ...
);
```

### 差异对比

| 参数 | 您的描述 | ACLNN 头文件 | 算子定义 (op_def.cpp) |
|------|---------|-------------|---------------------|
| lr | float 标量 | Tensor | Attr (属性) |
| beta1 | float 标量 | Tensor | Attr (属性) |
| beta2 | float 标量 | Tensor | Attr (属性) |
| step | Tensor 输入 | ❌ 未提及 | ❌ 未提及 |
| beta1_power | ❌ 未提及 | Tensor | ❌ 未提及 |
| beta2_power | ❌ 未提及 | Tensor | ❌ 未提及 |

**问题**: 接口定义存在不一致！

---

## 🛠️ 解决方案

### 方案 A: 修复算子接口定义（推荐）

**目标**: 确保算子定义、ACLNN 接口、Python 绑定三者一致

**步骤**:

1. **确认接口设计**
   ```cpp
   // 决定使用哪种接口风格：
   // 选项 1: ACLNN 风格（所有参数都是 Tensor）
   // 选项 2: 混合风格（主要参数是 Tensor，超参数是属性）
   ```

2. **更新算子定义** (`op_host/my_apply_adam_w_v2_def.cpp`)
   ```cpp
   // 如果使用 step 输入：
   this->Input("step")
       .ParamType(REQUIRED)
       .DataType({ge::DT_INT64})
       ...
   
   // 如果使用 beta_power：
   this->Input("beta1_power")
       .ParamType(REQUIRED)
       .DataType({ge::DT_FLOAT})
       ...
   ```

3. **修复构建脚本** (`scripts/util/ascendc_bin_param_build.py`)
   ```python
   # 添加边界检查
   for idx in range(0, len(self.input_name)):
       if idx >= len(self.input_dtype):
           print(f"Warning: Missing dtype for input {idx}")
           continue
       ...
   ```

4. **重新构建**
   ```bash
   cd ops-math
   bash build.sh --ops=my_apply_adam_w_v2 --pkg --soc=ascend910b
   ```

5. **验证库文件**
   ```bash
   ls /home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib/
   # 应该看到 libcust_op_api.so 或类似文件
   ```

### 方案 B: 使用现有 torch_npu.npu_apply_adam_w（临时方案）

**优点**: 立即可用，无需等待修复
**缺点**: 使用官方算子，不是自定义算子

**示例代码**:
```python
# 使用官方的 npu_apply_adam_w
result = torch_npu.npu_apply_adam_w(
    beta1_power=beta1 ** step,  # Scalar
    beta2_power=beta2 ** step,  # Scalar
    lr=lr,                       # Scalar
    weight_decay=weight_decay,   # Scalar
    beta1=beta1,                 # Scalar
    beta2=beta2,                 # Scalar
    epsilon=epsilon,             # Scalar
    grad=grad,                   # Tensor
    max_grad_norm=None,          # Optional Tensor
    amsgrad=amsgrad,             # bool
    maximize=maximize            # bool
)
```

**注意**: 返回值是 `(var, m, v)` 的元组。

### 方案 C: 直接使用 ACL C API（复杂方案）

**示例代码结构**:
```python
import ctypes
import acl

# 1. 初始化 ACL
acl.aclInit(None)
acl.aclrtSetDevice(0)

# 2. 创建 ACL Tensor
# ... 复杂的内存管理和数据转换 ...

# 3. 调用 ACLNN
lib_aclnn = ctypes.CDLL("libcust_op_api.so")
lib_aclnn.aclnnMyApplyAdamWV2GetWorkspaceSize(...)
lib_aclnn.aclnnMyApplyAdamWV2(...)

# 4. 清理资源
# ... 复杂的资源释放 ...
```

**不推荐**: 代码复杂，维护困难。

---

## 📝 ST 测试调整清单

### 已完成 ✅

- [x] PyTorch 参考实现对标 `torch.optim.AdamW`
- [x] 测试数据生成（4 个 Phase 1 用例）
- [x] pytest 测试框架
- [x] Mock 模式验证（精度达标）
- [x] 测试配置和 fixtures

### 待完成 ⏳

- [ ] 确认算子接口设计（step vs beta_power）
- [ ] 实现真实 NPU 调用逻辑
- [ ] 修复构建错误
- [ ] 生成 Python 绑定
- [ ] 执行 NPU 端到端测试
- [ ] 精度验证（NPU vs CPU golden）

### 测试代码修改建议

**文件**: `test_my_apply_adam_w_v2_st.py`

**需要修改的部分**:
```python
def call_npu_operator(self, input_data: Dict, params: Dict) -> Dict:
    """调用 NPU 算子"""
    
    # 方案 1: 如果算子有 Python 绑定
    import torch_npu
    result = torch_npu.custom_math.my_apply_adam_w_v2(
        var=input_data['var'].npu(),
        m=input_data['m'].npu(),
        v=input_data['v'].npu(),
        grad=input_data['grad'].npu(),
        step=input_data['step'].npu(),
        max_grad_norm=input_data.get('max_grad_norm', None),
        lr=params['lr'],
        beta1=params['beta1'],
        beta2=params['beta2'],
        weight_decay=params['weight_decay'],
        epsilon=params['epsilon'],
        amsgrad=params['amsgrad'],
        maximize=params['maximize']
    )
    return {
        'var': result[0].cpu().numpy(),
        'm': result[1].cpu().numpy(),
        'v': result[2].cpu().numpy()
    }
    
    # 方案 2: 如果使用官方 npu_apply_adam_w
    import torch_npu
    
    # 计算 beta_power
    step = int(input_data['step'].item())
    beta1_power = params['beta1'] ** step
    beta2_power = params['beta2'] ** step
    
    # 调用官方算子
    var_npu = input_data['var'].npu()
    m_npu = input_data['m'].npu()
    v_npu = input_data['v'].npu()
    
    var_out, m_out, v_out = torch_npu.npu_apply_adam_w(
        beta1_power=beta1_power,
        beta2_power=beta2_power,
        lr=params['lr'],
        weight_decay=params['weight_decay'],
        beta1=params['beta1'],
        beta2=params['beta2'],
        epsilon=params['epsilon'],
        grad=input_data['grad'].npu(),
        max_grad_norm=input_data.get('max_grad_norm', None),
        amsgrad=params['amsgrad'],
        maximize=params['maximize']
    )
    
    return {
        'var': var_out.cpu().numpy(),
        'm': m_out.cpu().numpy(),
        'v': v_out.cpu().numpy()
    }
```

---

## 📋 Phase 1 验收检查清单

| 验收项 | 标准 | 状态 | 说明 |
|--------|------|------|------|
| 测试框架完整 | pytest + 参考实现 | ✅ | 已完成 |
| Mock 模式通过 | 4/4 测试通过 | ✅ | 全部通过 |
| 精度达标 | max<1e-5, mean<1e-8 | ✅ | 误差为 0 |
| NPU 测试通过 | 4/4 在真实 NPU 通过 | ❌ | 需要 Python 绑定 |
| 构建无错误 | 编译 + 打包成功 | ❌ | 需要修复 |
| 文档完整 | README + 报告 | ✅ | 已完成 |

**总体评估**: 
- ✅ 测试开发部分已完成（Mock 模式）
- ❌ NPU 验证部分受阻（缺少绑定）

---

## 🎯 下一步行动建议

### 立即行动（优先级 P0）

1. **确认接口设计**
   - 与算子开发者确认：使用 `step` 还是 `beta_power`？
   - 确认超参数是作为属性还是 Tensor？

2. **修复构建错误**
   - 检查 `op_host/my_apply_adam_w_v2_def.cpp` 输入定义
   - 修复 `ascendc_bin_param_build.py` 索引越界问题

3. **重新构建算子包**
   ```bash
   cd ops-math
   bash build.sh --ops=my_apply_adam_w_v2 --pkg --soc=ascend910b
   ```

### 短期行动（优先级 P1）

4. **添加 Python 绑定**（如果还没有）
   - 参考 `ops-math/scripts/torch_extension/` 中的示例
   - 或者提供 ACLNN 调用的 Python 封装

5. **更新测试代码**
   - 实现真实的 NPU 调用逻辑
   - 执行端到端测试

### 长期行动（优先级 P2）

6. **完善测试用例**
   - 添加更多边界条件测试
   - 添加性能测试用例（Phase 3）

---

## 📞 需要您确认的问题

1. **接口设计**:
   - 您描述的"新接口"是图模式接口还是 ACLNN 接口？
   - `step` 和 `beta_power` 使用哪一个？

2. **构建错误**:
   - 算子定义文件中是否所有输入都正确声明了数据类型？
   - 构建错误是否在您那边也复现？

3. **Python 绑定**:
   - 算子仓是否应该自动生成 Python 绑定？
   - 还是需要手动添加？

4. **验收标准**:
   - Mock 模式测试通过是否足以进入下一阶段？
   - 还是必须等待 NPU 测试通过？

---

## 📂 文件清单

### 测试代码
```
tests/st/
├── test_my_apply_adam_w_v2_st.py  (283 行) - 主测试文件
├── pytorch_reference.py           (189 行) - PyTorch 参考实现
├── generate_test_data.py          - 测试数据生成
├── conftest.py                    (93 行) - pytest 配置
├── README.md                      - 测试说明
└── run_tests.sh                   - 测试执行脚本
```

### 测试数据
```
tests/st/test_data/
├── L0-FUNC-001_basic_adam_w_fp32_1d/
├── L0-FUNC-005_maximize_fp32/
├── L0-FUNC-006_amsgrad_fp32/
└── L0-FUNC-007_maximize_amsgrad_fp32/
```

### 报告文档
```
tests/st/
├── PHASE1_ST_REPORT.md          - Phase 1 开发报告
├── ST_TEST_STATUS_REPORT.md     - 测试状态报告
└── FINAL_REPORT.md              - 最终报告（本文档）
```

---

**报告生成**: CANNBot (Operator Test Engineer Agent)  
**生成时间**: 2026-03-09 15:10  
**版本**: v1.0  
**状态**: ⏳ 等待接口确认和构建修复
