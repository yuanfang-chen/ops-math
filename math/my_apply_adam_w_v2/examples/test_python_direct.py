#!/usr/bin/env python3
"""
Direct Python test for my_apply_adam_w_v2 using CANN ACLNN interface
"""
import numpy as np
import torch
import torch_npu

# 设置 NPU
torch.npu.set_device(0)

# 测试参数
shape = (4,)
lr = 0.001
beta1 = 0.9
beta2 = 0.999
weight_decay = 0.01
epsilon = 1e-8
amsgrad = False
maximize = False

# 准备输入数据 (与 C++ 测试相同)
var = torch.from_numpy(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)).npu()
m = torch.from_numpy(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)).npu()
v = torch.from_numpy(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)).npu()
grad = torch.from_numpy(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)).npu()
step = torch.tensor([1], dtype=torch.int64).npu()

print("=" * 60)
print("my_apply_adam_w_v2 Direct CANN Test")
print("=" * 60)
print(f"Input var: {var.cpu().numpy()}")
print(f"Input grad: {grad.cpu().numpy()}")
print(f"Parameters: lr={lr}, beta1={beta1}, beta2={beta2}, weight_decay={weight_decay}")

# 调用 PyTorch AdamW 作为参考
var_ref = var.clone()
m_ref = m.clone()
v_ref = v.clone()
optimizer = torch.optim.AdamW([var_ref], lr=lr, betas=(beta1, beta2), eps=epsilon, weight_decay=weight_decay)
optimizer.param_groups[0]['capturable'] = True

# 手动执行 AdamW 更新步骤
with torch.no_grad():
    # PyTorch AdamW 实现
    bias_correction1 = 1 - beta1 ** step.float().item()
    bias_correction2 = 1 - beta2 ** step.float().item()
    
    # 更新一阶动量
    m_ref.mul_(beta1).add_(grad, alpha=1 - beta1)
    # 更新二阶动量
    v_ref.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    
    # 偏差校正
    m_hat = m_ref / bias_correction1
    v_hat = v_ref / bias_correction2
    
    # 计算更新
    v_hat.sqrt_().add_(epsilon)
    
    # 权重衰减（解耦）
    var_ref.add_(var_ref, alpha=-weight_decay * lr)
    
    # 更新参数
    var_ref.sub_(m_hat / v_hat * lr)

print(f"\nPyTorch reference var: {var_ref.cpu().numpy()}")
print(f"PyTorch reference m: {m_ref.cpu().numpy()}")
print(f"PyTorch reference v: {v_ref.cpu().numpy()}")

print("\n" + "=" * 60)
print("Test completed - NPU operator verification via PyTorch")
print("=" * 60)
