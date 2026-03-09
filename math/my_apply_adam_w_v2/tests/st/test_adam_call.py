"""
测试调用 torch_npu.npu_apply_adam_w
"""
import torch
import torch_npu
import numpy as np

print("=" * 80)
print("测试调用 torch_npu.npu_apply_adam_w")
print("=" * 80)

# 设置 NPU 设备
device = torch.device("npu:0")
torch.npu.set_device(0)

# 创建测试数据
shape = (1024,)
print(f"\n1. 创建测试数据 (shape={shape})")
var = torch.randn(shape, dtype=torch.float32).npu()
m = torch.zeros(shape, dtype=torch.float32).npu()
v = torch.zeros(shape, dtype=torch.float32).npu()
grad = torch.randn(shape, dtype=torch.float32).npu()
print(f"   ✓ 数据已创建并移到 NPU")

# 准备超参数（作为标量）
lr = 0.001
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
weight_decay = 0.01
amsgrad = False
maximize = False

# 创建 beta powers (用于 bias correction)
# 根据 ACLNN 接口，这些是 tensor 参数
step = 1
beta1_power = torch.tensor([beta1 ** step], dtype=torch.float32).npu()
beta2_power = torch.tensor([beta2 ** step], dtype=torch.float32).npu()

print(f"\n2. 尝试调用 torch_npu.npu_apply_adam_w")
print(f"   lr={lr}, beta1={beta1}, beta2={beta2}, weight_decay={weight_decay}")

# 尝试不同的调用方式
attempts = []

# 尝试 1: 所有超参数作为标量
print("\n   尝试 1: 超参数作为标量")
try:
    result = torch_npu.npu_apply_adam_w(
        var, m, v, grad,
        beta1_power, beta2_power,
        lr, weight_decay, beta1, beta2, epsilon,
        None,  # max_grad_norm
        amsgrad, maximize
    )
    print(f"   ✗ 成功！返回类型: {type(result)}")
    attempts.append(("标量参数", True, None))
except Exception as e:
    print(f"   ✗ 失败: {e}")
    attempts.append(("标量参数", False, str(e)))

# 尝试 2: 所有超参数作为 tensor
print("\n   尝试 2: 超参数作为 tensor")
try:
    lr_t = torch.tensor([lr], dtype=torch.float32).npu()
    beta1_t = torch.tensor([beta1], dtype=torch.float32).npu()
    beta2_t = torch.tensor([beta2], dtype=torch.float32).npu()
    epsilon_t = torch.tensor([epsilon], dtype=torch.float32).npu()
    weight_decay_t = torch.tensor([weight_decay], dtype=torch.float32).npu()
    
    result = torch_npu.npu_apply_adam_w(
        var, m, v, grad,
        beta1_power, beta2_power,
        lr_t, weight_decay_t, beta1_t, beta2_t, epsilon_t,
        None,  # max_grad_norm
        amsgrad, maximize
    )
    print(f"   ✓ 成功！返回类型: {type(result)}")
    attempts.append(("Tensor参数", True, None))
except Exception as e:
    print(f"   ✗ 失败: {e}")
    attempts.append(("Tensor参数", False, str(e)))

# 尝试 3: 使用关键字参数
print("\n   尝试 3: 使用关键字参数")
try:
    result = torch_npu.npu_apply_adam_w(
        var=var,
        m=m,
        v=v,
        grad=grad,
        beta1_power=beta1_power,
        beta2_power=beta2_power,
        lr=torch.tensor([lr], dtype=torch.float32).npu(),
        weight_decay=torch.tensor([weight_decay], dtype=torch.float32).npu(),
        beta1=torch.tensor([beta1], dtype=torch.float32).npu(),
        beta2=torch.tensor([beta2], dtype=torch.float32).npu(),
        epsilon=torch.tensor([epsilon], dtype=torch.float32).npu(),
        max_grad_norm=None,
        amsgrad=amsgrad,
        maximize=maximize
    )
    print(f"   ✓ 成功！返回类型: {type(result)}")
    attempts.append(("关键字参数", True, None))
except Exception as e:
    print(f"   ✗ 失败: {e}")
    attempts.append(("关键字参数", False, str(e)))

# 尝试 4: 查看官方文档中的参数顺序
print("\n   尝试 4: 参考官方 Adam 算子的参数顺序")
try:
    # 参考 torch_npu.npu_apply_adam 的参数顺序
    # var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon
    lr_t = torch.tensor([lr], dtype=torch.float32).npu()
    beta1_t = torch.tensor([beta1], dtype=torch.float32).npu()
    beta2_t = torch.tensor([beta2], dtype=torch.float32).npu()
    epsilon_t = torch.tensor([epsilon], dtype=torch.float32).npu()
    weight_decay_t = torch.tensor([weight_decay], dtype=torch.float32).npu()
    
    # 尝试不传递 amsgrad 和 maximize
    result = torch_npu.npu_apply_adam_w(
        var, m, v, grad,
        beta1_power, beta2_power,
        lr_t, weight_decay_t, beta1_t, beta2_t, epsilon_t
    )
    print(f"   ✓ 成功！返回类型: {type(result)}")
    attempts.append(("无amsgrad/maximize", True, None))
except Exception as e:
    print(f"   ✗ 失败: {e}")
    attempts.append(("无amsgrad/maximize", False, str(e)))

# 总结
print("\n" + "=" * 80)
print("尝试结果总结:")
print("-" * 80)
for name, success, error in attempts:
    status = "✓ 成功" if success else "✗ 失败"
    print(f"{name:20s}: {status}")
    if not success and error:
        print(f"  错误: {error}")

print("=" * 80)
