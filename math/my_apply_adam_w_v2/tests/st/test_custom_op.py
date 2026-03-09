"""
测试调用自定义算子 my_apply_adam_w_v2
"""
import torch
import torch_npu
import numpy as np

print("=" * 80)
print("测试调用自定义算子 my_apply_adam_w_v2")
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
step = torch.tensor([1], dtype=torch.int64).npu()  # step 作为输入
print(f"   ✓ 数据已创建并移到 NPU")

# 准备超参数
lr = 0.001
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
weight_decay = 0.01
amsgrad = False
maximize = False

print(f"\n2. 尝试查找自定义算子 my_apply_adam_w_v2")
print(f"   lr={lr}, beta1={beta1}, beta2={beta2}, weight_decay={weight_decay}")

# 尝试 1: 查找 torch_npu 中是否有我们的算子
print("\n   检查 torch_npu 中的算子...")
custom_ops = [x for x in dir(torch_npu) if 'my_apply' in x.lower()]
print(f"   包含 'my_apply' 的算子: {custom_ops}")

# 尝试 2: 查找 torch.ops 中的算子
print("\n   检查 torch.ops 中的算子...")
if hasattr(torch.ops, 'custom_math'):
    print(f"   ✓ 找到 torch.ops.custom_math")
    ops_list = [x for x in dir(torch.ops.custom_math) if not x.startswith('_')]
    print(f"   可用算子: {ops_list}")
else:
    print(f"   ✗ 未找到 torch.ops.custom_math")
    # 尝试列出所有可用的命名空间
    all_ops = [x for x in dir(torch.ops) if not x.startswith('_')]
    print(f"   可用的命名空间: {all_ops[:20]}")

# 尝试 3: 通过 torch.classes 调用
print("\n   检查 torch.classes.custom_math...")
try:
    # 尝试获取自定义算子
    if hasattr(torch.classes, 'custom_math'):
        print(f"   ✓ torch.classes.custom_math 存在")
        
        # 尝试调用
        print(f"   尝试调用 custom_math.my_apply_adam_w_v2...")
        try:
            # 根据 op_api 定义，尝试调用
            # 输入: var, m, v, grad, step, max_grad_norm(可选)
            # 属性: lr, beta1, beta2, weight_decay, epsilon, amsgrad, maximize
            
            # 尝试方式 1: 直接调用
            result = torch.classes.custom_math.my_apply_adam_w_v2(
                var, m, v, grad, step,
                lr=lr, beta1=beta1, beta2=beta2,
                weight_decay=weight_decay, epsilon=epsilon,
                amsgrad=amsgrad, maximize=maximize
            )
            print(f"   ✓ 成功！返回类型: {type(result)}")
        except Exception as e:
            print(f"   ✗ 调用失败: {e}")
            print(f"      尝试其他参数组合...")
            
            # 尝试方式 2: 使用 max_grad_norm
            try:
                max_grad_norm = torch.tensor([], dtype=torch.float32).npu()  # 空tensor表示None
                result = torch.classes.custom_math.my_apply_adam_w_v2(
                    var, m, v, grad, step, max_grad_norm,
                    lr=lr, beta1=beta1, beta2=beta2,
                    weight_decay=weight_decay, epsilon=epsilon,
                    amsgrad=amsgrad, maximize=maximize
                )
                print(f"   ✓ 成功（带max_grad_norm）！返回类型: {type(result)}")
            except Exception as e2:
                print(f"   ✗ 仍然失败: {e2}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 尝试 4: 检查是否需要使用 torch.jit
print("\n   检查 torch.jit...")
try:
    # 尝试使用 torch.jit.script 或 torch.jit.trace
    print(f"   torch.jit 相关函数: {[x for x in dir(torch.jit) if 'script' in x or 'trace' in x]}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 尝试 5: 直接使用 torch_npu._C 调用
print("\n   检查 torch_npu._C...")
if hasattr(torch_npu, '_C'):
    # 查找算子注册相关的函数
    c_attrs = [x for x in dir(torch_npu._C) if 'custom' in x.lower() or 'op' in x.lower()]
    print(f"   相关属性: {c_attrs[:10]}")

print("\n" + "=" * 80)
print("建议：")
print("1. 检查算子是否正确注册")
print("2. 查看 CANN 官方文档中关于自定义算子调用的说明")
print("3. 检查算子的 Python 绑定是否正确生成")
print("=" * 80)
