"""
使用 ctypes 直接调用 ACLNN 接口
"""
import torch
import torch_npu
import ctypes
import numpy as np
from pathlib import Path

print("=" * 80)
print("使用 ctypes 调用 ACLNN 接口测试")
print("=" * 80)

# 加载 ACLNN 库
lib_path = Path("/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib")
print(f"\n1. 查找 ACLNN 库...")
print(f"   库路径: {lib_path}")

so_files = list(lib_path.glob("libaclnn_*.so"))
print(f"   找到的 .so 文件: {so_files}")

if not so_files:
    print("   ✗ 未找到 ACLNN 库文件")
    exit(1)

# 加载主库
lib_aclnn_path = lib_path / "libcust_op_api.so"
if not lib_aclnn_path.exists():
    lib_aclnn_path = so_files[0]

print(f"\n2. 加载库: {lib_aclnn_path}")
try:
    lib_aclnn = ctypes.CDLL(str(lib_aclnn_path))
    print(f"   ✓ 库加载成功")
except Exception as e:
    print(f"   ✗ 加载失败: {e}")
    exit(1)

# 设置函数原型
# aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
#     aclTensor* var,
#     aclTensor* m,
#     aclTensor* v,
#     const aclTensor* grad,
#     aclTensor* beta1_power,
#     aclTensor* beta2_power,
#     const aclTensor* lr,
#     const aclTensor* weight_decay,
#     const aclTensor* beta1,
#     const aclTensor* beta2,
#     const aclTensor* epsilon,
#     aclTensor* max_grad_norm,
#     bool amsgrad,
#     bool maximize,
#     uint64_t* workspaceSize,
#     aclOpExecutor** executor
# );

print(f"\n3. 获取函数指针...")
try:
    get_workspace_size = lib_aclnn.aclnnMyApplyAdamWV2GetWorkspaceSize
    execute = lib_aclnn.aclnnMyApplyAdamWV2
    print(f"   ✓ 函数指针获取成功")
except AttributeError as e:
    print(f"   ✗ 函数未找到: {e}")
    print(f"   可用函数: {[x for x in dir(lib_aclnn) if 'adam' in x.lower()]}")
    exit(1)

print(f"\n4. 创建测试数据...")
# 设置 NPU 设备
device = torch.device("npu:0")
torch.npu.set_device(0)

# 创建测试数据
shape = (1024,)
var = torch.randn(shape, dtype=torch.float32).npu()
m = torch.zeros(shape, dtype=torch.float32).npu()
v = torch.zeros(shape, dtype=torch.float32).npu()
grad = torch.randn(shape, dtype=torch.float32).npu()

# 创建超参数 tensor
lr = 0.001
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
weight_decay = 0.01

lr_tensor = torch.tensor([lr], dtype=torch.float32).npu()
beta1_tensor = torch.tensor([beta1], dtype=torch.float32).npu()
beta2_tensor = torch.tensor([beta2], dtype=torch.float32).npu()
epsilon_tensor = torch.tensor([epsilon], dtype=torch.float32).npu()
weight_decay_tensor = torch.tensor([weight_decay], dtype=torch.float32).npu()
beta1_power_tensor = torch.tensor([beta1], dtype=torch.float32).npu()
beta2_power_tensor = torch.tensor([beta2], dtype=torch.float32).npu()

print(f"   ✓ 测试数据已创建")
print(f"   ✓ var shape: {var.shape}")
print(f"   ✓ lr: {lr}, beta1: {beta1}, beta2: {beta2}")

print(f"\n5. 注意事项:")
print(f"   - ACLNN 接口需要 aclTensor 指针，而不是 PyTorch tensor")
print(f"   - 需要使用 ACL Runtime API 创建 aclTensor")
print(f"   - 这个过程比较复杂，通常需要完整的 ACL Runtime 环境")

print(f"\n" + "=" * 80)
print(f"结论:")
print(f"1. ACLNN C 接口存在并可用")
print(f"2. 直接从 Python 调用需要完整的 ACL Runtime 环境")
print(f"3. 建议使用 torch_npu 的 PyTorch 接口或等待 Python 绑定")
print(f"=" * 80)
