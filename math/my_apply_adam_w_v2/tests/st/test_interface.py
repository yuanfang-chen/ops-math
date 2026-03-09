"""
测试脚本：探索 my_apply_adam_w_v2 算子的正确调用方式
"""
import torch
import torch_npu
import numpy as np

print("=" * 80)
print("测试 my_apply_adam_w_v2 算子调用")
print("=" * 80)

# 设置 NPU 设备
device = torch.device("npu:0")
torch.npu.set_device(0)
print(f"✓ NPU 设备已设置: {device}")

# 创建测试数据
print("\n1. 创建测试数据...")
shape = (1024,)
var = torch.randn(shape, dtype=torch.float32).npu()
m = torch.zeros(shape, dtype=torch.float32).npu()
v = torch.zeros(shape, dtype=torch.float32).npu()
grad = torch.randn(shape, dtype=torch.float32).npu()
print(f"   ✓ var shape: {var.shape}, dtype: {var.dtype}")
print(f"   ✓ m shape: {m.shape}, dtype: {m.dtype}")
print(f"   ✓ v shape: {v.shape}, dtype: {v.dtype}")
print(f"   ✓ grad shape: {grad.shape}, dtype: {grad.dtype}")

# 尝试方式 1: 使用 torch_npu.npu.my_apply_adam_w_v2
print("\n2. 尝试调用方式 1: torch_npu.npu.my_apply_adam_w_v2")
try:
    if hasattr(torch_npu.npu, 'my_apply_adam_w_v2'):
        print("   ✓ 找到 torch_npu.npu.my_apply_adam_w_v2")
        # 检查函数签名
        import inspect
        sig = inspect.signature(torch_npu.npu.my_apply_adam_w_v2)
        print(f"   函数签名: {sig}")
    else:
        print("   ✗ 未找到 torch_npu.npu.my_apply_adam_w_v2")
        print(f"   可用的 npu 算子: {[x for x in dir(torch_npu.npu) if not x.startswith('_')][:10]}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 尝试方式 2: 使用 torch.classes
print("\n3. 尝试调用方式 2: torch.classes")
try:
    # 尝试查找自定义算子
    print("   查找自定义算子...")
    if hasattr(torch.classes, 'custom_math'):
        print("   ✓ 找到 torch.classes.custom_math")
        print(f"   可用算子: {dir(torch.classes.custom_math)}")
    else:
        print("   ✗ 未找到 torch.classes.custom_math")
        print(f"   可用的 classes: {[x for x in dir(torch.classes) if not x.startswith('_')]}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 尝试方式 3: 使用 torch_npu 自定义算子注册表
print("\n4. 尝试调用方式 3: 查找算子注册表")
try:
    # 检查是否有其他方式访问算子
    import torch_npu
    
    # 尝试列出所有可用的 NPU 算子
    print("   检查 torch_npu 模块...")
    npu_attrs = [x for x in dir(torch_npu) if 'adam' in x.lower()]
    print(f"   包含 'adam' 的属性: {npu_attrs}")
    
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 尝试方式 4: 直接使用 torch_npu 扩展接口
print("\n5. 尝试调用方式 4: 查找 torch_npu 扩展接口")
try:
    # 检查是否有 _C 模块
    if hasattr(torch_npu, '_C'):
        print("   ✓ 找到 torch_npu._C")
        c_attrs = [x for x in dir(torch_npu._C) if 'adam' in x.lower() or 'custom' in x.lower()]
        print(f"   相关属性: {c_attrs[:10]}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

print("\n" + "=" * 80)
print("建议：查看 CANN 官方文档或算子仓中的其他 ST 测试示例")
print("=" * 80)
