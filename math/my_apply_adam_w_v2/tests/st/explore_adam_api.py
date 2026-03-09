"""
探索 torch_npu.npu_apply_adam_w 的接口
"""
import torch
import torch_npu
import inspect

print("=" * 80)
print("探索 torch_npu.npu_apply_adam_w 接口")
print("=" * 80)

# 检查 npu_apply_adam_w 的接口
print("\n1. torch_npu.npu_apply_adam_w")
print("-" * 80)
if hasattr(torch_npu, 'npu_apply_adam_w'):
    func = torch_npu.npu_apply_adam_w
    print(f"类型: {type(func)}")
    
    # 尝试获取函数签名
    try:
        sig = inspect.signature(func)
        print(f"函数签名: {sig}")
    except Exception as e:
        print(f"无法获取签名: {e}")
    
    # 检查文档字符串
    if func.__doc__:
        print(f"\n文档字符串:\n{func.__doc__}")
    else:
        print("\n无文档字符串")
    
    # 尝试查看函数的属性
    print("\n函数属性:")
    for attr in dir(func):
        if not attr.startswith('_'):
            print(f"  - {attr}")

# 检查其他相关函数
print("\n2. 检查其他 Adam 相关函数")
print("-" * 80)
for name in ['npu_apply_adam', 'npu_apply_adam_w', 'npu_bert_apply_adam']:
    if hasattr(torch_npu, name):
        func = getattr(torch_npu, name)
        print(f"\n{name}:")
        try:
            sig = inspect.signature(func)
            print(f"  签名: {sig}")
        except:
            print(f"  类型: {type(func)}")

# 尝试查找自定义算子的调用方式
print("\n3. 检查 torch.classes.custom_math")
print("-" * 80)
print(f"custom_math 类型: {type(torch.classes.custom_math)}")
print(f"custom_math 属性: {[x for x in dir(torch.classes.custom_math) if not x.startswith('_')]}")

# 尝试查看 torch_npu._C 中的相关函数
print("\n4. 检查 torch_npu._C 中的相关函数")
print("-" * 80)
if hasattr(torch_npu, '_C'):
    # 查找与自定义算子相关的函数
    c_funcs = [x for x in dir(torch_npu._C) if 'custom' in x.lower() or 'register' in x.lower()]
    print(f"相关函数: {c_funcs}")

print("\n" + "=" * 80)
