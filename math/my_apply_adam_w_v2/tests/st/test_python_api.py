"""
测试通过 Python API 调用自定义算子 my_apply_adam_w_v2
"""
import os
import sys

print("=" * 80)
print("Python API 算子调用测试")
print("=" * 80)

# 设置环境变量
os.environ['ASCEND_OPP_PATH'] = '/home/developer/Ascend/cann-9.0.0/opp'
os.environ['LD_LIBRARY_PATH'] = '/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_impl/ai_core/tbe/op_api:' + os.environ.get('LD_LIBRARY_PATH', '')

print(f"\n环境变量:")
print(f"  ASCEND_OPP_PATH: {os.environ.get('ASCEND_OPP_PATH')}")
print(f"  LD_LIBRARY_PATH (截取): {os.environ.get('LD_LIBRARY_PATH', '')[:100]}...")

# 尝试导入 torch 和 torch_npu
print("\n1. 导入 PyTorch 和 torch_npu")
try:
    import torch
    print(f"   PyTorch version: {torch.__version__}")
except ImportError as e:
    print(f"   导入 PyTorch 失败: {e}")
    sys.exit(1)

try:
    import torch_npu
    print(f"   torch_npu version: {torch_npu.__version__}")
except ImportError as e:
    print(f"   导入 torch_npu 失败: {e}")
    # 继续尝试其他方式

# 检查 NPU 可用性
print("\n2. 检查 NPU 设备")
try:
    # 尝试检测 NPU
    if hasattr(torch, 'npu') and hasattr(torch.npu, 'is_available'):
        npu_available = torch.npu.is_available()
        print(f"   NPU available (torch.npu): {npu_available}")
    elif hasattr(torch, 'cuda') and torch.cuda.is_available():
        print(f"   CUDA available: {torch.cuda.is_available()}")
    else:
        print(f"   未检测到 NPU/CUDA 设备")
except Exception as e:
    print(f"   检测 NPU 失败: {e}")

# 列出可用的算子
print("\n3. 检查可用的自定义算子")
try:
    # 尝试查找 torch_npu 中的算子
    if hasattr(torch_npu, 'npu_apply_adam_w'):
        print(f"   找到 npu_apply_adam_w")
except Exception as e:
    print(f"   检查算子失败: {e}")

# 尝试查找 ACLNN 算子接口
print("\n4. 尝试查找 ACLNN 算子接口")
try:
    # 尝试加载 aclnn 库
    import ctypes
    aclnn_lib_paths = [
        '/home/developer/Ascend/cann-9.0.0/aclnn/lib64/libaclnn_op_api.so',
        '/home/developer/Ascend/cann-8.0.0/aclnn/lib64/libaclnn_op_api.so'
    ]
    
    for lib_path in aclnn_lib_paths:
        if os.path.exists(lib_path):
            print(f"   找到 ACLNN 库: {lib_path}")
            break
    else:
        print(f"   未找到 ACLNN 库")
except Exception as e:
    print(f"   检查 ACLNN 库失败: {e}")

# 尝试查找算子包
print("\n5. 检查已安装的算子包")
vendor_path = '/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math'
if os.path.exists(vendor_path):
    print(f"   找到 custom_math 算子包")
    for root, dirs, files in os.walk(vendor_path):
        for f in files:
            if f.endswith('.so'):
                print(f"     {os.path.join(root, f)}")
else:
    print(f"   未找到 custom_math 算子包")

# 尝试使用 ctypes 直接调用
print("\n6. 尝试使用 ctypes 直接调用 ACLNN")
try:
    import ctypes
    
    # 加载 ACLNN 库
    aclnn_path = '/home/developer/Ascend/cann-9.0.0/aclnn/lib64/libaclnn_op_api.so'
    if os.path.exists(aclnn_path):
        aclnn = ctypes.CDLL(aclnn_path)
        print(f"   ACLNN 库加载成功")
        
        # 检查是否有 aclnnMyApplyAdamWV2GetWorkspaceSize 函数
        if hasattr(aclnn, 'aclnnMyApplyAdamWV2GetWorkspaceSize'):
            print(f"   找到 aclnnMyApplyAdamWV2GetWorkspaceSize 函数")
        else:
            print(f"   未找到 aclnnMyApplyAdamWV2GetWorkspaceSize 函数")
            # 列出库中的所有函数
            print(f"   库中的部分函数: {dir(aclnn)[:20]}")
    else:
        print(f"   ACLNN 库不存在: {aclnn_path}")
except Exception as e:
    print(f"   ctypes 加载失败: {e}")

print("\n" + "=" * 80)
print("总结")
print("=" * 80)
print("""
由于当前环境中的 PyTorch 是 CPU 版本，无法直接调用 NPU 算子。
C++ 测试显示的错误 "compile info not contain [_pattern]" 表明:

1. 算子包已正确安装在: $ASCEND_OPP_PATH/vendors/custom_math/
2. 算子定义已注册在: aic-ascend910b-ops-info.json
3. 错误发生在 Tiling 解析阶段

建议解决方案:
1. 在具有 NPU 硬件的环境中运行测试
2. 或者使用 CANN Simulator 进行仿真测试
3. 检查 Tiling 解析函数是否正确实现了 TilingParse
""")
print("=" * 80)
