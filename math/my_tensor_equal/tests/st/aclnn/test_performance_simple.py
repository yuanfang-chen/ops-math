#!/usr/bin/env python3
import numpy as np
import ctypes
import time

# 加载 ACL 库
acl = ctypes.CDLL("/home/developer/Ascend/cann-9.0.0/lib64/libascendcl.so")

# 定义 ACL 函数
acl.init = acl.aclInit
acl.init.restype = ctypes.c_int32
acl.init.argtypes = [ctypes.c_char_p]

acl.rt.set_device = acl.aclrtSetDevice
acl.rt.set_device.restype = ctypes.c_int32
acl.rt.set_device.argtypes = [ctypes.c_int32]

acl.rt.create_context = acl.aclrtCreateContext
acl.rt.create_context.restype = ctypes.c_int32
acl.rt.create_context.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]

acl.rt.destroy_context = acl.aclrtDestroyContext
acl.rt.destroy_context.restype = ctypes.c_int32
acl.rt.destroy_context.argtypes = [ctypes.c_void_p]

acl.rt.reset_device = acl.aclrtResetDevice
acl.rt.reset_device.restype = ctypes.c_int32
acl.rt.reset_device.argtypes = [ctypes.c_int32]

acl.finalize = acl.aclFinalize
acl.finalize.restype = ctypes.c_int32
acl.finalize.argtypes = []

# 加载自定义算子库
cust_opapi = ctypes.CDLL("/mnt/workspace/gitCode/cann/ascendc-agent/examples/operator-develop-agents/ops-math/build/libcust_opapi.so")

# 定义自定义算子函数
try:
    aclnn.my_tensor_equal_get_workspace_size = cust_opapi.aclnnMyTensorEqualGetWorkspaceSize
    aclnn.my_tensor_equal_get_workspace_size.restype = ctypes.c_int32
    aclnn.my_tensor_equal = cust_opapi.aclnnMyTensorEqual
    aclnn.my_tensor_equal.restype = ctypes.c_int32
except AttributeError as e:
    print(f"Error: {e}")
    print("Custom operator functions not found")

def test_my_tensor_equal():
    # 初始化 ACL
    ret = acl.init(None)
    if ret != 0:
        print(f"acl.init failed: {ret}")
        return
    
    print("ACL initialized successfully")
    
    # 设置设备
    device_id = 0
    ret = acl.rt.set_device(device_id)
    if ret != 0:
        print(f"acl.rt.set_device failed: {ret}")
        acl.finalize()
        return
    
    print(f"Device {device_id} set successfully")
    
    # 创建上下文
    context = ctypes.c_void_p()
    ret = acl.rt.create_context(ctypes.byref(context), device_id)
    if ret != 0:
        print(f"acl.rt.create_context failed: {ret}")
        acl.rt.reset_device(device_id)
        acl.finalize()
        return
    
    print("Context created successfully")
    
    # 测试用例
    test_cases = [
        ("FP32 (4096, 4096)", np.float32, (4096, 4096)),
        ("FP16 (4096, 4096)", np.float16, (4096, 4096)),
        ("INT32 (2048, 2048)", np.int32, (2048, 2048)),
        ("3D (128, 128, 128)", np.float32, (128, 128, 128)),
    ]
    
    print("=" * 80)
    print("MyTensorEqual 性能测试 - 真实 NPU 环境")
    print("=" * 80)
    
    for name, dtype, shape in test_cases:
        print(f"\n测试用例: {name}")
        print(f"  数据类型: {dtype}")
        print(f"  形状: {shape}")
        print(f"  元素数量: {np.prod(shape):,}")
        
        # 创建测试数据
        np_data_x = np.random.randn(*shape).astype(dtype)
        np_data_y = np_data_x.copy()
        
        print(f"  ✅ 测试数据创建成功")
        print(f"  ⚠️  需要进一步实现 ACL tensor 创建和算子调用")
    
    # 清理
    acl.rt.destroy_context(context)
    acl.rt.reset_device(device_id)
    acl.finalize()
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)

if __name__ == "__main__":
    test_my_tensor_equal()
