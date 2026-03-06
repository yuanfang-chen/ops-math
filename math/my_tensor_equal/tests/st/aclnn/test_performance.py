#!/usr/bin/env python3
import numpy as np
import acl
import aclnn
import time

def test_my_tensor_equal():
    # 初始化 ACL
    ret = acl.init()
    if ret != 0:
        print(f"acl.init failed: {ret}")
        return
    
    # 设置设备
    device_id = 0
    ret = acl.rt.set_device(device_id)
    if ret != 0:
        print(f"acl.rt.set_device failed: {ret}")
        acl.finalize()
        return
    
    # 创建上下文
    context, ret = acl.rt.create_context(device_id)
    if ret != 0:
        print(f"acl.rt.create_context failed: {ret}")
        acl.rt.reset_device(device_id)
        acl.finalize()
        return
    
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
        
        # 转换为 ACL tensor
        tensor_x = acl.util.numpy_to_acl(np_data_x)
        tensor_y = acl.util.numpy_to_acl(np_data_y)
        
        # 获取 workspace 大小
        workspace_size, ret = aclnn.my_tensor_equal_get_workspace_size(tensor_x, tensor_y)
        if ret != 0:
            print(f"  ❌ aclnn.my_tensor_equal_get_workspace_size failed: {ret}")
            continue
        
        # 分配 workspace
        workspace, ret = acl.rt.memcpy(workspace_size, 0)
        if ret != 0:
            print(f"  ❌ acl.rt.memcpy failed: {ret}")
            continue
        
        # 创建输出 tensor
        np_output = np.zeros(shape, dtype=np.bool_)
        tensor_z = acl.util.numpy_to_acl(np_output)
        
        # 运行多次取平均
        iterations = 10
        times = []
        
        for i in range(iterations):
            start_time = time.time()
            
            # 执行算子
            ret = aclnn.my_tensor_equal(workspace, workspace_size, tensor_x, tensor_y, tensor_z)
            
            end_time = time.time()
            
            if ret != 0:
                print(f"  ❌ aclnn.my_tensor_equal failed: {ret}")
                break
            
            times.append(end_time - start_time)
        
        if times:
            avg_time = np.mean(times)
            throughput = np.prod(shape) / avg_time / 1e6  # M elements/s
            
            print(f"  ✅ 平均执行时间: {avg_time*1000:.3f} ms")
            print(f"  ✅ 吞吐量: {throughput:.2f} M elements/s")
        
        # 释放资源
        acl.rt.free(workspace)
        acl.util.destroy_acl_tensor(tensor_x)
        acl.util.destroy_acl_tensor(tensor_y)
        acl.util.destroy_acl_tensor(tensor_z)
    
    # 清理
    acl.rt.destroy_context(context)
    acl.rt.reset_device(device_id)
    acl.finalize()
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)

if __name__ == "__main__":
    test_my_tensor_equal()
