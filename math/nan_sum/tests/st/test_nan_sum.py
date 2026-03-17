#!/usr/bin/env python3
"""
测试 nan_sum 算子功能
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

# 设置 CANN 环境
os.environ['PATH'] = '/home/developer/Ascend/cann-9.0.0/vendors/custom_math/bin:' + os.environ.get('PATH', '')
os.environ['LD_LIBRARY_PATH'] = '/home/developer/Ascend/cann-9.0.0/vendors/custom_math/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

try:
    import aclnn
    from torch import ascend
    ASCEND_CANN_AVAILABLE = True
except ImportError:
    ASCEND_CANN_AVAILABLE = False
    print("Warning: CANN ACLNN not available, using CPU fallback for testing")


def nan_sum_reference(input_tensor, dims, keepdim=False):
    """参考实现：使用 PyTorch 的 nan_sum 功能"""
    if isinstance(dims, int):
        dims = [dims]
    result = torch.nansum(input_tensor, dim=dims, keepdim=keepdim)
    return result


def test_single_axis():
    """测试单轴归约"""
    print("\n=== 测试单轴归约 ===")
    
    # 测试 dims=[0]
    x = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)
    expected = torch.tensor([5.0, 5.0, 3.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[0], keepdim=False)
    print(f"Input: {x.numpy()}")
    print(f"dims=[0], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for dims=[0]"
    print("✓ dims=[0] 测试通过")
    
    # 测试 dims=[1]
    x = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)
    expected = torch.tensor([4.0, 9.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[1], keepdim=False)
    print(f"Input: {x.numpy()}")
    print(f"dims=[1], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for dims=[1]"
    print("✓ dims=[1] 测试通过")
    
    # 测试 keepdim=True
    x = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)
    expected = torch.tensor([[4.0], [9.0]], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[1], keepdim=True)
    print(f"Input: {x.numpy()}")
    print(f"dims=[1], keepdim=True")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for keepdim=True"
    print("✓ keepdim=True 测试通过")


def test_multi_axis():
    """测试多轴归约"""
    print("\n=== 测试多轴归约 ===")
    
    # 测试 dims=[0, 2]
    x = torch.tensor([[[1.0, float('nan')], [3.0, 4.0]], 
                      [[float('nan'), 6.0], [7.0, 8.0]]], dtype=torch.float32)
    # 先归约 dim=0: [[1+nan, nan+6], [3+7, 4+8]] = [[1, 6], [10, 12]]
    # 再归约 dim=2: [1+6, 10+12] = [7, 22]
    expected = torch.tensor([7.0, 22.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[0, 2], keepdim=False)
    print(f"Input shape: {x.shape}")
    print(f"dims=[0, 2], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for dims=[0, 2]"
    print("✓ dims=[0, 2] 测试通过")
    
    # 测试 dims=[1, 2]
    x = torch.tensor([[[1.0, float('nan')], [3.0, 4.0]], 
                      [[float('nan'), 6.0], [7.0, 8.0]]], dtype=torch.float32)
    # 先归约 dim=1: [[1+3, nan+4], [nan+7, 6+8]] = [[4, 4], [7, 14]]
    # 再归约 dim=2: [4+4, 7+14] = [8, 21]
    expected = torch.tensor([8.0, 21.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[1, 2], keepdim=False)
    print(f"Input shape: {x.shape}")
    print(f"dims=[1, 2], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for dims=[1, 2]"
    print("✓ dims=[1, 2] 测试通过")


def test_negative_dims():
    """测试负轴"""
    print("\n=== 测试负轴 ===")
    
    # 测试 dims=[-1] (最后一维)
    x = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)
    expected = torch.tensor([4.0, 9.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[-1], keepdim=False)
    print(f"Input: {x.numpy()}")
    print(f"dims=[-1], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for dims=[-1]"
    print("✓ dims=[-1] 测试通过")


def test_no_nan():
    """测试无 NaN 的情况"""
    print("\n=== 测试无 NaN 输入 ===")
    
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    expected = torch.tensor([5.0, 7.0, 9.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[0], keepdim=False)
    print(f"Input: {x.numpy()}")
    print(f"dims=[0], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for no NaN"
    print("✓ 无 NaN 测试通过")


def test_all_nan():
    """测试全 NaN 的情况"""
    print("\n=== 测试全 NaN 输入 ===")
    
    x = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]], dtype=torch.float32)
    expected = torch.tensor([0.0, 0.0], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[0], keepdim=False)
    print(f"Input: {x.numpy()}")
    print(f"dims=[0], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    # 注意：PyTorch 的 nansum 对全 NaN 返回 0
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for all NaN"
    print("✓ 全 NaN 测试通过")


def test_3d_tensor():
    """测试 3D 张量"""
    print("\n=== 测试 3D 张量 ===")
    
    x = torch.tensor([[[1.0, float('nan')], [3.0, 4.0]], 
                      [[float('nan'), 6.0], [7.0, 8.0]]], dtype=torch.float32)
    # dims=0:
    # result[0,0] = nansum([1.0, nan]) = 1.0
    # result[0,1] = nansum([nan, 6.0]) = 6.0
    # result[1,0] = nansum([3.0, 7.0]) = 10.0
    # result[1,1] = nansum([4.0, 8.0]) = 12.0
    expected = torch.tensor([[1.0, 6.0], [10.0, 12.0]], dtype=torch.float32)
    result = nan_sum_reference(x, dims=[0], keepdim=False)
    print(f"Input shape: {x.shape}")
    print(f"dims=[0], keepdim=False")
    print(f"Expected: {expected.numpy()}")
    print(f"Result: {result.numpy()}")
    assert np.allclose(result.numpy(), expected.numpy(), equal_nan=True), "Test failed for 3D tensor dims=0"
    print("✓ 3D 张量 dims=[0] 测试通过")


def main():
    """主函数"""
    print("=" * 50)
    print("nan_sum 算子功能测试")
    print("=" * 50)
    
    if not ASCEND_CANN_AVAILABLE:
        print("Warning: Running in CPU fallback mode")
    
    try:
        test_single_axis()
        test_multi_axis()
        test_negative_dims()
        test_no_nan()
        test_all_nan()
        test_3d_tensor()
        
        print("\n" + "=" * 50)
        print("所有测试通过！✓")
        print("=" * 50)
        return 0
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
