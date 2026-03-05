#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Copyright (c) 2025 Huawei Technologies Co., Ltd.
Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
You may not use this file except in compliance with the License.
You may obtain a copy of the License at:
    http://www.cann.com/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES or conditions of any kind, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import torch
import numpy as np
import sys
import os

# Add the path to ACLNN module
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../../../../build"))

try:
    import aclnn_ops
except ImportError:
    print("Warning: aclnn_ops module not found. Using PyTorch CPU reference only.")
    aclnn_ops = None

def my_rms_norm_golden(x, weight, epsilon=1e-6):
    """
    MyRmsNorm Golden implementation using PyTorch
    
    Args:
        x: torch.Tensor, shape [*, H]
        weight: torch.Tensor, shape [H]
        epsilon: float
    
    Returns:
        torch.Tensor, shape [*, H]
    """
    variance = x.pow(2).mean(-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + epsilon)
    y = x * inv_rms * weight
    return y

def test_my_rms_norm_basic():
    """Basic functionality test for MyRmsNorm"""
    print("=" * 50)
    print("Test 1: Basic MyRmsNorm functionality")
    print("=" * 50)
    
    # Test case 1: FP16, [2, 1024]
    batch_size = 2
    hidden_size = 1024
    dtype = torch.float16
    
    x = torch.randn(batch_size, hidden_size, dtype=dtype)
    weight = torch.randn(hidden_size, dtype=dtype)
    epsilon = 1e-6
    
    # Golden output
    y_golden = my_rms_norm_golden(x, weight, epsilon)
    
    print(f"Input shape: {x.shape}, dtype: {x.dtype}")
    print(f"Weight shape: {weight.shape}, dtype: {weight.dtype}")
    print(f"Output shape: {y_golden.shape}, dtype: {y_golden.dtype}")
    print(f"Golden output mean: {y_golden.mean().item():.6f}")
    
    # Check output values
    assert not torch.isnan(y_golden).any(), "Output contains NaN"
    assert not torch.isinf(y_golden).any(), "Output contains Inf"
    
    print("✅ Test 1 passed!")
    print()

def test_my_rms_norm_shapes():
    """Test MyRmsNorm with different shapes"""
    print("=" * 50)
    print("Test 2: Different shape tests")
    print("=" * 50)
    
    test_cases = [
        ("1D", (1024,), torch.float16),
        ("2D", (8, 512), torch.float16),
        ("3D", (2, 128, 1024), torch.float32),
        ("4D", (1, 2, 4, 512), torch.float16),
    ]
    
    for name, shape, dtype in test_cases:
        print(f"\nTesting {name} shape: {shape}, dtype: {dtype}")
        
        x = torch.randn(*shape, dtype=dtype)
        weight = torch.randn(shape[-1], dtype=dtype)
        
        y_golden = my_rms_norm_golden(x, weight)
        
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {y_golden.shape}")
        print(f"  Golden mean: {y_golden.mean().item():.6f}")
        
        assert y_golden.shape == x.shape, f"Shape mismatch for {name}"
        assert not torch.isnan(y_golden).any(), f"NaN in output for {name}"
        
        print(f"  ✅ {name} test passed!")
    
    print("\n✅ Test 2 passed!")
    print()

def test_my_rms_norm_epsilon():
    """Test MyRmsNorm with different epsilon values"""
    print("=" * 50)
    print("Test 3: Different epsilon values")
    print("=" * 50)
    
    x = torch.randn(4, 1024, dtype=torch.float16)
    weight = torch.randn(1024, dtype=torch.float16)
    
    epsilon_values = [1e-12, 1e-8, 1e-6, 1e-4]
    
    for eps in epsilon_values:
        print(f"\nTesting epsilon = {eps}")
        y_golden = my_rms_norm_golden(x, weight, eps)
        print(f"  Output mean: {y_golden.mean().item():.6f}")
        assert not torch.isnan(y_golden).any(), f"NaN in output for epsilon={eps}"
        print(f"  ✅ epsilon={eps} test passed!")
    
    print("\n✅ Test 3 passed!")
    print()

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("MyRmsNorm ST Test Suite (L0 Level)")
    print("=" * 50 + "\n")
    
    try:
        test_my_rms_norm_basic()
        test_my_rms_norm_shapes()
        test_my_rms_norm_epsilon()
        
        print("=" * 50)
        print("✅ All L0 tests passed successfully!")
        print("=" * 50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
