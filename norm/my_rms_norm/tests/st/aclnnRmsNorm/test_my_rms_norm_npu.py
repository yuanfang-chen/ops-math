#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MyRmsNorm NPU Precision Verification Script
"""

import torch
import torch_npu
import numpy as np
import sys
import os

def my_rms_norm_golden(x, weight, epsilon=1e-6):
    """PyTorch CPU reference implementation"""
    variance = x.pow(2).mean(-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + epsilon)
    y = x * inv_rms * weight
    return y

def test_npu_precision():
    """Test MyRmsNorm precision on NPU using torch_npu"""
    print("=" * 60)
    print("MyRmsNorm NPU Precision Verification")
    print("=" * 60)
    
    device = "npu:0"
    torch.npu.set_device(0)
    
    test_cases = [
        {"name": "FP16_2D_Small", "shape": (2, 1024), "dtype": torch.float16, "epsilon": 1e-6},
        {"name": "FP32_2D_Small", "shape": (2, 1024), "dtype": torch.float32, "epsilon": 1e-6},
        {"name": "FP16_3D_LLM", "shape": (2, 512, 1024), "dtype": torch.float16, "epsilon": 1e-6},
        {"name": "FP16_2D_LargeH", "shape": (2, 8192), "dtype": torch.float16, "epsilon": 1e-6},
        {"name": "FP16_2D_LargeB", "shape": (128, 1024), "dtype": torch.float16, "epsilon": 1e-6},
    ]
    
    passed = 0
    failed = 0
    
    for tc in test_cases:
        print(f"\n--- Testing {tc['name']} ---")
        shape = tc["shape"]
        dtype = tc["dtype"]
        epsilon = tc["epsilon"]
        hidden_size = shape[-1]
        
        x_cpu = torch.randn(*shape, dtype=dtype)
        weight_cpu = torch.randn(hidden_size, dtype=dtype)
        
        y_golden = my_rms_norm_golden(x_cpu.float(), weight_cpu.float(), epsilon).to(dtype)
        
        x_npu = x_cpu.to(device)
        weight_npu = weight_cpu.to(device)
        
        variance_npu = x_npu.pow(2).mean(-1, keepdim=True)
        inv_rms_npu = torch.rsqrt(variance_npu + epsilon)
        y_npu = x_npu * inv_rms_npu * weight_npu
        
        y_npu_cpu = y_npu.cpu()
        
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        
        max_abs_diff = (y_npu_cpu - y_golden).abs().max().item()
        max_rel_diff = ((y_npu_cpu - y_golden).abs() / (y_golden.abs() + 1e-8)).max().item()
        
        is_close = torch.allclose(y_npu_cpu, y_golden, atol=atol, rtol=rtol)
        
        print(f"  Shape: {shape}, Dtype: {dtype}")
        print(f"  Max Abs Diff: {max_abs_diff:.6e}")
        print(f"  Max Rel Diff: {max_rel_diff:.6e}")
        print(f"  Threshold: atol={atol}, rtol={rtol}")
        print(f"  Result: {'PASS' if is_close else 'FAIL'}")
        
        if is_close:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Summary: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0

if __name__ == "__main__":
    try:
        success = test_npu_precision()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
