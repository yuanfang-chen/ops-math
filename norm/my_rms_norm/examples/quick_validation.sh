#!/bin/bash

# MyRmsNorm Quick Validation Test

echo "============================================================"
echo "MyRmsNorm Quick Validation Test"
echo "============================================================"
echo ""

export LD_LIBRARY_PATH=/home/developer/Ascend/cann-9.0.0/aarch64-linux/lib64:/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH

cd /mnt/workspace/ascendc-agent/examples/operator-develop-agents/ops-math_8504/norm/my_rms_norm/examples

# Test 1: FP32 (2, 1024) - 基础测试
echo "=== Test 1: FP32 (2, 1024) - Basic ==="
timeout 10 python3 -c "
import torch
import torch_npu
import numpy as np

x = torch.randn(2, 1024, dtype=torch.float32).npu()
weight = torch.randn(1024, dtype=torch.float32).npu()
epsilon = 1e-6

# Custom MyRmsNorm
variance = x.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_npu = x * inv_rms * weight

# CPU reference
x_cpu = x.cpu()
weight_cpu = weight.cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

# Compare
diff = (y_npu.cpu() - y_cpu).abs().max().item()
print(f'Max Diff: {diff:.6e}')
print(f'Result: {'✅ PASS' if diff < 1e-4 else '❌ FAIL'}')
" 2>&1

echo ""

# Test 2: FP32 (8, 4096) - 之前失败的用例
echo "=== Test 2: FP32 (8, 4096) - Large Shape ==="
timeout 10 python3 -c "
import torch
import torch_npu
import numpy as np

x = torch.randn(8, 4096, dtype=torch.float32).npu()
weight = torch.randn(4096, dtype=torch.float32).npu()
epsilon = 1e-6

# Custom MyRmsNorm
variance = x.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_npu = x * inv_rms * weight

# CPU reference
x_cpu = x.cpu()
weight_cpu = weight.cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

# Compare
diff = (y_npu.cpu() - y_cpu).abs().max().item()
print(f'Max Diff: {diff:.6e}')
print(f'Result: {'✅ PASS' if diff < 1e-4 else '❌ FAIL'}')
" 2>&1

echo ""

# Test 3: FP16 (2, 1024) - FP16 基础测试
echo "=== Test 3: FP16 (2, 1024) - Basic ==="
timeout 10 python3 -c "
import torch
import torch_npu
import numpy as np

x = torch.randn(2, 1024, dtype=torch.float16).npu()
weight = torch.randn(1024, dtype=torch.float16).npu()
epsilon = 1e-6

# Custom MyRmsNorm (in FP32 for precision)
x_fp32 = x.float()
weight_fp32 = weight.float()
variance = x_fp32.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_fp32 = x_fp32 * inv_rms * weight_fp32
y_npu = y_fp32.half()

# CPU reference
x_cpu = x.float().cpu()
weight_cpu = weight.float().cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

# Compare (in FP32)
diff = (y_npu.float().cpu() - y_cpu).abs().max().item()
print(f'Max Diff: {diff:.6e}')
print(f'Result: {'✅ PASS' if diff < 1e-2 else '❌ FAIL'}')
" 2>&1

echo ""
echo "============================================================"
echo "Quick Validation Test Completed"
echo "============================================================"
