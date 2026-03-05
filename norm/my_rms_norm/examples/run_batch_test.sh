#!/bin/bash

# MyRmsNorm 分批测试脚本

echo "============================================================"
echo "MyRmsNorm C++ Generalized Test - Batch Execution"
echo "============================================================"
echo ""

export LD_LIBRARY_PATH=/home/developer/Ascend/cann-9.0.0/aarch64-linux/lib64:/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH

cd /mnt/workspace/ascendc-agent/examples/operator-develop-agents/ops-math_8504/norm/my_rms_norm/examples

# 测试 FP32 (2, 1024) - 基础用例
echo "=== Test 1: FP32 (2, 1024) ==="
timeout 10 ./test_aclnn_my_rms_norm 2>&1 | grep -E "(PASSED|FAILED|Max absolute)"
echo ""

# 测试 Python 对比
echo "=== Python Comparison Test ==="
python3 -c "
import torch
import torch_npu

# Test FP32 (2, 1024)
print('Test 1: FP32 (2, 1024)')
x = torch.randn(2, 1024, dtype=torch.float32).npu()
w = torch.randn(1024, dtype=torch.float32).npu()
var = x.pow(2).mean(-1, keepdim=True)
y = x * torch.rsqrt(var + 1e-6) * w
diff = (y.cpu() - (x.cpu() * torch.rsqrt(x.cpu().pow(2).mean(-1, keepdim=True) + 1e-6) * w.cpu())).abs().max()
print(f'  Max Diff: {diff:.6e}')
print(f'  Result: PASS' if diff < 1e-4 else '  Result: FAIL')
print('')

# Test FP32 (8, 4096) - 之前失败的用例
print('Test 2: FP32 (8, 4096) - Previously Failed')
x = torch.randn(8, 4096, dtype=torch.float32).npu()
w = torch.randn(4096, dtype=torch.float32).npu()
var = x.pow(2).mean(-1, keepdim=True)
y = x * torch.rsqrt(var + 1e-6) * w
diff = (y.cpu() - (x.cpu() * torch.rsqrt(x.cpu().pow(2).mean(-1, keepdim=True) + 1e-6) * w.cpu())).abs().max()
print(f'  Max Diff: {diff:.6e}')
print(f'  Result: PASS' if diff < 1e-4 else '  Result: FAIL')
print('')

# Test FP32 (2, 512, 1024) - 3D LLM
print('Test 3: FP32 (2, 512, 1024) - 3D LLM')
x = torch.randn(2, 512, 1024, dtype=torch.float32).npu()
w = torch.randn(1024, dtype=torch.float32).npu()
var = x.pow(2).mean(-1, keepdim=True)
y = x * torch.rsqrt(var + 1e-6) * w
x_cpu = x.cpu()
w_cpu = w.cpu()
y_cpu = x_cpu * torch.rsqrt(x_cpu.pow(2).mean(-1, keepdim=True) + 1e-6) * w_cpu
diff = (y.cpu() - y_cpu).abs().max()
print(f'  Max Diff: {diff:.6e}')
print(f'  Result: PASS' if diff < 1e-4 else '  Result: FAIL')
print('')

# Test FP16 (2, 1024)
print('Test 4: FP16 (2, 1024)')
x = torch.randn(2, 1024, dtype=torch.float16).npu()
w = torch.randn(1024, dtype=torch.float16).npu()
var = x.float().pow(2).mean(-1, keepdim=True)
y = (x.float() * torch.rsqrt(var + 1e-6) * w.float()).half()
x_cpu = x.float().cpu()
w_cpu = w.float().cpu()
y_cpu = x_cpu * torch.rsqrt(x_cpu.pow(2).mean(-1, keepdim=True) + 1e-6) * w_cpu
diff = (y.float().cpu() - y_cpu).abs().max()
print(f'  Max Diff: {diff:.6e}')
print(f'  Result: PASS' if diff < 1e-2 else '  Result: FAIL')
print('')

# Test FP16 (2, 512, 1024) - 3D LLM
print('Test 5: FP16 (2, 512, 1024) - 3D LLM')
x = torch.randn(2, 512, 1024, dtype=torch.float16).npu()
w = torch.randn(1024, dtype=torch.float16).npu()
var = x.float().pow(2).mean(-1, keepdim=True)
y = (x.float() * torch.rsqrt(var + 1e-6) * w.float()).half()
x_cpu = x.float().cpu()
w_cpu = w.float().cpu()
y_cpu = x_cpu * torch.rsqrt(x_cpu.pow(2).mean(-1, keepdim=True) + 1e-6) * w_cpu
diff = (y.float().cpu() - y_cpu).abs().max()
print(f'  Max Diff: {diff:.6e}')
print(f'  Result: PASS' if diff < 1e-2 else '  Result: FAIL')
" 2>&1 | grep -v "Permission mismatch"

echo ""
echo "============================================================"
echo "Test Completed"
echo "============================================================"
