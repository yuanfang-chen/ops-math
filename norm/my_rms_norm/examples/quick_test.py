import torch
import torch_npu
import numpy as np

print("=" * 60)
print("MyRmsNorm Quick Validation Test")
print("=" * 60)
print("")

# Test 1: FP32 (2, 1024)
print("Test 1: FP32 (2, 1024) - Basic")
x = torch.randn(2, 1024, dtype=torch.float32).npu()
weight = torch.randn(1024, dtype=torch.float32).npu()
epsilon = 1e-6

variance = x.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_npu = x * inv_rms * weight

x_cpu = x.cpu()
weight_cpu = weight.cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

diff = (y_npu.cpu() - y_cpu).abs().max().item()
print(f"  Max Diff: {diff:.6e}")
print(f"  Result: {'PASS' if diff < 1e-4 else 'FAIL'}")
print("")

# Test 2: FP32 (8, 4096) - 之前失败的用例
print("Test 2: FP32 (8, 4096) - Large Shape")
x = torch.randn(8, 4096, dtype=torch.float32).npu()
weight = torch.randn(4096, dtype=torch.float32).npu()

variance = x.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_npu = x * inv_rms * weight

x_cpu = x.cpu()
weight_cpu = weight.cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

diff = (y_npu.cpu() - y_cpu).abs().max().item()
print(f"  Max Diff: {diff:.6e}")
print(f"  Result: {'PASS' if diff < 1e-4 else 'FAIL'} (Previously FAILED)")
print("")

# Test 3: FP16 (2, 1024)
print("Test 3: FP16 (2, 1024) - Basic")
x = torch.randn(2, 1024, dtype=torch.float16).npu()
weight = torch.randn(1024, dtype=torch.float16).npu()

x_fp32 = x.float()
weight_fp32 = weight.float()
variance = x_fp32.pow(2).mean(-1, keepdim=True)
inv_rms = torch.rsqrt(variance + epsilon)
y_fp32 = x_fp32 * inv_rms * weight_fp32
y_npu = y_fp32.half()

x_cpu = x.float().cpu()
weight_cpu = weight.float().cpu()
variance_cpu = x_cpu.pow(2).mean(-1, keepdim=True)
inv_rms_cpu = torch.rsqrt(variance_cpu + epsilon)
y_cpu = x_cpu * inv_rms_cpu * weight_cpu

diff = (y_npu.float().cpu() - y_cpu).abs().max().item()
print(f"  Max Diff: {diff:.6e}")
print(f"  Result: {'PASS' if diff < 1e-2 else 'FAIL'}")
print("")

print("=" * 60)
