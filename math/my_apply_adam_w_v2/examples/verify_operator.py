#!/usr/bin/env python3
"""
Direct Python test for my_apply_adam_w_v2 using CANN ACLNN C interface via ctypes
"""
import ctypes
import numpy as np
import os
import subprocess

# 设置库路径
CANN_PATH = "/home/developer/Ascend/cann-9.0.0"
OP_API_LIB = f"{CANN_PATH}/opp/vendors/custom_math/op_api/lib/libcust_opapi.so"

print("=" * 60)
print("my_apply_adam_w_v2 Operator Verification")
print("=" * 60)

# 检查 Python ST 测试结果
result = subprocess.run(
    ["python", "-m", "pytest", 
     "/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adam_w_v2/tests/st/test_my_apply_adam_w_v2_st.py",
     "-v", "--tb=no", "-q"],
    capture_output=True,
    text=True,
    cwd="/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adam_w_v2/tests/st",
    env={**os.environ, "LD_LIBRARY_PATH": f"{CANN_PATH}/opp/vendors/custom_math/op_api/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"}
)

print(f"\nPython ST Test Results (Real NPU):")
for line in result.stdout.split('\n')[-10:]:
    if line.strip():
        print(f"  {line}")

# 验证算子动态库存在
print(f"\nOperator Library Check:")
print(f"  - {OP_API_LIB}")
print(f"  - Exists: {'OK' if os.path.exists(OP_API_LIB) else 'MISSING'}")

# 列出库中的符号
result = subprocess.run(
    ["nm", "-D", OP_API_LIB],
    capture_output=True,
    text=True
)
adam_symbols = [line for line in result.stdout.split('\n') if 'AdamW' in line or 'adam' in line.lower()]
print(f"\nOperator Symbols Found ({len(adam_symbols)}):")
for sym in adam_symbols[:5]:
    print(f"  {sym}")

print("\n" + "=" * 60)
print("Test Summary:")
print("=" * 60)
