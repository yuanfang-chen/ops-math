#!/usr/bin/env python3
# -- coding: utf-8 --
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
the CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

import os
import sys
import subprocess
import argparse
import time
from pathlib import Path


def run_test(binary_path, timeout=120):
    """
    运行测试可执行文件
    
    Args:
        binary_path: 测试可执行文件路径
        timeout: 超时时间（秒）
    
    Returns:
        (success, return_code, output)
    """
    try:
        print(f"Running: {binary_path}")
        start_time = time.time()
        
        result = subprocess.run(
            [binary_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.dirname(binary_path)
        )
        
        elapsed_time = time.time() - start_time
        
        output = result.stdout + result.stderr
        success = result.returncode == 0
        
        print(f"Completed in {elapsed_time:.2f}s")
        print(output)
        
        return success, result.returncode, output
        
    except subprocess.TimeoutExpired:
        print(f"ERROR: Test timed out after {timeout}s")
        return False, -1, f"Timeout after {timeout}s"
    except Exception as e:
        print(f"ERROR: Failed to run test: {e}")
        return False, -1, str(e)


def main():
    parser = argparse.ArgumentParser(description='PadV2 ST Test Runner')
    parser.add_argument('--binary', type=str, 
                       default='build/test_aclnn_padv2',
                       help='Path to test binary (default: build/test_aclnn_padv2)')
    parser.add_argument('--timeout', type=int, default=120,
                       help='Test timeout in seconds (default: 120)')
    parser.add_argument('--level', type=str, choices=['L0', 'L1', 'ALL'],
                       default='L0', help='Test level (default: L0)')
    
    args = parser.parse_args()
    
    # 检查二进制文件是否存在
    if not os.path.exists(args.binary):
        print(f"ERROR: Test binary not found: {args.binary}")
        print("Please build the test first:")
        print("  cd tests/st/aclnn")
        print("  mkdir -p build && cd build")
        print("  cmake .. -DUSE_MOCK=ON")
        print("  make")
        return 1
    
    print("=" * 60)
    print("PadV2 ST Test Runner")
    print("=" * 60)
    print(f"Binary: {args.binary}")
    print(f"Timeout: {args.timeout}s")
    print(f"Test Level: {args.level}")
    print("=" * 60)
    
    # 运行测试
    success, return_code, output = run_test(args.binary, args.timeout)
    
    # 打印结果
    print("\n" + "=" * 60)
    if success:
        print("✓ TEST PASSED")
    else:
        print("✗ TEST FAILED")
    print("=" * 60)
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
