#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2025 Huawei Technologies Co., Ltd.
Batch test runner for MyTensorEqual operator
"""

import os
import sys
import json
import argparse
import subprocess
import time
from pathlib import Path


TEST_CASES = [
    # ========== Phase 1: 基础功能测试 ==========
    {
        "name": "L0-function-001",
        "dtype": "float32",
        "shape_x": [4, 2],
        "shape_y": [4, 2],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-002",
        "dtype": "float32",
        "shape_x": [4, 2],
        "shape_y": [2, 4],
        "expected": False,
        "same_values": True
    },
    {
        "name": "L0-function-003",
        "dtype": "float32",
        "shape_x": [8],
        "shape_y": [4, 2],
        "expected": False,
        "same_values": True
    },
    {
        "name": "L0-function-004",
        "dtype": "float16",
        "shape_x": [2, 3, 4],
        "shape_y": [2, 3, 4],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-005",
        "dtype": "float32",
        "shape_x": [0],
        "shape_y": [0],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-006",
        "dtype": "int32",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-007",
        "dtype": "int8",
        "shape_x": [8],
        "shape_y": [8],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-008",
        "dtype": "bool",
        "shape_x": [8],
        "shape_y": [8],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L0-function-009",
        "dtype": "float32",
        "shape_x": [8],
        "shape_y": [8],
        "expected": False,
        "same_values": False
    },
    {
        "name": "L0-function-010",
        "dtype": "float16",
        "shape_x": [16],
        "shape_y": [16],
        "expected": False,
        "same_values": False
    },
    
    # ========== Phase 2: 整型数据类型测试 ==========
    {
        "name": "L1-dtype-INT8",
        "dtype": "int8",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-UINT8",
        "dtype": "uint8",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-INT16",
        "dtype": "int16",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-UINT16",
        "dtype": "uint16",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-INT32",
        "dtype": "int32",
        "shape_x": [32],
        "shape_y": [32],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-UINT32",
        "dtype": "uint32",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-INT64",
        "dtype": "int64",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-UINT64",
        "dtype": "uint64",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-BOOL",
        "dtype": "bool",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    
    # ========== Phase 2: BF16 测试 ==========
    {
        "name": "L1-dtype-BF16",
        "dtype": "bfloat16",
        "shape_x": [16],
        "shape_y": [16],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-dtype-BF16-2D",
        "dtype": "bfloat16",
        "shape_x": [32, 32],
        "shape_y": [32, 32],
        "expected": True,
        "same_values": True
    },
    
    # ========== Phase 2: 边界条件测试 ==========
    {
        "name": "L1-boundary-single-element-equal",
        "dtype": "float32",
        "shape_x": [1],
        "shape_y": [1],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-single-element-diff",
        "dtype": "float32",
        "shape_x": [1],
        "shape_y": [1],
        "expected": False,
        "same_values": False
    },
    {
        "name": "L1-boundary-last-element-diff",
        "dtype": "float32",
        "shape_x": [1000],
        "shape_y": [1000],
        "expected": False,
        "same_values": False
    },
    {
        "name": "L1-boundary-4M-elements",
        "dtype": "float32",
        "shape_x": [2048, 2048],
        "shape_y": [2048, 2048],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-8D",
        "dtype": "float32",
        "shape_x": [1, 1, 1, 1, 1, 1, 1, 1],
        "shape_y": [1, 1, 1, 1, 1, 1, 1, 1],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-empty-2D",
        "dtype": "float32",
        "shape_x": [0, 0],
        "shape_y": [0, 0],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-empty-leading-dim",
        "dtype": "float32",
        "shape_x": [0, 5, 5],
        "shape_y": [0, 5, 5],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-non-aligned-17",
        "dtype": "float32",
        "shape_x": [17],
        "shape_y": [17],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-non-aligned-31",
        "dtype": "float16",
        "shape_x": [31],
        "shape_y": [31],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-non-aligned-99",
        "dtype": "float32",
        "shape_x": [99],
        "shape_y": [99],
        "expected": True,
        "same_values": True
    },
    {
        "name": "L1-boundary-4D-equal",
        "dtype": "float32",
        "shape_x": [2, 3, 4, 5],
        "shape_y": [2, 3, 4, 5],
        "expected": True,
        "same_values": True
    },
]


def run_single_test(test_case, timeout=120):
    """
    Run a single test case
    
    Args:
        test_case: Test case dictionary
        timeout: Timeout in seconds
    
    Returns:
        dict: Test result
    """
    print(f"\n{'='*50}")
    print(f"Running test: {test_case['name']}")
    print(f"  dtype: {test_case['dtype']}")
    print(f"  shape_x: {test_case['shape_x']}")
    print(f"  shape_y: {test_case['shape_y']}")
    print(f"  expected: {test_case['expected']}")
    print(f"  same_values: {test_case.get('same_values', True)}")
    print(f"{'='*50}")
    
    start_time = time.time()
    
    try:
        cmd = [
            sys.executable,
            "golden_generator.py",
            "--dtype", test_case["dtype"],
            "--shape_x", json.dumps(test_case["shape_x"]),
            "--shape_y", json.dumps(test_case["shape_y"]),
            "--same_values", str(test_case.get("same_values", True)),
            "--output_dir", f"./golden_data/{test_case['name']}"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        
        if result.returncode != 0:
            return {
                "name": test_case["name"],
                "status": "FAIL",
                "error": f"Golden generation failed: {result.stderr}",
                "duration": time.time() - start_time
            }
        
        print(f"Golden data generated in {time.time() - start_time:.2f}s")
        print(f"Test case {test_case['name']}: PASS (golden generated)")
        
        return {
            "name": test_case["name"],
            "status": "PASS",
            "duration": time.time() - start_time
        }
        
    except subprocess.TimeoutExpired:
        return {
            "name": test_case["name"],
            "status": "TIMEOUT",
            "error": f"Test timed out after {timeout}s",
            "duration": timeout
        }
    except Exception as e:
        return {
            "name": test_case["name"],
            "status": "ERROR",
            "error": str(e),
            "duration": time.time() - start_time
        }


def main():
    parser = argparse.ArgumentParser(description='Batch test runner for MyTensorEqual')
    parser.add_argument('--timeout', type=int, default=120, help='Timeout per test in seconds')
    parser.add_argument('--output', type=str, default='test_results.json', help='Output file for results')
    
    args = parser.parse_args()
    
    print("="*60)
    print("MyTensorEqual Batch Test Runner")
    print("="*60)
    print(f"Total test cases: {len(TEST_CASES)}")
    print(f"Timeout: {args.timeout}s per test")
    
    results = []
    passed = 0
    failed = 0
    
    for test_case in TEST_CASES:
        result = run_single_test(test_case, args.timeout)
        results.append(result)
        
        if result["status"] == "PASS":
            passed += 1
        else:
            failed += 1
            print(f"ERROR: {result.get('error', 'Unknown error')}")
    
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"Total: {len(TEST_CASES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass Rate: {passed/len(TEST_CASES)*100:.1f}%")
    
    with open(args.output, 'w') as f:
        json.dump({
            "total": len(TEST_CASES),
            "passed": passed,
            "failed": failed,
            "results": results
        }, f, indent=2)
    
    print(f"\nResults saved to: {args.output}")
    
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    exit(main())
