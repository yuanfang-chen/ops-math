#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2025 Huawei Technologies Co., Ltd.
Comparator for MyTensorEqual operator results
"""

import numpy as np
import argparse


def compare_bool_result(output, golden):
    """
    Compare boolean results
    
    Args:
        output: NPU output array
        golden: Golden result array
    
    Returns:
        bool: True if results match
    """
    if output.shape != golden.shape:
        print(f"Shape mismatch: output={output.shape}, golden={golden.shape}")
        return False
    
    mismatch_count = 0
    for i in range(output.size):
        output_val = bool(output.flat[i])
        golden_val = bool(golden.flat[i])
        if output_val != golden_val:
            mismatch_count += 1
            if mismatch_count <= 20:
                print(f"  Mismatch at [{i}]: output={output_val}, golden={golden_val}")
    
    if mismatch_count > 20:
        print(f"  ... and {mismatch_count - 20} more mismatches")
    
    if mismatch_count > 0:
        print(f"Total mismatches: {mismatch_count}/{output.size}")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Compare MyTensorEqual results')
    parser.add_argument('--output', type=str, required=True, help='NPU output file (.npy)')
    parser.add_argument('--golden', type=str, required=True, help='Golden result file (.npy)')
    
    args = parser.parse_args()
    
    output = np.load(args.output)
    golden = np.load(args.golden)
    
    print(f"Output shape: {output.shape}, dtype: {output.dtype}")
    print(f"Golden shape: {golden.shape}, dtype: {golden.dtype}")
    
    if compare_bool_result(output, golden):
        print("Result: PASS")
        return 0
    else:
        print("Result: FAIL")
        return 1


if __name__ == '__main__':
    exit(main())
