#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

"""
Golden generator for MyTensorEqual operator using PyTorch CPU
"""

import torch
import numpy as np
import argparse
import json
import os


def golden_my_tensor_equal(input_x, input_y):
    """
    Golden implementation of MyTensorEqual using PyTorch
    
    Args:
        input_x: First input tensor
        input_y: Second input tensor
    
    Returns:
        bool: True if tensors have same shape and elements, False otherwise
    """
    result = torch.equal(input_x, input_y)
    return result


def generate_golden_data(dtype, shape_x, shape_y, value_range=(-10, 10), seed=None, same_values=True):
    """
    Generate golden data for testing
    
    Args:
        dtype: Data type string (float16, float32, int32, etc.)
        shape_x: Shape of first tensor
        shape_y: Shape of second tensor
        value_range: Value range for random generation
        seed: Random seed for reproducibility
    
    Returns:
        tuple: (input_x, input_y, output_golden)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    dtype_map = {
        'float16': torch.float16,
        'float32': torch.float32,
        'bfloat16': torch.bfloat16,
        'int8': torch.int8,
        'uint8': torch.uint8,
        'int16': torch.int16,
        'uint16': torch.uint16,
        'int32': torch.int32,
        'uint32': torch.uint32,
        'int64': torch.int64,
        'uint64': torch.uint64,
        'bool': torch.bool
    }
    
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype == 'bool':
        input_x = torch.randint(0, 2, shape_x, dtype=torch.bool)
        if same_values:
            input_y = input_x.clone()
        else:
            input_y = torch.randint(0, 2, shape_y, dtype=torch.bool)
            if shape_x == shape_y:
                input_y[0] = ~input_y[0]
    elif dtype.startswith('int') or dtype.startswith('uint'):
        input_x = torch.randint(value_range[0], value_range[1] + 1, shape_x, dtype=torch_dtype)
        if same_values:
            input_y = input_x.clone()
        else:
            input_y = torch.randint(value_range[0], value_range[1] + 1, shape_y, dtype=torch_dtype)
            if shape_x == shape_y:
                input_y = input_y + 1
    else:
        input_x = torch.rand(shape_x, dtype=torch_dtype) * (value_range[1] - value_range[0]) + value_range[0]
        if same_values:
            input_y = input_x.clone()
        else:
            input_y = torch.rand(shape_y, dtype=torch_dtype) * (value_range[1] - value_range[0]) + value_range[0]
            if shape_x == shape_y:
                input_y = input_y + 0.5
    
    output_golden = golden_my_tensor_equal(input_x, input_y)
    
    return input_x.numpy(), input_y.numpy(), np.array([output_golden], dtype=np.bool_)


def main():
    parser = argparse.ArgumentParser(description='Generate golden data for MyTensorEqual')
    parser.add_argument('--dtype', type=str, required=True, help='Data type')
    parser.add_argument('--shape_x', type=str, required=True, help='Shape of first tensor (JSON format)')
    parser.add_argument('--shape_y', type=str, required=True, help='Shape of second tensor (JSON format)')
    parser.add_argument('--value_range', type=str, default='[-10,10]', help='Value range (JSON format)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--same_values', type=lambda x: x.lower() != 'false', default=True, help='Generate same values for both tensors (default: True)')
    parser.add_argument('--output_dir', type=str, default='./golden_data', help='Output directory')
    
    args = parser.parse_args()
    
    shape_x = json.loads(args.shape_x)
    shape_y = json.loads(args.shape_y)
    value_range = json.loads(args.value_range)
    
    input_x, input_y, output_golden = generate_golden_data(
        args.dtype, shape_x, shape_y, value_range, args.seed, args.same_values
    )
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    np.save(os.path.join(args.output_dir, 'input_x.npy'), input_x)
    np.save(os.path.join(args.output_dir, 'input_y.npy'), input_y)
    np.save(os.path.join(args.output_dir, 'output_golden.npy'), output_golden)
    
    print(f"Generated golden data:")
    print(f"  input_x shape: {input_x.shape}, dtype: {input_x.dtype}")
    print(f"  input_y shape: {input_y.shape}, dtype: {input_y.dtype}")
    print(f"  output_golden: {output_golden}")


if __name__ == '__main__':
    main()
