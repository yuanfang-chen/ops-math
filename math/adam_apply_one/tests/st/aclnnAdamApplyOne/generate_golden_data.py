#!/usr/bin/env python3
"""
AdamApplyOne 算子 ST 测试 - Golden 数据生成脚本
基于 numpy 实现生成 golden 数据，用于精度比对
"""

import numpy as np
import json
import os
import argparse

def parse_shape(shape_list):
    """解析 shape"""
    if shape_list is None:
        return []
    return list(shape_list)

def generate_tensor(shape, dtype, range_values, ensure_positive=False):
    """生成随机张量数据"""
    if not shape:
        # 标量
        if isinstance(range_values, list):
            value = float(np.random.uniform(range_values[0], range_values[1]))
        else:
            value = float(range_values)
        if ensure_positive:
            value = abs(value) + 0.1  # 确保为正数
        return value
    else:
        # 张量
        if isinstance(range_values, list):
            data = np.random.uniform(range_values[0], range_values[1], shape).astype(dtype)
        else:
            data = np.full(shape, float(range_values), dtype=dtype)
        if ensure_positive:
            data = np.abs(data) + 0.1  # 确保为正数
        return data

def convert_dtype(dtype_str):
    """转换数据类型字符串到 numpy dtype"""
    dtype_map = {
        'fp16': np.float16,
        'fp32': np.float32,
        'bf16': np.float32,  # numpy 没有 bf16，用 fp32 代替
        'float16': np.float16,
        'float32': np.float32,
        'float': np.float32
    }
    return dtype_map.get(dtype_str.lower(), np.float32)

def adam_apply_one_golden(input0, input1, input2, input3, input4,
                         mul0_x, mul1_x, mul2_x, mul3_x, add2_y):
    """
    AdamApplyOne 算子的 numpy 实现
    
    公式:
    output_0 = input_0^2 × mul_3_x + input_1 × mul_2_x
    output_1 = input_2 × mul_0_x + input_0 × mul_1_x
    output_2 = input_3 - (output_1 / sqrt(output_0) + add_2_y) × input_4
    """
    # 计算 output0
    output0 = np.square(input0) * mul3_x + input1 * mul2_x
    
    # 计算 output1
    output1 = input2 * mul0_x + input0 * mul1_x
    
    # 计算 output2
    output2 = input3 - (output1 / np.sqrt(output0) + add2_y) * input4
    
    return output0, output1, output2

def generate_golden_data(json_file, output_dir):
    """生成 golden 数据"""
    # 读取测试用例 JSON 文件
    with open(json_file, 'r') as f:
        test_cases = json.load(f)
    
    print(f"读取到 {len(test_cases)} 个测试用例")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, tc in enumerate(test_cases):
        print(f"\n生成测试用 {idx}: {tc['description']}")
        
        # 提取输入参数
        inputs = tc['inputs']
        input_dict = {}
        for inp in inputs:
            name = inp['name']
            dtype = convert_dtype(inp['dtype'])
            shape = parse_shape(inp['shape'])
            range_values = inp['range_values']
            
            # 生成数据
            # 确保 mul2_x, mul3_x, input1 为正数，以保证 output0 = input0^2 * mul3_x + input1 * mul2_x > 0
            ensure_positive = name in ['mul2_x', 'mul3_x', 'input1']
            data = generate_tensor(shape, dtype, range_values, ensure_positive)
            if not shape:
                # 标量，广播到与 input0 相同的 shape
                input0_shape = parse_shape(inputs[0]['shape'])
                data = np.full(input0_shape, data, dtype=dtype)
            else:
                if hasattr(data, 'astype'):
                    data = data.astype(dtype)
            
            input_dict[name] = data
        
        # 计算 golden 数据
        output0, output1, output2 = adam_apply_one_golden(
            input_dict['input0'],
            input_dict['input1'],
            input_dict['input2'],
            input_dict['input3'],
            input_dict['input4'],
            input_dict['mul0_x'],
            input_dict['mul1_x'],
            input_dict['mul2_x'],
            input_dict['mul3_x'],
            input_dict['add2_y']
        )
        
        # 保存输入和输出数据
        case_dir = os.path.join(output_dir, f'case_{idx:04d}')
        os.makedirs(case_dir, exist_ok=True)
        
        # 保存输入数据
        for name in ['input0', 'input1', 'input2', 'input3', 'input4',
                     'mul0_x', 'mul1_x', 'mul2_x', 'mul3_x', 'add2_y']:
            np.save(os.path.join(case_dir, f'{name}.npy'), input_dict[name])
        
        # 保存 golden 输出数据
        np.save(os.path.join(case_dir, 'golden_output0.npy'), output0)
        np.save(os.path.join(case_dir, 'golden_output1.npy'), output1)
        np.save(os.path.join(case_dir, 'golden_output2.npy'), output2)
        
        # 保存测试用例信息
        with open(os.path.join(case_dir, 'test_case.json'), 'w') as f:
            json.dump(tc, f, indent=2)
        
        print(f"  Shape: {input_dict['input0'].shape}")
        print(f"  Dtype: {tc['inputs'][0]['dtype']}")
        print(f"  保存到: {case_dir}")
    
    print(f"\n所有 golden 数据已生成到: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='生成 AdamApplyOne 算子的 golden 数据')
    parser.add_argument('--json-file', type=str,
                       default='ops-math/math/adam_apply_one/tests/st/aclnnAdamApplyOne/all_aclnnAdamApplyOne.json',
                       help='测试用例 JSON 文件路径')
    parser.add_argument('--output-dir', type=str,
                       default='ops-math/math/adam_apply_one/tests/st/aclnnAdamApplyOne/golden_data',
                       help='golden 数据输出目录')
    
    args = parser.parse_args()
    
    generate_golden_data(args.json_file, args.output_dir)

if __name__ == '__main__':
    main()
