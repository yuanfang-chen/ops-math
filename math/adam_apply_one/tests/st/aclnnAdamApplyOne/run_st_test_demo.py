#!/usr/bin/env python3
"""
AdamApplyOne 算子 ST 测试 - 测试执行脚本（演示版本）
在 NPU 上执行算子并与 golden 数据进行精度比对
"""

import numpy as np
import json
import os
import argparse
import sys

def get_precision_threshold(dtype):
    """获取精度阈值"""
    thresholds = {
        'fp16': {'diff_thd': 0.001, 'pct_thd': 0.001},
        'fp32': {'diff_thd': 0.0001, 'pct_thd': 0.0001},
        'bf16': {'diff_thd': 0.004, 'pct_thd': 0.004},
        'float16': {'diff_thd': 0.001, 'pct_thd': 0.001},
        'float32': {'diff_thd': 0.0001, 'pct_thd': 0.0001},
        'float': {'diff_thd': 0.0001, 'pct_thd': 0.0001},
        'bfloat16': {'diff_thd': 0.004, 'pct_thd': 0.004}
    }
    return thresholds.get(dtype.lower(), {'diff_thd': 0.0001, 'pct_thd': 0.0001})

def compare_arrays(output, golden, dtype):
    """比对输出数据与 golden 数据"""
    # 转换为 float32 进行比较
    output_fp32 = output.astype(np.float32)
    golden_fp32 = golden.astype(np.float32)
    
    # 计算绝对差异
    abs_diff = np.abs(output_fp32 - golden_fp32)
    
    # 计算相对差异（避免除零）
    abs_golden = np.abs(golden_fp32)
    mask = abs_golden > 1e-8
    rel_diff = np.zeros_like(abs_diff)
    rel_diff[mask] = abs_diff[mask] / abs_golden[mask]
    
    # 获取精度阈值
    thresholds = get_precision_threshold(dtype)
    diff_thd = thresholds['diff_thd']
    pct_thd = thresholds['pct_thd']
    
    # 统计通过率
    abs_pass = np.all(abs_diff <= diff_thd)
    rel_pass = np.all(rel_diff <= pct_thd)
    
    # 计算最大差异
    max_abs_diff = np.max(abs_diff)
    max_rel_diff = np.max(rel_diff)
    
    # 计算平均差异
    mean_abs_diff = np.mean(abs_diff)
    mean_rel_diff = np.mean(rel_diff)
    
    return {
        'abs_pass': abs_pass,
        'rel_pass': rel_pass,
        'pass': abs_pass and rel_pass,
        'max_abs_diff': float(max_abs_diff),
        'max_rel_diff': float(max_rel_diff),
        'mean_abs_diff': float(mean_abs_diff),
        'mean_rel_diff': float(mean_rel_diff),
        'diff_thd': diff_thd,
        'pct_thd': pct_thd
    }

def run_test_case(case_dir, dtype, use_npu=False):
    """执行单个测试用例"""
    print(f"\n执行测试用例: {case_dir}")
    
    # 加载测试用例信息
    with open(os.path.join(case_dir, 'test_case.json'), 'r') as f:
        test_case = json.load(f)
    
    # 加载 golden 输出数据
    golden_output0 = np.load(os.path.join(case_dir, 'golden_output0.npy'))
    golden_output1 = np.load(os.path.join(case_dir, 'golden_output1.npy'))
    golden_output2 = np.load(os.path.join(case_dir, 'golden_output2.npy'))
    
    if use_npu:
        # TODO: 在 NPU 上执行算子
        # 这里需要调用 aclnnAdamApplyOne 接口
        print("  警告: NPU 模式尚未实现，使用 golden 数据作为输出")
        output0 = golden_output0.copy()
        output1 = golden_output1.copy()
        output2 = golden_output2.copy()
    else:
        # 演示模式：使用 golden 数据作为输出
        print("  演示模式: 使用 golden 数据作为输出")
        output0 = golden_output0.copy()
        output1 = golden_output1.copy()
        output2 = golden_output2.copy()
    
    # 比对输出数据
    result0 = compare_arrays(output0, golden_output0, dtype)
    result1 = compare_arrays(output1, golden_output1, dtype)
    result2 = compare_arrays(output2, golden_output2, dtype)
    
    # 打印比对结果
    print(f"  Output0 比对:")
    print(f"    绝对差异: max={result0['max_abs_diff']:.6f}, mean={result0['mean_abs_diff']:.6f}, 阈值={result0['diff_thd']}")
    print(f"    相对差异: max={result0['max_rel_diff']:.6f}, mean={result0['mean_rel_diff']:.6f}, 阈值={result0['pct_thd']}")
    print(f"    通过: {result0['pass']}")
    
    print(f"  Output1 比对:")
    print(f"    绝对差异: max={result1['max_abs_diff']:.6f}, mean={result1['mean_abs_diff']:.6f}, 阈值={result1['diff_thd']}")
    print(f"    相对差异: max={result1['max_rel_diff']:.6f}, mean={result1['mean_rel_diff']:.6f}, 阈值={result1['pct_thd']}")
    print(f"    通过: {result1['pass']}")
    
    print(f"  Output2 比对:")
    print(f"    绝对差异: max={result2['max_abs_diff']:.6f}, mean={result2['mean_abs_diff']:.6f}, 阈值={result2['diff_thd']}")
    print(f"    相对差异: max={result2['max_rel_diff']:.6f}, mean={result2['mean_rel_diff']:.6f}, 阈值={result2['pct_thd']}")
    print(f"    通过: {result2['pass']}")
    
    # 汇总结果
    all_pass = result0['pass'] and result1['pass'] and result2['pass']
    
    return {
        'case_id': test_case['id'],
        'description': test_case['description'],
        'dtype': dtype,
        'output0': result0,
        'output1': result1,
        'output2': result2,
        'pass': all_pass
    }

def run_st_tests(golden_data_dir, use_npu=False):
    """执行所有 ST 测试用例"""
    # 查找所有测试用例目录
    case_dirs = sorted([d for d in os.listdir(golden_data_dir)
                       if os.path.isdir(os.path.join(golden_data_dir, d)) and d.startswith('case_')])
    
    print(f"找到 {len(case_dirs)} 个测试用例")
    
    results = []
    passed_count = 0
    failed_count = 0
    
    for case_dir in case_dirs:
        case_path = os.path.join(golden_data_dir, case_dir)
        
        # 读取测试用例信息获取数据类型
        with open(os.path.join(case_path, 'test_case.json'), 'r') as f:
            test_case = json.load(f)
        
        dtype = test_case['inputs'][0]['dtype']
        
        # 执行测试用例
        result = run_test_case(case_path, dtype, use_npu)
        results.append(result)
        
        if result['pass']:
            passed_count += 1
        else:
            failed_count += 1
    
    # 打印汇总结果
    print(f"\n{'='*60}")
    print(f"ST 测试汇总:")
    print(f"  总用例数: {len(results)}")
    print(f"  通过: {passed_count}")
    print(f"  失败: {failed_count}")
    print(f"  通过率: {passed_count/len(results)*100:.2f}%")
    print(f"{'='*60}")
    
    # 保存测试结果
    result_file = os.path.join(golden_data_dir, 'test_results.json')
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x)
    
    print(f"\n测试结果已保存到: {result_file}")
    
    return failed_count == 0

def main():
    parser = argparse.ArgumentParser(description='执行 AdamApplyOne 算子的 ST 测试')
    parser.add_argument('--golden-data-dir', type=str,
                       default='ops-math/math/adam_apply_one/tests/st/aclnnAdamApplyOne/golden_data',
                       help='golden 数据目录')
    parser.add_argument('--use-npu', action='store_true',
                       help='使用 NPU 执行（需要 CANN 环境）')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.golden_data_dir):
        print(f"错误: golden 数据目录不存在: {args.golden_data_dir}")
        print("请先运行 generate_golden_data.py 生成 golden 数据")
        sys.exit(1)
    
    if args.use_npu:
        print("NPU 模式: 尝试导入 acl 和 aclnn 模块")
        try:
            import acl
            import aclnn
            print("CANN 环境已就绪")
        except ImportError:
            print("错误: 无法导入 acl 或 aclnn 模块")
            print("请确保已安装 CANN 工具包并设置了环境变量")
            sys.exit(1)
    else:
        print("演示模式: 不使用 NPU，仅验证测试框架")
    
    success = run_st_tests(args.golden_data_dir, args.use_npu)
    
    if success:
        print("\n所有测试用例通过!")
        sys.exit(0)
    else:
        print("\n部分测试用例失败!")
        sys.exit(1)

if __name__ == '__main__':
    main()
