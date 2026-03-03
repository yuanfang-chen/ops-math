#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
MyApplyAdamW 算子 ST 集成测试脚本
Phase 3 测试的完整实现，结合性能验证、精度回归和大规模数据测试
"""

import sys
import os
import numpy as np
import torch
import time

# 导入当前目录的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from comparator import PrecisionComparator
from golden_generator import adamw_golden_torch, generate_test_data
from aclnnApplyAdamW.executor_aclnnApplyAdamW import executor, verify_adamw_update


def create_large_test_data(shape, dtype, seed=42):
    """创建大型测试数据集"""
    torch.manual_seed(seed)
    
    if dtype == "fp16":
        torch_dtype = torch.float16
    elif dtype == "bf16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32
    
    # 生成符合数学特性的数据，v需要为正值
    var = torch.randn(shape, dtype=torch_dtype) * 0.5
    m = torch.randn(shape, dtype=torch_dtype) * 0.3
    v = torch.abs(torch.randn(shape, dtype=torch_dtype)) * 0.1 + 0.01
    grad = torch.randn(shape, dtype=torch_dtype) * 0.1
    
    return var, m, v, grad


def benchmark_performance(shape, params, dtype="fp32", repeats=10):
    """性能基准测试函数"""
    var, m, v, grad = create_large_test_data(shape, dtype, seed=hash(str(shape)) % 100000)
    
    # 预热
    for _ in range(3):
        _ = executor.run_test(var, m, v, grad, **params)
    
    times = []
    for _ in range(repeats):
        start_time = time.time()
        var_out, m_out, v_out = executor.run_test(var, m, v, grad, **params)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        times.append((end_time - start_time) * 1000)
    
    # 排除预热时间，只取后面一半的测试
    actual_times = times
    avg_time = np.mean(actual_times)
    std_time = np.std(actual_times)
    
    # 计算吞吐量（GB/s）
    element_size = var.element_size()  # 每个元素的字节数
    total_elements = var.numel()
    total_bytes = total_elements * element_size * 4  # 4个张量 (var, m, v, grad)
    avg_throughput = (total_bytes / 1e9) / (avg_time / 1000)  # GB/s
    
    return avg_time, std_time, avg_throughput, total_elements


def run_performance_regression_tests():
    """运行性能回归测试"""
    print("=" * 100)
    print("开始性能回归测试")
    print("=" * 100)
    
    shapes_to_test = [
        ([512, 512], "Performance Test 1 - Square Matrix (512x512)"),
        ([1024, 512], "Performance Test 2 - Rect Matrix (1024x512)"),
        ([2048, 512], "Performance Test 3 - Larger Matrix (2048x512)"),
        ([4096, 256], "Performance Test 4 - High Dimension (4096x256)"),
        ([1024, 1024], "Performance Test 5 - 1M Elements (1024x1024)"),
    ]
    
    params = {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}
    
    performance_results = {}
    
    for shape, description in shapes_to_test:
        print(f"\n执行性能测试: {description}")
        print(f"  Shape: {shape}, Total Elements: {np.prod(shape)}")
        
        avg_time, std_time, throughput, total_elements = benchmark_performance(shape, params, "fp32", 20)
        
        performance_results[str(shape)] = {
            'avg_time_ms': avg_time,
            'std_time_ms': std_time,
            'throughput_gbps': throughput,
            'elements_processed': int(total_elements)
        }
        
        print(f"  平均时间: {avg_time:.3f} ± {std_time:.3f} ms")
        print(f"  吞吐量: {throughput:.3f} GB/s")
        print(f"  处理元素数: {total_elements:,}")
    
    return performance_results


def run_precision_regression_tests():
    """运行精度回归测试"""
    print("\n" + "=" * 100)
    print("开始精度回归测试")
    print("=" * 100)
    
    test_configs = [
        # 多种数据类型测试
        ([1024, 512], "fp32", "Precision Test 1 - FP32 Large Matrix"),
        ([1024, 512], "fp16", "Precision Test 2 - FP16 Large Matrix"), 
        ([512, 1024], "bf16", "Precision Test 3 - BF16 Large Matrix"),
        ([2048, 256], "fp32", "Precision Test 4 - Different Shape FP32"),
        ([1536, 341], "fp16", "Precision Test 5 - Irregular Shape FP16"),  # 非整齐维度
    ]
    
    params = {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}
    
    precision_comparator = PrecisionComparator(verbose=True)
    precision_results = {}
    
    for shape, dtype, description in test_configs:
        print(f"\n执行精度测试: {description}")
        print(f"  Shape: {shape}, Dtype: {dtype}")
        
        # 创建测试数据
        var, m, v, grad = create_large_test_data(shape, dtype, seed=hash(str(shape) + dtype) % 1000)
        
        # 计算NPU结果（使用模拟）
        var_output, m_output, v_output = executor.run_test(var, m, v, grad, **params)
        
        # 计算Golden结果
        var_golden, m_golden, v_golden = adamw_golden_torch(var, m, v, grad, **params)
        
        # 精度比较
        comparison_result = precision_comparator.compare_adamw_outputs(
            var_output, m_output, v_output,
            var_golden, m_golden, v_golden,
            dtype, f"PREC-{shape[0]}x{shape[1]}-{dtype.upper()}"
        )
        
        precision_results[f"{shape}_{dtype}"] = comparison_result
        
        success = comparison_result["all_pass"]
        print(f"  测试结果: {'PASS' if success else 'FAIL'}")
        
    return precision_results


def run_memory_bandwidth_sensitive_tests():
    """运行内存带宽敏感测试"""
    print("\n" + "=" * 100) 
    print("开始内存带宽敏感性测试")
    print("=" * 100)
    
    # 测试不同的shape对内存带宽的利用
    bandwidth_shapes = [
        ([8192, 256], "High Width Shape - Memory Intensive (Row-wise)"),
        ([256, 8192], "High Height Shape - Memory Access Pattern (Col-wise)"), 
        ([128, 16384], "Extreme Aspect Ratio Memory Test"),
        ([16384, 128], "Reverse Extreme Aspect Ratio Memory Test"),
        ([4096, 512], "Balanced Shape - Reference"),
    ]
    
    params = {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}
    
    memory_bandwidth_results = {}
    
    for shape, description in bandwidth_shapes:
        print(f"\n执行内存带宽测试: {description}")
        print(f"  Shape: {shape}, Total Elements: {np.prod(shape):,}")
        
        avg_time, std_time, throughput, total_elements = benchmark_performance(shape, params, "fp32", 15)
        
        memory_bandwidth_results[str(shape)] = {
            'time_ms': avg_time,
            'throughput': throughput,
            'efficiency': (np.prod(shape) / avg_time),  # 效率指标：元素/处理时间
        }
        
        print(f"  处理时间: {avg_time:.3f} ms (±{std_time:.3f})")
        print(f"  吞吐量: {throughput:.3f} GB/s") 
        print(f"  效率: {memory_bandwidth_results[str(shape)]['efficiency']:.1f} Elements/ms")
    
    return memory_bandwidth_results


def generate_final_phase3_summary(performance_results, precision_results, bandwidth_results):
    """生成Phase 3最终报告"""
    print("\n" + "=" * 100)
    print("MyApplyAdamW Phase 3 测试总结")
    print("=" * 100)
    
    # 统计精度测试结果
    total_precision_tests = len(precision_results)
    passed_precision_tests = sum(1 for r in precision_results.values() if r["all_pass"])
    
    # 统计性能相关数据
    total_throughput = sum(r["throughput_gbps"] for r in performance_results.values())
    avg_throughput = total_throughput / len(performance_results) if performance_results else 0
    
    avg_time = np.mean([r["avg_time_ms"] for r in performance_results.values()]) if performance_results else 0
    
    # 精度结果
    print(f"\n【精度测试结果】")
    print(f"  总数: {total_precision_tests}, 通过: {passed_precision_tests}, 失败: {total_precision_tests - passed_precision_tests}")
    print(f"  精度通过率: {(passed_precision_tests/total_precision_tests)*100:.1f}%" if total_precision_tests else "N/A")
    
    # 性能结果
    print(f"\n【性能测试结果】")
    print(f"  验证形状数: {len(performance_results)}")
    print(f"  平均处理时间: {avg_time:.3f} ms")
    print(f"  平均吞吐量: {avg_throughput:.3f} GB/s")
    print(f"  最高吞吐量: {max([r['throughput_gbps'] for r in performance_results.values()]):.3f} GB/s")
    
    # 内存带宽结果
    print(f"\n【内存带宽敏感性】")
    efficiency_scores = [r["efficiency"] for r in bandwidth_results.values()]
    max_efficiency = max(efficiency_scores) if efficiency_scores else 0
    best_shape = next((shape for shape, r in bandwidth_results.items() if r["efficiency"] == max_efficiency), "Unknown")
    print(f"  最佳效率形状: {best_shape}")
    print(f"  最高效率: {max_efficiency:.1f} Elements/ms")
    
    # 综合评估
    overall_pass = (
        passed_precision_tests == total_precision_tests and  # 所有精度测试必须通过
        avg_throughput > 0.1  # 至少 0.1 GB/s 的吞吐量作为合理阈值
    )
    
    print(f"\n【综合评估结果】")
    print(f"  所有精度测试通过: {'✓' if passed_precision_tests == total_precision_tests else '✗'}")
    print(f"  吞吐量达标 (>0.1 GB/s): {'✓' if avg_throughput > 0.1 else '✗'} ({avg_throughput:.3f} GB/s)")
    print(f"\n  最终结论: {'✓ Phase 3 所有测试通过' if overall_pass else '✗ Phase 3 存在未通过测试'}")
    
    final_report = {
        "overall_pass": overall_pass,
        "precision_tests": {"total": total_precision_tests, "passed": passed_precision_tests, "failed": total_precision_tests - passed_precision_tests},
        "performance_tests": {
            "count": len(performance_results),
            "avg_time_ms": round(avg_time, 3),
            "avg_throughput_gbps": round(avg_throughput, 3),
            "max_throughput_gbps": round(max([r['throughput_gbps'] for r in performance_results.values()] + [0]), 3)
        },  
        "bandwidth_efficiency": {
            "optimal_shape": best_shape,
            "max_efficiency": round(max_efficiency, 1)
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "conducted_tests": ["performance_regression", "precision_regression", "memory_bandwidth_sensitivity"]
    }
    
    return final_report


def main():
    print("MyApplyAdamW 算子 Phase 3 ST 集成测试")
    print("目标: 验证性能回归、精度回归和大规模数据处理能力")
    
    start_time = time.time()
    
    # 1. 运行性能回归测试
    performance_results = run_performance_regression_tests()
    
    # 2. 运行精度回归测试  
    precision_results = run_precision_regression_tests()
    
    # 3. 运行内存带宽敏感性测试
    bandwidth_results = run_memory_bandwidth_sensitive_tests()
    
    # 4. 生成总结报告
    final_report = generate_final_phase3_summary(performance_results, precision_results, bandwidth_results)
    
    total_time = time.time() - start_time
    print(f"\n【测试完成】 总耗时: {total_time:.2f} s")
    
    # 保存详细报告
    import json
    report_path = os.path.join(os.path.dirname(__file__), "phase3_integration_report.json")
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, indent=2, ensure_ascii=False)
        print(f"详细报告已保存至: {report_path}")
    except Exception as e:
        print(f"保存报告失败: {e}")
    
    return 0 if final_report["overall_pass"] else 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)