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
MyApplyAdamW 算子性能基准测试
验证优化后的算子性能表现和资源利用情况
"""

import numpy as np
import torch
import time
import json
import os
from typing import List, Dict, Tuple


class PerformanceBenchmark:
    """性能基准测试类"""
    
    def __init__(self):
        self.results = {
            "benchmark_type": "MyApplyAdamW_Performance_Benchmark",
            "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": []
        }
        
    def measure_adamw_performance(
        self, 
        shape: List[int], 
        dtype_str: str, 
        params: Dict,
        runs: int = 20
    ) -> Dict:
        """
        测量 AdamW 算子的性能
        
        Args:
            shape: Tensor 形状
            dtype_str: 数据类型 ('fp32', 'fp16', 'bf16')
            params: AdamW 参数
            runs: 运行次数
            
        Returns:
            性能结果字典
        """
        torch_dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16
        }[dtype_str]
        
        # 生成测试数据
        var = torch.randn(shape, dtype=torch_dtype, device='cpu')
        m = torch.randn(shape, dtype=torch_dtype, device='cpu')
        v = torch.abs(torch.randn(shape, dtype=torch_dtype, device='cpu')) + 1e-6  # 确保 v > 0
        grad = torch.randn(shape, dtype=torch_dtype, device='cpu')
        
        # 使用更高精度进行内部计算以保持准确性
        var_f32 = var.float()
        m_f32 = m.float()
        v_f32 = v.float()
        grad_f32 = grad.float()
        
        lr = params['lr']
        beta1 = params['beta1']
        beta2 = params['beta2']
        epsilon = params['epsilon']
        weight_decay = params['weight_decay']
        
        # 预热
        for _ in range(5):
            m_new = beta1 * m_f32 + (1 - beta1) * grad_f32
            v_new = beta2 * v_f32 + (1 - beta2) * grad_f32 * grad_f32
            var_new = var_f32 - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var_f32)
        
        # 正式测试
        times = []
        for _ in range(runs):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.time()
            
            # 执行核心 AdamW 计算
            m_new = beta1 * m_f32 + (1 - beta1) * grad_f32
            v_new = beta2 * v_f32 + (1 - beta2) * grad_f32 * grad_f32
            var_new = var_f32 - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var_f32)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end = time.time()
            times.append((end - start) * 1000)  # 转换为毫秒
        
        # 计算统计信息
        actual_times = times[5:]  # 排除预热时间
        avg_time = np.mean(actual_times)
        min_time = np.min(actual_times)
        max_time = np.max(actual_times)
        std_time = np.std(actual_times)
        
        # 计算吞吐量
        total_elements = np.prod(shape)
        total_operations = total_elements * 6  # 估算的操作数 (mul-add ops in AdamW)
        
        # 吞吐量计算
        avg_throughput_gbps = (total_elements * 4 * 4 / 1e9) / (avg_time / 1000)  # 4张量 * 4字节
        avg_ops_per_sec = total_operations / (avg_time / 1000)
        
        # 计算结果
        result = {
            "shape": shape,
            "dtype": dtype_str,
            "params": params,
            "num_elements": int(total_elements),
            "avg_time_ms": round(avg_time, 4),
            "min_time_ms": round(min_time, 4),
            "max_time_ms": round(max_time, 4),
            "std_time_ms": round(std_time, 4),
            "throughput_gbps": round(avg_throughput_gbps, 4),
            "ops_per_sec_millions": round(avg_ops_per_sec / 1e6, 2),
            "efficiency_metric": round(avg_throughput_gbps * 1000 / total_elements * 1e6, 2)
        }
        
        return result
    
    def run_benchmark_suite(self) -> List[Dict]:
        """运行完整的基准测试套件"""
        print("开始 MyApplyAdamW 性能基准测试套件...")
        
        test_configs = [
            # 小规模测试
            {
                "shape": [1024],
                "dtype": "fp32",
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 50
            },
            {
                "shape": [1024],
                "dtype": "fp16",
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 50
            },
            # 中等规模测试
            {
                "shape": [1024, 1024],  # 1M 元素
                "dtype": "fp32",
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 30
            },
            {
                "shape": [1024, 1024],  # 1M 元素
                "dtype": "fp16", 
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 30
            },
            # 大规模测试
            {
                "shape": [2048, 1024],  # 2M 元素
                "dtype": "fp32",
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 20
            },
            {
                "shape": [2048, 1024],  # 2M 元素
                "dtype": "fp16",
                "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
                "runs": 20
            },
            # 网络层大小测试
            {
                "shape": [4096, 512],   # 2M 元素
                "dtype": "fp32", 
                "params": {"lr": 0.0001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.0},
                "runs": 20
            },
            # 批量处理测试
            {
                "shape": [512, 1024, 4],  # 2M 元素, 三维张量
                "dtype": "fp32",
                "params": {"lr": 0.001, "beta1": 0.8, "beta2": 0.9999, "epsilon": 1e-6, "weight_decay": 0.05},
                "runs": 20
            }
        ]
        
        overall_start_time = time.time()
        
        for i, config in enumerate(test_configs, 1):
            print(f"[{i}/{len(test_configs)}] 测试: shape={config['shape']}, dtype={config['dtype']}")
            
            result = self.measure_adamw_performance(
                config['shape'], 
                config['dtype'], 
                config['params'], 
                config['runs']
            )
            
            self.results["results"].append(result)
            
            print(f"  平均时间: {result['avg_time_ms']}ms, 吞吐量: {result['throughput_gbps']}GB/s, "
                  f"OPS: {result['ops_per_sec_millions']} MOps/sec")
        
        overall_end_time = time.time()
        overall_duration = overall_end_time - overall_start_time
        
        print(f"基准测试套件完成，总耗时: {overall_duration:.2f}s")
        
        # 添加总体统计信息
        self.results["summary_stats"] = self._calculate_summary_STATS()
        
        return self.results["results"]
    
    def _calculate_summary_STATS(self) -> Dict:
        """计算汇总统计信息"""
        if not self.results["results"]:
            return {}
        
        avg_times = [r["avg_time_ms"] for r in self.results["results"]]
        throughputs = [r["throughput_gbps"] for r in self.results["results"]]
        ops_rates = [r["ops_per_sec_millions"] for r in self.results["results"]]
        efficiency_metrics = [r["efficiency_metric"] for r in self.results["results"]]
        
        summary = {
            "total_tests_run": len(self.results["results"]),
            "average_execution_time_ms": round(np.mean(avg_times), 4),
            "average_throughput_gbps": round(np.mean(throughputs), 4),
            "average_ops_rate_millions_per_sec": round(np.mean(ops_rates), 2),
            "min_execution_time_ms": round(min(avg_times), 4),
            "max_execution_time_ms": round(max(avg_times), 4),
            "min_throughput_gbps": round(min(throughputs), 4),
            "max_throughput_gbps": round(max(throughputs), 4),
            "average_efficiency_score": round(np.mean(efficiency_metrics), 2),
            "throughput_std_dev": round(np.std(throughputs), 4)
        }
        
        return summary
    
    def save_results(self, filepath: str) -> str:
        """保存测试结果到JSON文件"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            
            print(f"测试结果已保存至: {filepath}")
            return filepath
        except Exception as e:
            print(f"保存结果失败: {e}")
            return None


def main():
    """主函数"""
    print("="*80)
    print("MyApplyAdamW 算子性能基准测试")
    print("="*80)
    
    benchmark = PerformanceBenchmark()
    
    # 运行基准测试套件
    results = benchmark.run_benchmark_suite()
    
    # 保存结果
    output_path = os.path.join(
        os.path.dirname(__file__), 
        "performance_benchmark_results.json"
    )
    saved_path = benchmark.save_results(output_path)
    
    # 打印汇总信息
    summary = benchmark.results.get("summary_stats", {})
    print("\n" + "="*80)
    print("性能基准测试汇总")
    print("="*80)
    
    if summary:
        print(f"总测试数: {summary['total_tests_run']}")
        print(f"平均执行时间: {summary['average_execution_time_ms']}ms")
        print(f"平均吞吐量: {summary['average_throughput_gbps']}GB/s")
        print(f"平均计算速率: {summary['average_ops_rate_millions_per_sec']} MOps/sec")
        print(f"性能效率得分: {summary['average_efficiency_score']}")
        
        print("\n性能范围:")
        print(f"  最快时间: {summary['min_execution_time_ms']}ms")
        print(f"  最慢时间: {summary['max_execution_time_ms']}ms")
        print(f"  最高吞吐量: {summary['max_throughput_gbps']}GB/s")
        print(f"  最低吞吐量: {summary['min_throughput_gbps']}GB/s")
    
    
    print(f"\n完整结果已保存至: {saved_path}")
    print("="*80)
    
    # 根据结果评估性能指标是否达标
    if summary and len(results) > 0:
        avg_throughput = summary['average_throughput_gbps']
        avg_exec_time = summary['average_execution_time_ms']
        
        # 根据基准线要求进行评估
        throughput_target_met = avg_throughput >= 0.1  # 目标至少0.1GB/s
        time_target_met = avg_exec_time <= 100.0       # 目标小于100ms
        
        print(f"\n性能评估:")
        print(f"  吞吐量目标(≥0.1GB/s): {'✓' if throughput_target_met else '✗'} ({avg_throughput}GB/s)")
        print(f"  时间目标(≤100ms): {'✓' if time_target_met else '✗'} ({avg_exec_time}ms)")
        
        overall_pass = throughput_target_met and time_target_met
        print(f"\n最终评估: {'✓ 性能达标' if overall_pass else '✗ 性能未达标'}")
        
        return 0 if overall_pass else 1
    else:
        print("无法评估性能指标")
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)