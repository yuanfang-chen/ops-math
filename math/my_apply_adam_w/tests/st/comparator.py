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
MyApplyAdamW 精度比对工具
用于 NPU 输出与 CPU golden 的精度验证
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Union
import json
import os


class PrecisionComparator:
    """精度比对器"""
    
    # 精度阈值配置
    PRECISION_THRESHOLD = {
        "fp16": {"diff_thd": 0.001, "pct_thd": 0.001},
        "fp32": {"diff_thd": 0.0001, "pct_thd": 0.0001},
        "bf16": {"diff_thd": 0.004, "pct_thd": 0.004},
    }
    
    def __init__(self, verbose: bool = True):
        """
        初始化比对器
        
        Args:
            verbose: 是否打印详细信息
        """
        self.verbose = verbose
        self.results = []
    
    def get_threshold(self, dtype: str) -> Tuple[float, float]:
        """
        获取精度阈值
        
        Args:
            dtype: 数据类型
            
        Returns:
            (diff_thd, pct_thd): 绝对误差阈值和比例误差阈值
        """
        if dtype in self.PRECISION_THRESHOLD:
            return (
                self.PRECISION_THRESHOLD[dtype]["diff_thd"],
                self.PRECISION_THRESHOLD[dtype]["pct_thd"]
            )
        # 默认使用 fp32 阈值
        return (0.0001, 0.0001)
    
    def compare_single_tensor(
        self,
        output: Union[np.ndarray, torch.Tensor],
        golden: Union[np.ndarray, torch.Tensor],
        dtype: str,
        tensor_name: str = "output"
    ) -> Dict:
        """
        比对单个张量
        
        Args:
            output: NPU 输出
            golden: CPU golden
            dtype: 数据类型
            tensor_name: 张量名称
            
        Returns:
            比对结果字典
        """
        # 获取阈值
        diff_thd, pct_thd = self.get_threshold(dtype)
        
        # 转换为 numpy
        if isinstance(output, torch.Tensor):
            output_np = output.float().cpu().numpy()
        else:
            output_np = output.astype(np.float32)
        
        if isinstance(golden, torch.Tensor):
            golden_np = golden.float().cpu().numpy()
        else:
            golden_np = golden.astype(np.float32)
        
        # 计算差异
        diff = np.abs(output_np - golden_np)
        max_diff = float(np.max(diff))
        mean_diff = float(np.mean(diff))
        pct_diff = float(np.sum(diff > diff_thd) / diff.size)
        
        # 判断是否通过
        is_pass = (max_diff < diff_thd) and (pct_diff < pct_thd)
        
        result = {
            "tensor_name": tensor_name,
            "dtype": dtype,
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "pct_diff": pct_diff,
            "diff_thd": diff_thd,
            "pct_thd": pct_thd,
            "is_pass": is_pass,
            "shape": list(output_np.shape),
            "total_elements": int(output_np.size)
        }
        
        if self.verbose:
            status = "✓ PASS" if is_pass else "✗ FAIL"
            print(f"  [{tensor_name}] {status}")
            print(f"    max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}, pct_diff={pct_diff:.6f}")
            if not is_pass:
                print(f"    阈值: diff_thd={diff_thd}, pct_thd={pct_thd}")
        
        return result
    
    def compare_adamw_outputs(
        self,
        var_npu: Union[np.ndarray, torch.Tensor],
        m_npu: Union[np.ndarray, torch.Tensor],
        v_npu: Union[np.ndarray, torch.Tensor],
        var_golden: Union[np.ndarray, torch.Tensor],
        m_golden: Union[np.ndarray, torch.Tensor],
        v_golden: Union[np.ndarray, torch.Tensor],
        dtype: str,
        case_id: str
    ) -> Dict:
        """
        比对 AdamW 的三个输出张量
        
        Args:
            var_npu: NPU 输出的 var
            m_npu: NPU 输出的 m
            v_npu: NPU 输出的 v
            var_golden: CPU golden 的 var
            m_golden: CPU golden 的 m
            v_golden: CPU golden 的 v
            dtype: 数据类型
            case_id: 测试用例 ID
            
        Returns:
            比对结果字典
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"测试用例: {case_id}")
            print(f"数据类型: {dtype}")
            print(f"{'='*60}")
        
        # 比对三个输出
        var_result = self.compare_single_tensor(var_npu, var_golden, dtype, "var")
        m_result = self.compare_single_tensor(m_npu, m_golden, dtype, "m")
        v_result = self.compare_single_tensor(v_npu, v_golden, dtype, "v")
        
        # 汇总结果
        all_pass = var_result["is_pass"] and m_result["is_pass"] and v_result["is_pass"]
        
        result = {
            "case_id": case_id,
            "dtype": dtype,
            "all_pass": all_pass,
            "var": var_result,
            "m": m_result,
            "v": v_result
        }
        
        self.results.append(result)
        
        if self.verbose:
            status = "✓ 全部通过" if all_pass else "✗ 验证失败"
            print(f"\n结果: {status}")
        
        return result
    
    def generate_report(self, output_path: str = None) -> str:
        """
        生成测试报告
        
        Args:
            output_path: 报告输出路径，如果为 None 则不保存
            
        Returns:
            报告字符串
        """
        total = len(self.results)
        passed = sum(1 for r in self.results if r["all_pass"])
        failed = total - passed
        
        report_lines = [
            "=" * 60,
            "MyApplyAdamW ST 测试报告",
            "=" * 60,
            f"总用例数: {total}",
            f"通过数: {passed}",
            f"失败数: {failed}",
            f"通过率: {passed/total*100:.1f}%" if total > 0 else "通过率: N/A",
            "=" * 60,
        ]
        
        # 按用例列出结果
        for result in self.results:
            status = "✓" if result["all_pass"] else "✗"
            report_lines.append(f"{status} {result['case_id']} ({result['dtype']})")
            if not result["all_pass"]:
                for tensor_name in ["var", "m", "v"]:
                    if not result[tensor_name]["is_pass"]:
                        report_lines.append(f"    - {tensor_name}: max_diff={result[tensor_name]['max_diff']:.6e}")
        
        report_lines.append("=" * 60)
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            print(f"报告已保存到: {output_path}")
        
        return report


def compare_and_report(
    var_npu: torch.Tensor,
    m_npu: torch.Tensor,
    v_npu: torch.Tensor,
    var_golden: torch.Tensor,
    m_golden: torch.Tensor,
    v_golden: torch.Tensor,
    dtype: str,
    case_id: str,
    diff_count_threshold: int = 20
) -> bool:
    """
    比对并打印详细报告（差异超过阈值的点打印前 N 个）
    
    Args:
        var_npu: NPU 输出的 var
        m_npu: NPU 输出的 m
        v_npu: NPU 输出的 v
        var_golden: CPU golden 的 var
        m_golden: CPU golden 的 m
        v_golden: CPU golden 的 v
        dtype: 数据类型
        case_id: 测试用例 ID
        diff_count_threshold: 打印差异点的阈值数量
        
    Returns:
        是否全部通过
    """
    comparator = PrecisionComparator(verbose=True)
    result = comparator.compare_adamw_outputs(
        var_npu, m_npu, v_npu,
        var_golden, m_golden, v_golden,
        dtype, case_id
    )
    
    # 如果有失败，打印差异较大的点
    if not result["all_pass"]:
        print("\n差异详情:")
        for tensor_name in ["var", "m", "v"]:
            tensor_result = result[tensor_name]
            if not tensor_result["is_pass"]:
                print(f"\n  {tensor_name} 差异较大的前 {diff_count_threshold} 个点:")
                
                # 根据 tensor_name 获取对应的 NPU 和 Golden 数据
                if tensor_name == "var":
                    npu_data = var_npu.float().cpu().numpy().flatten()
                    golden_data = var_golden.float().cpu().numpy().flatten()
                elif tensor_name == "m":
                    npu_data = m_npu.float().cpu().numpy().flatten()
                    golden_data = m_golden.float().cpu().numpy().flatten()
                elif tensor_name == "v":
                    npu_data = v_npu.float().cpu().numpy().flatten()
                    golden_data = v_golden.float().cpu().numpy().flatten()
                else:
                    continue  # 跳过未知的tensor name
                 
                # 计算差异
                diff = np.abs(npu_data - golden_data)
                
                # 找出差异最大的点
                top_indices = np.argsort(diff)[-diff_count_threshold:][::-1]
                
                for idx in top_indices:
                    print(f"    idx={idx}: npu={npu_data[idx]:.6f}, golden={golden_data[idx]:.6f}, diff={diff[idx]:.6f}")
    
    return result["all_pass"]


if __name__ == "__main__":
    # 简单测试
    print("精度比对工具测试")
    
    # 创建比对器
    comparator = PrecisionComparator()
    
    # 测试数据
    var_npu = torch.randn(1024, dtype=torch.float32)
    m_npu = torch.randn(1024, dtype=torch.float32)
    v_npu = torch.randn(1024, dtype=torch.float32)
    
    # 添加一些误差
    var_golden = var_npu.clone()
    m_golden = m_npu.clone()
    v_golden = v_npu.clone()
    
    # 比较
    result = comparator.compare_adamw_outputs(
        var_npu, m_npu, v_npu,
        var_golden, m_golden, v_golden,
        "fp32", "TEST-001"
    )
    
    # 生成报告
    print(comparator.generate_report())