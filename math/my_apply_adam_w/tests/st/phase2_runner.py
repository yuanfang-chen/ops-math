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
MyApplyAdamW 算子 Phase 2 ST 测试执行器
执行所有 L1 级别的测试用例（边界条件、数据类型、Shape、参数组合）
"""

import sys
import os
import pytest
import unittest
from typing import List, Dict, Tuple

# 添加项目根目录到 Python 路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, "..", "..", ".."))


def run_l1_boundary_tests():
    """执行边界条件测试 (L1-001 到 L1-010)"""
    print("="*60)
    print("执行边界条件测试 (L1-001 至 L1-010)")
    print("="*60)
    
    # 这些是边界条件的代表性测试
    test_dir = os.path.join(project_root, "test_my_apply_adam_w_L1.py")
    cmd_args = [test_dir, "-k", "boundary", "-v"]
    
    exit_code = pytest.main(cmd_args)
    return exit_code == 0


def run_l1_datatype_tests():
    """执行数据类型测试 (L1-011 到 L1-016)"""
    print("="*60)
    print("执行数据类型测试 (L1-011 至 L1-016)")
    print("="*60)
    
    test_dir = os.path.join(project_root, "test_my_apply_adam_w_L1.py")
    cmd_args = [test_dir, "-k", "datatype", "-v"]
    
    exit_code = pytest.main(cmd_args)
    return exit_code == 0


def run_l1_shape_tests():
    """执行 Shape 测试 (L1-017 到 L1-023)"""
    print("="*60)
    print("执行 Shape 测试 (L1-017 至 L1-023)")
    print("="*60)
    
    test_dir = os.path.join(project_root, "test_my_apply_adam_w_L1.py")
    cmd_args = [test_dir, "-k", "shape", "-v"]
    
    exit_code = pytest.main(cmd_args)
    return exit_code == 0


def run_l1_param_tests():
    """执行参数组合测试 (L1-024 到 L1-027)"""
    print("="*60)
    print("执行参数组合测试 (L1-024 至 L1-027)")
    print("="*60)
    
    test_dir = os.path.join(project_root, "test_my_apply_adam_w_L1.py")
    cmd_args = [test_dir, "-k", "parameter", "-v"]
    
    exit_code = pytest.main(cmd_args)
    return exit_code == 0


def run_all_l1_tests():
    """执行所有 L1 测试"""
    print("MyApplyAdamW Phase 2 测试套件")
    print("="*60)
    print("开始执行 L1 级别测试用例 (共 27 个)")
    print("="*60)
    
    # 执行各类测试
    results = {}
    
    # 1. 边界条件测试
    print("\n【1】边界条件测试 (L1-001 到 L1-010)")
    res1 = run_l1_boundary_tests()
    results['boundary'] = res1
    
    # 2. 数据类型测试
    print("\n【2】数据类型测试 (L1-011 到 L1-016)")
    res2 = run_l1_datatype_tests()
    results['datatype'] = res2
    
    # 3. Shape 测试
    print("\n【3】Shape 测试 (L1-017 到 L1-023)")
    res3 = run_l1_shape_tests()
    results['shape'] = res3
    
    # 4. 参数组合测试
    print("\n【4】参数组合测试 (L1-024 到 L1-027)")
    res4 = run_l1_param_tests()
    results['param'] = res4
    
    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    
    total_passed = sum(1 for passed in results.values() if passed)
    total_tests = len(results)
    
    print(f"类别总数: {total_tests}")
    print(f"通过类别: {total_passed}")
    print(f"失败类别: {total_tests - total_passed}")
    
    categories = {
        'boundary': '边界条件 (10个)',
        'datatype': '数据类型 (6个)', 
        'shape': 'Shape测试 (7个)',
        'param': '参数组合 (4个)'
    }
    
    for key, desc in categories.items():
        status = "✓ PASS" if results.get(key, False) else "✗ FAIL"
        print(f"- {desc:15s}: {status}")
    
    overall_success = all(results.values())
    print(f"\n总体结果: {'✓ ALL PASSED' if overall_success else '✗ SOME FAILED'}")
    
    # 如果有失败情况，输出详细失败信息
    if not overall_success:
        failed_categories = [k for k, v in results.items() if not v]
        print(f"失败类别: {', '.join(categories[k] for k in failed_categories)}")
    
    return overall_success


def run_specific_case(case_id_prefix: str):
    """运行特定的测试用例类型"""
    test_dir = os.path.join(project_root, "test_my_apply_adam_w_L1.py")
    
    if case_id_prefix == "L1-001" or case_id_prefix.startswith("L1-00"):
        # 这属于边界条件测试
        cmd_args = [test_dir, "-k", "boundary", "-v"]
        return pytest.main(cmd_args) == 0
        
    elif case_id_prefix.startswith("L1-01"):
        # 这属于数据类型测试
        cmd_args = [test_dir, "-k", "datatype", "-v"]
        return pytest.main(cmd_args) == 0
        
    elif case_id_prefix.startswith("L1-02"):
        # 这属于shape或参数测试
        if case_id_prefix >= "L1-017" and case_id_prefix <= "L1-023":
            cmd_args = [test_dir, "-k", "shape", "-v"]
        else:  # L1-024 to L1-027
            cmd_args = [test_dir, "-k", "parameter", "-v"]
        return pytest.main(cmd_args) == 0
    else:
        print(f"未找到匹配的测试用例前缀: {case_id_prefix}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='MyApplyAdamW Phase 2 ST Test Runner')
    parser.add_argument('--case', type=str, help='Run specific test case category (e.g., L1-001, L1-011)')
    parser.add_argument('--all', action='store_true', help='Run all L1 tests')
    
    args = parser.parse_args()
    
    if args.case:
        # 运行指定的测试用例
        success = run_specific_case(args.case)
        print(f"测试结果: {'PASS' if success else 'FAIL'}")
        sys.exit(0 if success else 1)
    elif args.all or len(sys.argv) == 1:
        # 运行所有测试
        success = run_all_l1_tests()
        sys.exit(0 if success else 1)
    else:
        parser.print_help()
        sys.exit(1)