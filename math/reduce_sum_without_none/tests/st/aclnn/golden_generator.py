#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ReduceSumWithoutNone Golden 生成器
使用 torch.nansum 生成标杆结果，用于 ST 测试验证
"""

import torch
import numpy as np
import json
from typing import List, Tuple, Dict, Any


def generate_golden(
    input_shape: List[int],
    axes: List[int],
    keep_dims: bool,
    dtype: str = "float32",
    include_nan: bool = False,
    all_nan: bool = False,
    include_inf: bool = False,
    seed: int = 42
) -> Dict[str, Any]:
    """
    生成测试数据和 golden 结果
    
    Args:
        input_shape: 输入 shape
        axes: 归约轴
        keep_dims: 是否保持维度
        dtype: 数据类型 ("float16", "float32", "bfloat16")
        include_nan: 是否包含 NaN
        all_nan: 是否全为 NaN
        include_inf: 是否包含 Inf
        seed: 随机种子
    
    Returns:
        包含输入数据、golden 结果和元数据的字典
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 生成输入数据
    input_size = np.prod(input_shape)
    
    if all_nan:
        input_data = torch.full(input_shape, float('nan'))
    else:
        # 生成随机数据
        if dtype == "float16":
            input_data = torch.randn(input_shape, dtype=torch.float16)
        elif dtype == "bfloat16":
            input_data = torch.randn(input_shape, dtype=torch.bfloat16)
        else:  # float32
            input_data = torch.randn(input_shape, dtype=torch.float32)
        
        # 添加 NaN
        if include_nan:
            mask = torch.rand(input_shape) < 0.3  # 30% 的元素为 NaN
            input_data[mask] = float('nan')
        
        # 添加 Inf
        if include_inf:
            mask = torch.rand(input_shape) < 0.2  # 20% 的元素为 Inf
            input_data[mask] = float('inf')
    
    # 计算 golden（使用 torch.nansum）
    # torch.nansum 会跳过 NaN 值进行求和
    with torch.no_grad():
        golden_output = torch.nansum(input_data, dim=axes, keepdim=keep_dims)
    
    # 转换为 numpy
    input_np = input_data.cpu().numpy()
    golden_np = golden_output.cpu().numpy()
    
    # 构造结果
    result = {
        "input_shape": input_shape,
        "axes": axes,
        "keep_dims": keep_dims,
        "dtype": dtype,
        "include_nan": include_nan,
        "all_nan": all_nan,
        "include_inf": include_inf,
        "input_data": input_np.tolist(),
        "golden_output": golden_np.tolist(),
        "golden_shape": list(golden_output.shape),
        "input_size": int(input_size),
        "output_size": int(golden_output.numel())
    }
    
    return result


def generate_test_cases() -> List[Dict[str, Any]]:
    """
    生成 Phase 1 测试用例（L0 级别）
    
    Returns:
        测试用例列表
    """
    test_cases = []
    
    # L0-001: FP32 数据类型基础功能
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-001-FP32-1D"
    
    # L0-002: FP16 数据类型基础功能
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float16"
    ))
    test_cases[-1]["case_name"] = "L0-002-FP16-1D"
    
    # L0-003: BF16 数据类型基础功能
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="bfloat16"
    ))
    test_cases[-1]["case_name"] = "L0-003-BF16-1D"
    
    # L0-004: 1D 张量归约
    test_cases.append(generate_golden(
        input_shape=[20],
        axes=[0],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-004-1D"
    
    # L0-005: 2D 张量归约
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[1],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-005-2D"
    
    # L0-006: 3D 张量归约
    test_cases.append(generate_golden(
        input_shape=[5, 10, 20],
        axes=[2],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-006-3D"
    
    # L0-007: 单轴归约（轴0）
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[0],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-007-单轴轴0"
    
    # L0-008: 多轴归约（轴0和轴1）
    test_cases.append(generate_golden(
        input_shape=[10, 20, 30],
        axes=[0, 1],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-008-多轴归约"
    
    # L0-009: 负索引（轴-1）
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[-1],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-009-负索引"
    
    # L0-010: 空 axes（不归约）
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-010-空axes"
    
    # L0-011: keep_dims=false
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[1],
        keep_dims=False,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-011-keep_dims_false"
    
    # L0-012: keep_dims=true
    test_cases.append(generate_golden(
        input_shape=[10, 20],
        axes=[1],
        keep_dims=True,
        dtype="float32"
    ))
    test_cases[-1]["case_name"] = "L0-012-keep_dims_true"
    
    # L0-013: 包含 NaN 的输入
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float32",
        include_nan=True
    ))
    test_cases[-1]["case_name"] = "L0-013-包含NaN"
    
    # L0-014: 全 NaN 输入
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float32",
        all_nan=True
    ))
    test_cases[-1]["case_name"] = "L0-014-全NaN"
    
    # L0-015: 无 NaN 输入
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float32",
        include_nan=False
    ))
    test_cases[-1]["case_name"] = "L0-015-无NaN"
    
    # L0-016: 包含 Inf 的输入
    test_cases.append(generate_golden(
        input_shape=[10],
        axes=[0],
        keep_dims=False,
        dtype="float32",
        include_inf=True
    ))
    test_cases[-1]["case_name"] = "L0-016-包含Inf"
    
    return test_cases


def main():
    """主函数"""
    print("=" * 60)
    print("ReduceSumWithoutNone Golden 生成器")
    print("=" * 60)
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 输出统计信息
    print(f"\n生成测试用例数: {len(test_cases)}")
    
    # 保存到 JSON 文件
    output_file = "golden_test_cases.json"
    with open(output_file, "w") as f:
        json.dump(test_cases, f, indent=2)
    
    print(f"\n测试用例已保存到: {output_file}")
    
    # 输出每个测试用例的摘要
    print("\n测试用例摘要:")
    print("-" * 60)
    for i, tc in enumerate(test_cases, 1):
        print(f"{i}. {tc['case_name']}")
        print(f"   输入 shape: {tc['input_shape']}")
        print(f"   axes: {tc['axes']}")
        print(f"   keep_dims: {tc['keep_dims']}")
        print(f"   dtype: {tc['dtype']}")
        print(f"   输出 shape: {tc['golden_shape']}")
        print(f"   包含 NaN: {tc['include_nan']}, 全 NaN: {tc['all_nan']}, 包含 Inf: {tc['include_inf']}")
    
    print("\n" + "=" * 60)
    print("Golden 生成完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
