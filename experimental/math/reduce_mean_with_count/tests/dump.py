#!/usr/bin/env python3
"""
精度检查工具：加载测试用例数据，比对实际输出与Golden输出的误差。
用法：python3 check_accuracy.py config.json
若需交互式环境，请使用：python3 -i check_accuracy.py config.json
"""

import json
import argparse
import numpy as np
import sys
from pathlib import Path
from ml_dtypes import bfloat16

# 数据类型映射
DTYPE_MAP = {
    "float16": np.float16,
    "float32": np.float32,
    "float": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "bfloat16": bfloat16,
}

def load_data(data_path, dtype_str, shape):
    """根据路径、数据类型和形状加载二进制数据"""
    dtype = DTYPE_MAP.get(dtype_str)
    if dtype is None:
        raise ValueError(f"不支持的数据类型: {dtype_str}")
    data = np.fromfile(data_path, dtype=dtype).astype(np.longdouble)
    if shape:  # 非空列表
        try:
            data = data.reshape(shape)
        except ValueError as e:
            raise ValueError(f"reshape失败，文件大小与形状不匹配: {data_path}, shape={shape}") from e
    else:
        # 标量情况，取第一个元素
        if data.size == 0:
            data = np.array([])
        else:
            data = data[0]
    return data

def check_accuracy(data, golden, rel_threshold, abs_threshold, name="output"):
    """检查数据与golden的精度，返回误差过大的索引列表及详细信息"""
    abs_err = np.abs(data - golden)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_err = np.where(golden != 0, abs_err / np.abs(golden), np.inf)

    exceed_mask = (abs_err > abs_threshold) | (rel_err > rel_threshold)
    indices = np.argwhere(exceed_mask)

    results = []
    for idx in indices:
        if idx.size == 0:
            coord = "[0]"
            data_val = data
            golden_val = golden
            abs_e = abs_err
            rel_e = rel_err
        else:
            coord = tuple(idx)
            data_val = data[tuple(idx)]
            golden_val = golden[tuple(idx)]
            abs_e = abs_err[tuple(idx)]
            rel_e = rel_err[tuple(idx)]
        results.append({
            "coord": coord,
            "data": data_val,
            "golden": golden_val,
            "abs_err": abs_e,
            "rel_err": rel_e,
        })
    return results

def custom_accuracy(data, golden, rel_th, abs_th, name="custom"):
    # 执行精度检查
    results = check_accuracy(data, golden, rel_th, abs_th, name)
    if not results:
        print("  所有数据均在误差范围内。")
    else:
        print(f"  发现 {len(results)} 个误差过大的位置，显示前10个:")
        for i, res in enumerate(results[:10]):
            coord = res["coord"]
            data_val = res["data"]
            golden_val = res["golden"]
            abs_e = res["abs_err"]
            rel_e = res["rel_err"]
            print(f"    {coord}: data={data_val}, golden={golden_val}, abs_err={abs_e:.6}, rel_err={rel_e:.6}")
        if len(results) > 10:
            print(f"    ... 还有 {len(results)-10} 个位置未显示。")

def main():
    parser = argparse.ArgumentParser(description="精度检查工具")
    parser.add_argument("config", help="JSON配置文件路径")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        test_cases = json.load(f)

    if not test_cases:
        print("错误: 配置文件中没有测试用例")
        sys.exit(1)

    case = test_cases[0]
    case_name = case.get("case_name", "未命名")

    # 加载输入数据
    inputs = {}
    for inp in case.get("input_desc", []):
        name = inp["name"]
        data_path = inp["data_path"]
        dtype = inp["data_type"]
        shape = inp["shape"]
        try:
            inputs[name] = load_data(data_path, dtype, shape)
        except Exception as e:
            print(f"加载输入 '{name}' 失败: {e}")
            sys.exit(1)

    attrs = {}
    for inp in case.get("attr_desc", []):
        name = inp["name"]
        value = inp["value"]
        try:
            attrs[name] = value
        except Exception as e:
            print(f"加载输入 '{name}' 失败: {e}")
            sys.exit(1)


    # 加载输出数据及golden
    outputs = {}
    goldens = {}
    thresholds = {}
    for out in case.get("output_desc", []):
        name = out["name"]
        data_path = out["data_path"]
        golden_path = out["golden_path"]
        dtype = out["data_type"]
        shape = out["shape"]
        err_th = out.get("err_threshold", [0.0, 0.0])
        abs_th, rel_th = err_th
        thresholds[name] = (rel_th, abs_th)

        try:
            outputs[name] = load_data(data_path, dtype, shape)
        except Exception as e:
            print(f"加载输出 '{name}' 失败: {e}")
            sys.exit(1)

        try:
            goldens[name] = load_data(golden_path, dtype, shape)
        except Exception as e:
            print(f"加载Golden '{name}' 失败: {e}")
            sys.exit(1)

    # 执行精度检查
    all_results = {}
    for name, data in outputs.items():
        golden = goldens[name]
        abs_th, rel_th = thresholds[name]
        print(f"abs_th={abs_th}, rel_th={rel_th}")
        results = check_accuracy(data, golden, rel_th, abs_th, name)
        all_results[name] = results
        if not results:
            print("  所有数据均在误差范围内。")
        else:
            print(f"  发现 {len(results)} 个误差过大的位置，显示前10个:")
            for i, res in enumerate(results[:10]):
                coord = res["coord"]
                data_val = res["data"]
                golden_val = res["golden"]
                abs_e = res["abs_err"]
                rel_e = res["rel_err"]
                print(f"    {coord}: data={data_val}, golden={golden_val}, abs_err={abs_e:.6}, rel_err={rel_e:.6}")
            if len(results) > 10:
                print(f"    ... 还有 {len(results)-10} 个位置未显示。")

    # 存储变量到全局，便于交互式使用
    global_vars = {
        "inputs": inputs,
        "outputs": outputs,
        "goldens": goldens,
        "thresholds": thresholds,
        "results": all_results,
        "case": case,
        "attrs": attrs
    }
    # 将inputs和outputs直接展开为全局变量
    for name, data in inputs.items():
        globals()[name] = data
    for name, data in outputs.items():
        globals()[name] = data
    for name, data in attrs.items():
        globals()[name] = data
    # 将其他变量注入到当前模块的全局命名空间
    globals().update(global_vars)

    print("  - inputs, outputs, goldens, thresholds, results, case 字典")
    print("  - 输入变量: " + ", ".join(inputs.keys()))
    print("  - 输出变量: " + ", ".join(outputs.keys()))
    print("  - 属性: " + ", ".join(attrs.keys()))

if __name__ == "__main__":
    main()