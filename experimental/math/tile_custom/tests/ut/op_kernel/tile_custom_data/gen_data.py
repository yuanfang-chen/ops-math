#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py
生成 TileCustom 测试用的 input/golden 数据，
并把 shape & multiples 写到 config/shape_tile.txt，供 C++ 读取。
"""

import argparse
import os
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Generate input & golden data for TileCustom")

    parser.add_argument(
        "--input_bin",
        type=str,
        default="input/input0.bin",
        help="Path to save input binary file",
    )
    parser.add_argument(
        "--golden_bin",
        type=str,
        default="output/golden0.bin",
        help="Path to save golden binary file",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="config/shape_tile.txt",
        help="Path to save shape & multiples config",
    )
    parser.add_argument(
        "--shape",
        type=str,
        default="1,3,8,8",         # N,C,H,W
        help="Input shape as 'N,C,H,W', e.g. '1,3,8,8'",
    )
    parser.add_argument(
        "--multiples",
        type=str,
        default="1,1,2,2",         # mul_n, mul_c, mul_h, mul_w
        help="Tile multiples as 'mn,mc,mh,mw', e.g. '1,1,2,2'",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32"],
        help="Data type for input/golden binary",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. 解析 shape & multiples
    shape = tuple(int(x) for x in args.shape.split(","))
    multiples = tuple(int(x) for x in args.multiples.split(","))
    if len(shape) != 4 or len(multiples) != 4:
        raise ValueError("shape 和 multiples 必须都是 4 维，例如 --shape 1,3,8,8 --multiples 1,1,2,2")

    print(f"[INFO] input  shape     = {shape}")
    print(f"[INFO] multiples       = {multiples}")

    # 2. 生成输入数据（先用 float32，方便后续扩展）
    input_fp32 = np.random.randn(*shape).astype(np.float32)

    # 3. 生成 golden（按 Tile 语义进行 np.tile）
    golden_fp32 = np.tile(input_fp32, multiples)
    print(f"[INFO] golden shape    = {golden_fp32.shape}")
    print(f"[INFO] input  elements = {input_fp32.size}, golden elements = {golden_fp32.size}")

    # 4. 按 dtype 转换并写入 bin
    if args.dtype == "float16":
        np_dtype = np.float16
    else:
        np_dtype = np.float32

    input_arr = input_fp32.astype(np_dtype)
    golden_arr = golden_fp32.astype(np_dtype)

    os.makedirs(os.path.dirname(args.input_bin), exist_ok=True)
    os.makedirs(os.path.dirname(args.golden_bin), exist_ok=True)

    input_arr.tofile(args.input_bin)
    golden_arr.tofile(args.golden_bin)

    print(f"[INFO] write input  bin to   {args.input_bin}")
    print(f"[INFO] write golden bin to   {args.golden_bin}")

    # 5. 写 shape & multiples 配置文件（两行：第一行 shape，第二行 multiples）
    os.makedirs(os.path.dirname(args.config_path), exist_ok=True)
    with open(args.config_path, "w") as f:
        f.write(" ".join(str(x) for x in shape) + "\n")
        f.write(" ".join(str(x) for x in multiples) + "\n")

    print(f"[INFO] write shape config to {args.config_path}")
    print("[INFO] gen_data.py done.")


if __name__ == "__main__":
    main()
