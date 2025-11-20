# #!/usr/bin/python3
# # -*- coding:utf-8 -*-
# # Copyright 2022-2023 Huawei Technologies Co., Ltd
# import numpy as np

# def sigmoid(x):
#     return 1 / (1 + np.exp(-x))

# def gen_golden_data_simple():
#     input_x = np.random.uniform(-3, 3, [8, 2048]).astype(np.float16)
#     golden = sigmoid(input_x)

#     input_x.tofile("./input/input_x.bin")
#     golden.tofile("./output/golden.bin")

# if __name__ == "__main__":
#     gen_golden_data_simple()

#################################################################################################
#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""
TileCustom 单算子测试数据生成脚本

功能：
1. 生成 NCHW 4D 输入张量 input0；
2. 根据 multiples 做 numpy.tile 得到 golden0；
3. 分别保存为：
   - script/input/input0.bin
   - script/output/golden0.bin
   同时保存 shape 信息，方便调试：
   - script/input/input0_shape.npy
   - script/output/golden0_shape.npy

使用方式（默认 NCHW=(1,3,8,8), multiples=(1,1,2,2)）：
    python3 script/gen_data.py

自定义形状/倍数：
    python3 script/gen_data.py \
        --shape 1 3 16 16 \
        --multiples 1 1 2 2 \
        --dtype float32
"""

import os
import argparse
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Generate data for TileCustom op.")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=4,
        default=[1, 3, 8, 8],  # 默认 NCHW
        help="Input shape N C H W.",
    )
    parser.add_argument(
        "--multiples",
        type=int,
        nargs=4,
        default=[1, 1, 2, 2],  # 默认只在 H/W 上 tile
        help="Tile multiples for N C H W.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float16"],
        help="Data type of input/output.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    n, c, h, w = args.shape
    mN, mC, mH, mW = args.multiples

    # 创建目录
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # 生成随机输入（用 float32 计算，最后按需要 cast）
    input_fp32 = np.random.randn(n, c, h, w).astype(np.float32)

    # 用 numpy.tile 直接做 Tile，注意 multiples 是按 NCHW 顺序
    multiples = (mN, mC, mH, mW)
    golden_fp32 = np.tile(input_fp32, multiples)

    if args.dtype == "float16":
        input_arr = input_fp32.astype(np.float16)
        golden_arr = golden_fp32.astype(np.float16)
        np_dtype = np.float16
    else:
        input_arr = input_fp32
        golden_arr = golden_fp32
        np_dtype = np.float32

    # 保存二进制数据
    input_bin_path = os.path.join(input_dir, "input0.bin")
    golden_bin_path = os.path.join(output_dir, "golden0.bin")
    input_arr.tofile(input_bin_path)
    golden_arr.tofile(golden_bin_path)

    # 保存 shape 信息，方便在 C++ 或调试脚本里使用
    np.save(os.path.join(input_dir, "input0_shape.npy"), np.array(input_arr.shape, dtype=np.int64))
    np.save(os.path.join(output_dir, "golden0_shape.npy"), np.array(golden_arr.shape, dtype=np.int64))

    # 也顺带保存一个简单的 attr 配置，便于 main.cpp 读 multiples
    attr = {
        "shape": [int(x) for x in input_arr.shape],
        "multiples": [int(mN), int(mC), int(mH), int(mW)],
        "dtype": str(np_dtype),
    }
    import json
    with open(os.path.join(base_dir, "tile_attr.json"), "w") as f:
        json.dump(attr, f, indent=2)

    print("=== gen_data done ===")
    print(f"Input shape   : {input_arr.shape}")
    print(f"Multiples     : {multiples}")
    print(f"Golden shape  : {golden_arr.shape}")
    print(f"Input bin     : {input_bin_path}")
    print(f"Golden bin    : {golden_bin_path}")
    print(f"Attr json     : {os.path.join(base_dir, 'tile_attr.json')}")


if __name__ == "__main__":
    main()
