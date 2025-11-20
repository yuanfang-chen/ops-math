# import os
# import sys
# import numpy as np

# loss = 1e-3 # 容忍偏差，一般fp16要求绝对误差和相对误差均不超过千分之一
# minimum = 10e-10

# def verify_result(real_result, golden):
#     real_result = np.fromfile(real_result, dtype=np.float16) # 从bin文件读取实际运算结果
#     golden = np.fromfile(golden, dtype=np.float16) # 从bin文件读取预期运算结果
#     print("---------------golden\n", golden)
#     result = np.abs(real_result - golden) # 计算运算结果和预期结果偏差
#     print("***************result\n", result)
#     deno = np.maximum(np.abs(real_result), np.abs(golden))  # 获取最大值并组成新数组
#     print("************deno\n", deno)
#     result_atol = np.less_equal(result, loss) # 计算绝对误差
#     result_rtol = np.less_equal(result / np.add(deno, minimum), loss) # 计算相对误差
#     if not result_rtol.all() and not result_atol.all():
#         if np.sum(result_rtol == False) > real_result.size * loss and np.sum(result_atol == False) > real_result.size * loss: # 误差超出预期时返回打印错误，返回对比失败
#             print("[ERROR] result error")
#             return False
#     print("test pass")
#     return True

# if __name__ == '__main__':
#     verify_result(sys.argv[1],sys.argv[2])

###################################################################################################################
#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""
TileCustom 单算子结果校验脚本

用法（和 Tril 示例保持类似风格）：
    python3 script/verify_result.py \
        script/output/output_0.bin \
        script/output/golden0.bin \
        --dtype float32

默认 dtype=float32，和 gen_data.py 保持一致。
"""

import os
import sys
import argparse
import numpy as np

# 容忍偏差（你可以根据实际需要调节，比如 fp16 用 1e-3，fp32 再调小）
LOSS = 1e-3
MINIMUM = 1e-10


def parse_args():
    parser = argparse.ArgumentParser(description="Verify TileCustom op result.")
    parser.add_argument("real_result", type=str, help="Path to real output bin file.")
    parser.add_argument("golden", type=str, help="Path to golden bin file.")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float16"],
        help="Data type of input/output.",
    )
    return parser.parse_args()


def verify_result(real_path, golden_path, dtype="float32"):
    if dtype == "float16":
        np_dtype = np.float16
    else:
        np_dtype = np.float32

    if not os.path.exists(real_path):
        print(f"[ERROR] real_result file not found: {real_path}")
        return False
    if not os.path.exists(golden_path):
        print(f"[ERROR] golden file not found: {golden_path}")
        return False

    real = np.fromfile(real_path, dtype=np_dtype)
    golden = np.fromfile(golden_path, dtype=np_dtype)

    print(f"real data_size={real.size}, golden data_size={golden.size}")


    if real.size != golden.size:
        print(f"[ERROR] size mismatch: real={real.size}, golden={golden.size}")
        return False

    # 打印前几个元素，方便肉眼对比
    print("======================================================\n")
    print("real   [:16] =", real[:16])
    print("golden [:16] =", golden[:16])
    print("======================================================\n")

    diff = np.abs(real - golden)
    deno = np.maximum(np.abs(real), np.abs(golden))

    # 绝对/相对误差
    result_atol = diff <= LOSS
    result_rtol = diff / (deno + MINIMUM) <= LOSS

    # 部分元素超过阈值时，检查比例
    bad_atol = np.sum(~result_atol)
    bad_rtol = np.sum(~result_rtol)
    total = real.size

    # 全部通过直接判定成功
    if result_atol.all() and result_rtol.all():
        print(f"Total elements : {total}")
        print(f"Bad (atol)     : {bad_atol}")
        print(f"Bad (rtol)     : {bad_rtol}")
        print("======================================================\n")
        print("[SUCCESS] test Operation success! (all elements within tolerance)")
        print("======================================================\n")
        return True

    print(f"Total elements : {total}")
    print(f"Bad (atol)     : {bad_atol}")
    print(f"Bad (rtol)     : {bad_rtol}")

    if (bad_atol > total * LOSS) and (bad_rtol > total * LOSS):
        print("[ERROR] result error: too many elements exceed tolerance.")
        return False

    print("[SUCCESS_most] test Operation success! (most elements within tolerance)")
    return True


if __name__ == "__main__":
    args = parse_args()
    ok = verify_result(args.real_result, args.golden, dtype=args.dtype)
    sys.exit(0 if ok else 1)
