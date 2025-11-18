#!/usr/bin/python3
# -*- coding:utf-8 -*-
import os
import sys
import argparse
import numpy as np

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

    print("=" * 50)
    print("real   [:8] =", real[:8])
    print("golden [:8] =", golden[:8])
    print("=" * 50)

    diff = np.abs(real - golden)
    deno = np.maximum(np.abs(real), np.abs(golden))

    result_atol = diff <= LOSS
    result_rtol = diff / (deno + MINIMUM) <= LOSS

    bad_atol = np.sum(~result_atol)
    bad_rtol = np.sum(~result_rtol)
    total = real.size

    if result_atol.all() and result_rtol.all():
        print(f"Total elements : {total}")
        print(f"Bad (atol)     : {bad_atol}")
        print(f"Bad (rtol)     : {bad_rtol}")
        print("[SUCCESS] test Operation success! (all elements within tolerance)")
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
