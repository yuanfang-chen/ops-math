"""
目的：对比 NPU 输出与 Golden 数据（支持多 case）。
原因：验证 DivMod 数值正确性。
时间：2026-01-23（单 case），2026-01-26（多 case 扩展）。
"""

import os
import sys
import numpy as np


def _read_meta(path):
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            meta[key.strip()] = value.strip()
    return meta


def _dtype_from_meta(meta):
    dtype = meta.get("dtype", "float16").lower()
    if dtype == "float16":
        return np.float16
    if dtype == "float32":
        return np.float32
    return np.float16


def _parse_shape(value):
    if not value:
        return []
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _pad_shape(shape, rank):
    return [1] * (rank - len(shape)) + list(shape)


def _broadcast_shape(x_shape, y_shape):
    rank = max(len(x_shape), len(y_shape))
    pad_x = _pad_shape(x_shape, rank)
    pad_y = _pad_shape(y_shape, rank)
    out = []
    for i in range(rank):
        x_dim = pad_x[i]
        y_dim = pad_y[i]
        if x_dim == y_dim or x_dim == 1 or y_dim == 1:
            out.append(max(x_dim, y_dim))
        else:
            return []
    return out


def _compute_stride(pad_shape, out_shape):
    stride = [0] * len(pad_shape)
    acc = 1
    for i in range(len(pad_shape) - 1, -1, -1):
        stride[i] = acc
        acc *= pad_shape[i]
    for i in range(len(pad_shape)):
        if pad_shape[i] == 1 and out_shape[i] > 1:
            stride[i] = 0
    return stride


def _offset_from_idx(idx, out_shape, stride):
    tmp = idx
    offset = 0
    for d in range(len(out_shape) - 1, -1, -1):
        coord = tmp % out_shape[d]
        tmp //= out_shape[d]
        offset += coord * stride[d]
    return offset


def _debug_mismatch(case_dir, npu_q, npu_r, golden_q, golden_r, dtype):
    meta = _read_meta(os.path.join(case_dir, "case_meta.txt"))
    x_shape = _parse_shape(meta.get("x_shape", ""))
    y_shape = _parse_shape(meta.get("y_shape", ""))
    if not x_shape or not y_shape:
        print("[Debug] case_meta.txt 缺少形状信息，无法定位问题。")
        return

    out_shape = _broadcast_shape(x_shape, y_shape)
    if not out_shape:
        print("[Debug] 输入形状不可广播，无法定位问题。")
        return

    x_path = os.path.join(case_dir, "input_x.bin")
    y_path = os.path.join(case_dir, "input_y.bin")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        print("[Debug] input_x.bin/input_y.bin 不存在，无法定位问题。")
        return

    x = np.fromfile(x_path, dtype=dtype)
    y = np.fromfile(y_path, dtype=dtype)
    pad_x = _pad_shape(x_shape, len(out_shape))
    pad_y = _pad_shape(y_shape, len(out_shape))
    stride_x = _compute_stride(pad_x, out_shape)
    stride_y = _compute_stride(pad_y, out_shape)

    rtol = 1e-3
    atol = 1e-3
    q_bad = ~np.isfinite(npu_q) | (np.abs(npu_q - golden_q) > (atol + rtol * np.abs(golden_q)))
    r_bad = ~np.isfinite(npu_r) | (np.abs(npu_r - golden_r) > (atol + rtol * np.abs(golden_r)))
    idxs = np.where(q_bad | r_bad)[0]

    print(f"[Debug] 不一致元素数: {len(idxs)}，仅打印前 5 个。")
    for i in idxs[:5]:
        off_x = _offset_from_idx(int(i), out_shape, stride_x)
        off_y = _offset_from_idx(int(i), out_shape, stride_y)
        x_val = x[off_x] if off_x < len(x) else None
        y_val = y[off_y] if off_y < len(y) else None
        print(
            f"[Debug] idx={i} off_x={off_x} off_y={off_y} x={x_val} y={y_val} "
            f"npu_q={npu_q[i]} golden_q={golden_q[i]} npu_r={npu_r[i]} golden_r={golden_r[i]}"
        )


def _verify_case(case_dir):
    meta = _read_meta(os.path.join(case_dir, "case_meta.txt"))
    dtype = _dtype_from_meta(meta)

    out_q = os.path.join(case_dir, "output_q.bin")
    out_r = os.path.join(case_dir, "output_r.bin")
    golden_q = os.path.join(case_dir, "golden_q.bin")
    golden_r = os.path.join(case_dir, "golden_r.bin")

    if not (os.path.exists(out_q) and os.path.exists(out_r)):
        print(f"[Fail] {case_dir}: output_q.bin/output_r.bin not found.")
        return False

    npu_q = np.fromfile(out_q, dtype=dtype)
    npu_r = np.fromfile(out_r, dtype=dtype)
    golden_q = np.fromfile(golden_q, dtype=dtype)
    golden_r = np.fromfile(golden_r, dtype=dtype)

    rtol = 1e-3
    atol = 1e-3
    is_q_pass = np.allclose(npu_q, golden_q, rtol, atol, equal_nan=True)
    is_r_pass = np.allclose(npu_r, golden_r, rtol, atol, equal_nan=True)

    if is_q_pass and is_r_pass:
        print(f"[Pass] {case_dir}: DivMod verification succeeded!")
        return True

    print(f"[Fail] {case_dir}: DivMod verification failed!")
    diff_q = np.abs(npu_q - golden_q)
    diff_r = np.abs(npu_r - golden_r)
    print(f"Max Diff Q: {np.max(diff_q)}")
    print(f"Max Diff R: {np.max(diff_r)}")
    _debug_mismatch(case_dir, npu_q, npu_r, golden_q, golden_r, dtype)
    return False


def verify():
    # 支持 compare_data.py [case_name]
    base_dir = os.getcwd()
    case_arg = sys.argv[1] if len(sys.argv) > 1 else None

    if case_arg:
        case_dir = os.path.join(base_dir, case_arg)
        return _verify_case(case_dir)

    # 当前目录是 case 目录
    if os.path.exists(os.path.join(base_dir, "case_meta.txt")):
        return _verify_case(base_dir)

    # 当前目录是 base，遍历所有 case 子目录
    ok = True
    for name in sorted(os.listdir(base_dir)):
        case_dir = os.path.join(base_dir, name)
        if not os.path.isdir(case_dir):
            continue
        if not os.path.exists(os.path.join(case_dir, "case_meta.txt")):
            continue
        ok = _verify_case(case_dir) and ok
    return ok


if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
