"""
DivMod 算子单元测试数据生成脚本。

生成多组同 shape 测试数据（x, y）及对应的 golden 输出（q, r），
用于 Kernel 侧单元测试的精度比对。

用法：
    python gen_data.py                    # 生成所有默认 case
    python gen_data.py --case case0_1d    # 只生成指定 case
    python gen_data.py --include_extreme  # 额外生成含 zero/nan 的极端 case
"""

import os
import sys
import numpy as np


def _write_meta(path, x_shape, y_shape, dtype):
    """将 case 的 shape 和 dtype 信息写入元数据文件。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"x_shape={','.join([str(i) for i in x_shape])}\n")
        f.write(f"y_shape={','.join([str(i) for i in y_shape])}\n")
        f.write(f"dtype={dtype}\n")


def _gen_case(case_dir, x_shape, y_shape, allow_zero=False, allow_nan=False):
    """
    生成单个 case 的输入和 golden 数据。

    输入 x 取 [-100, 100] 均匀分布，y 取 [0.1, 10] 并随机翻转符号。
    Golden 计算：q = floor(x / y), r = x - q * y（在 float32 精度下计算）。
    """
    os.makedirs(case_dir, exist_ok=True)
    x = np.random.uniform(-100, 100, x_shape).astype(np.float16)
    y = np.random.uniform(0.1, 10, y_shape).astype(np.float16)

    mask = np.random.randint(0, 2, y_shape).astype(bool)
    y[mask] = -y[mask]

    if allow_zero:
        zero_mask = np.random.randint(0, 20, y_shape).astype(bool)
        y[zero_mask] = 0

    if allow_nan:
        nan_mask = np.random.randint(0, 50, x_shape).astype(bool)
        x[nan_mask] = np.nan

    x_f32 = x.astype(np.float32)
    y_f32 = y.astype(np.float32)
    q = np.floor(x_f32 / y_f32).astype(np.float16)
    r = (x_f32 - q.astype(np.float32) * y_f32).astype(np.float16)

    x.tofile(os.path.join(case_dir, "input_x.bin"))
    y.tofile(os.path.join(case_dir, "input_y.bin"))
    q.tofile(os.path.join(case_dir, "golden_q.bin"))
    r.tofile(os.path.join(case_dir, "golden_r.bin"))
    _write_meta(os.path.join(case_dir, "case_meta.txt"), x_shape, y_shape, "float16")


def gen_data():
    """生成所有测试 case 的数据。"""
    # 同 shape 测试用例：(名称, x_shape, y_shape, allow_zero, allow_nan)
    cases = [
        ("case0_1d",      (2048,),     (2048,),     False, False),
        ("case1_2d",      (4, 32),     (4, 32),     False, False),
        ("case2_3d",      (2, 4, 8),   (2, 4, 8),   False, False),
    ]

    include_extreme = "--include_extreme" in sys.argv
    if include_extreme:
        cases.append(("case3_zero_nan", (256,), (256,), True, True))

    case_arg = None
    if "--case" in sys.argv:
        idx = sys.argv.index("--case")
        if idx + 1 < len(sys.argv):
            case_arg = sys.argv[idx + 1]

    for name, x_shape, y_shape, allow_zero, allow_nan in cases:
        if case_arg and case_arg != name:
            continue
        _gen_case(name, x_shape, y_shape, allow_zero, allow_nan)

    print("Data generated.")


if __name__ == "__main__":
    gen_data()
