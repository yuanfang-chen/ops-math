from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch_npu

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common.reduce_std_with_mean_test_utils import CASE_LIST, CASE_MAP, random_dynamic_cases, resolve_call_modes, run_custom_correctness


def run_profile(case_name: str) -> None:
    from common.reduce_std_with_mean_test_utils import make_runtime_tensors, call_custom_op, canonicalize_dims

    case = CASE_MAP[case_name]
    _, _, _, x_npu, mean_npu = make_runtime_tensors(case)
    dims = canonicalize_dims(len(case.shape), list(case.dim))
    warmup = int(os.environ.get("WARMUP", "5"))
    iters = int(os.environ.get("PROFILE_ITERS", str(case.profile_iters)))

    with torch.no_grad():
        out = None
        for _ in range(warmup):
            out = call_custom_op(
                x_npu,
                mean_npu,
                dims,
                case.unbiased,
                case.keepdim,
                case.invert,
                case.epsilon,
                case.correction,
            )
        torch_npu.npu.synchronize()

        for _ in range(iters):
            out = call_custom_op(
                x_npu,
                mean_npu,
                dims,
                case.unbiased,
                case.keepdim,
                case.invert,
                case.epsilon,
                case.correction,
            )
        torch_npu.npu.synchronize()

    if out is None:
        raise RuntimeError(f"{case_name} profiling 执行失败")
    print(f"{case_name} profiling 完成: shape={case.shape}, dim={list(case.dim)}, iters={iters}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法: python3 test_op.py all | <case_id>")

    arg = str(sys.argv[1]).strip().lower()
    if arg == "all":
        static_modes = tuple(resolve_call_modes(os.environ.get("EAGER_CALL_MODES", "pybind,torch_ops")))
        for case in CASE_LIST:
            print(f"\n[正确性] {case.name}: shape={case.shape} dim={list(case.dim)}")
            run_custom_correctness(case, call_modes=static_modes)
            print(f"{case.name} 正确性通过 (repeat={case.repeat}, call_modes={list(static_modes)})")

        dynamic_cases = int(os.environ.get("DYNAMIC_CASES", "24"))
        dynamic_seed = int(os.environ.get("DYNAMIC_SEED", "20260326"))
        dynamic_modes = tuple(resolve_call_modes(os.environ.get("DYNAMIC_CALL_MODES", "pybind")))
        if dynamic_cases > 0:
            for case in random_dynamic_cases(dynamic_cases, dynamic_seed):
                print(f"\n[正确性] {case.name}: shape={case.shape} dim={list(case.dim)}")
                run_custom_correctness(case, call_modes=dynamic_modes)
                print(f"{case.name} 正确性通过 (repeat={case.repeat}, call_modes={list(dynamic_modes)})")
        return

    case_name = f"case{int(arg)}"
    if case_name not in CASE_MAP:
        raise SystemExit(f"未定义 {case_name}，可用 case: {[case.name for case in CASE_LIST]}")
    print(f"\n[Profiling] {case_name}: shape={CASE_MAP[case_name].shape} dim={list(CASE_MAP[case_name].dim)}")
    run_profile(case_name)


if __name__ == "__main__":
    main()
