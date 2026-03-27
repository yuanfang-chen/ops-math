from __future__ import annotations

import os
import sys
from pathlib import Path

import torch_npu

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common.reduce_std_with_mean_test_utils import (
    LOG_DIR,
    ensure_graph_components,
    make_runtime_tensors,
    call_custom_op,
    canonicalize_dims,
    golden_tensor,
    verify_result,
    build_graph_runner,
    measure_callable,
    resolve_profile_cases,
    builtin_graph_is_supported,
    write_csv,
    write_markdown_summary,
)


def main() -> None:
    ensure_graph_components()

    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PROFILE_COMPARE_CASES", "")
    cases = resolve_profile_cases(arg)
    warmup = int(os.environ.get("PROFILE_WARMUP", "5"))
    iters_override = os.environ.get("PROFILE_COMPARE_ITERS")
    rows = []

    for case in cases:
        dims, x_cpu, mean_cpu, x_npu, mean_npu = make_runtime_tensors(case)
        golden = golden_tensor(
            x_cpu,
            mean_cpu,
            dims,
            case.keepdim,
            case.unbiased,
            case.invert,
            case.epsilon,
            case.correction,
        )

        def eager_runner(x, mean):
            return call_custom_op(
                x,
                mean,
                dims,
                case.unbiased,
                case.keepdim,
                case.invert,
                case.epsilon,
                case.correction,
            )

        custom_graph_runner = build_graph_runner(case, "custom")
        iters = int(iters_override or case.profile_iters)

        custom_eager_out, custom_eager_us = measure_callable(eager_runner, x_npu, mean_npu, warmup, iters)
        custom_graph_out, custom_graph_us = measure_callable(custom_graph_runner, x_npu, mean_npu, warmup, iters)
        builtin_supported = builtin_graph_is_supported(case)
        if builtin_supported:
            builtin_graph_runner = build_graph_runner(case, "builtin")
            builtin_graph_out, builtin_graph_us = measure_callable(builtin_graph_runner, x_npu, mean_npu, warmup, iters)
        else:
            builtin_graph_out = None
            builtin_graph_us = float("nan")
        torch_npu.npu.synchronize()

        if not verify_result(custom_eager_out.cpu(), golden, case.dtype, f"{case.name} eager vs CPU参考"):
            raise RuntimeError(f"{case.name} eager 正确性失败")
        if not verify_result(custom_graph_out.cpu(), golden, case.dtype, f"{case.name} graph custom vs CPU参考"):
            raise RuntimeError(f"{case.name} custom graph 正确性失败")
        if builtin_supported:
            if not verify_result(builtin_graph_out.cpu(), golden, case.dtype, f"{case.name} graph builtin vs CPU参考"):
                raise RuntimeError(f"{case.name} builtin graph 正确性失败")
            if not verify_result(custom_graph_out.cpu(), builtin_graph_out.cpu(), case.dtype, f"{case.name} graph custom vs builtin"):
                raise RuntimeError(f"{case.name} custom/builtin graph 不一致")

        ratio = custom_graph_us / builtin_graph_us if builtin_supported and builtin_graph_us > 0.0 else float("nan")
        rows.append(
            {
                "case": case.name,
                "dtype": str(case.dtype).replace("torch.", ""),
                "shape": str(case.shape),
                "dim": str(canonicalize_dims(len(case.shape), list(case.dim))),
                "keepdim": int(case.keepdim),
                "unbiased": int(case.unbiased),
                "invert": int(case.invert),
                "epsilon": case.epsilon,
                "correction": case.correction,
                "custom_eager_us": custom_eager_us,
                "custom_graph_us": custom_graph_us,
                "builtin_graph_us": builtin_graph_us,
                "custom_vs_builtin": ratio,
                "target_ratio": 1.0526315789,
            }
        )
        if builtin_supported:
            print(
                f"{case.name}: eager={custom_eager_us:.3f}us, "
                f"custom_graph={custom_graph_us:.3f}us, builtin_graph={builtin_graph_us:.3f}us, "
                f"custom/builtin={ratio:.4f}"
            )
        else:
            print(
                f"{case.name}: eager={custom_eager_us:.3f}us, "
                f"custom_graph={custom_graph_us:.3f}us, builtin_graph=skip, "
                f"custom/builtin=skip"
            )

    csv_path = LOG_DIR / "profile_compare.csv"
    md_path = LOG_DIR / "profile_compare.md"
    fieldnames = [
        "case",
        "dtype",
        "shape",
        "dim",
        "keepdim",
        "unbiased",
        "invert",
        "epsilon",
        "correction",
        "custom_eager_us",
        "custom_graph_us",
        "builtin_graph_us",
        "custom_vs_builtin",
        "target_ratio",
    ]
    write_csv(csv_path, rows, fieldnames)
    write_markdown_summary(md_path, rows)
    print(f"[INFO] 已输出性能对比 CSV: {csv_path}")
    print(f"[INFO] 已输出性能对比 Markdown: {md_path}")


if __name__ == "__main__":
    main()
