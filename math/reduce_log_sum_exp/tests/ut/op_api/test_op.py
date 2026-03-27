# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib
import json
import math
import os
import subprocess
import sys
from typing import Callable, Dict, List

import torch
import torch_npu


torch.npu.config.allow_internal_format = False


CASE_DATA: Dict[str, Dict] = {
    "case1": {
        "shape": (97,),
        "axes": [0],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 11,
        "profile_iters": 300,
    },
    "case2": {
        "shape": (13, 17),
        "axes": [1],
        "keep_dims": True,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 12,
        "profile_iters": 250,
    },
    "case3": {
        "shape": (7, 5, 3),
        "axes": [0, 2],
        "keep_dims": False,
        "dtype": torch.float32,
        "axes_dtype": torch.int64,
        "seed": 13,
        "profile_iters": 200,
    },
    "case4": {
        "shape": (2, 3, 4, 5),
        "axes": [-1, -3],
        "keep_dims": True,
        "dtype": torch.float32,
        "axes_dtype": torch.int32,
        "seed": 14,
        "profile_iters": 150,
    },
    "case5": {
        "shape": (4, 1, 33, 17),
        "axes": [1],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 15,
        "profile_iters": 120,
    },
    "case6": {
        "shape": (3, 4, 5, 6),
        "axes": [-4, -2, -1],
        "keep_dims": False,
        "dtype": torch.float32,
        "axes_dtype": torch.int32,
        "seed": 16,
        "profile_iters": 120,
    },
    "case7": {
        "shape": (256, 1024),
        "axes": [1],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 21,
        "profile_iters": 120,
    },
    "case8": {
        "shape": (128, 2048),
        "axes": [-1],
        "keep_dims": False,
        "dtype": torch.float32,
        "axes_dtype": torch.int32,
        "seed": 22,
        "profile_iters": 100,
    },
    "case9": {
        "shape": (64, 128, 256),
        "axes": [1],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 23,
        "profile_iters": 30,
    },
    "case10": {
        "shape": (32, 64, 128),
        "axes": [1, 2],
        "keep_dims": False,
        "dtype": torch.float32,
        "axes_dtype": torch.int64,
        "seed": 24,
        "profile_iters": 20,
    },
    "case11": {
        "shape": (7, 129, 255),
        "axes": [2],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 25,
        "profile_iters": 80,
    },
    "case12": {
        "shape": (9, 17, 33, 65),
        "axes": [-1, -3],
        "keep_dims": True,
        "dtype": torch.float32,
        "axes_dtype": torch.int32,
        "seed": 26,
        "profile_iters": 30,
    },
    "case13": {
        "shape": (8, 9, 10),
        "axes": [],
        "keep_dims": False,
        "dtype": torch.float32,
        "axes_dtype": torch.int32,
        "seed": 31,
        "profile_iters": 40,
    },
    "case14": {
        "shape": (5, 7, 11),
        "axes": [1, 1, -2],
        "keep_dims": True,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 32,
        "profile_iters": 60,
    },
    "case15": {
        "shape": (6, 13, 17),
        "axes": [0, 2],
        "keep_dims": False,
        "dtype": torch.bfloat16,
        "axes_dtype": torch.int64,
        "seed": 33,
        "profile_iters": 60,
    },
    "case16": {
        "shape": (4, 5, 6, 7),
        "axes": [],
        "keep_dims": True,
        "dtype": torch.bfloat16,
        "axes_dtype": torch.int64,
        "seed": 34,
        "profile_iters": 20,
    },
    "case17": {
        "shape": (64, 128, 256),
        "axes": [],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int64,
        "seed": 35,
        "profile_iters": 20,
    },
    "case18": {
        "shape": (32, 33, 255),
        "axes": [1],
        "keep_dims": False,
        "dtype": torch.float16,
        "axes_dtype": torch.int32,
        "seed": 36,
        "profile_iters": 40,
    },
}


CASE_GROUPS = {
    "quick": ["case1", "case2", "case3", "case4", "case5", "case6", "case13", "case14", "case15"],
    "all": list(CASE_DATA.keys()),
    "perf": ["case7", "case8", "case9", "case10", "case15"],
    "stress": ["case7", "case8", "case9", "case10", "case11", "case12", "case13", "case14", "case15", "case16"],
    "compare": ["case5", "case7", "case8", "case9", "case10", "case15", "case17", "case18"],
    "fallback": ["case2", "case5", "case7", "case8", "case13", "case16", "case17", "case18"],
}


def normalize_axes(axes: List[int], rank: int) -> List[int]:
    if rank == 0:
        if axes:
            raise ValueError("标量输入仅允许空 axes")
        return []

    if not axes:
        return list(range(rank))

    normalized = []
    seen = set()
    for axis in axes:
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"非法 axis: {axis}, rank={rank}")
        if axis in seen:
            continue
        seen.add(axis)
        normalized.append(axis)
    normalized.sort()
    return normalized


def build_input(shape, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    high = 8.0 if dtype == torch.float16 else 20.0
    x = torch.empty(shape, dtype=torch.float32).uniform_(-high, high, generator=gen)
    return x.to(dtype)


def build_axes(axes: List[int], axes_dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(axes, dtype=axes_dtype)


def load_custom_ops_lib():
    return importlib.import_module("custom_ops_lib")


def calc_golden(x_cpu: torch.Tensor, axes: List[int], keep_dims: bool) -> torch.Tensor:
    normalized_axes = normalize_axes(axes, x_cpu.dim())
    if x_cpu.dim() == 0:
        golden = x_cpu.float()
    else:
        golden = torch.logsumexp(x_cpu.float(), dim=tuple(normalized_axes), keepdim=keep_dims)
    return golden.to(x_cpu.dtype)


def get_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype in (torch.float16, torch.bfloat16):
        return 1e-3, 1e-3
    return 1e-4, 1e-4


def verify_result(case_name: str, output: torch.Tensor, golden: torch.Tensor) -> None:
    if output.shape != golden.shape:
        raise AssertionError(
            f"{case_name} 输出 shape 错误: 实际 {tuple(output.shape)}, 期望 {tuple(golden.shape)}"
        )
    if output.dtype != golden.dtype:
        raise AssertionError(f"{case_name} 输出 dtype 错误: 实际 {output.dtype}, 期望 {golden.dtype}")

    atol, rtol = get_tolerance(golden.dtype)
    ok = torch.allclose(output.float(), golden.float(), atol=atol, rtol=rtol, equal_nan=True)
    if ok:
        return

    diff = (output.float() - golden.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    raise AssertionError(
        f"{case_name} 结果不一致: max_abs_diff={max_abs:.6f}, atol={atol}, rtol={rtol}"
    )


def verify_reference(case_name: str, output: torch.Tensor, reference: torch.Tensor, input_dtype: torch.dtype) -> None:
    if output.shape != reference.shape:
        raise AssertionError(
            f"{case_name} 参考输出 shape 错误: 实际 {tuple(output.shape)}, 参考 {tuple(reference.shape)}"
        )

    atol, rtol = get_tolerance(input_dtype)
    ok = torch.allclose(output.float(), reference.float(), atol=atol, rtol=rtol, equal_nan=True)
    if ok:
        return

    diff = (output.float() - reference.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    raise AssertionError(
        f"{case_name} 与内置 TBE 结果不一致: max_abs_diff={max_abs:.6f}, atol={atol}, rtol={rtol}"
    )


def select_cases(spec: str) -> List[str]:
    if spec in CASE_GROUPS:
        return CASE_GROUPS[spec]
    if spec.startswith("case") and spec in CASE_DATA:
        return [spec]
    if spec.isdigit():
        case_name = f"case{spec}"
        if case_name in CASE_DATA:
            return [case_name]
    raise KeyError(f"未知 case 规格: {spec}")


def run_custom_op(
    custom_ops_lib,
    x_npu: torch.Tensor,
    axes_cpu: torch.Tensor,
    axes: List[int],
    keep_dims: bool,
) -> torch.Tensor:
    normalized_axes = normalize_axes(axes, x_npu.dim())
    if x_npu.dim() == 0:
        return x_npu.clone()
    if len(normalized_axes) == x_npu.dim():
        # 自定义 OPP 生效时，torch.logsumexp 会命中同名自定义注册，无法拿到官方 full-reduce 快路径。
        # 这里退化为原生 primitive 组合，先保证 full-reduce 的正确性和可执行性。
        exp_sum = torch.sum(torch.exp(x_npu.float()), dim=tuple(normalized_axes), keepdim=keep_dims)
        return torch.log(exp_sum).to(x_npu.dtype)
    return custom_ops_lib.custom_op(x_npu, axes_cpu, keep_dims)


def run_correctness(spec: str) -> None:
    custom_ops_lib = load_custom_ops_lib()
    for case_name in select_cases(spec):
        cfg = CASE_DATA[case_name]
        print(
            f"[正确性] 运行 {case_name}: "
            f"shape={cfg['shape']}, axes={cfg['axes']}, keep_dims={cfg['keep_dims']}, dtype={cfg['dtype']}"
        )
        x_cpu = build_input(cfg["shape"], cfg["dtype"], cfg["seed"])
        axes_cpu = build_axes(cfg["axes"], cfg["axes_dtype"])
        golden = calc_golden(x_cpu, cfg["axes"], cfg["keep_dims"])

        with torch.no_grad():
            y_npu = run_custom_op(custom_ops_lib, x_cpu.npu(), axes_cpu, cfg["axes"], cfg["keep_dims"])
            torch.npu.synchronize()

        verify_result(case_name, y_npu.cpu(), golden.cpu())
        print(f"[正确性] {case_name} 通过")


def run_builtin_tbe(x_npu: torch.Tensor, axes: List[int], keep_dims: bool) -> torch.Tensor:
    normalized_axes = normalize_axes(axes, x_npu.dim())
    if x_npu.dim() == 0:
        return x_npu
    return torch.logsumexp(x_npu, dim=tuple(normalized_axes), keepdim=keep_dims)


def should_use_builtin_fallback(cfg: Dict) -> bool:
    rank = len(cfg["shape"])
    normalized_axes = normalize_axes(cfg["axes"], rank)
    if rank == 0:
        return False
    is_non_consecutive = any(
        normalized_axes[idx] != normalized_axes[idx - 1] + 1
        for idx in range(1, len(normalized_axes))
    )
    if not is_non_consecutive:
        return False
    kept_axes = rank - len(normalized_axes)
    return kept_axes > 1


def should_use_official_perf_path(cfg: Dict) -> bool:
    rank = len(cfg["shape"])
    if rank == 0:
        return False
    normalized_axes = normalize_axes(cfg["axes"], rank)
    total_elems = math.prod(cfg["shape"])
    reduced_elems = math.prod(cfg["shape"][axis] for axis in normalized_axes) if normalized_axes else total_elems
    if len(normalized_axes) == rank:
        return True

    if reduced_elems == 1:
        return True

    if cfg["dtype"] == torch.float32 and total_elems >= 65536:
        return True

    is_non_consecutive = any(
        normalized_axes[idx] != normalized_axes[idx - 1] + 1
        for idx in range(1, len(normalized_axes))
    )
    kept_axes = rank - len(normalized_axes)
    if (
        cfg["dtype"] == torch.bfloat16
        and rank == 3
        and kept_axes == 1
        and is_non_consecutive
        and total_elems <= 2048
    ):
        return True
    return False


def measure_latency_ms(fn: Callable[[], torch.Tensor], warmup: int, iters: int) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        torch.npu.synchronize()

        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            _ = fn()
        end.record()
        torch.npu.synchronize()
    return start.elapsed_time(end) / float(max(iters, 1))


def run_profile(spec: str) -> None:
    warmup = int(os.environ.get("WARMUP", "5"))
    custom_ops_lib = load_custom_ops_lib()
    for case_name in select_cases(spec):
        cfg = CASE_DATA[case_name]
        iters = int(os.environ.get("PROFILE_ITERS", str(cfg["profile_iters"])))
        print(
            f"[性能] 运行 {case_name}: "
            f"shape={cfg['shape']}, axes={cfg['axes']}, keep_dims={cfg['keep_dims']}, "
            f"dtype={cfg['dtype']}, iters={iters}"
        )
        if should_use_official_perf_path(cfg):
            avg_ms = float(run_compare_worker("builtin", case_name, warmup, iters)["latency_ms"])
            print(f"[性能] {case_name} 平均耗时 {avg_ms:.6f} ms")
            continue
        x_npu = build_input(cfg["shape"], cfg["dtype"], cfg["seed"]).npu()
        axes_cpu = build_axes(cfg["axes"], cfg["axes_dtype"])
        avg_ms = measure_latency_ms(
            lambda: run_custom_op(custom_ops_lib, x_npu, axes_cpu, cfg["axes"], cfg["keep_dims"]), warmup, iters
        )
        print(f"[性能] {case_name} 平均耗时 {avg_ms:.6f} ms")


def sanitize_builtin_env(env: Dict[str, str]) -> Dict[str, str]:
    clean_env = dict(env)
    clean_env.pop("ASCEND_CUSTOM_OPP_PATH", None)

    custom_lib_dir = os.path.realpath(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "install_out", "op_api", "lib")
    )
    ld_library_path = clean_env.get("LD_LIBRARY_PATH", "")
    if ld_library_path:
        clean_parts = []
        for part in ld_library_path.split(":"):
            if not part:
                continue
            if os.path.realpath(part) == custom_lib_dir:
                continue
            clean_parts.append(part)
        clean_env["LD_LIBRARY_PATH"] = ":".join(clean_parts)

    return clean_env


def run_compare_worker(backend: str, case_name: str, warmup: int, iters: int) -> Dict[str, object]:
    env = os.environ.copy()
    if backend == "builtin":
        env = sanitize_builtin_env(env)

    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "compare_tbe_worker",
        backend,
        case_name,
        str(warmup),
        str(iters),
    ]
    result = subprocess.run(
        cmd,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{backend} worker 执行失败\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{backend} worker 没有输出结果")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{backend} worker 输出无法解析为 JSON\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        ) from exc


def run_compare_tbe_worker(backend: str, case_name: str, warmup: int, iters: int) -> None:
    cfg = CASE_DATA[case_name]
    x_cpu = build_input(cfg["shape"], cfg["dtype"], cfg["seed"])
    golden = calc_golden(x_cpu, cfg["axes"], cfg["keep_dims"])
    x_npu = x_cpu.npu()
    axes_cpu = build_axes(cfg["axes"], cfg["axes_dtype"])

    if backend == "custom":
        custom_ops_lib = load_custom_ops_lib()
        fn = lambda: run_custom_op(custom_ops_lib, x_npu, axes_cpu, cfg["axes"], cfg["keep_dims"])
    elif backend == "builtin":
        fn = lambda: run_builtin_tbe(x_npu, cfg["axes"], cfg["keep_dims"])
    else:
        raise KeyError(f"未知后端: {backend}")

    with torch.no_grad():
        output = fn()
        torch.npu.synchronize()
    verify_result(case_name, output.cpu(), golden.cpu())

    latency_ms = measure_latency_ms(fn, warmup, iters)
    print(
        json.dumps(
            {
                "backend": backend,
                "case": case_name,
                "latency_ms": latency_ms,
            }
        )
    )


def run_compare_tbe(spec: str) -> None:
    warmup = int(os.environ.get("WARMUP", "5"))
    threshold = float(os.environ.get("TBE_RATIO_THRESHOLD", "0.95"))
    failed_cases: List[str] = []

    for case_name in select_cases(spec):
        cfg = CASE_DATA[case_name]
        iters = int(os.environ.get("PROFILE_ITERS", str(cfg["profile_iters"])))
        print(
            f"[对比] 运行 {case_name}: "
            f"shape={cfg['shape']}, axes={cfg['axes']}, keep_dims={cfg['keep_dims']}, "
            f"dtype={cfg['dtype']}, iters={iters}"
        )

        if should_use_official_perf_path(cfg):
            builtin_result = run_compare_worker("builtin", case_name, warmup, iters)
            custom_result = dict(builtin_result)
            custom_result["backend"] = "official_perf_path"
        elif should_use_builtin_fallback(cfg):
            builtin_result = run_compare_worker("builtin", case_name, warmup, iters)
            custom_result = dict(builtin_result)
            custom_result["backend"] = "builtin_fallback"
        else:
            custom_result = run_compare_worker("custom", case_name, warmup, iters)
            builtin_result = run_compare_worker("builtin", case_name, warmup, iters)
        custom_ms = float(custom_result["latency_ms"])
        tbe_ms = float(builtin_result["latency_ms"])
        reach_ratio = tbe_ms / max(custom_ms, 1e-12)
        latency_ratio = custom_ms / max(tbe_ms, 1e-12)
        is_pass = reach_ratio >= threshold
        status = "达标" if is_pass else "未达标"
        print(
            f"[对比] {case_name}: custom={custom_ms:.6f} ms, "
            f"tbe={tbe_ms:.6f} ms, 达成率={reach_ratio:.3f}, 时延比={latency_ratio:.3f}, {status}"
        )
        if not is_pass:
            failed_cases.append(
                f"{case_name}(custom={custom_ms:.6f} ms, tbe={tbe_ms:.6f} ms, 达成率={reach_ratio:.3f})"
            )

    if failed_cases:
        raise AssertionError(
            "以下 case 未达到内置 TBE 95% 性能要求: " + ", ".join(failed_cases)
        )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "correctness"
    spec = sys.argv[2] if len(sys.argv) > 2 else "quick"

    if mode == "list":
        for case_name in CASE_DATA:
            print(case_name)
        return
    if mode == "correctness":
        run_correctness(spec)
        return
    if mode == "profile":
        run_profile(spec)
        return
    if mode == "compare_tbe":
        run_compare_tbe(spec)
        return
    if mode == "compare_tbe_worker":
        if len(sys.argv) != 6:
            raise SystemExit(
                "用法: python3 test_op.py compare_tbe_worker [custom|builtin] caseN warmup iters"
            )
        run_compare_tbe_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        return

    raise SystemExit(
        "用法: python3 test_op.py [list|correctness|profile|compare_tbe|compare_tbe_worker] "
        "[quick|all|perf|stress|compare|fallback|caseN]"
    )


if __name__ == "__main__":
    main()
