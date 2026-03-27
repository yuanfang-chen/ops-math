from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable
import csv
import os
import random
import time

import torch
import torch_npu


torch.npu.config.allow_internal_format = False

ROOT_DIR = Path(__file__).resolve().parents[3]
TESTS_DIR = ROOT_DIR / "tests"
LOCAL_TESTS_DIR = TESTS_DIR / "local"
BUILD_OUT_DIR = ROOT_DIR / "build_backend" / "Project_v2" / "build_out"
LOG_DIR = LOCAL_TESTS_DIR / "logs"

DEFAULT_CALL_MODE = os.environ.get("CALL_MODE", "pybind").strip().lower() or "pybind"

_GRAPH_LIB = None
_GRAPH_READY = False


@dataclass(frozen=True)
class ReduceStdWithMeanCase:
    name: str
    shape: tuple[int, ...]
    dim: tuple[int, ...]
    dtype: torch.dtype
    keepdim: bool
    unbiased: bool
    invert: bool
    epsilon: float
    correction: int
    seed: int
    profile_iters: int = 20
    repeat: int = 1


def _build_static_cases() -> list[ReduceStdWithMeanCase]:
    return [
        ReduceStdWithMeanCase("case1", (4096, 1024), (1,), torch.float16, False, True, False, 0.001, 1, 0, 50, 3),
        ReduceStdWithMeanCase("case2", (2048, 513), (1,), torch.float16, True, False, False, 0.001, 0, 1, 80, 2),
        ReduceStdWithMeanCase("case3", (128, 64, 1025), (2,), torch.bfloat16, False, True, True, 0.001, 1, 2, 20, 3),
        ReduceStdWithMeanCase("case4", (32, 33, 65), (1, 2), torch.float32, True, True, False, 0.001, 1, 3, 100, 2),
        ReduceStdWithMeanCase("case5", (7, 11, 13, 17), (-2, -1), torch.float16, False, False, True, 0.001, 0, 4, 50, 2),
        ReduceStdWithMeanCase("case6", (63, 65), (0, 1), torch.bfloat16, False, True, False, 0.001, 1, 5, 120, 2),
        ReduceStdWithMeanCase("case7", (9, 7, 11), (0, 2), torch.float32, False, True, False, 0.001, -3, 6, 60, 2),
        ReduceStdWithMeanCase("case8", (1, 257, 33), (0,), torch.float32, True, False, True, 0.001, 0, 7, 120, 3),
        ReduceStdWithMeanCase("case9", (17, 19, 23), tuple(), torch.float16, False, True, False, 0.001, 1, 8, 80, 2),
        ReduceStdWithMeanCase("case10", (5, 7, 9, 11), (1, 3), torch.bfloat16, True, True, False, 0.001, 2, 9, 60, 3),
        ReduceStdWithMeanCase("case11", (33, 65), (1,), torch.bfloat16, True, False, True, 0.001, 0, 10, 100, 3),
        ReduceStdWithMeanCase("case12", (4, 5, 6, 7, 8), (0, 2, 4), torch.float32, False, True, True, 0.001, 1, 11, 80, 2),
        ReduceStdWithMeanCase("case13", (64, 1, 127), (1,), torch.float16, False, True, False, 0.001, 1, 12, 100, 2),
        ReduceStdWithMeanCase("case14", (15, 17, 19), (-3, -1), torch.float32, True, True, False, 0.001, -1, 13, 100, 2),
        ReduceStdWithMeanCase("case15", (3, 5, 7, 9), tuple(), torch.bfloat16, True, False, True, 0.001, 0, 14, 80, 3),
        ReduceStdWithMeanCase("case16", (2, 33, 129, 5), (1, 2), torch.float16, False, True, True, 0.001, 1, 15, 50, 2),
        ReduceStdWithMeanCase("case17", (513,), (0,), torch.float32, False, False, False, 0.125, 0, 16, 150, 2),
        ReduceStdWithMeanCase("case18", (1025,), (0,), torch.float16, True, True, True, 1e-5, 1, 17, 120, 2),
        ReduceStdWithMeanCase("case19", (2, 3, 4, 5, 6, 7), (1, 3, 5), torch.float32, True, True, False, 0.001, 1, 18, 80, 2),
        ReduceStdWithMeanCase("case20", (8, 9, 10, 11), (3, -3, 3, 1), torch.bfloat16, False, False, True, 0.125, 0, 19, 60, 3),
        ReduceStdWithMeanCase("case21", (16, 17, 18, 19), (2, 3), torch.float16, True, True, False, 0.001, 1, 20, 80, 2),
        ReduceStdWithMeanCase("case22", (3, 4, 5, 6, 7), tuple(), torch.float32, True, False, True, 0.125, 0, 21, 100, 2),
        ReduceStdWithMeanCase("case23", (257, 1, 33, 2), (0,), torch.bfloat16, False, True, False, 0.001, 1, 22, 70, 3),
        ReduceStdWithMeanCase("case24", (4, 33, 1, 65, 2), (1, 2, 3), torch.float16, True, False, False, 0.001, 0, 23, 80, 2),
        ReduceStdWithMeanCase("case25", (127, 3), (-1,), torch.float32, False, True, True, 0.25, -1, 24, 140, 2),
        ReduceStdWithMeanCase("case26", (2, 5, 1, 7), (-1, 0, -4, 0), torch.float16, True, True, False, 0.001, 1, 25, 120, 2),
        ReduceStdWithMeanCase("case27", (9, 1, 11), (1,), torch.float32, False, True, False, 0.001, 1, 26, 90, 2),
        ReduceStdWithMeanCase("case28", (1, 1, 1, 1), tuple(), torch.bfloat16, True, False, True, 0.5, 0, 27, 120, 3),
    ]


CASE_LIST = _build_static_cases()
CASE_MAP = {case.name: case for case in CASE_LIST}
DEFAULT_GRAPH_CASES = (
    "case1",
    "case3",
    "case4",
    "case10",
    "case12",
    "case19",
    "case21",
    "case23",
)
DEFAULT_PROFILE_CASES = (
    "case1",
    "case3",
    "case4",
    "case10",
    "case12",
    "case13",
    "case16",
    "case19",
    "case20",
    "case21",
    "case23",
    "case24",
)


def canonicalize_dims(rank: int, dims: list[int] | tuple[int, ...]) -> list[int]:
    if len(dims) == 0:
        return list(range(rank))
    canonical = []
    for dim in dims:
        dim_i = int(dim)
        if dim_i < 0:
            dim_i += rank
        if dim_i < 0 or dim_i >= rank:
            raise ValueError(f"dim 越界: dim={dim_i}, rank={rank}")
        canonical.append(dim_i)
    return sorted(set(canonical))


def reduce_elements(shape: tuple[int, ...], dims: list[int] | tuple[int, ...]) -> int:
    total = 1
    for dim in dims:
        total *= int(shape[int(dim)])
    return total


def infer_output_shape(shape: tuple[int, ...], dims: list[int] | tuple[int, ...], keepdim: bool) -> tuple[int, ...]:
    canonical = canonicalize_dims(len(shape), dims)
    if keepdim:
        out = list(shape)
        for dim in canonical:
            out[dim] = 1
        return tuple(out)
    return tuple(shape[i] for i in range(len(shape)) if i not in set(canonical))


def dtype_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-3, 1e-3


def normalize_call_mode(value: str | None) -> str:
    mode = str(value or DEFAULT_CALL_MODE).strip().lower()
    if mode in ("pybind", "default", ""):
        return "pybind"
    if mode in ("torch_ops", "torchops", "ops"):
        return "torch_ops"
    raise ValueError(f"不支持的 CALL_MODE: {value}")


def resolve_call_modes(value: str | None, default: tuple[str, ...] | list[str] | None = None) -> list[str]:
    if value is None:
        source = list(default or ("pybind",))
    else:
        normalized = str(value).strip().lower()
        if normalized in ("", "default"):
            source = list(default or ("pybind",))
        elif normalized == "both":
            source = ["pybind", "torch_ops"]
        else:
            tokens = normalized.replace(",", " ").split()
            source = [token for token in tokens if token]

    modes = []
    for token in source:
        mode = normalize_call_mode(token)
        if mode not in modes:
            modes.append(mode)
    return modes


def build_input(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    data = torch.rand(shape, generator=generator, dtype=torch.float32) * 2.0 - 1.0
    return data.to(dtype).contiguous()


def build_mean(x_cpu: torch.Tensor, dims: list[int] | tuple[int, ...]) -> torch.Tensor:
    mean_keepdim = x_cpu.float().mean(dim=tuple(canonicalize_dims(x_cpu.dim(), dims)), keepdim=True)
    return mean_keepdim.expand_as(x_cpu).to(x_cpu.dtype).contiguous()


def golden_tensor(
    x_tensor: torch.Tensor,
    mean_tensor: torch.Tensor,
    dims: list[int] | tuple[int, ...],
    keepdim: bool,
    unbiased: bool,
    invert: bool,
    epsilon: float,
    correction: int,
) -> torch.Tensor:
    canonical = canonicalize_dims(x_tensor.dim(), dims)
    centered = x_tensor.float() - mean_tensor.float()
    var_sum = torch.sum(centered * centered, dim=tuple(canonical), keepdim=keepdim)
    reduce_ele = reduce_elements(tuple(x_tensor.shape), canonical)
    if unbiased:
        denom = float(reduce_ele - correction) if reduce_ele > correction else 1.0
    else:
        denom = float(reduce_ele)
    variance = var_sum / denom
    output = torch.rsqrt(variance + float(epsilon)) if invert else torch.sqrt(variance)
    return output.to(x_tensor.dtype)


def verify_result(real: torch.Tensor, golden: torch.Tensor, dtype: torch.dtype, label: str) -> bool:
    atol, rtol = dtype_tolerance(dtype)
    if torch.allclose(real, golden, rtol=rtol, atol=atol, equal_nan=True):
        return True
    abs_diff = torch.abs(real.float() - golden.float())
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
    denom = torch.maximum(torch.abs(real.float()), torch.abs(golden.float()))
    rel_diff = abs_diff / torch.clamp(denom, min=1e-12)
    max_rel = float(rel_diff.max().item()) if rel_diff.numel() > 0 else 0.0
    mismatch = int((abs_diff > (atol + rtol * torch.abs(golden.float()))).sum().item())
    print(
        f"[ERROR] {label} 结果不一致: max_abs={max_abs:.6e}, max_rel={max_rel:.6e}, "
        f"mismatch={mismatch}, atol={atol}, rtol={rtol}"
    )
    return False


def make_runtime_tensors(case: ReduceStdWithMeanCase) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dims = canonicalize_dims(len(case.shape), list(case.dim))
    x_cpu = build_input(case.shape, case.dtype, case.seed)
    mean_cpu = build_mean(x_cpu, dims)
    x_npu = x_cpu.npu()
    mean_npu = mean_cpu.npu()
    return dims, x_cpu, mean_cpu, x_npu, mean_npu


def call_custom_op(
    x: torch.Tensor,
    mean: torch.Tensor,
    dim: list[int] | tuple[int, ...],
    unbiased: bool,
    keepdim: bool,
    invert: bool,
    epsilon: float,
    correction: int,
    call_mode: str | None = None,
) -> torch.Tensor:
    import custom_ops_lib

    mode = normalize_call_mode(call_mode if call_mode is not None else os.environ.get("CALL_MODE", DEFAULT_CALL_MODE))
    if mode == "torch_ops":
        return torch.ops.reduce_std_with_mean_ops.reduce_std_with_mean(
            x,
            mean,
            list(dim),
            unbiased,
            keepdim,
            invert,
            float(epsilon),
            int(correction),
        )
    return custom_ops_lib.custom_op(x, mean, list(dim), unbiased, keepdim, invert, float(epsilon), int(correction))


def run_custom_correctness(case: ReduceStdWithMeanCase, call_modes: list[str] | tuple[str, ...] | None = None) -> None:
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
    with torch.no_grad():
        golden_npu = golden_tensor(
            x_npu,
            mean_npu,
            dims,
            case.keepdim,
            case.unbiased,
            case.invert,
            case.epsilon,
            case.correction,
        )
        torch_npu.npu.synchronize()
    if not verify_result(golden_npu.cpu(), golden, case.dtype, f"{case.name} NPU参考 vs CPU参考"):
        raise RuntimeError(f"{case.name} 参考实现不一致")

    selected_modes = resolve_call_modes(None, tuple(call_modes) if call_modes is not None else ("pybind",))
    mode_outputs: dict[str, torch.Tensor] = {}
    for mode in selected_modes:
        previous = None
        for attempt in range(case.repeat):
            with torch.no_grad():
                out_npu = call_custom_op(
                    x_npu,
                    mean_npu,
                    dims,
                    case.unbiased,
                    case.keepdim,
                    case.invert,
                    case.epsilon,
                    case.correction,
                    call_mode=mode,
                )
                torch_npu.npu.synchronize()
            if out_npu is None:
                raise RuntimeError(f"{case.name} [{mode}] 第{attempt + 1}次执行失败: 返回 None")
            if out_npu.dtype != case.dtype:
                raise RuntimeError(f"{case.name} [{mode}] 输出 dtype 错误: 期望 {case.dtype}, 实际 {out_npu.dtype}")
            out_cpu = out_npu.cpu()
            if not verify_result(out_cpu, golden, case.dtype, f"{case.name} [{mode}] 自定义算子 vs CPU参考"):
                raise RuntimeError(f"{case.name} [{mode}] 正确性失败")
            if not verify_result(out_cpu, golden_npu.cpu(), case.dtype, f"{case.name} [{mode}] 自定义算子 vs NPU参考"):
                raise RuntimeError(f"{case.name} [{mode}] NPU参考对比失败")
            if previous is not None and not torch.equal(out_cpu, previous):
                raise RuntimeError(f"{case.name} [{mode}] 重复执行结果不稳定")
            previous = out_cpu
        if previous is None:
            raise RuntimeError(f"{case.name} [{mode}] 未产生有效输出")
        mode_outputs[mode] = previous

    if len(mode_outputs) > 1:
        base_mode = selected_modes[0]
        base_output = mode_outputs[base_mode]
        for mode in selected_modes[1:]:
            if not verify_result(mode_outputs[mode], base_output, case.dtype, f"{case.name} [{mode}] vs [{base_mode}]"):
                raise RuntimeError(f"{case.name} 多 eager 调用路径结果不一致")


def random_dynamic_cases(num: int, seed: int) -> list[ReduceStdWithMeanCase]:
    rng = random.Random(seed)
    dtype_list = [torch.float16, torch.float32, torch.bfloat16]
    size_pool = [1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129]
    epsilon_pool = [1e-5, 1e-3, 0.125, 0.25]
    cases = []
    for i in range(num):
        rank = [1, 2, 3, 4, 5, 6][i % 6]
        shape = []
        total = 1
        for _ in range(rank):
            dim_value = size_pool[rng.randrange(len(size_pool))]
            shape.append(dim_value)
            total *= dim_value
        while total > 260000:
            idx = rng.randrange(rank)
            total //= shape[idx]
            shape[idx] = max(1, shape[idx] // 2)
            total *= shape[idx]

        mode = i % 5
        if mode == 0:
            dims = []
        elif mode == 1:
            dims = [rank - 1]
        elif mode == 2:
            dims = list(range(max(0, rank - min(2, rank)), rank))
        elif mode == 3:
            dims = sorted(set([0, rank - 1]))
        else:
            all_dims = list(range(rank))
            rng.shuffle(all_dims)
            dims = sorted(all_dims[: rng.randint(1, rank)])
            if dims and ((i + seed) % 3 == 0):
                dims.append(dims[0])

        unbiased = bool((i + seed) & 1)
        correction = 0
        if unbiased:
            reduce_ele = reduce_elements(tuple(shape), dims if dims else list(range(rank)))
            correction_choices = [-3, -1, 0, 1, 2, 3]
            correction = correction_choices[i % len(correction_choices)]
            if reduce_ele <= correction:
                correction = 0

        dim_spec = []
        if dims:
            for pos, dim in enumerate(dims):
                dim_spec.append(dim if ((i + pos) % 2 == 0) else dim - rank)
            if len(dim_spec) > 1 and (i % 2 == 0):
                dim_spec = list(reversed(dim_spec))
            if dim_spec and (i % 4 == 1):
                dim_spec.append(dim_spec[0])

        cases.append(
            ReduceStdWithMeanCase(
                name=f"dynamic{i}",
                shape=tuple(shape),
                dim=tuple(dim_spec),
                dtype=dtype_list[i % len(dtype_list)],
                keepdim=bool((i + rank) & 1),
                unbiased=unbiased,
                invert=bool((i + rank + seed) & 1),
                epsilon=epsilon_pool[i % len(epsilon_pool)],
                correction=correction,
                seed=seed + 1000 + i,
                profile_iters=20,
                repeat=2 if dtype_list[i % len(dtype_list)] == torch.bfloat16 else 1,
            )
        )
    return cases


def resolve_profile_cases(value: str | None = None) -> list[ReduceStdWithMeanCase]:
    if value is None or str(value).strip() == "":
        return [CASE_MAP[name] for name in DEFAULT_PROFILE_CASES]
    normalized = str(value).strip().lower()
    if normalized in ("profile", "perf", "default"):
        return [CASE_MAP[name] for name in DEFAULT_PROFILE_CASES]
    if normalized == "all":
        return list(CASE_LIST)
    selected = []
    for token in str(value).replace(",", " ").split():
        token = token.strip().lower()
        if token.startswith("case"):
            selected.append(CASE_MAP[token])
        else:
            selected.append(CASE_MAP[f"case{int(token)}"])
    return selected


def builtin_graph_is_supported(case: ReduceStdWithMeanCase) -> bool:
    dims = canonicalize_dims(len(case.shape), list(case.dim))
    if not case.unbiased:
        return True
    return reduce_elements(case.shape, dims) > case.correction


def measure_callable(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], x: torch.Tensor, mean: torch.Tensor, warmup: int, iters: int) -> tuple[torch.Tensor, float]:
    with torch.no_grad():
        result = None
        for _ in range(max(warmup, 0)):
            result = fn(x, mean)
        torch_npu.npu.synchronize()
        start = time.perf_counter()
        for _ in range(max(iters, 1)):
            result = fn(x, mean)
        torch_npu.npu.synchronize()
        end = time.perf_counter()
    if result is None:
        raise RuntimeError("性能测量失败: 返回 None")
    avg_us = (end - start) * 1_000_000.0 / max(iters, 1)
    return result, avg_us


def _graph_builtin_reference(
    x: torch.Tensor,
    mean: torch.Tensor,
    dim: list[int],
    unbiased: bool,
    keepdim: bool,
    invert: bool,
    epsilon: float,
    correction: int,
) -> torch.Tensor:
    return golden_tensor(x, mean, dim, keepdim, unbiased, invert, epsilon, correction)


def ensure_graph_components():
    global _GRAPH_LIB
    global _GRAPH_READY

    import custom_ops_lib  # noqa: F401

    import torch_npu.dynamo.torchair as torchair
    from torchair import register_fx_node_ge_converter
    from torch_npu.dynamo.torchair import ge
    from torchair._ge_concrete_graph import ge_apis
    from torchair.ge._ge_graph import Tensor, TensorSpec

    if _GRAPH_LIB is None:
        lib = torch.library.Library("reduce_std_with_mean_graph", "DEF")
        lib.define(
            "builtin(Tensor x, Tensor mean, int[] dim, bool unbiased, bool keepdim, bool invert, float epsilon, int correction) -> Tensor"
        )

        @torch.library.impl(lib, "builtin", "Meta")
        def builtin_meta(x, mean, dim, unbiased, keepdim, invert, epsilon, correction):
            out_shape = infer_output_shape(tuple(x.shape), dim, keepdim)
            return torch.empty(out_shape, device="meta", dtype=x.dtype)

        torch.library.impl(lib, "builtin", "CPU")(_graph_builtin_reference)
        torch.library.impl(lib, "builtin", "PrivateUse1")(_graph_builtin_reference)
        _GRAPH_LIB = lib

    if not _GRAPH_READY:
        @register_fx_node_ge_converter(torch.ops.reduce_std_with_mean_graph.builtin.default)
        def convert_builtin(
            x: Tensor,
            mean: Tensor,
            dim,
            unbiased,
            keepdim,
            invert,
            epsilon,
            correction,
            meta_outputs: TensorSpec = None,
        ):
            return ge_apis.ReduceStdWithMean(
                x,
                mean,
                dim=dim,
                unbiased=unbiased,
                keepdim=keepdim,
                invert=invert,
                epsilon=epsilon,
                correction=correction,
            )

        @register_fx_node_ge_converter(torch.ops.reduce_std_with_mean_ops.reduce_std_with_mean.default)
        def convert_custom(
            x: Tensor,
            mean: Tensor,
            dim,
            unbiased,
            keepdim,
            invert,
            epsilon,
            correction,
            meta_outputs: TensorSpec = None,
        ):
            return ge.custom_op(
                "ReduceStdWithMeanCustom",
                inputs={"x": x, "mean": mean},
                attrs={
                    "dim": dim,
                    "unbiased": unbiased,
                    "keepdim": keepdim,
                    "invert": invert,
                    "epsilon": epsilon,
                    "correction": correction,
                },
                outputs=["y"],
            )

        _GRAPH_READY = True

    return torchair


@lru_cache(maxsize=1)
def get_graph_backend():
    torchair = ensure_graph_components()
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    return torchair.get_npu_backend(compiler_config=config)


def build_graph_runner(case: ReduceStdWithMeanCase, kind: str):
    dims = canonicalize_dims(len(case.shape), list(case.dim))
    backend = get_graph_backend()

    class GraphModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = dims
            self.unbiased = case.unbiased
            self.keepdim = case.keepdim
            self.invert = case.invert
            self.epsilon = case.epsilon
            self.correction = case.correction
            self.kind = kind

        def forward(self, x, mean):
            if self.kind == "custom":
                return torch.ops.reduce_std_with_mean_ops.reduce_std_with_mean(
                    x,
                    mean,
                    self.dim,
                    self.unbiased,
                    self.keepdim,
                    self.invert,
                    self.epsilon,
                    self.correction,
                )
            return torch.ops.reduce_std_with_mean_graph.builtin(
                x,
                mean,
                self.dim,
                self.unbiased,
                self.keepdim,
                self.invert,
                self.epsilon,
                self.correction,
            )

    return torch.compile(GraphModule().npu(), backend=backend)


def run_graph_correctness(case: ReduceStdWithMeanCase) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    custom_runner = build_graph_runner(case, "custom")
    with torch.no_grad():
        custom_out = custom_runner(x_npu, mean_npu)
        torch_npu.npu.synchronize()
    custom_cpu = custom_out.cpu()
    if not verify_result(custom_cpu, golden, case.dtype, f"{case.name} graph custom vs CPU参考"):
        raise RuntimeError(f"{case.name} graph custom 正确性失败")
    if not builtin_graph_is_supported(case):
        return golden, custom_out, None
    builtin_runner = build_graph_runner(case, "builtin")
    with torch.no_grad():
        builtin_out = builtin_runner(x_npu, mean_npu)
        torch_npu.npu.synchronize()
    builtin_cpu = builtin_out.cpu()
    if not verify_result(builtin_cpu, golden, case.dtype, f"{case.name} graph builtin vs CPU参考"):
        raise RuntimeError(f"{case.name} graph builtin 正确性失败")
    if not verify_result(custom_cpu, builtin_cpu, case.dtype, f"{case.name} graph custom vs builtin"):
        raise RuntimeError(f"{case.name} graph custom/builtin 不一致")
    return golden, custom_out, builtin_out


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ReduceStdWithMean 性能对比",
        "",
        "| case | dtype | shape | dim | custom_eager_us | custom_graph_us | builtin_graph_us | custom_vs_builtin |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        ratio = row.get("custom_vs_builtin", "")
        if isinstance(ratio, float):
            ratio_text = f"{ratio:.4f}"
        else:
            ratio_text = str(ratio)
        lines.append(
            f"| {row['case']} | {row['dtype']} | `{row['shape']}` | `{row['dim']}` | "
            f"{row['custom_eager_us']:.3f} | {row['custom_graph_us']:.3f} | "
            f"{row['builtin_graph_us']:.3f} | {ratio_text} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
