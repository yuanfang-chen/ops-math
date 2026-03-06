import torch
import torch_npu
import numpy as np
import sys

DTYPES = [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
    ("int32", torch.int32),
    ("int16", torch.int16),
    ("int8", torch.int8),
    ("uint8", torch.uint8),
    ("bool", torch.bool),
]

TEST_CASES = [
    {"shape": (4,), "multiples": (3,), "name": "1D_basic"},
    {"shape": (2, 3), "multiples": (3, 2), "name": "2D_basic"},
    {"shape": (2, 3, 4), "multiples": (1, 2, 3), "name": "3D_basic"},
    {"shape": (1, 256), "multiples": (64, 1), "name": "2D_broadcast"},
    {"shape": (128, 1), "multiples": (1, 256), "name": "2D_col_broadcast"},
    {"shape": (7,), "multiples": (5,), "name": "1D_nonalign"},
    {"shape": (3, 5), "multiples": (2, 7), "name": "2D_nonalign"},
    {"shape": (1024, 1024), "multiples": (2, 2), "name": "large_2D"},
    {"shape": (256, 256, 4), "multiples": (2, 2, 2), "name": "large_3D"},
    {"shape": (1, 1024), "multiples": (1024, 1), "name": "large_broadcast"},
    {"shape": (128,), "multiples": (8192,), "name": "large_1D_repeat"},
    {"shape": (1,), "multiples": (1,), "name": "scalar_noop"},
]


def get_atol(dtype_name):
    if dtype_name == "float32":
        return 1e-4
    if dtype_name in ("float16", "bfloat16"):
        return 1e-3
    return 0


def run_test(dtype_name, torch_dtype, case):
    shape = case["shape"]
    multiples = case["multiples"]
    name = case["name"]

    if torch_dtype == torch.bool:
        x_cpu = torch.randint(0, 2, shape, dtype=torch.int32).to(torch.bool)
    elif torch_dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        x_cpu = torch.randint(0, 100, shape, dtype=torch.int32).to(torch_dtype)
    else:
        x_cpu = torch.randn(shape, dtype=torch_dtype)

    expected = x_cpu.repeat(multiples)

    x_npu = x_cpu.npu()
    torch.npu.synchronize()
    result_npu = x_npu.repeat(multiples)
    torch.npu.synchronize()
    result_cpu = result_npu.cpu()

    atol = get_atol(dtype_name)
    if torch_dtype == torch.bool:
        passed = torch.equal(result_cpu, expected)
    else:
        passed = torch.allclose(result_cpu.float(), expected.float(), atol=atol, rtol=0)

    status = "PASS" if passed else "FAIL"
    if not passed:
        diff = (result_cpu.float() - expected.float()).abs().max().item()
        print(f"  [{status}] {dtype_name:>8s} {name:<20s} max_diff={diff}")
    else:
        print(f"  [{status}] {dtype_name:>8s} {name:<20s}")
    return passed


def run_perf(dtype_name, torch_dtype, case, warmup=50, repeat=200):
    shape = case["shape"]
    multiples = case["multiples"]
    name = case["name"]

    if torch_dtype == torch.bool:
        x_cpu = torch.randint(0, 2, shape, dtype=torch.int32).to(torch.bool)
    elif torch_dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        x_cpu = torch.randint(0, 100, shape, dtype=torch.int32).to(torch_dtype)
    else:
        x_cpu = torch.randn(shape, dtype=torch_dtype)

    x_npu = x_cpu.npu()
    torch.npu.synchronize()

    for _ in range(warmup):
        _ = x_npu.repeat(multiples)
    torch.npu.synchronize()

    import time
    t0 = time.time()
    for _ in range(repeat):
        _ = x_npu.repeat(multiples)
    torch.npu.synchronize()
    us = (time.time() - t0) / repeat * 1e6
    print(f"  [PERF] {dtype_name:>8s} {name:<20s} {us:.1f} us")


def main():
    bench_mode = "--bench" in sys.argv

    print("="*50)
    print("Tile aclnn (aclnnRepeat) Correctness Test")
    print("="*50)

    total = 0
    passed = 0
    for dtype_name, torch_dtype in DTYPES:
        for case in TEST_CASES:
            total += 1
            if run_test(dtype_name, torch_dtype, case):
                passed += 1

    print(f"\nResult: {passed}/{total} passed")

    if bench_mode:
        perf_cases = [c for c in TEST_CASES if "large" in c["name"]]
        print("\n" + "="*50)
        print("Tile aclnn (aclnnRepeat) Performance")
        print("="*50)
        for dtype_name, torch_dtype in DTYPES:
            for case in perf_cases:
                run_perf(dtype_name, torch_dtype, case)

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
