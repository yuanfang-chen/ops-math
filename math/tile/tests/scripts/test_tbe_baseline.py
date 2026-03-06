import torch
import torch_npu
import numpy as np
import time
import struct
import os

torch.npu.set_device(0)

DTYPE_MAP = {
    'float32': torch.float32,
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'int32': torch.int32,
    'int16': torch.int16,
    'int8': torch.int8,
    'uint8': torch.uint8,
}

ATOL_MAP = {
    'float32': 1e-4,
    'float16': 1e-3,
    'bfloat16': 1e-3,
    'int32': 0,
    'int16': 0,
    'int8': 0,
    'uint8': 0,
}

TEST_CASES = [
    # (shape, multiples, dtype_name, description)
    # --- Basic 1D ---
    ((4,), (3,), 'float32', '1D_basic_f32'),
    ((1,), (100,), 'float32', '1D_scalar_tile_f32'),
    ((128,), (1,), 'float32', '1D_noop_f32'),

    # --- Basic 2D ---
    ((2, 3), (3, 2), 'float32', '2D_basic_f32'),
    ((1, 256), (64, 1), 'float32', '2D_row_broadcast_f32'),
    ((128, 1), (1, 256), 'float32', '2D_col_broadcast_f32'),

    # --- Higher dimensions ---
    ((2, 3, 4), (1, 2, 3), 'float32', '3D_basic_f32'),
    ((1, 1, 1, 8), (2, 3, 4, 1), 'float32', '4D_broadcast_f32'),

    # --- Dtype coverage ---
    ((64, 64), (2, 2), 'float16', '2D_f16'),
    ((64, 64), (2, 2), 'bfloat16', '2D_bf16'),
    ((64, 64), (2, 2), 'int32', '2D_i32'),
    ((32, 32), (3, 3), 'int16', '2D_i16'),
    ((32, 32), (3, 3), 'int8', '2D_i8'),
    ((32, 32), (3, 3), 'uint8', '2D_u8'),

    # --- Large tensors (performance) ---
    ((1024, 1024), (2, 2), 'float32', 'large_2D_f32'),
    ((256, 256, 4), (2, 2, 2), 'float32', 'large_3D_f32'),
    ((1, 1024), (1024, 1), 'float32', 'large_broadcast_f32'),

    # --- Edge cases ---
    ((1,), (1,), 'float32', 'single_elem_noop'),
    ((1, 1, 1), (2, 3, 4), 'float32', 'all_ones_input'),

    # --- Non-aligned sizes ---
    ((7,), (5,), 'float32', '1D_nonalign_f32'),
    ((3, 5), (2, 7), 'float32', '2D_nonalign_f32'),
    ((3, 5), (2, 7), 'float16', '2D_nonalign_f16'),
    ((3, 5), (2, 7), 'int8', '2D_nonalign_i8'),
]

def run_test_case(shape, multiples, dtype_name, desc):
    dtype = DTYPE_MAP[dtype_name]
    atol = ATOL_MAP[dtype_name]

    if dtype in (torch.float32, torch.float16, torch.bfloat16):
        x_cpu = torch.randn(shape, dtype=dtype)
    else:
        low = 0 if dtype == torch.uint8 else -50
        high = 100 if dtype == torch.uint8 else 50
        x_cpu = torch.randint(low, high, shape, dtype=dtype)

    ref = x_cpu.float().numpy() if dtype == torch.bfloat16 else x_cpu.numpy()
    for axis, m in enumerate(multiples):
        ref = np.concatenate([ref] * m, axis=axis)

    x_npu = x_cpu.npu()
    torch.npu.synchronize()

    y_npu = x_npu.repeat(multiples)
    torch.npu.synchronize()

    y_cpu = y_npu.cpu()

    if dtype in (torch.float32, torch.float16, torch.bfloat16):
        y_np = y_cpu.float().numpy() if dtype == torch.bfloat16 else y_cpu.numpy()
        if dtype == torch.float16:
            y_np = y_np.astype(np.float32)
            ref_np = ref.astype(np.float32)
        else:
            ref_np = ref.astype(np.float32) if ref.dtype != np.float32 else ref
            y_np = y_np.astype(np.float32) if y_np.dtype != np.float32 else y_np
        max_diff = np.max(np.abs(y_np - ref_np))
        passed = max_diff <= atol
    else:
        y_np = y_cpu.numpy()
        passed = np.array_equal(y_np, ref)
        max_diff = 0 if passed else np.max(np.abs(y_np.astype(np.int64) - ref.astype(np.int64)))

    return passed, max_diff

def benchmark_tbe(shape, multiples, dtype_name, warmup=50, repeat=200):
    dtype = DTYPE_MAP[dtype_name]
    if dtype in (torch.float32, torch.float16, torch.bfloat16):
        x_cpu = torch.randn(shape, dtype=dtype)
    else:
        x_cpu = torch.randint(0, 100, shape, dtype=dtype)
    x_npu = x_cpu.npu()

    for _ in range(warmup):
        _ = x_npu.repeat(multiples)
    torch.npu.synchronize()

    start = time.time()
    for _ in range(repeat):
        _ = x_npu.repeat(multiples)
    torch.npu.synchronize()
    elapsed = (time.time() - start) / repeat
    return elapsed

def main():
    print("=" * 70)
    print("TBE Tile (aclnnRepeat) Baseline Test")
    print("=" * 70)

    all_passed = True
    results = []
    for shape, multiples, dtype_name, desc in TEST_CASES:
        passed, max_diff = run_test_case(shape, multiples, dtype_name, desc)
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {desc:30s}  shape={str(shape):20s} mult={str(multiples):20s} dtype={dtype_name:8s} max_diff={max_diff:.6g}")
        results.append((desc, passed, max_diff))

    print()
    print("=" * 70)
    print("Performance Benchmark (TBE baseline)")
    print("=" * 70)

    PERF_CASES = [
        ((1024, 1024), (2, 2), 'float32', 'large_2D_f32'),
        ((256, 256, 4), (2, 2, 2), 'float32', 'large_3D_f32'),
        ((1, 1024), (1024, 1), 'float32', 'large_broadcast_f32'),
        ((64, 64), (2, 2), 'float16', 'medium_2D_f16'),
        ((1024, 1024), (2, 2), 'float16', 'large_2D_f16'),
        ((128,), (8192,), 'float32', 'large_1D_repeat_f32'),
        ((4, 4, 4, 4), (2, 2, 2, 2), 'float32', '4D_small_f32'),
    ]

    perf_results = []
    for shape, multiples, dtype_name, desc in PERF_CASES:
        elapsed = benchmark_tbe(shape, multiples, dtype_name)
        out_shape = tuple(s * m for s, m in zip(shape, multiples))
        out_elems = 1
        for d in out_shape:
            out_elems *= d
        print(f"  {desc:30s}  out_shape={str(out_shape):20s} time={elapsed*1e6:10.2f} us")
        perf_results.append((desc, shape, multiples, dtype_name, out_shape, elapsed))

    os.makedirs('/root/tst/op_race/tile/test/data', exist_ok=True)
    with open('/root/tst/op_race/tile/test/data/tbe_perf.txt', 'w') as f:
        for desc, shape, multiples, dtype_name, out_shape, elapsed in perf_results:
            f.write(f"{desc},{shape},{multiples},{dtype_name},{out_shape},{elapsed}\n")

    print()
    if all_passed:
        print("ALL CORRECTNESS TESTS PASSED")
    else:
        print("SOME TESTS FAILED")

    # Save golden test data for AscendC testing
    print("\nSaving golden test data for AscendC tests...")
    save_golden_data()
    print("Done.")

def save_golden_data():
    outdir = '/root/tst/op_race/tile/test/data'
    os.makedirs(outdir, exist_ok=True)

    GOLDEN_CASES = [
        ((4,), (3,), 'float32'),
        ((2, 3), (3, 2), 'float32'),
        ((2, 3, 4), (1, 2, 3), 'float32'),
        ((1, 256), (64, 1), 'float32'),
        ((128, 1), (1, 256), 'float32'),
        ((1024, 1024), (2, 2), 'float32'),
        ((7,), (5,), 'float32'),
        ((3, 5), (2, 7), 'float32'),
        ((64, 64), (2, 2), 'float16'),
        ((3, 5), (2, 7), 'float16'),
        ((64, 64), (2, 2), 'int32'),
        ((32, 32), (3, 3), 'int8'),
        ((32, 32), (3, 3), 'uint8'),
        ((1,), (1,), 'float32'),
        ((1, 1, 1), (2, 3, 4), 'float32'),
        ((3, 5), (2, 7), 'bfloat16'),
        ((1024, 1024), (2, 2), 'float16'),
        ((128,), (8192,), 'float32'),
    ]

    for idx, (shape, multiples, dtype_name) in enumerate(GOLDEN_CASES):
        dtype = DTYPE_MAP[dtype_name]
        torch.manual_seed(42 + idx)
        if dtype in (torch.float32, torch.float16, torch.bfloat16):
            x_cpu = torch.randn(shape, dtype=torch.float32).to(dtype)
        elif dtype == torch.uint8:
            x_cpu = torch.randint(0, 200, shape, dtype=dtype)
        else:
            x_cpu = torch.randint(-50, 50, shape, dtype=dtype)

        ref_cpu = x_cpu.repeat(multiples)

        fname = f"case_{idx}_{dtype_name}_{'x'.join(str(s) for s in shape)}_m{'x'.join(str(m) for m in multiples)}"
        np.savez(
            os.path.join(outdir, fname + '.npz'),
            input=x_cpu.numpy() if dtype != torch.bfloat16 else x_cpu.float().numpy(),
            output=ref_cpu.numpy() if dtype != torch.bfloat16 else ref_cpu.float().numpy(),
            shape=np.array(shape, dtype=np.int64),
            multiples=np.array(multiples, dtype=np.int64),
            dtype_name=np.array(dtype_name),
        )

    print(f"  Saved {len(GOLDEN_CASES)} golden test cases to {outdir}/")

if __name__ == '__main__':
    main()
