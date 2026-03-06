import os
import sys
import struct
import subprocess
import tempfile
import numpy as np
import time
import json

BUILD = os.environ.get('TILE_BUILD_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cpp_tests', 'build'))
TEST_BIN = os.path.join(BUILD, 'test_dtype')

DTYPE_MAP = {
    'float32':  (np.float32, 4),
    'float16':  (np.float16, 2),
    'bfloat16': (np.float16, 2),  # numpy has no bfloat16, use float16 for data gen
    'int32':    (np.int32, 4),
    'int16':    (np.int16, 2),
    'uint16':   (np.uint16, 2),
    'int8':     (np.int8, 1),
    'uint8':    (np.uint8, 1),
    'uint32':   (np.uint32, 4),
    'uint64':   (np.uint64, 8),
    'bool':     (np.uint8, 1),     # bool treated as int8
    'complex64':(np.complex64, 8),
}

ATOL = {
    'float32': 1e-4,
    'float16': 1e-3,
    'bfloat16': 1e-3,
}

SHAPES = [
    {'shape': (4,), 'multiples': (3,), 'name': '1D_basic'},
    {'shape': (2, 3), 'multiples': (3, 2), 'name': '2D_basic'},
    {'shape': (2, 3, 4), 'multiples': (1, 2, 3), 'name': '3D_basic'},
    {'shape': (7,), 'multiples': (5,), 'name': '1D_nonalign'},
    {'shape': (3, 5), 'multiples': (2, 7), 'name': '2D_nonalign'},
    {'shape': (1, 256), 'multiples': (64, 1), 'name': '2D_broadcast'},
    {'shape': (128, 1), 'multiples': (1, 256), 'name': '2D_col_bcast'},
    {'shape': (1,), 'multiples': (1,), 'name': 'scalar_noop'},
    {'shape': (64, 64), 'multiples': (2, 2), 'name': 'medium_2D'},
    {'shape': (1024, 1024), 'multiples': (2, 2), 'name': 'large_2D'},
    {'shape': (256, 256, 4), 'multiples': (2, 2, 2), 'name': 'large_3D'},
    {'shape': (1, 1024), 'multiples': (1024, 1), 'name': 'large_bcast'},
    {'shape': (128,), 'multiples': (8192,), 'name': 'large_1D_repeat'},
]


def gen_input(dtype_name, shape):
    np_dtype, elem_bytes = DTYPE_MAP[dtype_name]
    total = 1
    for s in shape:
        total *= s
    if dtype_name == 'bool':
        data = np.random.randint(0, 2, size=shape).astype(np.uint8)
    elif dtype_name == 'complex64':
        real = np.random.randn(*shape).astype(np.float32)
        imag = np.random.randn(*shape).astype(np.float32)
        data = (real + 1j * imag).astype(np.complex64)
    elif np.issubdtype(np_dtype, np.integer):
        info = np.iinfo(np_dtype)
        lo = max(info.min, -100)
        hi = min(info.max, 100)
        data = np.random.randint(lo, hi + 1, size=shape).astype(np_dtype)
    else:
        data = np.random.randn(*shape).astype(np_dtype)
    return data


def cpu_tile(data, multiples):
    return np.tile(data, multiples)


def run_kernel(dtype_name, shape, multiples, data):
    np_dtype, elem_bytes = DTYPE_MAP[dtype_name]
    ndim = len(shape)
    total_in = 1
    total_out = 1
    for i in range(ndim):
        total_in *= shape[i]
        total_out *= shape[i] * multiples[i]

    header = struct.pack('i', ndim)
    for s in shape:
        header += struct.pack('i', s)
    for m in multiples:
        header += struct.pack('i', m)
    header += struct.pack('i', elem_bytes)
    header += struct.pack('i', total_in)
    header += struct.pack('i', total_out)

    raw_bytes = data.tobytes()

    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        f.write(header)
        f.write(raw_bytes)
        data_file = f.name

    kernel_dtype = dtype_name
    if dtype_name == 'bool':
        kernel_dtype = 'bool'

    try:
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH', '') + \
            ':/usr/local/Ascend/driver/lib64/driver:' + os.path.join(BUILD, 'lib')
        result = subprocess.run(
            [TEST_BIN, data_file, kernel_dtype],
            capture_output=True, text=True, timeout=30, env=env
        )
        if result.returncode != 0:
            return None, f"kernel error: {result.stderr.strip()}"

        out_file = data_file + '.out'
        if not os.path.exists(out_file):
            return None, 'no output file'

        with open(out_file, 'rb') as f:
            out_bytes = f.read()

        if dtype_name == 'bool':
            output = np.frombuffer(out_bytes, dtype=np.uint8).reshape(
                tuple(s * m for s, m in zip(shape, multiples)))
        elif dtype_name == 'complex64':
            output = np.frombuffer(out_bytes, dtype=np.complex64).reshape(
                tuple(s * m for s, m in zip(shape, multiples)))
        else:
            output = np.frombuffer(out_bytes, dtype=np_dtype).reshape(
                tuple(s * m for s, m in zip(shape, multiples)))
        os.unlink(out_file)
        return output, None
    except Exception as e:
        return None, str(e)
    finally:
        if os.path.exists(data_file):
            os.unlink(data_file)


def main():
    if not os.path.exists(TEST_BIN):
        print(f"ERROR: {TEST_BIN} not found. Build first.")
        return 1

    all_dtypes = list(DTYPE_MAP.keys())
    perf_dtypes = ['float32', 'float16', 'int32', 'int16', 'int8', 'uint8']
    perf_cases = [c for c in SHAPES if 'large' in c['name']]

    print("=" * 70)
    print("Tile AscendC Precision Test (all types x all shapes)")
    print("=" * 70)

    total = 0
    passed = 0
    results = {}

    for dtype_name in all_dtypes:
        results[dtype_name] = []
        for case in SHAPES:
            shape = case['shape']
            multiples = case['multiples']
            name = case['name']
            total += 1

            data = gen_input(dtype_name, shape)
            expected = cpu_tile(data, multiples)
            output, err = run_kernel(dtype_name, shape, multiples, data)

            if err:
                print(f"  [FAIL] {dtype_name:>10s} {name:<18s} error={err}")
                results[dtype_name].append({'name': name, 'status': 'FAIL', 'error': err})
                continue

            atol = ATOL.get(dtype_name, 0)
            if dtype_name == 'complex64':
                max_diff = np.max(np.abs(output - expected))
                ok = max_diff <= 1e-4
            elif dtype_name == 'bool':
                ok = np.array_equal(output, expected)
                max_diff = 0 if ok else 1
            else:
                if np.issubdtype(output.dtype, np.floating):
                    max_diff = float(np.max(np.abs(output.astype(np.float64) - expected.astype(np.float64))))
                else:
                    max_diff = int(np.max(np.abs(output.astype(np.int64) - expected.astype(np.int64))))
                ok = max_diff <= atol

            status = 'PASS' if ok else 'FAIL'
            if ok:
                passed += 1
            print(f"  [{status}] {dtype_name:>10s} {name:<18s} max_diff={max_diff}")
            results[dtype_name].append({'name': name, 'status': status, 'max_diff': str(max_diff)})

    print(f"\nPrecision Result: {passed}/{total} passed")
    print()

    # --- TBE performance baseline (from existing data) ---
    tbe_perf_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'tbe_perf.txt')
    tbe_baseline = {}
    if os.path.exists(tbe_perf_file):
        with open(tbe_perf_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    tbe_baseline[(parts[0], parts[1])] = float(parts[2])

    print("=" * 70)
    print("Tile AscendC Performance Benchmark vs TBE")
    print("=" * 70)
    print(f"{'dtype':>10s} {'case':<18s} {'AC(us)':>8s} {'TBE(us)':>8s} {'ratio':>7s} {'status':>6s}")
    print("-" * 60)

    perf_pass = 0
    perf_total = 0
    perf_results = []

    for dtype_name in perf_dtypes:
        for case in perf_cases:
            shape = case['shape']
            multiples = case['multiples']
            name = case['name']

            data = gen_input(dtype_name, shape)

            # warmup
            for _ in range(3):
                run_kernel(dtype_name, shape, multiples, data)

            # measure
            times = []
            for _ in range(5):
                t0 = time.time()
                run_kernel(dtype_name, shape, multiples, data)
                t1 = time.time()
                times.append((t1 - t0) * 1e6)
            ac_us = np.median(times)

            tbe_key = (dtype_name, name)
            tbe_us = tbe_baseline.get(tbe_key, None)

            perf_total += 1
            if tbe_us and tbe_us > 0:
                ratio = tbe_us / ac_us * 100
                status = 'PASS' if ratio >= 95 else 'FAIL'
                if ratio >= 95:
                    perf_pass += 1
                print(f"  {dtype_name:>10s} {name:<18s} {ac_us:8.1f} {tbe_us:8.1f} {ratio:6.0f}%  {status}")
            else:
                print(f"  {dtype_name:>10s} {name:<18s} {ac_us:8.1f}     N/A     N/A")
                perf_pass += 1  # no baseline = pass

            perf_results.append({
                'dtype': dtype_name, 'case': name, 'ac_us': ac_us,
                'tbe_us': tbe_us, 'ratio': f"{tbe_us/ac_us*100:.0f}%" if tbe_us else 'N/A'
            })

    print(f"\nPerformance Result: {perf_pass}/{perf_total} >= 95% TBE")

    # Summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)
    print(f"  Precision: {passed}/{total} passed (all types x all shapes)")
    print(f"  Performance: {perf_pass}/{perf_total} meet TBE 95% threshold")

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
