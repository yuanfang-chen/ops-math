import os, sys, struct, subprocess, tempfile, numpy as np

ASCEND = '/usr/local/Ascend/ascend-toolkit/latest'
BUILD = os.environ.get('TILE_BUILD_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cpp_tests', 'build'))

DTYPE_MAP = {
    'float32': ('float32', 4, 'float32'),
    'float16': ('float16', 2, 'float16'),
    'bfloat16': ('bfloat16', 2, 'bfloat16'),
    'int32':   ('int32',   4, 'int32'),
    'int16':   ('int16',   2, 'int16'),
    'uint16':  ('uint16',  2, 'uint16'),
    'int8':    ('int8',    1, 'int8'),
    'uint8':   ('uint8',   1, 'uint8'),
    'uint32':  ('uint32',  4, 'uint32'),
    'uint64':  ('uint64',  8, 'uint64'),
}

CASES = [
    ((64, 64),  (2, 2)),
    ((3, 5),    (2, 7)),
    ((128,),    (8,)),
    ((1, 32),   (16, 1)),
]

ATOL = {'float32': 1e-4, 'float16': 1e-3, 'bfloat16': 1e-3}

def make_input(shape, dtype_name):
    if dtype_name in ('float32', 'float16', 'bfloat16'):
        return np.random.randn(*shape).astype(np.float32)
    elif dtype_name in ('uint8', 'uint16', 'uint32', 'uint64'):
        return np.random.randint(0, 100, shape).astype(getattr(np, dtype_name))
    else:
        return np.random.randint(-50, 50, shape).astype(getattr(np, dtype_name))

def tile_ref(x, mult):
    return np.tile(x, mult)

def run_test(shape, mult, dtype_name):
    _, elem_bytes, _ = DTYPE_MAP[dtype_name]
    np.random.seed(42)
    x = make_input(shape, dtype_name)
    ref = tile_ref(x, mult)
    if dtype_name == 'bfloat16':
        x_bytes = x.astype(np.float32).view(np.uint32)
        x_bf16 = ((x_bytes >> 16) & 0xFFFF).astype(np.uint16)
        x_bin = x_bf16.tobytes()
        ref_f32 = ref.astype(np.float32).view(np.uint32)
        ref_bf16 = ((ref_f32 >> 16) & 0xFFFF).astype(np.uint16)
        ref_bin = ref_bf16.tobytes()
    elif dtype_name == 'float16':
        x_bin = x.astype(np.float16).tobytes()
        ref_bin = ref.astype(np.float16).tobytes()
    else:
        x_bin = x.tobytes()
        ref_bin = ref.tobytes()

    total_in = int(np.prod(shape))
    total_out = int(np.prod([s*m for s,m in zip(shape, mult)]))
    in_bytes = total_in * elem_bytes
    out_bytes = total_out * elem_bytes

    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        fname = f.name
        ndim = len(shape)
        f.write(struct.pack('i', ndim))
        for s in shape: f.write(struct.pack('i', s))
        for m in mult: f.write(struct.pack('i', m))
        f.write(struct.pack('i', elem_bytes))
        f.write(struct.pack('i', total_in))
        f.write(struct.pack('i', total_out))
        f.write(x_bin)

    exe = os.path.join(BUILD, 'test_dtype')
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH','') + f':{ASCEND}/lib64:/usr/local/Ascend/driver/lib64/driver:{BUILD}/lib'
    try:
        result = subprocess.run([exe, fname, dtype_name], capture_output=True, text=True, timeout=30, env=env)
        if result.returncode != 0:
            return False, f'exit={result.returncode} {result.stderr[:200]}'
        out_file = fname + '.out'
        if not os.path.exists(out_file):
            return False, 'no output file'
        with open(out_file, 'rb') as of:
            out_bin = of.read()
        os.unlink(out_file)
        if len(out_bin) != out_bytes:
            return False, f'size mismatch {len(out_bin)} vs {out_bytes}'

        atol = ATOL.get(dtype_name, 0)
        if dtype_name == 'bfloat16':
            out_u16 = np.frombuffer(out_bin, dtype=np.uint16)
            ref_u16 = np.frombuffer(ref_bin, dtype=np.uint16)
            out_f32 = (out_u16.astype(np.uint32) << 16).view(np.float32)
            ref_f32 = (ref_u16.astype(np.uint32) << 16).view(np.float32)
            max_diff = float(np.max(np.abs(out_f32 - ref_f32)))
            passed = max_diff <= atol
        elif dtype_name == 'float16':
            out_arr = np.frombuffer(out_bin, dtype=np.float16).astype(np.float32)
            ref_arr = np.frombuffer(ref_bin, dtype=np.float16).astype(np.float32)
            max_diff = float(np.max(np.abs(out_arr - ref_arr)))
            passed = max_diff <= atol
        elif dtype_name == 'float32':
            out_arr = np.frombuffer(out_bin, dtype=np.float32)
            ref_arr = np.frombuffer(ref_bin, dtype=np.float32)
            max_diff = float(np.max(np.abs(out_arr - ref_arr)))
            passed = max_diff <= atol
        else:
            passed = (out_bin == ref_bin)
            max_diff = 0 if passed else -1
        return passed, f'max_diff={max_diff}'
    except Exception as e:
        return False, str(e)
    finally:
        if os.path.exists(fname): os.unlink(fname)

if __name__ == '__main__':
    print('=' * 70)
    print('Multi-Dtype Tile Tests')
    print('=' * 70)
    all_pass = True
    for dtype_name in DTYPE_MAP:
        for shape, mult in CASES:
            ok, msg = run_test(shape, mult, dtype_name)
            status = 'PASS' if ok else 'FAIL'
            if not ok: all_pass = False
            print(f'  [{status}] {dtype_name:10s} {str(shape):15s} x {str(mult):15s} {msg}')
    print()
    print('ALL PASSED' if all_pass else 'SOME FAILED')
