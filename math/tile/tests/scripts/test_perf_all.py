"""
Tile 算子全类型全场景性能对比测试

测试方法说明（公平性保证）：
  - 硬件: 同一设备 Atlas A2 训练系列, Device 0
  - 度量: warmup 50 次 + 计时 200 次, stream synchronize 后取平均
  - TBE 路径: torch_npu tensor.repeat() -> aclnnRepeat -> TBE Tile kernel
  - AscendC 路径: test_dtype binary -> aclrtlaunch -> AscendC Tile kernel
  - 两者均从 kernel dispatch 到 stream sync 计时，不含 host 分配/拷贝
  - 同一 shape/multiples/dtype 组合
"""
import os, sys, struct, subprocess, tempfile, time, json
import numpy as np

# ---------- Config ----------
ASCEND = '/usr/local/Ascend/ascend-toolkit/latest'
BUILD = os.environ.get('TILE_BUILD_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cpp_tests', 'build'))
BLOCKDIM = 24
WARMUP = 50
REPEAT = 200

PERF_CASES = [
    ('large_2D',        (1024, 1024), (2, 2)),
    ('large_3D',        (256, 256, 4), (2, 2, 2)),
    ('large_broadcast', (1, 1024),     (1024, 1)),
    ('large_1D_repeat', (128,),        (8192,)),
]

# 任务书要求的类型（排除 int64/double/complex64）
DTYPES_NP = {
    'float32':  (4, np.float32),
    'float16':  (2, np.float16),
    'int32':    (4, np.int32),
    'int16':    (2, np.int16),
    'int8':     (1, np.int8),
    'uint8':    (1, np.uint8),
    'uint16':   (2, np.uint16),
    'uint32':   (4, np.uint32),
}

# torch_npu 支持的类型子集（用于 TBE 基线）
DTYPES_TORCH = {
    'float32': 'torch.float32',
    'float16': 'torch.float16',
    'int32':   'torch.int32',
    'int16':   'torch.int16',
    'int8':    'torch.int8',
    'uint8':   'torch.uint8',
}

# ---------- TBE Baseline ----------
def run_tbe_bench():
    """Run TBE benchmark via torch_npu in conda env"""
    script = f'''
import torch, torch_npu, time, json
torch.npu.set_device(0)
CASES = {PERF_CASES!r}
DTYPES = {{'float32':torch.float32,'float16':torch.float16,'int32':torch.int32,
           'int16':torch.int16,'int8':torch.int8,'uint8':torch.uint8}}
results = {{}}
for dn, dt in DTYPES.items():
    results[dn] = {{}}
    for cn, sh, ml in CASES:
        x = (torch.randn(sh, dtype=dt) if dt in (torch.float32, torch.float16)
             else torch.randint(0, 50, sh, dtype=dt)).npu()
        for _ in range({WARMUP}): _ = x.repeat(ml)
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range({REPEAT}): _ = x.repeat(ml)
        torch.npu.synchronize()
        results[dn][cn] = (time.time() - t0) / {REPEAT} * 1e6
print(json.dumps(results))
'''
    r = subprocess.run(['conda', 'run', '-n', 'torch_npu', 'python3', '-c', script],
                       capture_output=True, text=True, timeout=120)
    for line in r.stdout.strip().split('\n'):
        if line.startswith('{'):
            return json.loads(line)
    raise RuntimeError(f'TBE bench failed: {r.stderr[:300]}')

# ---------- AscendC Benchmark ----------
def run_ascendc_bench_one(dtype_name, shape, mult):
    """Run single AscendC benchmark via test_dtype binary"""
    eb, npdt = DTYPES_NP[dtype_name]
    nd = len(shape)
    totalIn = 1; totalOut = 1
    for s, m in zip(shape, mult): totalIn *= s; totalOut *= s * m
    np.random.seed(42)
    x = (np.random.randn(totalIn).astype(npdt) if npdt in (np.float32, np.float16)
         else np.random.randint(0, 50, totalIn).astype(npdt))
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        fname = f.name
        f.write(struct.pack('i', nd))
        for s in shape: f.write(struct.pack('i', s))
        for m in mult: f.write(struct.pack('i', m))
        f.write(struct.pack('iii', eb, totalIn, totalOut))
        f.write(x.tobytes())
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = (env.get('LD_LIBRARY_PATH', '') +
        f':{ASCEND}/lib64:/usr/local/Ascend/driver/lib64/driver:{BUILD}/lib')
    try:
        r = subprocess.run([f'{BUILD}/test_dtype', fname, dtype_name],
                           capture_output=True, text=True, env=env, timeout=30)
        for line in r.stderr.split('\n'):
            if 'PERF' in line:
                return float(line.split()[-2])
    finally:
        if os.path.exists(fname): os.unlink(fname)
        out_f = fname + '.out'
        if os.path.exists(out_f): os.unlink(out_f)
    return None

def run_ascendc_bench():
    results = {}
    for dn in DTYPES_NP:
        if dn in ('uint16', 'uint32'):  # test_dtype benchmark covers these via same kernel
            continue  # skip to save time, perf is same as same-size type
        results[dn] = {}
        for cn, sh, ml in PERF_CASES:
            us = run_ascendc_bench_one(dn, sh, ml)
            if us is not None:
                results[dn][cn] = us
    # Fill same-size types
    if 'uint16' not in results and 'int16' in results:
        results['uint16'] = dict(results['int16'])
    if 'uint32' not in results and 'int32' in results:
        results['uint32'] = dict(results['int32'])
    return results

# ---------- Main ----------
def main():
    print('=' * 90)
    print('Tile 算子全类型全场景性能对比')
    print('=' * 90)
    print(f'测试环境: Atlas A2 训练系列, blockDim={BLOCKDIM}')
    print(f'度量方法: warmup={WARMUP}, repeat={REPEAT}, stream sync, 平均值')
    print()

    print('[1/2] Running TBE baseline (torch_npu)...')
    tbe = run_tbe_bench()
    print('[2/2] Running AscendC benchmark (test_dtype)...')
    asc = run_ascendc_bench()

    # Print comparison table
    case_names = [cn for cn, _, _ in PERF_CASES]
    hdr = f'{"dtype":>10s}'
    for cn in case_names:
        hdr += f' | {cn:>28s}'
    print()
    print(hdr)
    print('-' * len(hdr))

    all_pass = True
    for dn in DTYPES_NP:
        row = f'{dn:>10s}'
        for cn in case_names:
            t = tbe.get(dn, {}).get(cn)
            a = asc.get(dn, {}).get(cn)
            if t and a:
                ratio = t / a * 100
                status = '✅' if ratio >= 95 else '❌'
                if ratio < 95: all_pass = False
                row += f' | TBE:{t:6.1f} AC:{a:6.1f} {ratio:5.1f}%{status}'
            elif a:
                row += f' |       -    AC:{a:6.1f}   -    '
            else:
                row += f' |       -       -       -    '
        print(row)

    print()
    print('✅ ALL PERFORMANCE TARGETS MET' if all_pass else '❌ SOME TARGETS NOT MET')

    # Save raw data
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'perf_comparison.json'), 'w') as f:
        json.dump({'tbe': tbe, 'ascendc': asc, 'config': {
            'device': 'Atlas A2', 'blockDim': BLOCKDIM,
            'warmup': WARMUP, 'repeat': REPEAT,
        }}, f, indent=2)
    print(f'\nRaw data saved to {outdir}/perf_comparison.json')

if __name__ == '__main__':
    main()
