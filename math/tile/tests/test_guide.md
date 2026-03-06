# Tile 算子测试指导

## 一、环境准备

### 1.1 硬件要求

- Atlas A2 训练系列 NPU
- CANN 8.x 已安装

### 1.2 软件依赖

```bash
# 设置 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash

# Python 依赖 (仅 aclnn/性能测试需要)
pip install torch torch_npu numpy
```

## 二、构建 C++ 测试

```bash
# 从 tile-ascendc/tests 目录开始
cd tests/cpp_tests
mkdir -p build && cd build
cmake .. -DSOC_VERSION=ascend910b2 -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/driver/lib64/driver:$(pwd)/lib
```

构建产物：
- `test_tile`：float32 功能 + 性能测试
- `test_dtype`：多类型测试驱动

## 三、测试执行步骤

> 以下命令均假设当前工作目录为 `tile-ascendc/`。
> 测试脚本会自动定位 `tests/cpp_tests/build/` 目录下的可执行文件。
> 若构建目录不在默认位置，可通过环境变量指定：`export TILE_BUILD_DIR=/path/to/build`

### T1: float32 功能测试 (16 case)

```bash
tests/cpp_tests/build/test_tile --bench 24
```

预期输出：所有 16 个 case 显示 `PASS`，无 `FAIL`。

### T2: 多类型正确性测试

```bash
python3 tests/scripts/test_multi_dtype.py
```

预期输出：所有类型×shape 组合显示 `PASS`。

### T3: 维度合并正确性测试

```bash
python3 tests/scripts/test_dim_merge.py
```

预期输出：所有 15 个 case 显示 `PASS`。该测试为纯 CPU 测试，不需要 NPU。

### T4: aclnn 端到端测试 (96 case)

```bash
python3 tests/scripts/test_tile_aclnn.py
```

预期输出：8 种类型 × 12 种 shape = 96 组全部 `PASS`。

加 `--bench` 参数可同时采集性能数据：

```bash
python3 tests/scripts/test_tile_aclnn.py --bench
```

### T5: 全量精度测试 (156 case)

```bash
python3 tests/scripts/test_precision_perf.py
```

预期输出：12 种类型 × 13 种 shape = 156 组，每组 `max_diff = 0`。

### T6: 全量性能对比 (TBE vs AscendC, 24 case)

```bash
python3 tests/scripts/test_perf_all.py
```

预期输出：6 种类型 × 4 种场景 = 24 组，每组 AscendC/TBE 比率 ≥ 95%。

### T7: TBE 基线采集 (可选)

```bash
python3 tests/scripts/test_tbe_baseline.py
```

已采集的基线数据存储在 `tests/data/tbe_perf.txt` 和 `tests/data/perf_comparison.json`。

## 四、测试数据说明

`tests/data/` 目录包含预生成的测试数据（npz 格式），共 18 组。

每个 npz 文件包含：
- `input`：输入张量
- `output`：期望输出（numpy.tile 计算）
- `shape`：输入 shape
- `multiples`：重复倍数

覆盖场景：1D/2D/3D 基本、广播、大矩阵、非对齐、最小输入、纯广播、大倍数、多数据类型（float32/float16/bfloat16/int32/int8/uint8）。

## 五、常见问题

1. **构建失败**：确认已执行 `source setenv.bash`，检查 `ASCEND_INSTALL_PATH` 环境变量
2. **运行时 so 找不到**：检查 `LD_LIBRARY_PATH` 是否包含 driver 和 build/lib 路径
3. **aclnn 测试报错**：确认已安装 `torch_npu`，且 NPU 设备可用 (`npu-smi info`)
4. **性能数据波动**：确保测试时无其他任务占用 NPU，warmup 足够 (50次)
5. **自定义构建路径**：若构建目录不在默认位置，设置 `export TILE_BUILD_DIR=/your/build/path`
