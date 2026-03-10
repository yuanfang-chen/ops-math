# Tile 算子测试指导

## 一、环境准备

### 1.1 硬件要求

- Atlas A2系列产品
- CANN 8.5.0 已安装

### 1.2 环境配置

```bash
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
```

## 二、编译部署

```bash
cd ${git_clone_path}/ops-math
bash build.sh --pkg --experimental --soc=ascend910b --ops=tile
./build_out/cann-ops-math-custom_linux-aarch64.run
```

## 三、单元测试 (UT)

```bash
bash build.sh -u --experimental --ops=tile
```

测试文件：
- `tests/ut/op_host/test_tile_infershape.cpp`：验证 InferShape 输出（3 case）

说明：Tiling UT 因 Tile 算子的 multiples 为数据依赖 tensor 输入（InputsDataDependency({1})），UT 框架的 TilingContextFaker 无法模拟 tensor 数据填充，因此不包含 Tiling UT。

## 四、Kernel 测试数据

```bash
# 生成测试数据
cd tests/ut/op_kernel/tile_data
python3 gen_data.py '2,3' '3,2' float32

# 对比结果
python3 compare_data.py float32_golden_t_tile.bin <output_file> float32
```

## 五、执行调用

```bash
bash build.sh --run_example tile eager cust --vendor_name=custom
```

## 六、测试覆盖

| 测试项 | 说明 | 用例数 |
|---------|------|--------|
| InferShape UT | 输出 shape 推导 | 3 case |
| Kernel 数据生成 | numpy.tile 参考数据 | 多组 |
| Kernel 结果对比 | 比较 golden 与实际输出 | 多组 |
| aclnn 调用示例 | examples/test_aclnn_tile.cpp | 1 组 |
