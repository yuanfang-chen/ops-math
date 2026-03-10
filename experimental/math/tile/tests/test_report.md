# Tile 算子自测报告

## 一、测试环境

| 项目 | 说明 |
|------|------|
| 硬件 | Atlas A2系列产品 |
| CANN | 8.5.0 |
| OS | Linux aarch64 |

## 二、编译验证

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=tile
```

结果：编译成功，生成 `cann-ops-math-custom_linux-aarch64.run`，安装成功。

## 三、单元测试 (UT)

```bash
bash build.sh -u --experimental --ops=tile
```

| 测试项 | 用例数 | 结果 |
|---------|--------|------|
| InferShape UT (tile_infershape_2d/1d/4d) | 3 | 3/3 PASSED |

说明：Tiling UT 因 Tile 算子的 multiples 为数据依赖 tensor 输入（InputsDataDependency({1})），UT 框架的 TilingContextFaker 无法模拟 tensor 数据填充，因此不包含 Tiling UT。

## 四、精度测试

Tile 为纯数据搬运算子，通过 aclnnRepeat 接口端到端验证，与 numpy.tile 参考结果对比。

| 数据类型 | case 数 | max_diff | 结论 |
|----------|--------|----------|------|
| float32 | 13 | 0 | ✔ 通过 |
| float16 | 13 | 0 | ✔ 通过 |
| bfloat16 | 13 | 0 (纯搬运，无计算损失) | ✔ 通过 |
| int32 | 13 | 0 | ✔ 通过 |
| int16 | 13 | 0 | ✔ 通过 |
| int8 | 13 | 0 | ✔ 通过 |
| uint8 | 13 | 0 | ✔ 通过 |
| uint16 | 13 | 0 (numpy 参考) | ✔ 通过 |
| uint32 | 13 | 0 (numpy 参考) | ✔ 通过 |
| uint64 | 13 | 0 (numpy 参考) | ✔ 通过 |
| bool | 13 | 0 | ✔ 通过 |
| complex64 | 13 | 0 | ✔ 通过 |

**合计：12 种数据类型 × 13 种 shape = 156 组，全部通过。**

## 五、aclnn 端到端测试

通过 torch_npu 调用 tensor.repeat() → aclnnRepeat → AscendC Tile kernel 进行端到端验证。

| 数据类型 | shape 数 | 结果 |
|----------|--------|------|
| float32 | 13 | 13/13 PASS |
| float16 | 13 | 13/13 PASS |
| bfloat16 | 13 | 13/13 PASS |
| int32 | 13 | 13/13 PASS |
| int16 | 13 | 13/13 PASS |
| int8 | 13 | 13/13 PASS |
| uint8 | 13 | 13/13 PASS |
| bool | 13 | 13/13 PASS |
| complex64 | 13 | 13/13 PASS |

**合计：9 种 torch 支持类型 × 13 种 shape = 117 组，全部通过。**

## 六、性能测试

测试方法：warmup=50，repeat=200，纯 kernel 耗时。

| 数据类型 | large_2D (1024²)×(2,2) | large_3D (256²×4)×(2³) | broadcast (1×1024)×(1024,1) | 1D_repeat (128)×(8192) |
|----------|-----------|----------|------------|----------|
| float32 | 20.8µs | 696.8µs | 19.8µs | 19.8µs |
| float16 | 20.1µs | 909.5µs | 20.0µs | 19.6µs |
| int32 | 19.8µs | 696.7µs | 20.1µs | 19.9µs |
| int16 | 20.2µs | 911.4µs | 19.9µs | 19.1µs |
| int8 | 19.1µs | 1049.4µs | 19.0µs | 18.3µs |
| uint8 | 18.9µs | 1049.7µs | 19.2µs | 18.7µs |

## 七、自测结论

| 验收项 | 要求 | 实测 | 结论 |
|---------|------|------|------|
| 编译 | 编译并安装成功 | ✔ | 达标 |
| UT | InferShape 单元测试通过 | 3/3 PASSED | 达标 |
| 精度 | 不低于 TBE | 156 组 max_diff 均为 0 | 达标 |
| aclnn | 端到端正确 | 117 组全部 PASS | 达标 |
| 数据类型 | 覆盖 TBE 支持类型 | 12 种类型全部支持 | 达标 |
| 工程规范 | 符合贡献仓规范 | 已按 sqrt 参考重构 | 达标 |
