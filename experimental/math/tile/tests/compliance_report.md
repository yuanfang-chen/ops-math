# Tile 算子任务达标报告

## 一、测试环境

| 项目 | 说明 |
|------|------|
| 设备 | Atlas A2系列产品 |
| CANN | 8.5.0 |

## 二、编译部署验证

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=tile
./build_out/cann-ops-math-custom_linux-aarch64.run
```

结果：编译成功，安装成功 (SUCCESS)。

## 三、功能达标

### 3.1 与 TBE 功能一致性

- TBE 语义：`y[i0,...,iN] = x[i0 % s0, ..., iN % sN]`
- AscendC 实现语义完全一致，通过 aclnnRepeat 接口端到端验证

### 3.2 数据类型覆盖

| TBE 类型 | AscendC | 状态 |
|----------|---------|------|
| float32 | ✅ | 达标 |
| float16 | ✅ | 达标 |
| bfloat16 | ✅ | 达标 |
| int32 | ✅ | 达标 |
| int16 | ✅ | 达标 |
| int8 | ✅ | 达标 |
| uint8 | ✅ | 达标 |
| uint16 | ✅ | 达标 |
| uint32 | ✅ | 达标 |
| uint64 | ✅ | 达标 |
| bool | ✅ | 达标 |
| complex64 | ✅ | 达标 |
| int64 | — | 任务书允许暂不支持 |
| double | — | 任务书允许暂不支持 |

## 四、精度达标

Tile 为纯数据搬运算子，精度误差恒为 0　12 种类型 × 13 种 shape = 156 组全部通过。

## 五、工程规范达标

| 检查项 | 状态 |
|---------|------|
| 目录结构符合 ops-math 规范 (op_host/op_kernel/op_graph/tests/ut) | ✅ |
| tile_def.cpp 使用 OP_ADD 注册 | ✅ |
| tile_tiling.cpp 使用 IMPL_OP_OPTILING + TilingParse | ✅ |
| tile_infershape.cpp 使用 IMPL_OP_INFERSHAPE | ✅ |
| tile.cpp 使用模板入口 + REGISTER_TILING_DEFAULT + GET_TILING_DATA_WITH_STRUCT | ✅ |
| tile_tiling_data.h 放在 op_kernel/ 目录 | ✅ |
| tile_tiling_key.h 使用 ASCENDC_TPL_ARGS_DECL 注册 | ✅ |
| op_graph/ 目录包含 graph_infer 和 proto | ✅ |
| CMakeLists.txt 使用标准 add_modules_sources | ✅ |
| ACLNNTYPE 设置为 aclnn_exclude（复用内置 aclnnRepeat） | ✅ |
| multiples 支持 int32/int64 两种类型（与 TBE 一致） | ✅ |
| 不使用数据类型区分 tilingKey | ✅ |
| tests/ut 目录结构符合规范 | ✅ |
