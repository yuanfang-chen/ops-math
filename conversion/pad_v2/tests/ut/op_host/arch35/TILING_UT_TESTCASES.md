# PadV2 Tiling UT 测试用例说明

## 测试文件

**文件路径**: `tests/ut/op_host/test_padv2_tiling.cpp`

## 测试框架

- **测试框架**: Google Test (gtest)
- **测试辅助**: `tiling_context_faker.h`, `tiling_case_executor.h`
- **被测对象**: PadV2 Tiling 实现（复用 PadV3 的 PadACTiling 类）

## 测试用例列表

### 1. Tiling 参数计算测试（10个用例）

| 用例编号 | 测试名称 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| 001 | padv2_tiling_simt_branch_001 | 小 shape SIMT 分支选择 | x: [10,10], pad: [[1,1],[1,1]] | TilingKey = 20000 |
| 002 | padv2_tiling_simt_huge_branch_002 | 大 shape SIMT_HUGE 分支选择 | x: [46340,46340], pad: [[0,0],[0,0]] | TilingKey = 20001 |
| 003 | padv2_tiling_cut_last_dim_branch_003 | 大尾轴切尾轴分支选择 | x: [10,10000], pad: [[1,1],[100,100]] | TilingKey = 30010 |
| 004 | padv2_tiling_cut_other_axis_branch_004 | 中等尾轴切其他轴分支选择 | x: [100,1000], pad: [[10,10],[20,20]] | 成功执行 |
| 005 | padv2_tiling_gather_branch_005 | 小尾轴 Gather 分支选择 | x: [1000,5], pad: [[0,0],[10,10]] | 成功执行 |
| 006 | padv2_tiling_scatter_branch_006 | 小尾轴 Scatter 分支选择 | x: [1000,2], pad: [[0,0],[50,50]] | 成功执行 |
| 007 | padv2_tiling_slice_branch_007 | Slice 分支选择（负填充） | x: [5,5], pad: [[-1,-1],[-2,-2]] | TilingKey = 10000 |
| 008 | padv2_tiling_dimension_collapse_008 | 维度折叠正确性 | x: [1,1,3,4], pad: [[0,0],[0,0],[1,1],[1,1]] | 成功执行 |
| 009 | padv2_tiling_empty_tensor_009 | 空 tensor 处理 | x: [0,3], pad: [[2,2],[0,0]] | 成功执行 |
| 010 | padv2_tiling_core_utilization_010 | 核利用率计算 | x: [1024,1024], pad: [[8,8],[8,8]] | 成功执行 |

### 2. Tiling 输入校验测试（5个用例）

| 用例编号 | 测试名称 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| 011 | padv2_tiling_invalid_dim_011 | 维度数校验（>8D） | x: 9D tensor | 返回错误 |
| 012 | padv2_tiling_paddings_dim_mismatch_012 | paddings 维度校验 | x: 2D, paddings: 1D | 返回错误 |
| 013 | padv2_tiling_invalid_paddings_dtype_013 | 数据类型校验 | paddings: FP32 | 返回错误 |
| 014 | padv2_tiling_negative_output_shape_014 | shape 非负校验 | pad: [[-5,-5],[-5,-5]] | 返回错误 |
| 015 | padv2_tiling_invalid_paddings_shape_015 | paddings 形状校验 | paddings: [2,3] | 返回错误 |

### 3. Tiling 边界条件测试（4个用例）

| 用例编号 | 测试名称 | 测试目的 | 输入规格 | 预期结果 |
|---------|---------|---------|---------|---------|
| 016 | padv2_tiling_min_shape_016 | 极小 shape（单元素） | x: [1,1] | 成功执行 |
| 017 | padv2_tiling_max_shape_017 | 极大 shape | x: [46340,46340] | 成功执行 |
| 018 | padv2_tiling_min_padding_018 | 极小填充（大负填充） | pad: [[-50,-49],[-50,-49]] | 成功执行 |
| 019 | padv2_tiling_max_padding_019 | 极大填充（大正填充） | pad: [[1000,1000],[1000,1000]] | 成功执行 |

## 测试覆盖分析

### TilingKey 分支覆盖

| TilingKey | 分支名称 | 测试用例 |
|-----------|---------|---------|
| 10000 | Slice 分支 | 007, 018 |
| 20000 | SIMT 分支 | 001 |
| 20001 | SIMT_HUGE 分支 | 002, 017 |
| 30010 | 切尾轴分支 | 003 |
| 30021~30041 | 切其他轴分支 | 004 |
| 30022~30042 | Gather 分支 | 005 |
| 30023~30043 | Scatter 分支 | 006 |

### 数据类型覆盖

- **x/constant_values/y**: FP32（主要测试类型）
- **paddings**: INT32（主要测试类型）

### Shape 覆盖

- **极小 shape**: [1,1] - 用例 016
- **小 shape**: [10,10] - 用例 001
- **中等 shape**: [100,1000] - 用例 004
- **大 shape**: [1024,1024] - 用例 010
- **超大 shape**: [46340,46340] - 用例 002, 017
- **空 tensor**: [0,3] - 用例 009
- **折叠维度**: [1,1,3,4] - 用例 008

### Padding 覆盖

- **正填充**: [[1,1],[1,1]] - 用例 001
- **负填充**: [[-1,-1],[-2,-2]] - 用例 007
- **零填充**: [[0,0],[0,0]] - 用例 002
- **混合填充**: [[-50,-49],[-50,-49]] - 用例 018
- **大填充**: [[1000,1000],[1000,1000]] - 用例 019

## 测试统计

| 测试类型 | 用例数量 | 通过标准 |
|---------|:-------:|---------|
| **参数计算测试** | 10 | 全部通过 |
| **输入校验测试** | 5 | 异常用例返回错误 |
| **边界条件测试** | 4 | 全部通过 |
| **总计** | **19** | 全部通过 |

## 编译和执行

### 编译命令

```bash
cd ops-math/conversion/pad_v2
bash build.sh
```

### 执行命令

```bash
cd tests/ut
./run_ut.sh
```

### 预期输出

```
[==========] Running 19 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 19 tests from PadV2TilingTest
[ RUN      ] PadV2TilingTest.padv2_tiling_simt_branch_001
[       OK ] PadV2TilingTest.padv2_tiling_simt_branch_001 (XX ms)
...
[ RUN      ] PadV2TilingTest.padv2_tiling_max_padding_019
[       OK ] PadV2TilingTest.padv2_tiling_max_padding_019 (XX ms)
[----------] 19 tests from PadV2TilingTest (XX ms total)

[==========] 19 tests from 1 test suite ran. (XX ms total)
[  PASSED  ] 19 tests.
```

## 测试要点

### 1. 复用验证

- **核心目标**: 验证 PadV2 正确复用了 PadV3 的 Tiling 实现
- **测试方法**: 测试各种场景下的 Tiling 行为是否与 PadV3 一致
- **验证内容**: TilingKey 选择、TilingData 生成、Workspace 计算

### 2. 分支选择

- **SIMT 分支**: 小 shape 场景
- **SIMT_HUGE 分支**: 超过 INT32_MAX 的大 shape 场景
- **切尾轴分支**: 大尾轴场景
- **切其他轴分支**: 中等尾轴场景
- **Gather/Scatter 分支**: 小尾轴大填充场景
- **Slice 分支**: 负填充场景

### 3. 异常处理

- **维度校验**: 超过最大维度（8D）
- **类型校验**: paddings 必须为 INT32/INT64
- **形状校验**: paddings 形状必须为 [N, 2]
- **数值校验**: 输出 shape 不能为负

### 4. 边界条件

- **极小值**: 单元素 tensor、极大负填充
- **极大值**: 接近 INT32_MAX 的 shape、极大正填充
- **特殊场景**: 空 tensor、维度折叠

## 与测试设计文档的对应

| 测试设计文档章节 | 测试用例 |
|----------------|---------|
| 5.2.1 Tiling 参数计算测试 | 001-010 |
| 5.2.2 Tiling 输入校验测试 | 011-015 |
| 5.2.3 Tiling 边界条件测试 | 016-019 |

## 注意事项

1. **测试环境**: 需要 ops-math 的 UT 测试框架支持
2. **依赖**: 测试需要链接 PadV3 的 Tiling 实现
3. **Mock 对象**: 使用 `TilingContextPara` 和 `ExecuteTestCase` 辅助函数
4. **性能**: 所有测试用例应在 100ms 内完成

## 修订历史

| 版本 | 日期 | 修订人 | 修订内容 |
|-----|------|--------|---------|
| v1.0 | 2026-03-06 | CANNBot | 初始版本，完成 19 个测试用例 |
