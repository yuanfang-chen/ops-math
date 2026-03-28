# 迭代三 汇合验证报告 - Atanh 算子

**日期**: 2026-03-28
**迭代**: 3（全量覆盖）
**目标**: 全功能实现（全dtype + 全shape + 全值域），编译通过 + NPU 精度验证通过

---

**状态**: ✅通过

**验证摘要**:
| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT验证 | 通过 | 通过率: 100% |
| ST验证 | 通过 | 通过率: 100% |
| 前序回归 | 通过 | 全量用例覆盖迭代一/二场景，无回归 |

**关键指标**:
- UT 总用例数: 5, 通过: 5, 失败: 0
- ST 总用例数: 51, 通过: 51, 失败: 0
- ST 通过率: 100.0%

---

## UT 验证详情

### 测试框架

- 框架: Google Test 1.14.0
- 构建: CMake + Old ABI (兼容 CANN libplatform.so)
- SOC: Ascend910B

### 测试结果

| 测试套件 | 用例名 | 结果 |
|---------|--------|------|
| AtanhInfershape | atanh_infershape_test_basic (shape=[2,3,4], fp32) | PASS |
| AtanhInfershape | atanh_infershape_test_1d (shape=[128], fp16) | PASS |
| AtanhInfershape | atanh_infershape_test_dynamic (shape=[1,-1,-1,64], fp32) | PASS |
| AtanhTilingTests/AtanhTilingTest | tiling_test/0 - atanh_fp32_basic (shape=[32,4,4,4], fp32) | PASS |
| AtanhTilingTests/AtanhTilingTest | tiling_test/1 - atanh_fp16_basic (shape=[32,4,4,4], fp16) | PASS |

**UT 覆盖范围**:
- InferShape: 基础 shape、1D shape、动态 shape (-1 维度)
- Tiling: fp32 基础 tiling、fp16 基础 tiling（含 TilingKey 和 TilingData 验证）

---

## ST 验证详情

### 测试模式

- 模式: Real (NPU)
- 精度标准: fp32 rtol=1e-4 / atol=1e-4; fp16 rtol=1e-2 / atol=1e-2
- 比对方式: NPU 输出 vs CPU golden (std::atanh)

### 用例分布

| 维度 | fp32 用例数 | fp16 用例数 | 总计 |
|------|-----------|-----------|------|
| Shape 维度覆盖 (1D-5D) | 20 | 0 | 20 |
| 值域分布覆盖 | 17 | 0 | 17 |
| 特殊模式覆盖 | 7 | 0 | 7 |
| Float16 类型覆盖 | 0 | 7 | 7 |
| **合计** | **44** | **7** | **51** |

### 全量用例结果

| ID | 用例名 | Shape | dtype | 元素数 | 结果 |
|----|--------|-------|-------|--------|------|
| 01 | 1D scalar-like [1] | [1] | fp32 | 1 | PASS |
| 02 | 1D tiny [2] | [2] | fp32 | 2 | PASS |
| 03 | 1D small [8] | [8] | fp32 | 8 | PASS |
| 04 | 1D medium [64] | [64] | fp32 | 64 | PASS |
| 05 | 1D large [256] | [256] | fp32 | 256 | PASS |
| 06 | 1D large [1024] | [1024] | fp32 | 1024 | PASS |
| 07 | 1D xlarge [4096] | [4096] | fp32 | 4096 | PASS |
| 08 | 1D xxlarge [8192] | [8192] | fp32 | 8192 | PASS |
| 09 | 2D [2,3] | [2,3] | fp32 | 6 | PASS |
| 10 | 2D [4,8] | [4,8] | fp32 | 32 | PASS |
| 11 | 2D [16,32] | [16,32] | fp32 | 512 | PASS |
| 12 | 2D [32,64] | [32,64] | fp32 | 2048 | PASS |
| 13 | 2D [64,64] | [64,64] | fp32 | 4096 | PASS |
| 14 | 3D [2,3,4] | [2,3,4] | fp32 | 24 | PASS |
| 15 | 3D [4,8,16] | [4,8,16] | fp32 | 512 | PASS |
| 16 | 3D [8,16,32] | [8,16,32] | fp32 | 4096 | PASS |
| 17 | 4D [2,3,4,5] | [2,3,4,5] | fp32 | 120 | PASS |
| 18 | 4D [4,4,4,4] | [4,4,4,4] | fp32 | 256 | PASS |
| 19 | 4D [2,4,8,16] | [2,4,8,16] | fp32 | 1024 | PASS |
| 20 | 5D [2,2,2,2,2] | [2,2,2,2,2] | fp32 | 32 | PASS |
| 21 | all-zero [64] | [64] | fp32 | 64 | PASS |
| 22 | const +0.5 [64] | [64] | fp32 | 64 | PASS |
| 23 | const -0.5 [64] | [64] | fp32 | 64 | PASS |
| 24 | const +0.99 [32] | [32] | fp32 | 32 | PASS |
| 25 | const -0.99 [32] | [32] | fp32 | 32 | PASS |
| 26 | near-zero [-0.01,0.01] | [128] | fp32 | 128 | PASS |
| 27 | tiny [-1e-4,1e-4] | [64] | fp32 | 64 | PASS |
| 28 | small-pos [0,0.1] | [128] | fp32 | 128 | PASS |
| 29 | small-neg [-0.1,0] | [128] | fp32 | 128 | PASS |
| 30 | mid-pos [0.1,0.5] | [128] | fp32 | 128 | PASS |
| 31 | mid-neg [-0.5,-0.1] | [128] | fp32 | 128 | PASS |
| 32 | mid-full [-0.5,0.5] | [256] | fp32 | 256 | PASS |
| 33 | large-pos [0.5,0.99] | [128] | fp32 | 128 | PASS |
| 34 | large-neg [-0.99,-0.5] | [128] | fp32 | 128 | PASS |
| 35 | near-boundary [0.9,0.999] | [64] | fp32 | 64 | PASS |
| 36 | near-boundary [-0.999,-0.9] | [64] | fp32 | 64 | PASS |
| 37 | full-range [-0.99,0.99] | [512] | fp32 | 512 | PASS |
| 38 | alternating +/-0.5 | [64] | fp32 | 64 | PASS |
| 39 | alternating +/-0.9 | [64] | fp32 | 64 | PASS |
| 40 | monotone-inc [0,0.99] | [256] | fp32 | 256 | PASS |
| 41 | monotone-dec [0.99,0] | [256] | fp32 | 256 | PASS |
| 42 | random-mix-1 [256] | [256] | fp32 | 256 | PASS |
| 43 | random-mix-2 [512] | [512] | fp32 | 512 | PASS |
| 44 | random-large [2048] | [2048] | fp32 | 2048 | PASS |
| 45 | fp16 basic [32] | [32] | fp16 | 32 | PASS |
| 46 | fp16 [128] | [128] | fp16 | 128 | PASS |
| 47 | fp16 3D [2,3,4] | [2,3,4] | fp16 | 24 | PASS |
| 48 | fp16 [512] | [512] | fp16 | 512 | PASS |
| 49 | fp16 near-zero [64] | [64] | fp16 | 64 | PASS |
| 50 | fp16 near-boundary [32] | [32] | fp16 | 32 | PASS |
| 51 | fp16 large [1024] | [1024] | fp16 | 1024 | PASS |

---

## 前序回归验证

迭代三为全量覆盖迭代，ST 用例集已包含迭代一（基础 shape + 单 dtype）和迭代二（多 shape）的全部覆盖场景：

| 前序迭代 | 覆盖范围 | 对应用例 | 回归结果 |
|---------|---------|---------|---------|
| 迭代一 | 基础 shape + fp32 | 用例 01-20 (shape 维度) + 用例 21-37 (值域分布) | 全部通过，无回归 |
| 迭代二 | 多 shape（1D-5D） | 用例 01-20（1D-5D 各规模 shape） | 全部通过，无回归 |

---

## 迭代三新增覆盖

| 新增维度 | 用例 | 说明 |
|---------|------|------|
| 全 dtype | 用例 45-51 | 新增 float16 类型支持（7 条用例） |
| 全值域 | 用例 21-37 | 全零、常数、近零、近边界、全范围 |
| 特殊模式 | 用例 38-44 | 交替符号、单调递增/递减、随机混合 |
| 边界场景 | 用例 35-36 | 近边界 [0.9, 0.999] 和 [-0.999, -0.9] |

---

## 结论

迭代三汇合验证全部通过。UT 5/5 通过，ST 51/51 通过（fp32 44 条 + fp16 7 条），覆盖 1D-5D shape、全值域分布、特殊模式、float16 类型。前序迭代无回归。算子功能完整，精度达标。
