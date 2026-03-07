# ops-math 缺失算子分析报告

> **生成日期**: 2026-03-06
> **项目**: CANN ops-math (Ascend NPU 算子库)
> **数据来源**: `docs/zh/op_list.md` + 目录结构分析

---

## 📋 概述

本报告分析了 ops-math 项目中**缺失或未完成的算子实现**。根据 `docs/zh/op_list.md` 中的标记（`×` 表示未实现），共有 **124 个算子**至少缺失一个组件。

### 算子实现的 4 个交付组件

| 组件 | 说明 |
|---|---|
| **op_kernel** | Ascend C 内核实现（计算核心） |
| **op_host** | Tiling + InferShape（主机端调度） |
| **op_api** | `aclnn` C API 接口（eager 模式调用） |
| **op_graph** | 图模式支持（编译时优化） |

---

## 🎯 缺失算子分类统计

| 类别 | 数量 | 适合贡献者类型 | 难度 |
|---|---|---|---|
| 🔴 **完全缺失 Ascend C 内核** | **54** | 内核开发者 | ⭐⭐⭐⭐⭐ |
| 🟠 **仅缺 op_api 接口** | **48** | API 集成开发者 | ⭐⭐ |
| 🟡 **缺 op_api + op_graph** | **14** | API + 图模式开发者 | ⭐⭐⭐ |
| 🟢 **仅缺 op_graph** | **3** | 图模式开发者 | ⭐⭐ |
| 🔵 **部分缺失 kernel/host** | **5** | 内核开发者 | ⭐⭐⭐⭐ |
| ⚪ **未在 op_list 中记录** | **37** | 文档贡献者 | ⭐ |

---

## 🔴 类别 1：完全缺失 Ascend C 内核实现（54 个）

这些算子在 `op_list.md` 中明确标注 **"该算子暂无 Ascend C 代码实现，欢迎开发者补充贡献"**。大多数已有 `op_host` 框架代码，但**缺少 `op_kernel` 内核实现**。

### math 类（45 个）

#### 三角函数与双曲函数
| 算子 | 功能 | 硬件单元 |
|---|---|---|
| `acosh` | 反双曲余弦 | AI Core |
| `asin` | 反正弦 | AI Core |
| `asinh` | 反双曲正弦 | AI Core |
| `atan2` | 双参数反正切 | AI Core |
| `atanh` | 反双曲正切 | AI Core |
| `cosh` | 双曲余弦 | AI Core |
| `tan` ⚠️ | 正切（有 kernel 目录但标记为缺失） | AI Core |

#### 误差函数与特殊函数
| 算子 | 功能 | 硬件单元 |
|---|---|---|
| `erf` | 误差函数 | AI Core |
| `erfc` | 互补误差函数 | AI Core |
| `expm1` | exp(x)-1 | AI Core |

#### 累积运算
| 算子 | 功能 | 硬件单元 |
|---|---|---|
| `accumulate_nv2` | 累积运算 v2 | AI Core |
| `cummax` | 累积最大值 | AI Core |
| `cummin` | 累积最小值 | AI Core |
| `cumprod` | 累积乘积 | AI Core |
| `cumsum_cube` | 立方累积和 | AI Core |

#### 归约运算（Reduce）
| 算子 | 功能 | 硬件单元 | 备注 |
|---|---|---|---|
| `reduce_all` | 逻辑全部为真 | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_any` | 逻辑任一为真 | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_log_sum` | log(sum(x)) | AI Core | |
| `reduce_log_sum_exp` | log(sum(exp(x))) | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_max` | 最大值归约 | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_min` | 最小值归约 | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_nansum` | 忽略 NaN 的求和 | AI Core | |
| `reduce_prod` | 乘积归约 | AI Core | ⚠️ 有 kernel 目录 |
| `reduce_std_v2_update` | 标准差更新 | AI Core | |
| `reduce_std_with_mean` | 带均值的标准差 | AI Core | |
| `reduce_sum_op` | 求和运算 | AI Core | |

#### 位运算
| 算子 | 功能 | 硬件单元 |
|---|---|---|
| `bitwise_not` | 按位取反 | AI Core |
| `bitwise_xor` | 按位异或 | AI Core |
| `sign_bits_pack` | 符号位打包 | AI Core |
| `sign_bits_unpack` | 符号位解包 | AI Core |

#### 其他数学运算
| 算子 | 功能 | 硬件单元 | 备注 |
|---|---|---|---|
| `complex` | 复数构造 | AI Core | |
| `div` | 除法 | AI Core | ⚠️ 有完整目录但标记缺失 |
| `expand` | 张量扩展 | AI Core | |
| `gcd` | 最大公约数 | AI Core | |
| `ger` | 外积 | AI Core | |
| `kl_div_v2` | KL 散度 | AI Core | |
| `log_add_exp` | log(exp(a)+exp(b)) | AI Core | |
| `masked_scale` | 掩码缩放 | AI Core | ⚠️ 有 kernel 目录 |
| `nan_to_num` | 替换 NaN/Inf | AI Core | |
| `pdist` | 成对距离 | AI Core | |
| `real` | 复数实部 | AI Core | |
| `scale` | 标量乘法 | AI Core | |
| `silent_check` | 静默检查 | AI Core | ❌ **无目录** |
| `trunc` | 截断取整 | AI Core | ⚠️ 有 kernel 目录 |
| `x_log_y` | x·log(y) | AI Core | |

### conversion 类（9 个）

| 算子 | 功能 | 硬件单元 | 备注 |
|---|---|---|---|
| `contiguous` | 内存连续化 | AI Core | ✅ 有 kernel |
| `flatten` | 展平维度 | AI Core | ✅ 有 kernel |
| `im2col` | 图像转列 | AI Core | ✅ 有 kernel |
| `npu_format_cast` | 格式转换 | AI Core | 仅有 host |
| `pad_v3_grad` | pad_v3 反向 | AI Core | ✅ 有 kernel |
| `reshape` | 张量重塑 | AI Core | 仅有 host |
| `roll` | 滚动移位 | AI Core | ⚠️ 有 api/graph 目录 |
| `strided_slice_v3` | 步进切片 v3 | AI Core | 仅有 host |
| `trans_data` | 数据转换 | AI Core | ⚠️ 有 kernel/graph |

> **⚠️ 注意**: 部分算子虽标记为"全部缺失"，但实际已有 `op_kernel` 目录，可能是 op_list.md 未及时更新。

---

## 🟠 类别 2：仅缺 op_api 接口（48 个）

**最适合贡献者入手！** 这些算子的 `op_kernel` 和 `op_host` 已完成，只需封装 `aclnn` C API 接口。

### math 类（35 个）

#### 基础运算
`add_lora`, `adjacent_difference`, `angle_v2`, `diag_part`, `diag_v2`, `div_no_nan`, `fused_mul_add_n`, `invert`, `mul_addn`, `pows`, `select_v2`

#### 梯度运算
`bias_add_grad`, `cross`, `inv_grad`, `rsqrt_grad`, `sqrt_grad`, `squared_difference`

#### 归约运算
`reduce_mean` (AI CPU)

#### 特殊算子
`grouped_bias_add_grad`, `hans_decode`, `hans_encode`, `histogram_v2`, `is_nan`, `lin_space`, `non_finite_check`, `ring_attention_update`, `sort_with_index`, `transform_bias_rescale_qkv`

#### AI CPU 算子
`assign_add`, `assign_sub`, `real_div`, `square_sum_v1`

### conversion 类（12 个）

`as_strided`, `assign`, `concat`, `concat_v2` (AI CPU), `diag_flat`, `feeds_repeat`, `fill_diagonal_v2`, `invert_permutation` (AI CPU), `slice`, `split`, `stack_ball_query`, `strided_slice`, `strided_slice_assign_v2`, `unpack`

### random 类（1 个）

`stateless_random_uniform_v2`

---

## 🟡 类别 3：缺 op_api + op_graph（14 个）

需要同时实现 `aclnn` API 接口和图模式支持。

### math 类（3 个）
- `rfft1_d` - 实数 FFT 一维
- `segsum` - 分段求和
- `sinkhorn` - Sinkhorn 距离（用于 MoE 路由）

### conversion 类（11 个）
`circular_pad`, `coalesce_sparse`, `masked_select_v3`, `mem_set_v2`, `pad_v3_grad_replicate`, `pad_v3_grad_replication`, `pad_v4_grad`, `reflection_pad3d_grad`, `strided_slice_grad`, `transpose_v2`, `unfold_grad`

---

## 🟢 类别 4：仅缺 op_graph（3 个）

kernel + host + op_api 均已完成，只需添加图模式支持。

| 算子 | 分类 | 功能 |
|---|---|---|
| `tile` | math | 张量平铺 |
| `exp_segsum_grad` | math | segsum 反向梯度 |
| `circular_pad_grad` | conversion | circular_pad 反向 |

---

## 🔵 类别 5：部分缺失 kernel/host（5 个）

| 算子 | 缺失组件 | 分类 |
|---|---|---|
| `broadcast_to` | kernel + host + api | conversion |
| `pad` | kernel + host + graph | conversion |
| `squeeze` | kernel + host + api | conversion |
| `unsqueeze` | kernel + host + api | conversion |
| `view_copy` | kernel + host + api | conversion |

---

## ⚪ 类别 6：有目录但未在 op_list.md 中记录（37 个）

这些算子存在于代码库中，但未在官方算子列表中记录，可能需要补充文档。

### math 类
`affine_grid`, `arg_common_base`, `cdist`, `cholesky`, `complex_abs`, `digamma`, `lgamma`, `linalg_qr`, `logdet`, `precision_compare`, `q_r`, `reduce_mean_with_count`, `reduce_sum`, `slogdet`, `svd`, `top_k_v2`, `topk`, `trace`, `zero_op`

### conversion 类
`depth_to_space`, `fills`, `matmul_v2_compress_dequant`, `matrix_diag`, `space_to_depth`, `squeezev2`, `squeezev3`, `unsqueezev2`, `unsqueezev3`

### random 类
`dsa_gen_bit_mask`, `dsa_random_normal`, `dsa_random_uniform`, `random_standard_normal_v2`, `random_uniform_v2`, `sim_thread_exponential`, `stateless_random_normal_v2`, `stateless_randperm`, `truncated_normal_v2`

---

## 📊 贡献优先级建议

### 🥇 高优先级（易上手 + 高价值）
**类别 2 - 仅缺 op_api 接口（48 个）**
- ✅ 内核已完成，只需封装 API
- ✅ 贡献门槛低，适合新手
- ✅ 可快速增加可用算子数量

**推荐起点**:
- `div_no_nan`, `invert`, `select_v2` - 简单数学运算
- `slice`, `split`, `concat` - 常用张量操作
- `bias_add_grad`, `sqrt_grad` - 梯度算子

### 🥈 中优先级（中等难度）
**类别 4 - 仅缺 op_graph（3 个）**
- `tile`, `exp_segsum_grad`, `circular_pad_grad`
- 内核和 API 完整，只需图模式集成

**类别 3 - 缺 op_api + op_graph（14 个）**
- 内核完整，需要双重集成
- 适合有 API 和图模式经验的开发者

### 🥉 低优先级（高难度 + 高价值）
**类别 1 - 完全缺失内核（54 个）**
- 需要从零实现 Ascend C 内核
- 适合有 NPU 编程经验的专家
- 高影响力贡献

**推荐起点**（相对简单）:
- `tan`, `asin`, `acosh` - 三角函数（可参考 `sin`, `cos`）
- `erf`, `erfc` - 误差函数
- `bitwise_not`, `bitwise_xor` - 位运算

### 📝 文档贡献
**类别 6 - 未记录算子（37 个）**
- 补充 `op_list.md` 文档
- 验证实现状态
- 添加使用示例

---

## 🔗 相关资源

- **贡献指南**: [CONTRIBUTING.md](./CONTRIBUTING.md)
- **算子列表**: [docs/zh/op_list.md](./docs/zh/op_list.md)
- **快速入门**: [QUICKSTART.md](./QUICKSTART.md)
- **开发指南**: [docs/zh/develop/aicore_develop_guide.md](./docs/zh/develop/aicore_develop_guide.md)
- **Issue 提交**: https://gitcode.com/cann/ops-math/issues

---

## 📌 贡献流程

1. **选择算子** - 从上述分类中选择适合自己的算子
2. **创建 Issue** - 在 GitCode 提交 `Requirement|需求建议` Issue
3. **需求评审** - 等待 Committer 评审并分配路径
4. **实现代码** - 按照标准交付件开发
5. **提交 PR** - 关联 Issue，触发 CI 门禁
6. **代码评审** - Committer 检视并反馈
7. **合入代码** - Maintainer 最终审核合入

---

**生成工具**: Claude Code (Sonnet 4.6)
**最后更新**: 2026-03-06
