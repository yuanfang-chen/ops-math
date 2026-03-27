# ReduceLogSumExp

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :------: |
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品 | √ |

当前版本已在 Ascend 910B3 本地环境完成功能与性能回归。

## 功能说明

- 算子功能：返回输入 Tensor 在指定维度上的 `log(sum(exp(x)))` 结果。
- 计算公式：

$$
\mathrm{ReduceLogSumExp}(x) = \log\left(\sum \exp(x)\right)
$$

## 参数说明

- `x`：输入 Tensor，当前实现支持 `FLOAT16 / FLOAT / BFLOAT16`。推荐直接传入连续 `ND` 张量；对于非连续视图或非 `ND` 格式输入，`op_api` 路径会先整理为连续 `ND` 临时张量再执行。
- `axes`：规约维度输入，支持 `INT32 / INT64`，支持空轴、负轴和重复轴去重。
- `keep_dims`：是否保留被规约维度。
- `y`：输出 Tensor，数据类型与 `x` 保持一致，shape 需与 `x + axes + keep_dims` 的推导结果完全匹配。

## 约束说明

- 当前实现重点覆盖全维规约、连续规约轴和非连续规约轴泛化场景。
- `op_api` 路径允许非连续 / 非 `ND` 输入，但会引入额外的 `Contiguous + ViewCopy` 开销；性能评估请优先使用连续 `ND` 输入。
- 输入输出语义与内置 `ReduceLogSumExp` 保持一致，不扩展广播语义。
- 当 `keep_dims=false` 且全部维度都被规约时，输出为标量。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| ---- | ---- | ---- |
| `aclnn` 最小调用 | [test_aclnn_logsumexp.cpp](examples/test_aclnn_logsumexp.cpp) | 演示 `aclnnLogSumExp` 两段式接口的最小调用链路。 |
| 图模式原型与推导 | [reduce_log_sum_exp_proto.h](op_graph/reduce_log_sum_exp_proto.h) / [reduce_log_sum_exp_graph_infer.cpp](op_graph/reduce_log_sum_exp_graph_infer.cpp) | 提供图模式 `IR` 原型定义与 dtype 推导注册，供 `msopst`/图模式链路识别 `ReduceLogSumExp`。 |
| Python 正确性与性能验证 | [test_op.py](tests/ut/op_api/test_op.py) | 通过 PyTorch NPU extension 间接调用自定义算子，覆盖正确性和 profiling 场景。 |
| Host infershape 单测 | [test_reduce_log_sum_exp_infershape.cpp](tests/ut/op_host/test_reduce_log_sum_exp_infershape.cpp) | 覆盖负轴、空轴、重复轴去重和 `keep_dims` 推导。 |
| 图模式 ST 验证 | [run_msopst_host.sh](tests/st/run_msopst_host.sh) | 通过 `msopst` 渲染并执行图模式 ST 用例，验证 `op_graph` 与 Host 推导链路。 |

## 实现摘要

- Host 侧在 tiling 阶段完成 `axes` 归一化、`reduced_mask` 构造，以及 `total_numel / output_count / reduce_count / outer_size / inner_size` 的推导。
- Kernel 侧根据规约拓扑分为 `AllReduce`、`ConsecutiveLastAxis`、`ConsecutiveInnerAxis` 和 `Generic` 四条路径；其中 `ConsecutiveInnerAxis` 采用按输出线性区间切核，避免只按 `outer_size` 切分时的核利用率损失。
- 数值主体统一采用稳定公式 `max + log(sum(exp(x - max)))`，兼顾正确性与性能。

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| KaranocaVe | 个人开发者 | ReduceLogSumExp | 2026/03/27 | ReduceLogSumExp 社区实现、设计文档和本地测试链路整理 |
