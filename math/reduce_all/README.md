# ReduceAll

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950 | √ |

## 自验证环境

当前实现的本地自验证环境如下：

| 项目 | 情况 |
| --- | --- |
| 本地 NPU | Ascend 910B3 |
| 本地 CANN | 8.5.1 |
| 目标提交目录 | `SampleCode/ops-math/math/reduce_all` |

## 功能说明

- 算子功能：对布尔输入 Tensor 在指定 `dim` 上执行逻辑与归约。
- 计算语义：仅当归约范围内所有元素都为 `True` 时输出 `True`，否则输出 `False`。
- 当 `keepdim=false` 时，被归约维度从输出 shape 中移除。
- 当 `keepdim=true` 时，被归约维度在输出中保留为 `1`。
- 当 `dim=[]` 时，当前实现走 copy path，输出与输入保持一致。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 当前实现类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `self` | 输入 | 待归约输入 Tensor | `BOOL` | `ND` |
| `dim` | 输入 | 归约轴张量 | `INT32`、`INT64` | `ND` |
| `keepdim` | 属性 | 是否保留归约维度 | `BOOL` | - |
| `out` | 输出 | 归约结果 Tensor | `BOOL` | `ND` |

## 当前约束

- 当前提交面按 `BOOL + ND` 进行实现与验证。
- `dim` 支持 `int32/int64` 和负轴；host 侧会做归一化、越界检查和重复轴检查，重复轴直接报错。
- 当前 host/kernel 的最大 rank 为 `25`。
- 连续归约场景优先走 fast path；非连续或运行时轴场景回退到 generic path。
- 当前不扩展 `ReduceAllD` 等其它变体。

## 目录结构

- `op_host/`：算子定义、InferShape、tiling。
- `op_host/arch35/`：`arch35` 目录下的 tiling 入口。
- `op_kernel/`：Ascend C kernel 入口与 tiling 数据。
- `op_kernel/arch35/`：架构相关 kernel 辅助头文件。
- `op_api/`：`l0op::ReduceAll` 与 `aclnnAll` 接口。
- `op_graph/`：图模式原型声明与图推导注册。
- `docs/`：接口文档与设计文档。
- `examples/`：`aclnn` 调用样例。
- `tests/`：提交面保留的 `ut/st` 测试。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| `aclnn` 调用 | [test_aclnn_all.cpp](examples/test_aclnn_all.cpp) | 通过 [aclnnAll.md](docs/aclnnAll.md) 中的接口调用 `ReduceAll`。 |
| 图模式调用 |  | 当前提交面包含 [reduce_all_proto.h](op_graph/reduce_all_proto.h) 与 [reduce_all_graph_infer.cpp](op_graph/reduce_all_graph_infer.cpp)。 |

## 构建与测试

当前目录作为 `ops-math` 仓中的 `math/reduce_all` 子目录提交，构建与测试由仓库根目录统一驱动。本目录保留 `examples/`、`docs/` 和 `tests/`，用于接口说明、调用样例与提交面回归。

## 当前状态

- 本地独立工程已完成构建、安装和 `RUN_E2E=1` 端到端验证。
- 图模式固定样例 `7` 组已通过。
- 可比性能样本中，`custom/TBE` 比值摘要为：平均 `0.575`、`p90` `0.925`、最差 `0.934`。
- `rank=25` 交错归约 generic-path 定向样本 `fixed15` 在 NPU 上平均耗时 `0.045 ms`。
- 当前重点已经转为 `ops-math` 提交面结构与文档收口。

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| --- | --- | --- | --- | --- |
| KaranocaVe | 个人开发者 | ReduceAll | 2026/03/27 | ReduceAll 提交面整理、验证与文档补充 |
