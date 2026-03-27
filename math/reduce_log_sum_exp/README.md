# ReduceLogSumExp 工程说明

这是 `ReduceLogSumExp` 的 Ascend C 工程，当前目录已经按 `SampleCode/ops-math/math/reduce_log_sum_exp` 的职责划分做了第一轮对齐，保留独立构建脚手架的同时，将算子源码、图描述和测试入口重新归位。

当前主要目录如下：

- `docs/`：文档和任务说明。
- `examples/`：对齐 `ops-math` 的示例目录，后续承载最小 `aclnn` 调用样例。
- `op_api/`：对齐 `ops-math` 的接口封装目录，后续承载正式 `aclnn` 接口源码。
- `op_graph/`：算子图描述与元数据。
- `framework/`：框架侧适配代码。
- `op_host/`：tiling / host 侧实现。
- `op_kernel/`：Ascend C kernel 实现。
- `tests/`：统一测试目录，其中 `tests/ut/op_api`、`tests/ut/op_host`、`tests/ut/op_kernel`、`tests/st` 分别对应接口验证、host 单测预留、kernel 单测和脚本驱动 ST。
- `BuildInstall.sh`、`runtests.sh`：当前独立工程保留的统一构建与回归入口。

其中 `build_out/`、`install_out/`、`tests/st/out/`、`tests/ut/op_kernel/out/` 以及 `tests/ut/op_api` 下的 wheel / so / PROF 目录都属于本地生成物，不属于最终提交到 `SampleCode/ops-math` 的源码结构。

当前已完成：

- 基于 `msopgen` 的 910B 工程实例化。
- 与内置 TBE 对齐的原型 `json`。
- `tests/ut/op_api`：正确性比对、压力 case、`msprof` 解析。
- `op_host` / `op_kernel`：标准化脚本入口。
- 根目录统一构建脚本 `BuildInstall.sh` 与测试脚本 `runtests.sh`。

常用命令：

```bash
bash BuildInstall.sh
bash runtests.sh smoke
bash runtests.sh op_api
bash runtests.sh profile
bash runtests.sh op_host run
bash runtests.sh op_kernel generate
```

当前工程已进入实装阶段，`op_kernel/reduce_log_sum_exp.cpp` 包含泛化兜底路径以及针对全维规约、末轴连续规约的性能路径，后续可继续基于本地 PROF 做专项调优。
