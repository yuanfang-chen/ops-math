# op_api 目录说明

当前独立工程的 `op_api` 入口主要通过 `msopgen` 生成并在构建阶段产出到 `build_out/op_api/`、`install_out/op_api/`。

因此本目录当前只承担迁移占位职责，目的是让工程布局向 `SampleCode/ops-math/math/reduce_log_sum_exp` 对齐：

- 最终并入 `ops-math` 时，正式的 `aclnn` 接口封装源码应落在这里。
- 可直接参考目标仓库当前命名：`aclnn_logsumexp.cpp/.h`、`reduce_logsumexp.cpp/.h`。
- 当前用于功能与性能验证的 PyTorch NPU extension 测试入口位于 `tests/ut/op_api/`。

后续迁移时，可优先将以下内容拆分并归并到本目录：

- `build_out/autogen/` 中和 `ReduceLogSumExp` 直接相关的 `aclnn` 接口封装源码。
- 现有独立工程里与 `op_api` 行为验证强相关的示例与接口说明。
