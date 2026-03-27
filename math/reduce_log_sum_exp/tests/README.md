# ReduceLogSumExp 测试目录

当前目录提供三类验收入口的标准脚本：

- `ut/op_api/`：`op_api` 路径，基于 PyTorch NPU extension 调用 `aclnnLogSumExp`，包含正确性比对和 `msprof` 性能采集。
- `ut/op_host/`：对齐 `ops-math` 的 host 单测目录预留位，后续可下沉 infershape / tiling 粒度用例。
- `st/`：`op_host` 路径，基于 `msopst run` 的图模式/Host 侧 ST 用例。
- `ut/op_kernel/`：`op_kernel` 路径，基于 `msopst ascendc_test` 生成单算子上板测试框架。

当前代码分支仍保留本地脚本驱动的验证方式，便于在仓外复现实测；后续并入主仓时，应优先复用仓内统一测试基础设施。

目录说明：

- `st/reduce_log_sum_exp_msopst.json`：Host ST 用例模板，脚本会自动渲染出绝对路径版 JSON。
- `st/reduce_log_sum_exp_expect.py`：渲染阶段自动生成的 msopst 正确性标杆函数，使用 `numpy.log(sum(exp(x)))` 计算期望值。
- `st/run_msopst_host.sh`：渲染/执行 Host ST 的统一入口。
- `ut/op_api/run.sh`：op_api 侧 wheel 构建、正确性、性能与对比入口。
- `ut/op_kernel/generate_kernel_ut.sh`：生成或执行 kernel 上板测试框架的统一入口。

注意：

- 当前阶段 `op_kernel/reduce_log_sum_exp.cpp` 已具备泛化兜底路径以及连续规约热路径。
- `ut/op_api/profile` 与 `compare_tbe` 依赖 `libcust_opapi.so` 被正确装载；若实际解析到系统 `libopapi.so`，性能数据只反映内置 `aclnnLogSumExp` 的复合调用链，不能用于评估自定义算子。
- `msopst ascendc_test` 在部分平台存在官方支持范围限制；本脚本仍保留标准生成入口，便于后续补齐 `op_kernel` 验证材料。
- `st/out/`、`ut/op_kernel/out/`、`ut/op_api/build/`、`ut/op_api/dist/`、`ut/op_api/PROF_*` 都是本地生成物，已通过 `.gitignore` 与源码树隔离。
- `correctness quick/perf/stress/compare/fallback` 五组用例均由 `ut/op_api/test_op.py` 统一管理；新增泛化 case 时应优先补到这里，再同步更新覆盖说明。
