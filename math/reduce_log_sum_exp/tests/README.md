# ReduceLogSumExp 测试目录

当前目录提供三类验收入口的标准脚本：

- `ut/op_api/`：`op_api` 路径，基于 PyTorch NPU extension 调用 `aclnnReduceLogSumExp`，包含正确性比对和 `msprof` 性能采集。
- `ut/op_host/`：对齐 `ops-math` 的 host 单测目录预留位，后续可下沉 infershape / tiling 粒度用例。
- `st/`：`op_host` 路径，基于 `msopst run` 的图模式/Host 侧 ST 用例。
- `ut/op_kernel/`：`op_kernel` 路径，基于 `msopst ascendc_test` 生成单算子上板测试框架。

推荐使用顺序：

1. 在工程根目录执行 `bash BuildInstall.sh` 完成构建和安装。
2. 执行 `bash runtests.sh smoke` 做脚手架级验证。
3. kernel 完成后：
   - `bash runtests.sh op_api`
   - `bash runtests.sh op_host`
   - `bash runtests.sh profile`
   - `bash runtests.sh op_kernel run`

目录说明：

- `st/reduce_log_sum_exp_msopst.json`：Host ST 用例模板，脚本会自动渲染出绝对路径版 JSON。
- `st/reduce_log_sum_exp_expect.py`：渲染阶段自动生成的 msopst 正确性标杆函数，使用 `numpy.log(sum(exp(x)))` 计算期望值。
- `st/run_msopst_host.sh`：渲染/执行 Host ST 的统一入口。
- `ut/op_api/run.sh`：op_api 侧 wheel 构建、正确性、性能与对比入口。
- `ut/op_kernel/generate_kernel_ut.sh`：生成或执行 kernel 上板测试框架的统一入口。

注意：

- 当前阶段 `op_kernel/reduce_log_sum_exp.cpp` 仍是占位实现，因此运行态正确性是否通过取决于 kernel 是否已补全。
- `msopst ascendc_test` 在部分平台存在官方支持范围限制；本脚本仍保留标准生成入口，便于后续补齐 `op_kernel` 验证材料。
- `st/out/`、`ut/op_kernel/out/`、`ut/op_api/build/`、`ut/op_api/dist/`、`ut/op_api/PROF_*` 都是本地生成物，已通过 `.gitignore` 与源码树隔离。
