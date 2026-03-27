# op_host 单测说明

当前工程的 host 侧验证主要通过 `tests/st/run_msopst_host.sh` 执行，属于脚本驱动的 ST 用例。

之所以保留这种布局，是为了不打断现有 `msopst run` 回归入口；但从 `ops-math` 的目录职责来看，后续可将更细粒度的 infershape/tiling 级用例逐步下沉到本目录。

目标仓库当前在该目录下放置的是 `test_reduce_log_sum_exp_infershape.cpp`，后续可按相同职责补齐。

当前可参考入口：

- `tests/st/reduce_log_sum_exp_msopst.json`
- `tests/st/reduce_log_sum_exp_expect.py`
- `tests/st/run_msopst_host.sh`
