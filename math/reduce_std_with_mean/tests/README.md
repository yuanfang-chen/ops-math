# ReduceStdWithMean Tests

本目录用于向 `SampleCode/ops-math/math/reduce_std_with_mean/tests` 结构对齐，同时保留当前竞赛环境下必需的本地 Python 回归链路。

测试设计要点：

- `mean` 由测试侧先按 `dim` 计算后扩展为与 `x` 同 shape，和当前算子支持范围保持一致。
- 正确性统一按 `float32` 中间精度计算 golden，再回写到输入 dtype：
  - `float32`: `atol=rtol=1e-4`
  - `float16/bfloat16`: `atol=rtol=1e-3`
- eager 与 graph 统一使用同一套 case，避免出现“接口正确、图模式错误”或“性能 case 与正确性 case 脱节”的问题。

目录说明：

- `ut/op_api/`：`ops-math` 风格的 op_api UT 分层，当前承载 Python 自验证。
- `ut/op_host/`：`ops-math` 风格的 op_host UT 分层，当前承载 Python 自验证。
- `ut/op_kernel/`：`ops-math` 风格的 op_kernel UT 分层，当前承载 Python 自验证。
- `ut/test_op_utils.py`：验证维度规范化、动态样例生成和测试矩阵配置。
- `st/`：预留给后续 `ops-math` ST JSON 驱动。
- `local/common/reduce_std_with_mean_test_utils.py`：共享 case、golden、graph converter、性能对比工具。
- `local/extension/custom_op.cpp`：PyTorch NPU eager 包装层，真实对接 `aclnnReduceStdWithMeanCustom`。
- `local/test_op.py`：eager 正确性与动态泛化回归。
- `local/test_graph.py`：8 个代表性 case 的 custom graph / builtin graph 对比。
- `local/profile_suite.py`：12 个代表性性能 case 的 custom eager / custom graph / builtin graph 性能对标，输出对比表。

常用命令：

```bash
bash BuildInstall.sh
bash runtests.sh
python3 tests/local/test_op.py all
python3 tests/local/test_graph.py all
python3 tests/local/profile_suite.py profile
python3 -m unittest discover -s tests/ut -p 'test_*.py' -v
PROFILE_CASES="1 3 4 10 12 13 16 19 20 21 23 24" bash ../runtests.sh
MSPROF_CASES="1 3 4 10 12 13 16 19 20 21 23 24" bash ../runtests.sh
```

`runtests.sh` 执行顺序：

1. 在 `tests/local/` 下构建并安装测试 wheel。
2. 跑 28 个静态 case 和 24 个动态 case 的 eager correctness。
3. 跑 8 个 graph correctness case。
4. 跑 `op_api / op_host / op_kernel / utils` UT。
5. 跑 12 个代表性性能 case 的 custom 与 builtin 图模式性能对比。
6. 跑 12 个代表性性能 case 的 `msprof` 并解析 `op_summary*.csv`。
