# 本地回归脚手架

本目录只服务当前竞赛环境下的独立构建和回归，不计划直接随最终 PR 一起迁入 `SampleCode/ops-math`。

当前内容包括：

- `common/`：共享 case、golden、图模式和性能对比工具。
- `extension/`：PyTorch NPU eager 包装层。
- `test_op.py`：eager 正确性与动态泛化回归。
- `test_graph.py`：图模式 custom / builtin 对照回归。
- `profile_suite.py`：custom eager / custom graph / builtin graph 性能对比。
- `setup.py`：本地测试 wheel 构建入口。
- `logs/`、`PROF_case*`：本地测试产物。

常用命令：

```bash
cd /workspace/ReduceStdWithMean
bash BuildInstall.sh
bash runtests.sh
python3 tests/local/test_op.py all
python3 tests/local/test_graph.py all
python3 tests/local/profile_suite.py profile
```
