# tests

本目录保留 `ReduceAll` 面向 `ops-math` 提交面的测试文件。

当前提交面中的测试内容包括：

- `tests/ut/op_api/test_aclnn_all.cpp`
  覆盖 `aclnnAll` 对外接口的基础行为、高 rank 输入以及重复轴等非法输入拦截。
- `tests/st/aclnnAll/all_aclnnAll.json`
  保留 `aclnnAll` 的标准 ST JSON 样例集合，并补充 `8` 维边界与零维输入场景。

说明：

- 比赛阶段独立工程中的 `test_op.py`、`test_graph.py`、`test_op_api.py`、`profile_suite.py` 继续承担更完整的本地正确性、图模式与性能验证。
- 当前 `ops-math` 提交面只保留必须的 `ut/st` 文件，不把本地 PyTorch 扩展和 profiling 工程整体带入子目录。
