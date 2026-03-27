# examples 目录说明

当前独立工程以构建脚本和测试脚本为主，还没有单独整理出面向 `aclnn` 的最小调用样例。

后续并入 `SampleCode/ops-math` 时，建议在本目录补齐：

- `aclnnReduceLogSumExp` 的最小 C++ 调用示例，可优先对齐 `test_aclnn_logsumexp.cpp` 这一类命名。
- 动态 shape / 多轴 reduce / keep_dims 典型样例。
- 与 `tests/ut/op_api/` 共享的输入构造方法说明。
