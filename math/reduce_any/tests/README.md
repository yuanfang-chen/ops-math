# tests

本目录提供面向 `ops-math/math/reduce_any/tests` 的实际提交测试面，不再只是占位目录。

当前目录中的内容分为两类：

- `tests/ut/op_api/test_aclnn_any_all.cpp`
  对齐 `ops-math` 风格的 `aclnnAny` C++ gtest 用例，覆盖空输入、非法 dtype、非法 shape、空 dim、非连续输入等接口场景。
- `tests/st/aclnnAny/all_aclnnAny.json`
  对齐 `ops-math` 风格的 ST JSON，用于描述多个 `aclnnAny` 调用样例。
- `tests/st/aclnnAny/test_aclnn_any_cases.py`
  当前独立工程环境下可直接调用的 `aclnn` Python 回归入口。
- `tests/st/graph/test_reduce_any_graph.py`
  当前独立工程环境下可直接调用的 graph Python 回归入口。

同时，当前竞赛环境下已经长期使用的大写目录 `Tests/` 仍保留为统一验证入口：

- `Tests/test_op.py`
- `Tests/test_graph.py`
- `Tests/test_random.py`
- `Tests/ut/*.py`

建议的本地执行方式：

```bash
cd /workspace/ReduceAny
./runtests.sh
ENABLE_RUNTIME_TESTS=1 PROFILE_CASES=0 ./runtests.sh
python3 tests/st/aclnnAny/test_aclnn_any_cases.py all
python3 tests/st/graph/test_reduce_any_graph.py all
```

配套文档见：

- [测试用例文档.md](/workspace/ReduceAny/测试用例文档.md)
- [测试自验证报告.md](/workspace/ReduceAny/测试自验证报告.md)
