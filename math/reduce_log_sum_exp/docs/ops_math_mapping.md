# ReduceLogSumExp 到 ops-math 的目录映射

当前工程原本是独立样板工程，根目录同时承载了：

- 仓级构建脚本
- 算子源码
- 图描述
- 多种测试脚手架

而 `SampleCode/ops-math/math/reduce_log_sum_exp` 采用的是“仓级基础设施共享、算子目录只放算子相关内容”的组织方式。

因此本工程已做如下第一轮对齐：

| 当前工程目录 | 对齐后的职责 | 对应 ops-math 位置 |
| --- | --- | --- |
| `docs/` | 文档、任务说明 | `math/reduce_log_sum_exp/docs/` |
| `examples/` | 最小调用样例 | `math/reduce_log_sum_exp/examples/` |
| `op_api/` | `aclnn` 接口封装源码落点 | `math/reduce_log_sum_exp/op_api/` |
| `op_graph/` | 图描述与元数据 | `math/reduce_log_sum_exp/op_graph/` |
| `framework/` | 框架侧适配 | `math/reduce_log_sum_exp/framework/` |
| `op_host/` | host/tiling 实现 | `math/reduce_log_sum_exp/op_host/` |
| `op_kernel/` | kernel 实现 | `math/reduce_log_sum_exp/op_kernel/` |
| `tests/ut/op_api/` | op_api 侧验证 | `math/reduce_log_sum_exp/tests/ut/op_api/` |
| `tests/ut/op_host/` | host 单测预留目录 | `math/reduce_log_sum_exp/tests/ut/op_host/` |
| `tests/ut/op_kernel/` | kernel 侧验证 | `math/reduce_log_sum_exp/tests/ut/op_kernel/` |
| `tests/st/` | 当前脚本驱动 ST | `math/reduce_log_sum_exp/tests/st/` |

当前仍保留在根目录、尚未完全并入 `ops-math` 习惯的部分：

- `BuildInstall.sh`
- `build.sh`
- `runtests.sh`
- `cmake/`
- `scripts/`

这些内容在独立工程下仍然需要存在，用于保证当前可构建、可测试；但最终 PR 进 `ops-math` 时，原则上应尽量复用目标仓库的公共基础设施，而不是整包带入。

另外，以下目录或文件属于当前独立工程的本地生成物，只用于本地构建、回归和性能分析，不应作为结构对齐结果的一部分进入最终 PR：

- `build_out/`
- `install_out/`
- `tests/st/out/`
- `tests/st/reduce_log_sum_exp_expect.py`
- `tests/ut/op_kernel/out/`
- `tests/ut/op_api/build/`
- `tests/ut/op_api/dist/`
- `tests/ut/op_api/custom_ops_lib*.so`
- `tests/ut/op_api/PROF_*/`
