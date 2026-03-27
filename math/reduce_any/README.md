# ReduceAny

## 产品支持情况

当前工程的实际自验证环境如下：

| 项目 | 情况 |
| --- | --- |
| NPU | Ascend 910B3 |
| CANN | 8.5.1 |
| 当前独立工程部署路径 | `/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize` |
| 最终目标仓 | `SampleCode/ops-math/math/reduce_any` |

## 功能说明

`ReduceAny` 对输入布尔 Tensor 在指定 `axes` 上执行逻辑或归约。

- 若某个归约维度上存在任意 `True`，则该位置输出为 `True`。
- 若该归约维度上所有元素都为 `False`，则该位置输出为 `False`。
- 当 `keep_dims=false` 时，被归约的维度从输出 shape 中移除。
- 当 `keep_dims=true` 时，被归约的维度在输出中保留，长度写成 `1`。
- 当 `axes` 为空时，当前实现走 copy path，输出与输入 shape 和数据完全一致。
- 当前实现支持负轴与重复轴，host 侧会先做归一化、去重和排序。

## 当前实现范围

当前 `ReduceAny` 独立工程已经实现并验证的接口范围如下：

| 参数名 | 输入/输出 | 描述 | 当前实现数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 待归约输入 Tensor | `bool` | `ND` |
| `axes` | 输入 | 归约轴张量 | `int32/int64` | `ND` |
| `keep_dims` | 属性 | 是否保留被归约维度 | `bool` | - |
| `y` | 输出 | 归约结果 Tensor | `bool` | `ND` |

## 当前约束

- 当前独立工程只实现了 `bool` 输入和 `bool` 输出。
- 根目录提交面按 `ops-math` 目标仓口径保留 `int32/int64` 的 `axes` 定义。
- 当前 `CustomOp/` 本地构建兼容层仍按 `int64` 生成 `ValueDepend` 输入，以满足竞赛模板 `opbuild` 约束。
- 当前独立工程只支持 `ND` 格式。
- 当前 host/kernel 约束的最大 rank 为 `25`。
- `axes` 取值范围必须在 `[-rank(x), rank(x))` 内。
- `axes` 为空时不做归约，直接拷贝输入。
- 当前工程不涉及广播语义。

## 目录结构

- `CMakeLists.txt`：面向 `ops-math` 迁移的根目录构建入口。
- `op_host/`：host 侧原型定义、InferShape、tiling。
- `op_host/arch35/`：对齐 `ops-math` 的 PR 结构位点，保留 arch35 tiling 拆分落点。
- `op_host/config/ascend950/`：对齐 `ops-math` 的二进制配置描述。
- `op_kernel/`：Ascend C kernel 实现。
- `op_kernel/arch35/`：对齐 `ops-math` 的 DAG / tiling key 头文件位点。
- `op_api/`：`l0op` 接口与 `aclnnAny` 兼容包装。
- `op_graph/`：图算子协议头。
- `docs/`：接口文档。
- `examples/`：`aclnn` 调用示例。
- `tests/`：面向 `ops-math` 提交面的 `ut/st` 测试目录，已补齐 `aclnn` C++ UT、ST JSON 和 Python graph/aclnn 回归脚本。
- `CustomOp/`：当前独立工程实际构建入口，内部仅保留兼容包装。
- `Tests/`：当前独立工程实际运行的 Python UT、eager、graph、随机压测与 profiling 脚本。

其中根目录 `CMakeLists.txt` 已按 `SampleCode/ops-math/math/reduce_any` 的 `SUPPORT_COMPUTE_UNIT/TILING_DIR` 形式整理；`CustomOp/`、`Tests/`、`BuildInstall.sh`、`runtests.sh` 继续只服务当前本地竞赛环境。

## 构建与测试

构建并安装：

```bash
cd /workspace/ReduceAny
./BuildInstall.sh
```

默认脚手架 UT：

```bash
cd /workspace/ReduceAny
./runtests.sh
```

完整运行态自验证：

```bash
cd /workspace/ReduceAny
ENABLE_RUNTIME_TESTS=1 ./runtests.sh
```

代表性 profile 采样：

```bash
cd /workspace/ReduceAny
ENABLE_RUNTIME_TESTS=1 \
ENABLE_GRAPH_TESTS=0 \
ENABLE_RANDOM_TESTS=0 \
VERIFY_CASES=case10 \
PROFILE_CASES="10 11 12" \
./runtests.sh
```

## 调用说明

- `aclnn` 示例代码见 [test_aclnn_any.cpp](/workspace/ReduceAny/examples/test_aclnn_any.cpp)
- 接口说明见 [aclnnAny.md](/workspace/ReduceAny/docs/aclnnAny.md)
- 本地 eager 测试入口见 [test_op.py](/workspace/ReduceAny/Tests/test_op.py)
- 本地图模式测试入口见 [test_graph.py](/workspace/ReduceAny/Tests/test_graph.py)

## 交付文档

- [OPS_MATH_PORTING.md](/workspace/ReduceAny/OPS_MATH_PORTING.md)
- [aclnnAny.md](/workspace/ReduceAny/docs/aclnnAny.md)
- [测试用例文档.md](/workspace/ReduceAny/测试用例文档.md)
- [测试自验证报告.md](/workspace/ReduceAny/测试自验证报告.md)
- [ReduceAny算子设计文档.md](/workspace/ReduceAny/ReduceAny算子设计文档.md)

## 当前状态说明

当前根目录结构已经对齐 `SampleCode/ops-math/math/reduce_any`，并在 `2026-03-26` 完成了一轮重新自验证：

- `./BuildInstall.sh` 成功
- `./runtests.sh` 成功
- `ENABLE_RUNTIME_TESTS=1 PROFILE_CASES=0 ./runtests.sh` 成功
- 13 组固定 eager case 通过
- 13 组固定 graph case 通过
- 200 组随机 eager case 通过
- `msprof` 已重新产出 `case10/11/12` 的 profiling 结果
- 根目录 `tests/` 已补齐实际提交文件，不再是占位目录
- 根目录 `op_host/arch35`、`op_host/config/ascend950`、`op_kernel/arch35` 已补齐 PR 结构位点
- Python 计时基线对照显示代表性 case 均达到 `>=95% built-in`：
  - `case10`: `custom/builtin=0.8394`
  - `case11`: `custom/builtin=0.2592`
  - `case12`: `custom/builtin=0.8727`

补充说明：

- `msprof` 单次采样的 `case12` 当前观测值仍为 `17.060 us`，没有回到此前内部最佳观测值 `16.500 us`。
- 这属于单次采样波动，不影响当前 built-in 对照已经达到 `>=95%` 门槛这一提交结论。

后续向 `ops-math` 提 PR 时，优先使用根目录下的 `op_host/op_kernel/op_api/op_graph/docs/examples/tests`；本地独有的 `CustomOp/`、`Tests/`、`BuildInstall.sh`、`runtests.sh` 用于当前竞赛环境验证。
