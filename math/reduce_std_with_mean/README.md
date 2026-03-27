# ReduceStdWithMean
## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Ascend 910B3</term> 本机实测环境 | √ |
| 其他产品 | × |

## 功能说明

- 接口功能：在给定 `dim` 上计算输入 `x` 的标准差或倒标准差，均值 `mean` 由上层预先计算并扩展到与 `x` 同 shape 后传入。
- 当前工程对外导出两段式自定义接口：
  - `aclnnReduceStdWithMeanCustomGetWorkspaceSize`
  - `aclnnReduceStdWithMeanCustom`
- 计算公式：

$$
\mathrm{diff}=x-mean
$$

$$
\mathrm{var\_sum}=\sum_{\text{dim}} (\mathrm{diff}^2)
$$

$$
\mathrm{denom}=
\begin{cases}
\max(\mathrm{reduceElems}-\mathrm{correction},1), & unbiased=true \\
\mathrm{reduceElems}, & unbiased=false
\end{cases}
$$

$$
\mathrm{variance}=\frac{\mathrm{var\_sum}}{\mathrm{denom}}
$$

$$
y=
\begin{cases}
\sqrt{\mathrm{variance}}, & invert=false \\
\mathrm{rsqrt}(\mathrm{variance}+\epsilon), & invert=true
\end{cases}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入张量 | 原始输入。 | `float16`、`float32`、`bfloat16` | `ND`、`NCHW`、`NHWC` |
| `mean` | 输入张量 | 与 `x` 同 shape 的均值张量。 | `float16`、`float32`、`bfloat16` | `ND`、`NCHW`、`NHWC` |
| `dim` | 输入属性 | 归约维度，支持空列表、负维、重复维。重复维会规范化去重。 | `list[int]` | - |
| `unbiased` | 输入属性 | 是否启用修正分母。 | `bool` | - |
| `keepdim` | 输入属性 | 是否保留归约维。 | `bool` | - |
| `invert` | 输入属性 | `false` 输出标准差，`true` 输出倒标准差。 | `bool` | - |
| `epsilon` | 输入属性 | 倒标准差路径的数值稳定项。 | `float` | - |
| `correction` | 输入属性 | 修正值，`unbiased=true` 时参与分母计算。 | `int64` | - |
| `y` | 输出张量 | 标准差或倒标准差结果。 | `float16`、`float32`、`bfloat16` | `ND`、`NCHW`、`NHWC` |

## 约束说明

- 当前版本仅支持 `mean` 与 `x` 同 shape，不支持广播。
- 当前版本仅支持 `float16 / float32 / bfloat16`，不支持 `int64 / double`。
- 当前版本仅验证了连续 Tensor 场景，不承诺非连续 Tensor。
- `dim=[]` 语义等价于“对所有维度做 reduce”。
- `dim` 支持负维，重复维会在 host 侧规范化去重排序。
- 当前实现仅在 `ascend910b` 配置上完成构建和验证。
- rank 上限由 tiling 数据结构约束为 `16`。

## 工程目录

- `CMakeLists.txt`：面向 `ops-math` 的根级 CMake 入口。
- `op_host/`：host 侧原型注册、shape 推导、tiling 计算。
- `op_graph/`：图模式原型声明与图模式数据类型推导。
- `op_kernel/`：Ascend C kernel 实现。
- `docs/`：接口文档、设计文档、测试用例文档、自验证报告、验收交付清单。
- `tests/ut/`：按 `op_api / op_host / op_kernel` 分层的 UT。
- `tests/st/`：预留给后续 `ops-math` ST JSON 驱动。
- `tests/local/`：当前竞赛环境下的 Python 回归脚手架与日志/PROF 产物。
- `build_backend/spec/ReduceStdWithMean.json`：本地 `msopgen` 原型定义。
- `build_backend/Project_v2/`：本地兼容构建后端。

## 调用与测试说明

| 调用方式 | 入口 | 说明 |
| :--- | :--- | :--- |
| eager `aclnn` 正确性 | `tests/local/test_op.py` | 28 个静态 case + 24 个动态 case，覆盖 `pybind + torch_ops` 双路径。 |
| 图模式正确性 | `tests/local/test_graph.py` | 8 个代表性 case，对照 custom graph 与 builtin graph。 |
| 性能对比 | `tests/local/profile_suite.py` | 12 个代表性性能 case，对比 custom eager / custom graph / builtin graph。 |
| 一键回归 | `runtests.sh` | 串联 wheel 构建、正确性、图模式、UT、性能对比和 `msprof`。 |

## 常用命令

```bash
cd /workspace/ReduceStdWithMean
bash BuildInstall.sh
FORCE_REGEN=1 bash BuildInstall.sh
bash runtests.sh
PROFILE_CASES="1 3 4 10 12 13 16 19 20 21 23 24" bash runtests.sh
MSPROF_CASES="1 3 4 10 12 13 16 19 20 21 23 24" bash runtests.sh
PROFILE_COMPARE_ITERS=20 python3 tests/local/profile_suite.py profile
REDUCE_STD_WITH_MEAN_FORCE_MAX_CORE=1 PROFILE_COMPARE_ITERS=20 python3 tests/local/profile_suite.py "1 3"
CALL_MODE=torch_ops python3 tests/local/test_op.py all
python3 tests/local/test_graph.py all
python3 -m unittest discover -s tests/ut -p 'test_*.py' -v
```

## 验收材料

- 接口文档：[docs/aclnnReduceStdWithMeanCustom.md](docs/aclnnReduceStdWithMeanCustom.md)
- 算子设计文档：[docs/算子设计文档.md](docs/算子设计文档.md)
- 测试用例文档：[docs/测试用例文档.md](docs/测试用例文档.md)
- 测试自验证报告：[docs/测试自验证报告.md](docs/测试自验证报告.md)
- 验收交付清单：[docs/验收交付清单.md](docs/验收交付清单.md)
