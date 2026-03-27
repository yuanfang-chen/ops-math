# ReduceAll 算子设计文档

## 1. 设计目标

`ReduceAll` 的目标是在昇腾 NPU 上提供与内置语义一致的 Ascend C 实现，并将比赛阶段的独立工程整理为可向 `SampleCode/ops-math/math/reduce_all` 提交的目录形态。

当前整理后的提交面重点包括：

- 算子定义、InferShape、tiling 与 kernel 路径清晰拆分。
- `aclnnAll` 对外接口可用。
- `ut/st` 提交面测试可保留。
- 文档、目录结构与当前真实实现范围一致。

## 2. 当前实现范围

当前提交面的实现范围如下：

- `self`：`bool`
- `dim`：`int32/int64`
- `out`：`bool`
- `format`：`ND`
- `keepdim`：`bool`

当前约束：

- 最大 rank 为 `25`。
- 支持负轴与重复轴，host 侧会先做归一化、去重和排序。
- `dim=[]` 时走 copy path。
- 连续归约场景优先使用 fast path，非连续或运行时轴场景回退到 generic path。

## 3. 参考实现与语义分析

内置 `ReduceAll` 的参考主要来自以下几类资料：

- `dynamic/reduce_all.py`
- `ascendc/reduce_all/reduce_all.cpp`
- `reduce_ops.h`
- `aic-ascend910b-ops-info-legacy.json`

从内置实现可以归纳出两点：

1. 数学语义是逻辑与归约。
2. 工程实现会先规范化 `dim`，再根据 shape、axes 与连续性决定不同执行路径。

## 4. Host 侧设计

当前 host 侧提交面拆分为三个文件：

- `op_host/reduce_all_def.cpp`
- `op_host/reduce_all_infershape.cpp`
- `op_host/arch35/reduce_all_tiling_arch35.cpp`

其中核心设计点如下。

### 4.1 元信息构建

host 侧统一构建 `ReduceAllMeta`，描述：

- `rank / dims / strides`
- 归约轴集合
- `outer / reduce_numel / inner`
- 输出元素数
- 运行路径 `path_id`
- 多核 `block_dim`
- fast path 与运行时轴 fallback 所需 tile 参数

### 4.2 路径划分

当前按以下路径执行：

1. `copy`
   `dim=[]` 时不做归约，直接搬运。

2. `contiguous_tail`
   归约轴连续且 `inner == 1`，优先面向尾轴热路径优化。

3. `contiguous_generic`
   归约轴连续但 `inner != 1`，按二维批量切分执行。

4. `generic`
   非连续归约或运行时轴场景，优先保证泛化正确性。

### 4.3 tiling 策略

tiling 的关键策略包括：

- 基于 UB 容量选择 `tile_major / tile_minor / tmp_size`。
- 基于输出工作量和 cache line 粒度选择 `block_dim`。
- 针对运行时轴 fallback 单独准备 `runtime_tail_tile` 与 `runtime_generic_tile`。

## 5. Kernel 侧设计

kernel 侧入口和核心辅助文件包括：

- `op_kernel/reduce_all_apt.cpp`
- `op_kernel/reduce_all_tiling_data.h`
- `op_kernel/arch35/reduce_all_tiling_key.h`
- `op_kernel/arch35/reduce_all_dag.h`

比赛阶段独立工程中的 kernel 热路径设计可以概括为：

- copy path 直接搬运输入。
- contiguous 路径优先使用向量化逻辑与与成块 `DataCopy`。
- generic 路径以泛化正确性为优先目标。
- 小 shape、空归约和运行时轴场景尽量压低固定开销。

## 6. API 与工具链兼容

提交面对外提供：

- `l0op::ReduceAll`
- `aclnnAllGetWorkspaceSize`
- `aclnnAll`

比赛阶段独立工程中还存在针对 CANN 8.5.1 自动生成问题的本地后处理脚本，用于修正 `IndexNumberType + ValueDepend` 相关生成物。提交到 `ops-math` 时，核心目标是保留算子实现和提交面结构，不把本地比赛脚本直接带入算子子目录。

## 7. 测试与性能结论

本地独立工程已完成以下验证：

- 本地独立工程构建安装成功。
- 本地端到端验证成功。
- 图模式固定样例 `7` 组通过。
- 固定 correctness、随机 correctness、非法输入拦截均通过。

性能方面，最近一轮自验证对可比基线样本得到的摘要为：

- `custom/TBE` 平均比值：`0.647`
- `custom/TBE` `p90`：`0.914`
- `custom/TBE` 最差：`0.933`

这些结果说明：在当前可比样本上，`ReduceAll` 已达到可提交的性能状态，后续重点转为提交面整理而非基础可用性修复。

## 8. 提交面目录说明

当前提交面采用 `ops-math` 目录形态：

- `README.md`
- `docs/`
- `examples/`
- `op_api/`
- `op_graph/`
- `op_host/`
- `op_kernel/`
- `tests/`

其中：

- `docs/reduce_all_design` 分支只保留设计文档，便于先提交设计说明。
- `stack/reduce_all-code` 分支保留完整代码、样例和测试，用于后续代码 PR。

## 9. 当前结论

`ReduceAll` 当前已经具备：

- 正确的算子语义实现
- 完整的 host/kernel 路径设计
- 可用的 `aclnn` 对外接口
- 可复现的本地正确性与性能验证结果
- 向 `ops-math` 提交所需的目录与文档基础

后续工作以提交面收口和分支整理为主，不再是基础功能补齐。
