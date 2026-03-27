# ReduceAll 算子设计文档

## 1. 设计目标

`ReduceAll` 的目标是在昇腾 NPU 上提供与内置语义一致的 Ascend C 实现，并整理为可向 `SampleCode/ops-math/math/reduce_all` 提交的目录形态。

本轮设计文档重点不再只是说明“目录里有什么”，而是要说明清楚：

- TBE 参考实现到底做了什么
- 当前 Ascend C 方案怎样把语义落地
- Host / Kernel 如何分工
- 连续热路径与泛化 fallback 如何兼顾

## 2. 当前实现范围

### 2.1 输入输出与属性

- `self`：`bool`
- `dim`：`int32/int64`
- `keepdim`：`bool`
- `out`：`bool`
- `format`：`ND`

### 2.2 当前真实约束

- 最大 `rank` 为 `25`
- 支持负轴
- 支持空轴 `dim=[]`
- 重复轴在 host 侧直接报错
- 连续归约优先走 fast path
- 非连续轴或运行时轴场景回退到 generic path

## 3. TBE 参考实现拆解

### 3.1 数学语义

`ReduceAll` 的数学语义是逻辑与归约：

- 只要归约范围内存在任意一个 `False/0`，输出就是 `False`
- 只有所有参与归约的元素都为 `True/1`，输出才为 `True`

### 3.2 TBE 实现思路

从内置参考资料可以将 TBE 路径抽象为：

1. 读取并规范化 `dim`
2. 将 `bool/int8` 输入转换到可参与数值 reduce 的 dtype
3. 对输入执行 `abs`
4. 沿目标轴执行 `reduce_min`
5. 将结果 cast 回输出 dtype

它的工程表达虽然不是显式逻辑与，但语义等价：

- `False -> 0`
- `True -> 1`
- `reduce_min` 会把任意一个 `0` 保留下来

### 3.3 TBE 详细计算流程图

```dot
digraph reduce_all_tbe_flow {
    rankdir=LR;
    graph [fontname="Helvetica"];
    node [shape=box, style="rounded", fontname="Helvetica"];
    dim_empty [shape=diamond, label="dim 是否为空"];
    input [label="输入 self / dim / keepdim"];
    copy_semantics [label="按全维或 copy 语义处理 dim"];
    read_dim [label="读取 dim Tensor"];
    normalize_axis [label="负轴归一化"];
    check_axis [label="轴范围检查"];
    build_axes [label="生成规范化 reduce 轴集合"];
    map_dtype [label="将输入映射为 TBE reduce 可处理的数值类型"];
    cast_dtype [label="bool / int8 -> float16"];
    abs_value [label="执行 abs"];
    reduce_args [label="按 keepdim 组装 reduce_min 参数"];
    reduce_min [label="沿 dim 执行 reduce_min"];
    cast_back [label="cast 回输出 dtype"];
    output [label="输出 out"];

    input -> dim_empty;
    dim_empty -> copy_semantics [label="是"];
    dim_empty -> read_dim [label="否"];
    read_dim -> normalize_axis -> check_axis -> build_axes -> map_dtype;
    copy_semantics -> map_dtype;
    map_dtype -> cast_dtype -> abs_value -> reduce_args -> reduce_min -> cast_back -> output;
}
```

### 3.4 TBE 与当前 Ascend C 的差异

- TBE 通过“类型转换 + `abs` + `reduce_min`”表达逻辑与。
- 当前 Ascend C 直接保持布尔 0/1 语义，在连续热路径上使用 `ReduceAll + And` 执行归约。
- TBE 调度成熟，Ascend C 方案则更容易针对连续场景手工优化搬运和 tile。

## 4. Host 侧设计

当前 Host 侧主要由以下文件组成：

- `op_host/reduce_all_def.cpp`
- `op_host/reduce_all_infershape.cpp`
- `op_host/arch35/reduce_all_tiling_arch35.cpp`

比赛阶段主工程中的 Host 逻辑，可以抽象为一个统一的 `ReduceAllMeta` 构建过程。

### 4.1 `ReduceAllMeta` 的职责

`ReduceAllMeta` 负责统一描述：

- `rank / dims / strides`
- 规范化后的 `axes`
- `reduce_mask`
- `output_numel`
- `reduce_numel`
- `outer / inner`
- `path_id`
- `block_dim`
- 线性 tile 和 fast path tile

这样做的价值在于，把：

- 轴合法性校验
- 输出 shape 推导
- 路径分类
- tile 搜索
- kernel 初始化参数

全部收敛到一个中间表示。

### 4.2 路径分类

当前实现按四条路径执行：

1. `copy`
   - `dim=[]`
   - 不做归约，直接搬运

2. `contiguous_tail`
   - 归约轴连续
   - 且 `inner == 1`
   - 这是主要热路径

3. `contiguous_generic`
   - 归约轴连续
   - 但 `inner != 1`
   - 仍可改写成二维批量归约

4. `generic`
   - 非连续轴
   - 或运行时轴场景
   - 优先保证泛化正确性

### 4.3 Host 路径选择流程图

```dot
digraph reduce_all_host_flow {
    rankdir=LR;
    graph [fontname="Helvetica"];
    node [shape=box, style="rounded", fontname="Helvetica"];
    dim_known [shape=diamond, label="dim 值在 host 是否可直接获取"];
    dim_empty [shape=diamond, label="dim 是否为空"];
    dim_contiguous [shape=diamond, label="dim 是否连续"];
    inner_is_one [shape=diamond, label="inner == 1"];
    input [label="读取输入 shape / dim / keepdim"];
    build_meta [label="构建 ReduceAllMeta"];
    runtime_axes [label="进入运行时 axes fallback 元信息"];
    normalize_dim [label="规范化 dim"];
    copy_path [label="path = copy"];
    calc_ranges [label="计算 output_numel / reduce_numel / outer / inner"];
    generic_path [label="path = generic"];
    tail_path [label="path = contiguous_tail"];
    generic_contiguous_path [label="path = contiguous_generic"];
    runtime_tile [label="搜索运行时路径 tile"];
    linear_tile [label="选择 block_dim / linear_tile"];
    tail_tile [label="搜索 tail fast path tile"];
    generic_tile [label="搜索 generic contiguous tile"];
    fill_tiling [label="填充 ReduceAllTilingData"];
    write_tiling [label="写入 raw tiling buffer"];

    input -> build_meta -> dim_known;
    dim_known -> runtime_axes [label="否"];
    dim_known -> normalize_dim [label="是"];
    normalize_dim -> dim_empty;
    dim_empty -> copy_path [label="是"];
    dim_empty -> calc_ranges [label="否"];
    calc_ranges -> dim_contiguous;
    dim_contiguous -> generic_path [label="否"];
    dim_contiguous -> inner_is_one [label="是"];
    inner_is_one -> tail_path [label="是"];
    inner_is_one -> generic_contiguous_path [label="否"];
    runtime_axes -> runtime_tile -> linear_tile;
    copy_path -> linear_tile;
    generic_path -> linear_tile;
    tail_path -> tail_tile -> linear_tile;
    generic_contiguous_path -> generic_tile -> linear_tile;
    linear_tile -> fill_tiling -> write_tiling;
}
```

### 4.4 Tiling 策略

当前 tiling 搜索分为几类：

- `SelectLinearTile`
  - 面向 `copy` 和 `generic`
  - 控制单次线性处理长度

- `SelectTailTile`
  - 面向 `contiguous_tail`
  - 搜索 `rows_tile / reduce_tile / tmp_size`

- `SelectGenericTile`
  - 面向 `contiguous_generic`
  - 搜索 `inner_tile / reduce_tile / tmp_size`

- `SelectRuntimeTailTile / SelectRuntimeGenericTile`
  - 针对运行时轴场景预留保守 tile

多核切分按输出 `64B cache line` 进行，优先保证不同 core 不会写同一条输出 cache line。

## 5. Kernel 侧设计

Kernel 主体位于：

- `op_kernel/reduce_all_apt.cpp`
- `op_kernel/arch35/reduce_all_dag.h`
- `op_kernel/arch35/reduce_all_tiling_key.h`

比赛主工程中的 Ascend C kernel 方案可以抽象为以下层次。

### 5.1 Kernel 初始化阶段

Kernel 初始化依次完成：

1. 读取 tiling data
2. 恢复 `path_id / rank / tile / runtime_axes`
3. 重建本地 `dims / strides`
4. 如为运行时轴场景，则从 GM 读取 `axes`
5. 构建规约计划
6. 按路径修正 tile
7. 初始化 `x_gm / y_gm`
8. 计算当前 core 的 `work_begin / work_end`
9. 初始化 UB buffer

### 5.2 Ascend C 详细计算流程图

```dot
digraph reduce_all_ascendc_flow {
    rankdir=LR;
    graph [fontname="Helvetica"];
    node [shape=box, style="rounded", fontname="Helvetica"];
    runtime_axes [shape=diamond, label="是否为运行时 axes"];
    path_switch [shape=diamond, label="path_id"];
    start [label="Kernel 启动"];
    load_tiling [label="读取 tiling_data"];
    restore_meta [label="恢复 path_id / rank / tile / runtime_axes 信息"];
    read_axes [label="从 GM 读取 axes"];
    normalize_axes [label="负轴归一化 / 越界检查 / 去重检查"];
    use_mask [label="直接使用 host 编码的 reduce_mask"];
    build_plan [label="BuildReductionPlan"];
    calc_meta [label="计算 output_numel / reduce_numel / outer / inner"];
    calc_work [label="按 blockDim 和 cache line 计算本 core 工作区间"];
    process_copy [label="ProcessCopy"];
    copy_in [label="GM -> UB 搬运"];
    copy_out [label="UB -> GM 回写"];
    process_tail [label="ProcessContiguousTail"];
    tail_tile [label="按 rows_tile / reduce_tile 分块"];
    tail_copy [label="GM -> UB 带 padding 搬运"];
    tail_reduce [label="ReduceAll AR 归约"];
    tail_and [label="partial 与 accum 做向量 And 累积"];
    tail_out [label="输出写回"];
    process_generic_contiguous [label="ProcessContiguousGeneric"];
    generic_tile [label="按 inner_tile / reduce_tile 分块"];
    generic_copy [label="GM -> UB 带 padding 搬运"];
    generic_reduce [label="ReduceAll RA 归约"];
    generic_and [label="向量 And 累积"];
    generic_out [label="输出写回"];
    process_generic [label="ProcessGeneric"];
    build_offset [label="逐输出位置构造 base_offset"];
    scalar_walk [label="按 axes 做标量遍历"];
    early_stop [label="遇到 0 立即提前退出"];
    write_value [label="写回 0/1"];

    start -> load_tiling -> restore_meta -> runtime_axes;
    runtime_axes -> read_axes [label="是"];
    runtime_axes -> use_mask [label="否"];
    read_axes -> normalize_axes -> build_plan;
    use_mask -> build_plan;
    build_plan -> calc_meta -> calc_work -> path_switch;
    path_switch -> process_copy [label="copy"];
    process_copy -> copy_in -> copy_out;
    path_switch -> process_tail [label="contiguous_tail"];
    process_tail -> tail_tile -> tail_copy -> tail_reduce -> tail_and -> tail_out;
    path_switch -> process_generic_contiguous [label="contiguous_generic"];
    process_generic_contiguous -> generic_tile -> generic_copy -> generic_reduce -> generic_and -> generic_out;
    path_switch -> process_generic [label="generic"];
    process_generic -> build_offset -> scalar_walk -> early_stop -> write_value;
}
```

### 5.3 各路径实现重点

#### 5.3.1 `copy`

- 直接搬运输入到输出
- 适用于 `dim=[]`
- 目标是把无归约场景的固定开销压到最低

#### 5.3.2 `contiguous_tail`

- 把每个输出位置视为一整段连续 `reduce_numel`
- 以 `rows_tile + reduce_tile` 为块批量搬运
- 使用 `Pattern::Reduce::AR`
- 用 `And` 将 partial 结果归并到 `accum`

这是当前最重要的性能热路径。

#### 5.3.3 `contiguous_generic`

- 把连续归约但 `inner != 1` 的场景改写成二维批量归约
- 使用 `Pattern::Reduce::RA`
- 仍保留向量化 reduce 能力

#### 5.3.4 `generic`

- 先把非归约轴压紧成 `output_dims_compact / output_strides_compact`
- 同步把归约轴压紧成 `reduce_dims / reduce_strides`
- 再根据非归约轴反推 `base_offset`
- 通过 `reduce_indices` 对归约轴做笛卡尔遍历
- 一旦读到 `0` 立即提前退出

这条路径主要负责泛化正确性兜底，不以极致性能为首要目标。

## 6. 性能与泛化策略

### 6.1 当前性能策略

当前实现把优化重点放在最有收益的路径上：

- `copy`：规避无意义的归约开销
- `contiguous_tail`：重点优化
- `contiguous_generic`：次热点优化
- `generic`：正确性优先

### 6.2 当前泛化策略

当前重点保证：

- `rank` 扩展到 `25`
- 支持 `int32/int64 dim`
- 支持负轴
- 支持空轴
- 支持高 rank 小 shape
- 支持含零维输入
- 支持运行时轴 fallback
- `generic path` 已改为顺序输出增量推进 base offset，降低高 rank 非连续归约的索引开销
- `generic path` 已预压紧输出轴与归约轴的维度/步长，减少循环内二次索引开销

## 7. 测试与结论

比赛阶段主工程已经覆盖：

- 固定 correctness
- 随机 correctness
- 高 rank 泛化
- `>8` 维、零归约轴、NPU fastpath 固定回归
- 非法输入
- 图模式
- `profile_suite.py` 性能统计
- `msprof` 采样

在当前可比本地样本上，最近一轮自验证结果为：

- `custom/TBE` 平均比值：`0.575`
- `custom/TBE` `p90`：`0.925`
- `custom/TBE` 最差：`0.934`
- `rank=25` 交错归约 generic-path 定向样本 `fixed15`：NPU 平均 `0.045 ms`

说明当前方案已经具备：

- 明确的 TBE 对照关系
- 完整的 Host / Kernel 分层设计
- 可提交的正确性与性能基础

后续继续优化时，重点会放在：

- `contiguous_generic` 的 tile 搜索收益
- `generic` 路径的高 rank 早停效率
- 更细粒度的 profile case 分类与 msprof 热点对照
