# ReduceAll 算子设计文档

## 一、需求背景

### 1.1 需求来源

本需求来源于社区任务，目标是在昇腾 NPU 上使用 Ascend C 实现与内置 `ReduceAll` 语义对齐的自定义算子，并最终以 `math/reduce_all` 目录形态提交到 `SampleCode/ops-math`。

### 1.2 背景介绍

#### 1.2.1 TBE 算子参考路径

当前设计严格以本机 CANN 8.5.1 环境中的内置实现为参考，关键路径如下：

- TBE 动态实现：
  - `/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_all.py`
  - `/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_all_apt.py`
- Ascend C 参考 kernel：
  - `/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_all/reduce_all.cpp`
- 内置算子原型：
  - `/usr/local/Ascend/cann-8.5.1/opp/built-in/op_graph/inc/reduce_ops.h`
- 算子信息库：
  - `/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`

#### 1.2.2 ReduceAll 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

根据 `reduce_ops.h` 与 `aic-ascend910b-ops-info-legacy.json`，内置 `ReduceAll` 的核心约束为：

- 输入 `x`：`bool`
- 输入 `axes`：`int32 / int64`
- 输出 `y`：`bool`
- 数据格式：`ND`
- 属性：`keep_dims: bool = false`
- 支持动态 shape、动态 rank 和动态 axes

当前 `ReduceAll` 提交面的实际实现范围与上述语义保持一致，同时保留以下工程约束：

- 当前只实现 `BOOL + ND`
- `axes` 支持 `INT32 / INT64`
- 当前最大 `rank` 为 `25`
- 支持空轴、负轴、重复轴拦截
- 连续归约优先走 fast path，非连续归约回退到 generic path

##### 1.2.2.2 TBE 算子实现描述

从内置 TBE 动态实现可以抽象出如下核心语义：

1. 读取并规范化 `axes`
2. 对负轴做归一化，对非法轴和重复轴做拦截
3. 根据 `keep_dims` 推导输出 shape
4. 将布尔值映射到可归约的数值语义
5. 沿目标轴执行逻辑与归约
6. 将结果按原型要求写回 `bool`

对 `ReduceAll` 而言，数学语义非常直接：

- 归约范围中只要存在任意一个 `False/0`，结果就是 `False`
- 只有全部元素都为 `True/1`，结果才为 `True`

当前 Ascend C 方案与 TBE 的差异主要在于：

- TBE 倾向于通过通用 reduce 图表达逻辑与
- 当前 Ascend C 直接保留布尔 `0/1` 语义，在连续路径上使用 `ReduceAll + And`
- 当前 Ascend C 显式划分 `copy / contiguous_tail / contiguous_generic / generic` 四条路径，便于控制性能与泛化取舍

##### 1.2.2.3 TBE / Ascend C 实现流程图

TBE 流程图：

![ReduceAll TBE 流程图](assets/reduce_all_tbe_flow.svg)

Ascend C 流程图：

![ReduceAll AscendC 流程图](assets/reduce_all_ascendc_flow.svg)

## 二、需求分析

### 2.1 外部组件依赖

- CANN 编译工具链与运行时
- `register/op_def_registry.h`、`register/op_impl_registry.h`
- Ascend C `ReduceSch` / `ReduceAllDag` 调度模板
- `aclnn` 两段式接口生成与加载机制
- 社区仓 `ops-math` 的 `math/reduce_all` 目录组织规范

### 2.2 内部适配模块

当前提交面中的核心模块如下：

- [README.md](../README.md)：算子总览与提交面说明
- [op_host/reduce_all_def.cpp](../op_host/reduce_all_def.cpp)：Ascend C 算子原型注册
- [op_host/reduce_all_infershape.cpp](../op_host/reduce_all_infershape.cpp)：InferShape 注册
- [op_host/arch35/reduce_all_tiling_arch35.cpp](../op_host/arch35/reduce_all_tiling_arch35.cpp)：tiling 入口
- [op_graph/reduce_all_proto.h](../op_graph/reduce_all_proto.h)：图模式原型定义
- [op_graph/reduce_all_graph_infer.cpp](../op_graph/reduce_all_graph_infer.cpp)：图模式 dtype 推导注册
- [op_kernel/reduce_all_apt.cpp](../op_kernel/reduce_all_apt.cpp)：kernel 入口
- [op_kernel/arch35/reduce_all_dag.h](../op_kernel/arch35/reduce_all_dag.h)：算子 DAG 描述
- [op_kernel/arch35/reduce_all_tiling_key.h](../op_kernel/arch35/reduce_all_tiling_key.h)：tilingKey 定义
- [op_api/reduce_all.cpp](../op_api/reduce_all.cpp)：`l0op::ReduceAll`
- [op_api/aclnn_all.cpp](../op_api/aclnn_all.cpp)：`aclnnAll`
- [docs/aclnnAll.md](aclnnAll.md)：接口说明
- [tests/README.md](../tests/README.md)：提交面测试说明

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

当前提交面已经同时补齐了 Host 原型注册与图模式原型定义，不再存在“只定义 Host、不定义 IR”或“只给 proto、不注册 graph infer”的缺口。

1. Host 侧原型注册位于 [op_host/reduce_all_def.cpp](../op_host/reduce_all_def.cpp)
2. 图模式原型位于 [op_graph/reduce_all_proto.h](../op_graph/reduce_all_proto.h)
3. 图模式数据类型推导注册位于 [op_graph/reduce_all_graph_infer.cpp](../op_graph/reduce_all_graph_infer.cpp)

当前提交面的原型设计可概括为：

- 输入 `x`：`BOOL`、`ND`
- 输入 `axes`：`INT32 / INT64`、`ND`
- 输出 `y`：`BOOL`、`ND`
- 属性 `keep_dims`：可选 `BOOL`，默认 `false`

Host 侧原型注册的关键代码如下：

```cpp
static const std::vector<ge::DataType> dataType = {ge::DT_BOOL, ge::DT_BOOL};
static const std::vector<ge::Format> format = {ge::FORMAT_ND, ge::FORMAT_ND};
static const std::vector<ge::DataType> axesDataType = {ge::DT_INT32, ge::DT_INT64};

this->Input("x").ParamType(REQUIRED).DataType(dataType).Format(format).UnknownShapeFormat(format);
this->Input("axes")
    .ParamType(REQUIRED)
    .ValueDepend(OPTIONAL)
    .DataType(axesDataType)
    .Format(format)
    .UnknownShapeFormat(format);
this->Output("y").ParamType(REQUIRED).DataType(dataType).Format(format).UnknownShapeFormat(format);
this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);
```

图模式原型定义的关键代码如下：

```cpp
REG_OP(ReduceAll)
    .INPUT(x, TensorType({DT_BOOL}))
    .INPUT(axes, TensorType::IndexNumberType())
    .OUTPUT(y, TensorType({DT_BOOL}))
    .ATTR(keep_dims, Bool, false)
    .OP_END_FACTORY_REG(ReduceAll)
```

图模式 dtype 推导当前保持最小闭环：

```cpp
static ge::graphStatus InferDataType4ReduceAll(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BOOL);
    return ge::GRAPH_SUCCESS;
}
```

#### 2.3.2 Ascend C 算子相关约束

当前实现与社区任务要求对齐的同时，保留以下明确约束：

- 当前只支持 `BOOL + ND`
- 当前不扩展 `ReduceAllD`
- 当前 `axes` 必须为 `INT32 / INT64`
- 当前最大 `rank` 为 `25`
- 当前性能优化重点在连续归约路径
- 非连续轴场景以泛化正确性优先

## 三、需求详细设计

### 3.1 使能方式

当前 `ReduceAll` 提交面保留两类接口入口：

1. `aclnn` 调用
   - `aclnnAllGetWorkspaceSize`
   - `aclnnAll`
2. 图模式调用
   - `REG_OP(ReduceAll)` 对应的 `op_graph/reduce_all_proto.h`
   - `IMPL_OP(ReduceAll).InferDataType(...)` 对应的 `op_graph/reduce_all_graph_infer.cpp`

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

##### 3.2.1.1 路径分类与分核策略

当前 Host 侧将 `ReduceAll` 分为四条执行路径：

- `copy`
  - `axes=[]`
  - 不做归约，直接搬运输入到输出
- `contiguous_tail`
  - 归约轴连续
  - 且 `inner == 1`
  - 是当前重点热路径
- `contiguous_generic`
  - 归约轴连续
  - 但 `inner != 1`
  - 可以改写为二维批量归约
- `generic`
  - 非连续轴
  - 或运行时轴场景
  - 保证泛化正确性

分核策略按输出工作量执行，核心点如下：

- `copy` 路径以输入元素数作为工作量
- 归约路径以输出元素数作为工作量
- 工作量先折算为 `64B cache line`
- `block_dim = min(core_num, work_cache_lines)`

这样可以避免小输出场景无意义拉满核数导致固定开销放大。

##### 3.2.1.2 数据分块和内存优化策略

当前 tiling 搜索围绕三类 tile 展开：

- `linear_tile`
  - 面向 `copy` 与 `generic`
  - 控制单次线性处理长度
- `tail_rows_tile / tail_reduce_tile`
  - 面向 `contiguous_tail`
  - 兼顾 `src / dst / tmp` 的 UB 占用
- `generic_inner_tile / generic_reduce_tile`
  - 面向 `contiguous_generic`
  - 保证连续段仍可用向量归约

UB 规划遵循以下原则：

- `src_buf` 优先按 `32B` 对齐
- `dst_buf` 为结果与累积缓冲双份预留
- `tmp_buf` 按 Ascend C reduce API 返回的临时空间需求预留
- 若 fast path tile 不可落入 UB，则自动回退到 `generic`

##### 3.2.1.3 tilingKey 规划策略

当前提交面保留标准 `tilingKey` 头文件 [reduce_all_tiling_key.h](../op_kernel/arch35/reduce_all_tiling_key.h)，用于与 `ops-math` 的 `arch35` 组织方式保持一致。

当前实现中的真实路径分发仍主要依赖元信息和 reduce 调度模板，而不是在 kernel 入口上拆成过多分支。这样做的原因是：

- 提交面需要保持结构规范
- kernel 模板实例数量不能无节制膨胀
- 当前工程重点是先保证语义闭环、泛化正确性和性能稳定性

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 整体执行路径

Kernel 初始化阶段会恢复如下元信息：

- `rank / dims / strides`
- `axes / reduce_mask`
- `output_numel / reduce_numel`
- `outer / inner`
- `path_id`
- tile 参数

之后根据 `path_id` 进入 `copy / contiguous_tail / contiguous_generic / generic` 四条路径之一。

##### 3.2.2.2 各执行路径说明

`copy` 路径：

- 直接搬运 `x -> y`
- 用于空轴 `axes=[]`
- 目标是把无归约场景的固定开销压到最低

`contiguous_tail` 路径：

- 将每个输出位置视为一整段连续 `reduce_numel`
- 使用 `Pattern::Reduce::AR`
- 通过 `ReduceAll + And` 完成分块归并
- 是当前最重要的性能热路径

`contiguous_generic` 路径：

- 将连续归约但 `inner != 1` 的场景改写成二维归约
- 使用 `Pattern::Reduce::RA`
- 仍保留向量化 reduce 能力

`generic` 路径：

- 用于非连续轴或运行时轴场景
- 通过 `base_offset + reduce_indices` 做笛卡尔遍历
- 一旦读到 `0` 就提前退出
- 以泛化正确性优先

##### 3.2.2.3 generic path 轻量优化

本轮针对 `generic` 路径补充的轻量优化点为：

- 将非归约轴压紧为 `output_dims_compact / output_strides_compact`
- 将归约轴压紧为 `reduce_dims / reduce_strides`
- 输出推进改为顺序增量更新 `base_offset`

这样可以减少循环内对原始轴号和 `dims / strides` 的二次间接访问，降低高 rank 非连续归约的索引开销。

#### 3.2.3 README / 接口 / 测试提交面对齐

当前提交面对齐情况如下：

- `README.md` 已补充目录结构、调用方式、性能摘要和贡献说明
- `docs/aclnnAll.md` 提供 `aclnnAll` 接口说明
- `op_graph/` 已同时具备 proto 与 graph infer
- `tests/` 保留 `ut / st` 入口，满足社区仓最小提交面要求

## 四、测试验证与结论

### 4.1 正确性与泛化覆盖

本地独立工程已经完成以下验证：

- `op_host / op_kernel / op_api` 脚手架验证
- `aclnn` eager smoke
- 固定 correctness case
- 随机泛化 case
- `rank=25` 高 rank 泛化
- `>8` 维、零归约轴、NPU fastpath 固定回归
- 图模式固定样例
- 非法输入拦截

### 4.2 最新性能口径

最近一轮本地 `RUN_E2E=1 ./runtests.sh` 汇总如下：

- 样本数：`20`
- 平均耗时：`0.031 ms`
- 中位数：`0.037 ms`
- 最小值：`0.005 ms`
- 最大值：`0.047 ms`

可比基线样本的 `custom / TBE` 比值摘要如下：

- 平均：`0.575`
- `p90`：`0.925`
- 最差：`0.934`

补充定向 case：

- `fixed15` 的 `rank=25` 交错归约 generic-path 在 NPU 上平均 `0.045 ms`

### 4.3 当前风险与后续优化方向

当前剩余风险和后续优化重点主要为：

- 非连续轴 `generic` 路径仍不是最强性能路径
- 运行时轴场景的 tile 仍偏保守
- `contiguous_generic` 的 tile 搜索空间仍可继续细化
- 高 rank 泛化虽然已覆盖到 `25`，但仍需要结合更多社区验收 case 继续观察

综上，当前 `ReduceAll` 已经具备：

- 与内置 TBE 对齐的原型与语义边界
- 社区任务设计文档所要求的背景、分析、原型和详细设计章节
- 可提交的本地正确性、性能与泛化验证基础
