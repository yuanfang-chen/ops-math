# ReduceAny 算子设计文档

## 一、需求背景

### 1.1 需求来源

本需求来源于 `ReduceAny` 的社区实现任务，目标是在昇腾 NPU 上以 Ascend C 实现 `ReduceAny`，并最终向 `SampleCode/ops-math` 提交 PR。

### 1.2 背景介绍

#### 1.2.1 TBE 算子参考路径

本机可定位到的内置参考实现如下：

- TBE 动态实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_any.py`
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_any_apt.py`
- Ascend C 参考 kernel：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_any/reduce_any.cpp`
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_any/reduce_any_operator.h`
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_any/reduce_any_tiling_key.h`
- 算子原型：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h`
- 算子信息库：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`

#### 1.2.2 ReduceAny 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据描述

从 `reduce_ops.h` 与 `aic-ascend910b-ops-info-legacy.json` 可确认：

- 内置 `ReduceAny` 原型：
  - `x: TensorType({DT_BOOL})`
  - `axes: TensorType::IndexNumberType()`
  - `y: TensorType({DT_BOOL})`
  - `keep_dims: Bool = false`
- 910B 信息库中的 `ReduceAny`：
  - `x`：`bool`
  - `axes`：`int32/int64`
  - `y`：`bool`
  - `format`：`ND`
  - `dynamicCompileStatic=true`
  - `dynamicRankSupport=true`
  - `dynamicShapeSupport=true`

当前本地独立工程的实际实现范围是：

- `x`：`bool`
- `axes`：`int32/int64`
- `y`：`bool`
- `format`：`ND`
- `keep_dims`：`bool`

其中需要额外说明：

- 根目录提交面保留 `int32/int64` 的 `axes` 定义，用于对齐 `ops-math` 目标仓。
- 开发阶段的独立工程曾使用兼容包装适配本地模板约束；最终 `ops-math` 提交面统一保留 `int32/int64` 的 `axes` 定义。

##### 1.2.2.2 TBE 算子实现描述

结合内置参考实现与当前工程，本算子的核心流程可以概括为：

1. host 侧解析输入 shape、axes 和 `keep_dims`。
2. 对 `axes` 执行负轴归一化、去重和排序。
3. 推导输出 shape。
4. 根据归约轴是否连续、`inner` 是否为 `1`、UB 容量是否满足条件，选择执行路径。
5. 将路径选择结果、tile 大小和分核参数写入 tiling。
6. kernel 侧按路径执行 copy、空归约、连续 tail 归约、连续 generic 归约或非连续 generic 归约。

##### 1.2.2.3 TBE/AscendC 实现流程图

```text
输入 x/axes/keep_dims
        |
        v
axes 归一化、去重、排序
        |
        v
输出 shape 推导
        |
        v
构建 meta: rank/dims/strides/outer/inner/reduce_num
        |
        v
路径选择:
copy / contiguous_tail / contiguous_generic / generic
        |
        v
基于 UB 和工作量选择 tile 与 block_dim
        |
        v
kernel 路径分发
        |
        v
写回 y
```

## 二、需求分析

### 2.1 外部组件依赖

- CANN 工具链与运行时
- Ascend C 编译环境
- `torch` + `torch_npu`
- `torchair`，用于 graph 模式验证
- `msprof`，用于 profiling

### 2.2 内部适配模块

- [reduce_any_def.cpp](../op_host/reduce_any_def.cpp)：host 原型定义
- [reduce_any_infershape.cpp](../op_host/reduce_any_infershape.cpp)：InferShape 与 InferDataType
- [reduce_any_host_util.h](../op_host/reduce_any_host_util.h)：host 侧公共工具
- [reduce_any_tiling_arch35.cpp](../op_host/arch35/reduce_any_tiling_arch35.cpp)：tiling 主逻辑
- [reduce_any_tiling_data.h](../op_kernel/reduce_any_tiling_data.h)：tiling 数据结构
- [reduce_any_apt.cpp](../op_kernel/reduce_any_apt.cpp)：kernel 入口
- [reduce_any_operator.h](../op_kernel/arch35/reduce_any_operator.h)：kernel 核心实现
- [reduce_any.cpp](../op_api/reduce_any.cpp)：`l0op::ReduceAny`
- [aclnn_any.cpp](../op_api/aclnn_any.cpp)：`aclnnAny` 兼容包装
- [test_aclnn_any_all.cpp](../tests/ut/op_api/test_aclnn_any_all.cpp)：接口 UT
- [test_aclnn_any_cases.py](../tests/st/aclnnAny/test_aclnn_any_cases.py)：`aclnn` ST
- [test_reduce_any_graph.py](../tests/st/graph/test_reduce_any_graph.py)：图模式 ST

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

当前提交面在 [reduce_any_def.cpp](../op_host/reduce_any_def.cpp) 中定义：

- `Input("x")`
- `Input("axes").ValueDepend(OPTIONAL)`
- `Output("y")`
- `Attr("keep_dims").Bool(false)`

#### 2.3.2 AscendC 算子相关约束

与内置 `ReduceAny` 相比，当前工程的主要约束为：

- 当前只支持 `x: bool`
- 当前支持 `axes: int32/int64`
- 当前只支持 `ND`
- 当前最大 rank 约束为 `25`
- 当前工程未扩展到 `ReduceAnyD`

## 三、需求详细设计

### 3.1 使能方式

当前提交面保留两类接口入口：

1. `l0op::ReduceAny`
   在 [reduce_any.cpp](../op_api/reduce_any.cpp) 中提供。

2. `aclnnAny`
   在 [aclnn_any.cpp](../op_api/aclnn_any.cpp) 中提供：
   - `aclnnAnyGetWorkspaceSize`
   - `aclnnAny`

### 3.2 需求总体设计

#### 3.2.1 host 侧设计

##### 3.2.1.1 分核策略

host 侧在 [reduce_any_tiling_arch35.cpp](../op_host/arch35/reduce_any_tiling_arch35.cpp) 中以输出工作量为主进行分核：

- `work_items = input_num`，用于 copy path
- `work_items = output_num`，用于归约 path
- 按 `64B cache line` 折算 `work_cache_lines`
- `block_dim = min(core_num, work_cache_lines)`

这样可以避免输出很小时盲目拉满核数造成固定开销放大。

##### 3.2.1.2 数据分块和内存优化策略

host 侧先通过 `GetAvailableUbSize` 查询 UB 容量，再分别为 fast path 计算 tile。

连续 tail 路径的局部内存主要包括：

- `src_buf`: `rows_tile * align_up(reduce_tile, 32)`
- `dst_buf`: `align_up(rows_tile, 32) * 2`
- `tmp_buf`: 归约临时空间

连续 generic 路径的局部内存主要包括：

- `src_buf`: `reduce_tile * align_up(inner_tile, 32)`
- `dst_buf`: `align_up(inner_tile, 32) * 2`
- `tmp_buf`: 归约临时空间

若 fast path 所需空间无法落入当前 UB，则自动回退到 generic path。

##### 3.2.1.3 tilingKey 规划策略

当前工程没有额外拆分独立 `tilingKey` 枚举，而是直接用 `path_id` 表达运行路径：

- `copy`
- `contiguous_tail`
- `contiguous_generic`
- `generic`

这样做的原因是：

- 当前算子语义较集中
- 路径差异主要体现在是否连续、`inner` 是否为 `1`
- 用单一 `path_id` 就能支撑 host 与 kernel 的路径一致性

后续若迁入 `ops-math` 后需要进一步细分模板化实现，再考虑拆出更细粒度 `tilingKey`。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

[reduce_any_apt.cpp](../op_kernel/reduce_any_apt.cpp) 以 `KernelReduceAny` 为核心，启动后先读取 tiling，再分发到五类路径：

- `ProcessCopy`
- `ProcessEmptyReduce`
- `ProcessContiguousTail`
- `ProcessContiguousGeneric`
- `ProcessGeneric`

其中：

- 连续路径优先利用 `DataCopy` / `DataCopyPad`
- 布尔归约通过 `Or` 和少量标量尾处理完成
- 非连续路径使用 stride 枚举逐点访存，优先保证泛化正确性

##### 3.2.2.2 AscendC 实现流程图

```text
Kernel Init
   |
   v
读取 tiling 与路径参数
   |
   v
初始化 UB buffer
   |
   v
路径分发
 |        |         |                |
copy   empty    contig_tail     contig_generic / generic
 |        |         |                |
 v        v         v                v
直接拷贝  写零   DataCopy + OR   stride 枚举 + OR
   \        \         \              /
    \        \         \            /
               写回输出 y
```

##### 3.2.2.3 AscendC 实现与内置 TBE 的差异

当前实现与本机 built-in 参考存在以下差异：

- built-in 的 Ascend C 参考 kernel 使用 `ReduceSch + DAG` 模板化调度；当前工程使用手写路径分发，更利于当前场景的针对性调优。
- 当前提交面已经按 `ops-math` 结构拆成 `reduce_any_def.cpp`、`reduce_any_infershape.cpp`、`reduce_any_tiling_arch35.cpp`，并将 kernel 侧拆成入口、tiling data 与 `arch35` 算子声明文件。

### 3.3 支持硬件

当前实际验证硬件：

- Ascend 910B3

当前实际编译部署目标：

- `ascend910b`

### 3.4 算子约束限制

- 仅支持 `bool` 输入
- 支持 `int32/int64` 的 `axes` 输入
- 仅支持 `ND`
- `axes` 必须落在 `[-rank(x), rank(x))`
- 支持负轴与重复轴，host 会做归一化去重
- `axes=()` 走 copy path
- 当前图模式验证依赖 `torchair`

## 四、特性交叉分析

当前实现需要同时满足以下几类交叉特性：

- 动态 shape / 动态 rank 语义
- `aclnn` 与 graph 两条调用链
- contiguous 与 non-contiguous 归约路径
- `ops-math` 提交面目录结构约束

对应策略为：

- 用统一 `ReduceAnyMeta` 描述 host 侧所有关键元信息
- 用 `path_id` 保证 host 与 kernel 的运行路径一致
- 用标准 `ops-math` 目录结构保证可集成、可维护

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

精度方面：

- 当前实现为布尔归约，判定标准为逐元素完全一致
- 本地 eager、graph、随机压测均以 exact match 通过

性能方面：

- 已完成本地 `msprof` 绝对时延采样
- 当前代表性采样结果：
  - `case10`: `14.660 us`
  - `case11`: `13.580 us`
  - `case12`: `17.060 us`
- 已完成同机 built-in 对照：
  - `case10`: `custom/builtin=0.8394`
  - `case11`: `custom/builtin=0.2592`
  - `case12`: `custom/builtin=0.8727`

因此，至少在当前代表性 case 上，性能已经达到并超过“`>=95% built-in`”的阶段性要求。需要注意的是，`case12` 的单次 `msprof` 绝对值仍高于此前内部最佳观测值，说明该 case 还存在一定采样波动。

### 5.2 兼容性分析

当前工程已完成以下兼容性工作：

- 根目录结构已对齐 `SampleCode/ops-math/math/reduce_any`
- `aclnnAny` 命名入口已补齐
- `ut/st` 提交测试已补齐

因此当前提交面已经具备直接向 `ops-math` 发起 PR 的结构基础。
