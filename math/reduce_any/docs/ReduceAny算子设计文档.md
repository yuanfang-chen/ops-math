# ReduceAny 算子设计文档

## 一、需求背景

### 1.1 需求来源

本需求来源于 [ReduceAny算子开发任务.md](ReduceAny算子开发任务.md) 中的社区任务，目标是在昇腾 NPU 上以 Ascend C 实现 `ReduceAny`，并最终向 `SampleCode/ops-math` 提交 PR。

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
- 当前 `CustomOp/` 本地竞赛构建层受 `opbuild` 对 `ValueDepend` 输入类型的限制，实际生成链路仍按 `int64` 的 `axes` 适配。

##### 1.2.2.2 TBE 算子实现描述

结合内置参考实现与当前工程，本算子的核心流程可以概括为：

1. host 侧解析输入 shape、axes 和 `keep_dims`。
2. 对 `axes` 执行负轴归一化、去重和排序。
3. 推导输出 shape。
4. 根据归约轴是否连续、`inner` 是否为 `1`、UB 容量是否满足条件，选择执行路径。
5. 将路径选择结果、tile 大小和分核参数写入 tiling。
6. kernel 侧按路径执行 copy、空归约、连续 tail 归约、连续 generic 归约或非连续 generic 归约。

##### 1.2.2.3 TBE/AscendC 实现流程图

![TBE/AscendC 实现流程图](./fig/reduce_any_tbe_ascendc_flow.svg)

图源码见 [reduce_any_tbe_ascendc_flow.dot](./fig/reduce_any_tbe_ascendc_flow.dot)。

这张图对应的是“参考 TBE 思路 + 当前 AscendC host 实现”的整体决策链。与内置参考相比，当前工程把路径分类、tile 枚举和回退逻辑显式写在 `op_host/arch35/reduce_any_tiling_arch35.cpp` 中，便于针对竞赛 case 做可控调优。

几个容易忽略但对实现正确性很关键的点如下：

1. `axes` 为空时，host 不再继续做归约路径选择，而是直接编码成 `copy` 语义。
2. `reduce_num == 0` 不是单独的 `path_id`，它作为元信息保留在 tiling 中，由 kernel 入口统一拦截并转到 `ProcessEmptyReduce`。
3. `contiguous_generic` 必须同时满足“归约轴连续”和“`inner >= ub_block_size`”，否则即便逻辑上连续，也会回退到 `generic` 路径。
4. `generic` 的向量化只是“按 inner 段批量搬运并累积”，并不改变多轴枚举本身；它解决的是 UB 内一段输出的吞吐问题，而不是把非连续归约改写成真正的连续访存。

## 二、需求分析

### 2.1 外部组件依赖

- CANN 工具链与运行时
- Ascend C 编译环境
- `torch` + `torch_npu`
- `torchair`，用于 graph 模式验证
- `msprof`，用于 profiling

### 2.2 内部适配模块

- [reduce_any_proto.h](../op_graph/reduce_any_proto.h)：图模式算子原型声明
- [reduce_any_def.cpp](../op_host/reduce_any_def.cpp)：host 原型定义
- [reduce_any_infershape.cpp](../op_host/reduce_any_infershape.cpp)：InferShape 与 InferDataType
- [reduce_any_tiling_arch35.cpp](../op_host/arch35/reduce_any_tiling_arch35.cpp)：tiling 主逻辑
- [reduce_any_tiling_data.h](../op_kernel/reduce_any_tiling_data.h)：tiling 数据结构
- [reduce_any_apt.cpp](../op_kernel/reduce_any_apt.cpp)：kernel 入口
- [reduce_any_operator.h](../op_kernel/arch35/reduce_any_operator.h)：kernel 核心实现
- [reduce_any.cpp](../op_api/reduce_any.cpp)：`l0op::ReduceAny`
- [aclnn_any.cpp](../op_api/aclnn_any.cpp)：`aclnnAny` 兼容包装
- [test_aclnn_any_cases.py](../tests/st/aclnnAny/test_aclnn_any_cases.py)：运行态正确性验证
- [test_reduce_any_graph.py](../tests/st/graph/test_reduce_any_graph.py)：graph correctness
- [test_aclnn_any_all.cpp](../tests/ut/op_api/test_aclnn_any_all.cpp)：接口 UT

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

当前工程在 [reduce_any_proto.h](../op_graph/reduce_any_proto.h) 中声明图模式原型，并在 [reduce_any_def.cpp](../op_host/reduce_any_def.cpp) 中注册 host 侧定义：

- `x`：`bool`、`ND`
- `axes`：`int32/int64`、`ND`
- `y`：`bool`、`ND`
- `keep_dims`：可选 `bool`

- `Input("x")`
- `Input("axes").ValueDepend(OPTIONAL)`
- `Output("y")`
- `Attr("keep_dims").Bool(false)`

本地独立工程的兼容层会在包含根目录源码前覆写宏，把 `axes` 切换成 `int64 + ValueDepend(REQUIRED)`，以满足当前模板工程的生成约束。

#### 2.3.2 AscendC 算子相关约束

与内置 `ReduceAny` 相比，当前工程的主要约束为：

- 当前只支持 `x: bool`
- 当前支持 `axes: int32/int64`
- 当前只支持 `ND`
- 当前最大 rank 约束为 `25`
- 当前工程未扩展到 `ReduceAnyD`

## 三、需求详细设计

### 3.1 使能方式

当前工程存在两套接口入口：

1. 当前独立工程真实部署链路  
   由自动生成和兼容包装共同导出：
   - `aclnnReduceAnyGetWorkspaceSize`
   - `aclnnReduceAny`

2. 面向 `ops-math` 迁移的根目录接口  
   在 [aclnn_any.cpp](op_api/aclnn_any.cpp) 中提供：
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

当前工程已经按提交面要求补齐了 [reduce_any_tiling_key.h](op_kernel/arch35/reduce_any_tiling_key.h)，并保留以下标准 `tilingKey` 宏：

- `REDUCE_ANY_TILING_KEY_COPY`
- `REDUCE_ANY_TILING_KEY_CONTIGUOUS_TAIL`
- `REDUCE_ANY_TILING_KEY_CONTIGUOUS_GENERIC`
- `REDUCE_ANY_TILING_KEY_GENERIC`

但在当前本机 `8.5.1` 工具链下，运行时 `GetReduceAnyTilingKey()` 仍统一返回单一 key，真实执行路径继续由 `path_id` 完成分发。这样做的原因是：

- 提交面结构需要与 `ops-math` 的模板化组织保持一致。
- 当前工具链下直接启用多 `tilingKey + 模板入口` 会带来 kernel 实例化稳定性问题。
- `path_id` 已足够支撑 host 与 kernel 在 copy、fast path、generic path 间保持一致。

后续若迁入正式提交环境后工具链兼容性允许，可以再把 `tilingKey` 从“结构对齐”进一步升级为“运行时真实分流”。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

[reduce_any_apt.cpp](op_kernel/reduce_any_apt.cpp) 以 `KernelReduceAny` 为核心，启动后先读取 tiling，再分发到五类路径：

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

![AscendC 实现流程图](./fig/reduce_any_kernel_flow.svg)

图源码见 [reduce_any_kernel_flow.dot](./fig/reduce_any_kernel_flow.dot)。

这张图对应的是当前 `KernelReduceAny` 的真实执行骨架。相比简化描述，这里把本核工作切分、UB 初始化方式、连续 fast path 的循环层次，以及 generic 路径里“向量段累积”和“标量枚举回退”两条支路都明确展开了。

对 kernel 来说，有三处特别影响性能与泛化性的关键点：

1. `reduce_num == 0` 会在真正进入路径分发前统一拦截，因此所有 host 路径都天然兼容零尺寸归约。
2. `ProcessContiguousGeneric` 在 `cur_inner != inner_` 时不再调用 `Pattern::RA`，而是切换到逐行 `OrRowToAccum`，这是为了处理 cache line 切分后落在 inner 边界上的段尾。
3. `ProcessGeneric` 的优化重点不是减少归约次数，而是把“同一个输出组的 inner 连续段”尽量打包到 UB 中累积；若 `inner` 太小，就退回依赖 `ReduceOneAxisByBase`、`ReduceTwoAxesByBase` 和 `ReduceGenericPrefixByBase` 的短路标量枚举。

##### 3.2.2.3 AscendC 实现与内置 TBE 的差异

当前实现与本机 built-in 参考存在以下差异：

- built-in 的 Ascend C 参考 kernel 使用 `ReduceSch + DAG` 模板化调度；当前工程使用手写路径分发，更利于当前竞赛环境快速调优。
- 当前工程把“根目录提交面”和“本地竞赛兼容层”拆开维护：前者对齐 `ops-math`，后者负责满足当前模板工程的编译约束。
- 当前工程已经按提交面拆成 `reduce_any_def.cpp`、`reduce_any_infershape.cpp`、`reduce_any_tiling_arch35.cpp`，并将 kernel 侧继续拆成入口、tiling data 与 `arch35` 算子声明文件。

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
- eager 与 graph 两条调用链
- contiguous 与 non-contiguous 归约路径
- 当前独立工程与后续 `ops-math` 根目录结构兼容

对应策略为：

- 用统一 `ReduceAnyMeta` 描述 host 侧所有关键元信息
- 用 `path_id` 保证 host 与 kernel 的运行路径一致
- 用根目录标准结构 + `CustomOp` 兼容包装保证当前可跑、后续可迁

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
- `CustomOp/` 保留为当前独立工程构建兼容层
- `Tests/` 保留为当前竞赛环境验证入口

因此当前工程既能继续在本地竞赛环境中构建、安装和验证，也具备后续整理后向 `ops-math` 迁移的基础。
