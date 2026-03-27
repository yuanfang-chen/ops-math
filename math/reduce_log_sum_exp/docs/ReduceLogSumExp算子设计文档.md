# ReduceLogSumExp 算子设计文档

## 一、需求背景

### 1.1 需求来源

本需求来源于社区算子开发任务，目标是在昇腾 NPU 上使用 Ascend C 实现与内置 `ReduceLogSumExp` 语义对齐的自定义算子工程，并在通过华为验收后迁入 `ops-math`。

### 1.2 背景介绍

#### 1.2.1 参考实现与资料路径

当前设计以本机 CANN 环境中的内置实现和信息库为参考，关键路径如下：

- TBE 静态实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/reduce_log_sum_exp.py`
- TBE 动态实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_log_sum_exp.py`
- 内置 Ascend C 参考实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_log_sum_exp/reduce_log_sum_exp.cpp`
- 算子原型：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h`
  - `REG_OP(ReduceLogSumExp)` 位于 `1669` 行附近
- 算子信息库：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`
  - `"ReduceLogSumExp"` 位于 `38393` 行附近

#### 1.2.2 内置算子现状分析

##### 1.2.2.1 内置接口与语义分析

根据 `reduce_ops.h` 与 `aic-ascend910b-ops-info-legacy.json`，内置 `ReduceLogSumExp` 的公开语义为：

- 输入：
  - `x`: `float16 / float32 / bfloat16`
  - `axes`: `int32 / int64`
- 输出：
  - `y`: 与 `x` 同 dtype
- 属性：
  - `keep_dims: bool = false`
- 特性：
  - `dynamicCompileStatic=true`
  - `dynamicRankSupport=true`
  - `dynamicShapeSupport=true`
  - `axes` 为 `valueDepend=optional`

从 TBE 与内置 Ascend C 参考实现可以看出，该算子的核心目标是对指定维度执行：

$$
y = \log\left(\sum \exp(x)\right)
$$

工程实现时需要同时处理：

- 全维规约
- 连续规约轴
- 泛化非连续规约轴
- `axes` 为空、负维、重复维等运行时输入情况

##### 1.2.2.2 TBE 算子实现描述

从 `dynamic/reduce_log_sum_exp.py` 可以看出，内置 TBE 动态实现并不是单纯的“写一个 compute 函数”，而是分成“前端参数处理、动态 shape 建模、DSL 计算定义、schedule 自动调度、build 输出”五层：

1. 前端入口 `reduce_log_sum_exp(...)`
   - 校验 `x` 的 dtype / shape
   - 校验 `axes` 的 dtype
   - 记录 `x["rel_pos_to_reduce"]` 与 `axes["rel_pos_to_reduce"]`
   - 通过 `tbe_context.get_context().add_compile_info("axes_idx", 1)` 告知编译链第二个输入是归约轴
   - 若 `axes` 自带 `const_value`，则转换成 Python 侧可直接使用的 `value`
2. 动态 shape 分类
   - 使用 `classify([x, axes], OpPatternMode.REDUCE, {"keepdims": keep_dims is True})`
   - 按 reduce 模式拆出一组组 `_x / _axes` 组合
3. 占位符与轴归一化
   - 用 `shape_util.variable_shape([_x, _axes], op_mode="reduce")` 建立动态 shape 占位
   - 为 `x` 与 `axes` 构造 `tvm.placeholder`
   - 使用 `shape_util.axis_check(len(shape_x), _axes.get("value"))` 规范化归约轴
4. DSL 计算定义 `reduce_log_sum_exp_compute(...)`
   - 检查 `vexp(float32)` 是否支持
   - 选择中间兼容 dtype：优先 `float32`，否则 `float16`
   - 若输入 dtype 与兼容 dtype 不同，则先 `cast`
   - 若当前兼容 dtype 为 `float16`，先执行一次 `x - 9`
   - 执行 `vexp`
   - 执行 `reduce_sum`
   - 若 `reduce_sum` 输出 dtype 与兼容 dtype 不同，则再次 `cast`
   - 执行 `vlog`
   - 若走 `float16` 路径，则执行一次 `+ 9`
   - 若原始输入 dtype 与兼容 dtype 不同，则再 `cast` 回原始 dtype
5. 调度与编译
   - `tbe.auto_schedule(res)` 自动生成 schedule
   - `tbe.build(schedules, config)` 输出最终可执行实现

其中“先减 9、后加 9”本质上是：

$$
\log\left(\sum e^{x}\right) = 9 + \log\left(\sum e^{x - 9}\right)
$$

这一步主要用于 `float16` 路径下压缩指数输入范围，降低直接 `exp(x)` 带来的溢出风险。也就是说，TBE 的核心实现语义可以概括为“兼容 dtype 选择 + 必要 cast + 稳定化 `exp/sum/log` 链路”。

##### 1.2.2.3 TBE 算子实现流程图

```text
TBE 动态实现的编译与运行整体链路

PyTorch / GE 前端给出 x / axes / y / keep_dims / impl_mode
                  |
                  v
Python 注册入口 reduce_log_sum_exp(...)
  - 检查 x.dtype / x.shape
  - 检查 axes.dtype
  - 标记 x["rel_pos_to_reduce"] = "before"
  - 标记 axes["rel_pos_to_reduce"] = "axis"
  - add_compile_info("axes_idx", 1)
                  |
                  v
编译期 axes 处理
  - axes.const_value 存在 -> 写回 axes["value"]
  - axes.const_value 不存在 -> 保持 value-dependent 归约轴输入
                  |
                  v
classify([x, axes], REDUCE, {"keepdims": keep_dims is True})
  - 将动态 reduce 模式拆成一组组 (_x, _axes)
                  |
                  v
遍历每一组 (_x, _axes)
  |
  +--> variable_shape([_x, _axes], op_mode="reduce")
  |     - 建立 x / axes 的动态 shape 占位
  |
  +--> tvm.placeholder(shape_x, name="data_input_x", dtype=x.dtype)
  |     tvm.placeholder(shape_axes, name="data_input_axes", dtype=axes.dtype)
  |
  +--> axis_check(len(shape_x), _axes.value)
  |     - 空轴 -> 全维
  |     - 负轴 -> 正轴
  |     - 非法轴 -> 直接报错
  |
  '--> reduce_log_sum_exp_compute(...)
          |
          +--> 检查 vexp(float32) 是否可用
          |       - 可用 -> compatible_dtype = float32
          |       - 不可用 -> compatible_dtype = float16
          |
          +--> 必要时 cast(x -> compatible_dtype)
          |
          +--> float16 保护分支
          |       - x = x - 9
          |
          +--> res_exp = vexp(x)
          |
          +--> reduced = reduce_sum(res_exp, axes_d, keep_dims)
          |
          +--> 必要时 cast(reduced -> compatible_dtype)
          |
          +--> res = vlog(reduced)
          |
          +--> float16 回补分支
          |       - res = res + 9
          |
          '--> 必要时 cast(res -> 原始输入 dtype)
                  |
                  v
为该组结果生成 schedule
  - with tvm.target.cce()
  - schedule = tbe.auto_schedule(res)
                  |
                  v
收集 tensors / schedules
  - tensor_list = [data_input_x, data_input_axes, res]
                  |
                  v
完成全部动态组合后执行 tbe.build
  - config = {"name": kernel_name, "tensor_list": tensors}
  - 输出动态 TBE 实现和元数据
                  |
                  v
运行时绑定真实 x / axes
  - 根据 compile_info 找到 axes 输入位置
  - 绑定真实 shape
  - 执行 exp / reduce_sum / log 链路
                  |
                  v
输出 y
```

## 二、需求分析

### 2.1 外部组件依赖

- Ascend C / GE 注册与 tiling 框架
  - `register/op_def_registry.h`
  - `register/tilingdata_base.h`
  - `tiling/platform/platform_ascendc.h`
- CANN 编译工具链与标准 `build.sh`
- 手写 `op_api` 包装与 `opbuild` 自动生成的辅助调用链
- 本地 PyTorch NPU extension 测试链路，仅用于自验证

### 2.2 内部模块划分

- `op_graph/reduce_log_sum_exp_proto.h`：图侧原型定义
- `op_host/reduce_log_sum_exp_def.cpp`：算子定义与 AICore 配置注册
- `op_host/reduce_log_sum_exp_infershape.cpp`：shape / dtype 推导
- `op_host/arch35/reduce_log_sum_exp_tiling_arch35.cpp`：axes 规范化、tiling 与分核
- `op_api/reduce_logsumexp.cpp`、`op_api/aclnn_logsumexp.cpp`：`aclnn` 两段式接口包装
- `op_kernel/reduce_log_sum_exp.cpp`：Ascend C kernel 主实现
- `examples/test_aclnn_logsumexp.cpp`：最小 `aclnn` 调用示例
- `tests/ut/op_api/test_op.py`：正确性与 profiling 入口
- `tests/ut/op_host/test_reduce_log_sum_exp_infershape.cpp`：Host infershape 单测
- `tests/st/`：`msopst` 图模式 / Host 侧验证入口
- `tests/ut/op_kernel/`：kernel 上板脚手架生成入口

### 2.3 算子原型与当前约束

当前提交形态下，算子原型由 `op_graph/reduce_log_sum_exp_proto.h` 与 `op_host/reduce_log_sum_exp_def.cpp` 共同定义，对外接口为：

- 输入：`x`、`axes`
- 输出：`y`
- 属性：`keep_dims`

当前版本相对理想提交形态存在以下约束：

- 当前原型仅覆盖 `ND` 格式
- `x` 仅支持 `float16 / float32 / bfloat16`
- 不支持 `int64 / double` 数据输入
- 不涉及广播语义
- 当前仍处于编码收敛阶段，设计文档先行，用于先发起设计评审

### 2.4 与代码评审清单的对齐策略

针对当前 `/workspace/代码评审清单.md` 中与工程形态最相关的条目，本算子设计按以下原则收敛：

- `op_host` 拆分为 `def.cpp + infershape.cpp + arch35/tiling.cpp`。
- 保留 `op_graph/reduce_log_sum_exp_proto.h`，使图侧原型与 `ops-math` 目录职责一致。
- 根目录 `CMakeLists.txt` 按 `add_all_modules_sources(...)` 形式组织，不再带独立工程脚手架。
- README 使用贡献仓标准格式，并补充贡献说明。
- `cpp/h/py/sh` 文件统一补齐 2026 年 license 头。
- 测试目录统一收敛到 `tests/ut/op_api`、`tests/ut/op_host`、`tests/ut/op_kernel`、`tests/st` 四层职责。

## 三、需求详细设计

### 3.1 使能方式

当前采用标准 `aclnn` 两段式接口链路：

1. `op_graph/reduce_log_sum_exp_proto.h` 定义图侧原型
2. `op_host/reduce_log_sum_exp_def.cpp` 注册算子定义和 AICore 配置
3. `op_host/reduce_log_sum_exp_infershape.cpp`、`op_host/arch35/reduce_log_sum_exp_tiling_arch35.cpp` 负责 shape/dtype 推导和 tiling
4. `op_api/reduce_logsumexp.cpp`、`op_api/aclnn_logsumexp.cpp` 提供 `aclnn` 两段式接口包装
5. `examples/test_aclnn_logsumexp.cpp` 提供最小调用样例，`tests/ut/op_api/test_op.py` 负责正确性与 profiling
6. 图模式验证通过 `tests/st/run_msopst_host.sh` 驱动

### 3.2 总体设计

#### 3.2.1 Ascend C 端到端流程图

```text
Ascend C 自定义算子整体执行链路

PyTorch / aclnn 调用方
        |
        v
Phase 1: aclnnLogSumExpGetWorkspaceSize
  - CheckNotNull
  - CheckDtypeValid
  - CheckFormatValid
  - CheckShapeValid
  - self 为空时走 FillOutputWithNegInf
  - self 非空时先做 l0op::Contiguous(self)
        |
        v
进入 l0op::ReduceLogSumExp(...)
  - dim 为空 -> GenerateDimTensor(0..rank-1)
  - dim 非空 -> ConvertToTensor(dim)
  - AllocTensor(out)
  - INFER_SHAPE(ReduceLogSumExp)
  - ADD_TO_LAUNCHER_LIST_AICORE(...)
        |
        v
op_graph/reduce_log_sum_exp_proto.h
op_host/reduce_log_sum_exp_def.cpp
  - 注册输入 / 输出 / 属性
  - 注册动态 shape / 动态 rank / AICore 能力
        |
        v
op_host/reduce_log_sum_exp_infershape.cpp
  - GetNormalizedAxes / NormalizeAxesFromTensor
  - 空 axes -> 全维
  - 负轴 -> 正轴
  - 重复轴 -> 去重
  - keep_dims 决定输出 shape
  - 输出 dtype = 输入 dtype
        |
        v
op_host/arch35/reduce_log_sum_exp_tiling_arch35.cpp
  - FillDimsAndStrides
  - BuildReducedMask
  - 统计 total_numel / output_count / reduce_count
  - 识别 mode_key:
      AllReduce
      Consecutive
      Generic
  - 计算 outer_size / inner_size
  - 读取平台核数并裁剪 block_dim
  - 推导 workspace
  - SaveTiling + SetBlockDim + SetTilingKey(0)
        |
        v
Phase 2: aclnnLogSumExp
  - CommonOpExecutorRun(workspace, workspaceSize, executor, stream)
        |
        v
Kernel 启动: op_kernel/reduce_log_sum_exp.cpp
  - GET_TILING_DATA
  - GetLogicalBlockInfo(host block_dim)
  - Init in/float/max/sum/tmp/out/work/scalar/sync buffer
  - 绑定 workspace: sync/stable-pair/output-staging
        |
        v
DispatchKernel 按 dtype_code 分发
  - fp16
  - fp32
  - bf16
        |
        v
DispatchKernel 按 mode_key 分支
  - reduce_count == 1 -> 直接拷贝
  - AllReduce -> ProcessAllReduce
  - Consecutive + inner_size == 1 -> ProcessLastAxis
  - Consecutive + inner_size > 1 -> ProcessInnerAxis
  - Generic -> ProcessGeneric
        |
        v
各路径内部的稳定版 log-sum-exp 计算
  - AllReduce:
      每核扫一段 contiguous range
      得到 partial_max / partial_sum
      通过 workspace 串行合并 stable pair
  - ProcessLastAxis:
      行内调用 AccumulateStableContiguousRange
      再 FinalizeStableLogSumExp
  - ProcessInnerAxis:
      ProcessInnerTile 两遍扫描
      第一遍逐元素求 max
      第二遍做 exp(x - max) / sum / ln / max 回补
  - ProcessGeneric:
      先试 TryProcessSingleKeepAxisGeneric
      失败则 DecodeBaseOffset + ReduceGenericAt
  - 必要时 FinalizeStagedOutput 回写
        |
        v
输出 y -> ViewCopy 到用户 out
```

##### 3.2.1.1 Host / Tiling 详细流程图

```text
Host / Tiling 细化链路

进入 Tiling4ReduceLogSumExp(context)
          |
          v
读取输入描述
  - GetInputShape(0)
  - GetInputTensor(1)
  - GetInputDesc(0)
  - GetAttrs()
          |
          v
基础合法性校验
  - context 非空
  - xShape / axesTensor / xDesc 非空
  - rank 在 [0, kReduceLogSumExpMaxRank] 内
          |
          v
GetNormalizedAxes
  - axes dtype 为 int32 / int64
  - NormalizeAxesFromTensor:
      空 axes -> 生成 0..rank-1
      负轴 -> 正轴
      重复轴 -> 去重
      最终排序
          |
          v
FillDimsAndStrides(storageShape)
  - 生成 dims[]
  - 生成 strides[]
  - 统计 total_numel
          |
          v
构造几何信息
  - keepDims = GetKeepDimsAttr(...)
  - reduced_mask = BuildReducedMask(...)
  - reduce_count = ProductForAxes(dims, normalizedAxes)
  - output_count = 非规约维乘积
  - 全维规约时:
      output_count = 1
      reduce_count = total_numel
          |
          v
判定执行模式
  - normalizedAxes 覆盖全部维 -> AllReduce
  - IsConsecutiveAxes == true  -> Consecutive
  - 其他                         -> Generic
          |
          v
仅 Consecutive 额外推导
  - outer_size = 归约区间前缀乘积
  - inner_size = 归约区间后缀乘积
          |
          v
读取平台核数
  - 优先 GetCoreNumAiv()
  - 否则 GetCoreNum()
  - 否则 GetCoreNumAic()
  - 都取不到则退化到 1
          |
          v
按 task_count 收缩 block_dim
  - AllReduce -> task_count = total_numel
  - 其余路径   -> task_count = output_count
  - task_count < block_dim 时主动收敛
          |
          v
按模式做二次修正
  - AllReduce -> block_dim = 1
  - Consecutive + inner_size > 1 + reduce_count > 1 + output_count <= 512 -> 1
  - Consecutive + inner_size > 1 + outer_size < block_dim -> FloorPow2U32(outer_size)
  - reduce_count == 1 且 block_dim > 8 -> block_dim = 8
          |
          v
写回 tiling 数据
  - mode_key / dtype_code / keep_dims / rank / block_dim
  - reduced_mask / total_numel / output_count / reduce_count
  - outer_size / inner_size
  - input_dims[] / input_strides[]
          |
          v
设置运行时信息
  - context->SetBlockDim(block_dim)
  - context->SetTilingKey(0)
  - SaveTiling(...)
          |
          v
推导 workspaceSize
  - block_dim == 1 -> 0
  - AllReduce -> (block_dim + 1) * 32
  - Consecutive + inner_size > 1 ->
      outputs_per_core = ceil(output_count / block_dim)
      stage_chunk_elems = AlignUpU64(outputs_per_core, align_elems)
      workspace = stage_chunk_elems * block_dim * dtype_bytes
  - Generic / LastAxis -> 0
          |
          v
输出给运行时
```

##### 3.2.1.2 Kernel 详细流程图

```text
Kernel 细化链路

reduce_log_sum_exp<<<blockDim>>>(x, axes, y, workspace, tiling)
            |
            v
GET_TILING_DATA / LoadRawTiling
  - 读取 mode_key / dtype_code / block_dim / dims / strides
            |
            v
DispatchKernel<T>
  - 按 dtype_code 选择 half / bfloat16 / float
            |
            v
FastReduceLogSumExpKernel.Init(...)
  - x_gm / y_gm SetGlobalBuffer
  - GetLogicalBlockInfo(host_block_dim)
  - 计算 tile_elems / work_elems
  - 计算 output_begin / output_end / outputs_per_core
  - 判定 use_output_staging / use_output_linear_partition
  - InitBuffer:
      in_buf / float_buf / max_buf / sum_buf / tmp_buf / out_buf
      work_buf / scalar_buf / sync_buf
  - 若有 workspace:
      绑定 sync_workspace_gm / workspace_float_gm / workspace_out_gm
            |
            v
统一入口分发
  - reduce_count == 1 -> ProcessIdentityCopy
  - mode_key == AllReduce -> ProcessAllReduce
  - mode_key == Consecutive && inner_size == 1 -> ProcessLastAxis
  - mode_key == Consecutive && inner_size > 1 -> ProcessInnerAxis
  - mode_key == Generic -> ProcessGeneric
            |
            v
ProcessIdentityCopy
  - 按输出切分到各核
  - DataCopy 对齐主体
  - 标量补齐尾部
            |
            +------------------------------------------------------+
            |                                                      |
            v                                                      v
     ProcessAllReduce                                      ProcessLastAxis
  - total_numel == 0 -> y = -Inf                         - 每核处理若干连续输出行
  - 单核 -> AccumulateStableContiguousRange              - row_elems == 0 -> -Inf
  - 多核 -> 每核处理 [begin, end)                        - row_elems == 1 -> 直接拷贝
  - 得到 partial_max / partial_sum                       - 否则:
  - 通过 workspace stable pair 串行合并                    current_max/current_sum
  - 最后一个核写最终结果                                   -> AccumulateStableContiguousRange
                                                          -> FinalizeStableLogSumExp
            |                                                      |
            +---------------------------+--------------------------+
                                        |
                                        v
                                 ProcessInnerAxis
                              - 行切分或 output_linear 切分
                              - 对每个 tile 调用 ProcessInnerTile
                              - 若 use_output_staging:
                                  先写 workspace_local_out_gm
                                  再 FinalizeStagedOutput
                                        |
                                        v
                               ProcessInnerTile 两遍扫描
                              - reduce_count == 0 -> 输出 -Inf
                              - reduce_count == 1 -> 直接拷贝
                              - 第一遍:
                                  LoadContiguousTile
                                  ConvertTileToFloat
                                  逐元素 Max 得到 max_local
                              - 第二遍:
                                  再次 Load + Convert
                                  Sub(tmp, tmp, max_local)
                                  Exp(tmp)
                                  Add(sum_local, sum_local, tmp)
                              - 收尾:
                                  Ln(sum_local)
                                  Add(sum_local, sum_local, max_local)
                                  max == -Inf 的位置覆写回 -Inf
                                  StoreOutputTile
                                        |
                                        v
                                  ProcessGeneric
                              - 先试 TryProcessSingleKeepAxisGeneric
                                复用连续 segment 的稳定累加
                              - 否则逐输出调用 ReduceGenericAt
                                内部通过 DecodeBaseOffset 反推输入基址
                                再用 UpdateStableLogSumExp 做标量稳定归约
                                        |
                                        v
                                   输出 y
```

#### 3.2.2 Host 侧设计

当前 Host 侧按贡献仓评审要求拆为三个文件：

- `op_host/reduce_log_sum_exp_def.cpp`
- `op_host/reduce_log_sum_exp_infershape.cpp`
- `op_host/arch35/reduce_log_sum_exp_tiling_arch35.cpp`

Host 侧承担以下职责：

- `def.cpp`
  - 定义输入 / 输出 / 属性约束
  - 注册动态 shape / 动态 rank 能力
- `infershape.cpp`
  - 根据 `axes` 和 `keep_dims` 推导输出 shape
  - 保证输出 dtype 与输入 dtype 一致
- `tiling.cpp`
  - 读取 `axes` tensor，并统一完成：
    - 空 `axes` 语义展开为全维
    - 负维归一化
    - 重复维去重
    - 排序
  - 解析输入 shape，生成：
    - `rank`
    - `input_dims`
    - `input_strides`
    - `total_numel`
    - `reduce_count`
    - `output_count`
    - `outer_size / inner_size`
- 根据归约模式选择 `mode_key`

当前 host 将执行模式划分为三类：

1. `AllReduce`
- `axes` 覆盖所有维度
- 输出为单元素
- 当前固定单核执行，优先稳定性

2. `Consecutive`
- 归约轴连续
- 进一步根据 `inner_size == 1` 或 `inner_size > 1` 走不同热路径
- 优先使用多核切分输出

3. `Generic`
- 非连续规约轴
- 优先保证泛化正确性
- 当输出规模足够大时，允许按输出元素做多核切分

#### 3.2.2.1 分核策略

当前分核策略的核心原则是“先稳，再扩性能”：

- 默认优先读取 AIV 核数作为 `block_dim` 上限
- 对 `task_count < block_dim` 场景主动收敛
- `AllReduce` 强制单核
- 连续规约但 `inner_size > 1` 且输出很小的场景，主动缩成单核
- 连续规约且 `inner_size > 1`、`outer_size` 较小的场景，将 `block_dim` 收敛为不超过 `outer_size` 的 2 次幂，避免逻辑 block 空洞
- `Generic` 路径在输出规模足够大时允许多核并行，每个核独立处理一段输出区间

#### 3.2.2.2 Workspace 策略

Host 只在确有必要时申请 workspace：

- 多核 `AllReduce`：为跨核归并准备小型 workspace
- 多核 `Consecutive + inner_size > 1`：为分段 stage 输出申请 workspace
- 其余场景 workspace 为 `0`

这保证了小规模和泛化路径不会无谓引入额外内存依赖。

#### 3.2.3 Kernel 侧设计

Kernel 主体文件为 `math/reduce_log_sum_exp/op_kernel/reduce_log_sum_exp.cpp`，当前重点是先建立稳定、可扩展的数值路径。

核心实现点如下：

- 统一维护 `ReduceLogSumExpTilingData`
- 通过 `mode_key` 区分：
  - `AllReduce`
  - `Consecutive`
  - `Generic`
- kernel 内部统一使用稳定版 log-sum-exp 思路：
  - `AllReduce` / `Generic` 走 stable partial merge
  - `Consecutive + inner_size == 1` 走稳定版 contiguous range 累加
  - `Consecutive + inner_size > 1` 走“两遍扫描”：
    第一遍求 tile 级逐元素最大值
    第二遍做 `exp(x - max)` 与累加
    最终做 `log(sum) + max`
- 为避免直接依赖大而重的数学库，当前实现内置：
  - `FastExp`
  - `FastLn`
  - 稳定 partial merge 逻辑

#### 3.2.3.1 数值稳定策略

直接先做 `exp` 再 `reduce_sum` 容易在大值场景溢出，因此当前实现采用稳定写法：

1. 遍历规约元素并维护最大值
2. 新值不超过当前最大值时，累加 `exp(value - current_max)`
3. 新值超过当前最大值时，先把已有部分重标定，再更新最大值
4. 最终返回：

$$
\mathrm{result} = current\_max + \log(current\_sum)
$$

这也是当前 kernel 里 `UpdateStableLogSumExp / CombineStablePartials / FinalizeStableLogSumExp` 的职责划分。

#### 3.2.3.2 路径设计

当前 kernel 已具备三类路径基础：

- `AllReduce`
  - 面向全维规约
  - 以数值稳定和跨核归并正确性为优先
- `Consecutive`
  - 面向连续规约轴
  - `inner_size == 1` 时按最后一维连续段处理
  - `inner_size > 1` 时按 tile 做逐元素稳定归约
- `Generic`
  - 通过 `DecodeBaseOffset` 回算输入地址
  - 覆盖任意非连续规约组合

其中 `Generic` 路径虽然性能不是当前主攻点，但保证了泛化正确性闭环。

### 3.3 支持硬件

当前设计与开发环境对齐：

- 目标产品：`Atlas A2 训练系列产品`
- 本机验证环境：`Ascend 910B3`

### 3.4 当前限制

- 当前仅覆盖 `ND` 格式
- 当前以 `ReduceLogSumExp` 单算子为目标，不扩展到其他衍生接口
- 图模式与完整验收材料仍在后续代码分支继续补齐
- 当前设计文档用于先发起华为设计评审，不代表代码分支已完成最终性能收敛

## 四、特性交叉分析

| 特性 | 当前结论 |
| :--- | :--- |
| 动态 shape | 已在 host 注册中打开 |
| 动态 rank | 已在 host 注册中打开 |
| `axes` 负维 / 重复维 | 已在 host 规范化逻辑中支持 |
| 全维规约 | 已单独建模 |
| 连续规约热路径 | 已建模，是后续重点优化方向 |
| 非连续泛化规约 | 已有 generic 兜底路径 |
| 数值稳定性 | 已采用稳定版 log-sum-exp 累加策略 |

## 五、可维可测分析

### 5.1 精度 / 性能目标

按任务书要求，目标为：

- `float32` 精度不低于 `1e-4`
- `float16 / bfloat16` 精度不低于 `1e-3`
- 性能最终需达到内置 TBE 的 `95%` 及以上

当前阶段的结论是：

- 精度实现路径已明确，稳定版 log-sum-exp 方案可支撑后续精度收敛
- 性能策略已明确，但仍需在代码分支继续做 case 驱动优化与 profiling 收敛

### 5.2 测试与演进计划

当前工程已具备：

- `examples/test_aclnn_logsumexp.cpp` 最小调用样例
- `tests/ut/op_api/test_op.py` 正确性与 profiling 入口
- `tests/ut/op_host/test_reduce_log_sum_exp_infershape.cpp` Host shape/dtype 推导单测
- `tests/st/` 下的图模式 / Host 侧 ST 入口
- `tests/ut/op_kernel/` 下的 kernel 脚手架生成入口

后续代码分支重点补齐：

- 更系统的测试用例文档
- 自验证报告
- 图模式调用验证
- 代表性性能 case 与 `msprof` 证据链

## 六、当前结论

`ReduceLogSumExp` 当前已经具备：

- 贡献仓目录形态下的原型定义
- host 路径拆分与职责划分
- `aclnn` 包装、最小调用示例与 Host 单测骨架
- kernel 稳定数值主框架
- 基础测试与 profiling 脚手架

当前设计文档分支的目标，是先把设计思路、约束边界和后续优化方向固定下来，便于先提交设计评审；完整代码与测试材料将在独立代码分支继续推进。
