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

从 `dynamic/reduce_log_sum_exp.py` 可以看出，内置 TBE 的实现并不是直接按数学公式“裸算” `exp -> sum -> log`，而是先围绕目标平台可用指令能力选择兼容 dtype：

1. 优先检查 `tbe.dsl.vexp` 是否支持 `float32`。
2. 若支持，则以 `float32` 作为中间计算 dtype。
3. 若不支持，则退化到 `float16` 路径。
4. 当输入 dtype 与兼容 dtype 不一致时，先执行一次 `cast`。

在实际计算阶段，TBE 的主路径为：

1. 规范化 `axes`，并把 `keep_dims` 直接传入归约算子。
2. 若当前兼容 dtype 为 `float16`，先对输入整体减去常数 `9`。
3. 对张量执行 `vexp`。
4. 沿目标轴执行 `reduce_sum`。
5. 对规约结果执行 `vlog`。
6. 若前面走的是 `float16` 路径，则在 `log` 结果上再加回常数 `9`。
7. 若输出 dtype 与兼容 dtype 不一致，再 `cast` 回原始 dtype。

其中“先减 9、后加 9”本质上是：

$$
\log\left(\sum e^{x}\right) = 9 + \log\left(\sum e^{x - 9}\right)
$$

这一步主要用于 `float16` 路径下压缩指数输入范围，降低直接 `exp(x)` 带来的溢出风险。也就是说，TBE 的核心实现语义可以概括为“兼容 dtype 选择 + 必要 cast + 稳定化 `exp/sum/log` 链路”。

##### 1.2.2.3 TBE 算子实现流程图

```text
输入 x / axes / keep_dims
         |
         v
规范化 axes
         |
         v
选择兼容 dtype
float32 可用 -> float32
否则 -> float16
         |
         v
必要时将 x cast 到兼容 dtype
         |
         v
float16 路径预减常数 9
         |
         v
执行 vexp
         |
         v
沿 axes 执行 reduce_sum
         |
         v
执行 vlog
         |
         v
float16 路径回补常数 9
         |
         v
必要时 cast 回输出 dtype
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

#### 3.2.1 Host 侧设计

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
- 当前收敛到单核，优先保证泛化正确性

#### 3.2.1.1 分核策略

当前分核策略的核心原则是“先稳，再扩性能”：

- 默认优先读取 AIV 核数作为 `block_dim` 上限
- 对 `task_count < block_dim` 场景主动收敛
- `AllReduce` 强制单核
- `Generic` 强制单核
- 连续规约但 `inner_size > 1` 且输出很小的场景，主动缩成单核
- 连续规约且 `inner_size > 1`、`outer_size` 较小的场景，将 `block_dim` 收敛为不超过 `outer_size` 的 2 次幂，避免逻辑 block 空洞

#### 3.2.1.2 Workspace 策略

Host 只在确有必要时申请 workspace：

- 多核 `AllReduce`：为跨核归并准备小型 workspace
- 多核 `Consecutive + inner_size > 1`：为分段 stage 输出申请 workspace
- 其余场景 workspace 为 `0`

这保证了小规模和泛化路径不会无谓引入额外内存依赖。

#### 3.2.2 Kernel 侧设计

Kernel 主体文件为 `math/reduce_log_sum_exp/op_kernel/reduce_log_sum_exp.cpp`，当前重点是先建立稳定、可扩展的数值路径。

核心实现点如下：

- 统一维护 `ReduceLogSumExpTilingData`
- 通过 `mode_key` 区分：
  - `AllReduce`
  - `Consecutive`
  - `Generic`
- kernel 内部使用稳定版 log-sum-exp 累加策略：
  - 保存当前最大值 `current_max`
  - 累加 `sum(exp(x - current_max))`
  - 最终输出 `current_max + log(current_sum)`
- 为避免直接依赖大而重的数学库，当前实现内置：
  - `FastExp`
  - `FastLn`
  - 稳定 partial merge 逻辑

#### 3.2.2.1 数值稳定策略

直接先做 `exp` 再 `reduce_sum` 容易在大值场景溢出，因此当前实现采用稳定写法：

1. 遍历规约元素并维护最大值
2. 新值不超过当前最大值时，累加 `exp(value - current_max)`
3. 新值超过当前最大值时，先把已有部分重标定，再更新最大值
4. 最终返回：

$$
\mathrm{result} = current\_max + \log(current\_sum)
$$

这也是当前 kernel 里 `UpdateStableLogSumExp / CombineStablePartials / FinalizeStableLogSumExp` 的职责划分。

#### 3.2.2.2 路径设计

当前 kernel 已具备三类路径基础：

- `AllReduce`
  - 面向全维规约
  - 以数值稳定和跨核归并正确性为优先
- `Consecutive`
  - 面向连续规约轴
  - 是后续主要性能优化目标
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
