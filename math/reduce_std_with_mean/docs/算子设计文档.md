# ReduceStdWithMean 算子设计文档

## 一、需求背景

### 1.1 需求来源

本需求来源于社区任务，目标是在昇腾 NPU 上使用 Ascend C 实现与内置 `ReduceStdWithMean` 语义对齐的自定义算子工程，并在通过华为验收后迁入 `SampleCode/ops-math`。

### 1.2 背景介绍

#### 1.2.1 参考实现与资料路径

当前设计严格以本机 CANN 环境中的内置 TBE 实现和算子信息库为参考，关键路径如下：

- TBE 动态实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_std_with_mean.py`
- TBE 静态实现：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/reduce_std_with_mean.py`
- 算子原型：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h`
  - `REG_OP(ReduceStdWithMean)` 位于 `1494` 行附近
- 算子信息库：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`
  - `"ReduceStdWithMean"` 位于 `39025` 行附近
- 内置二进制配置：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/reduce_std_with_mean.json`

#### 1.2.2 ReduceStdWithMean 现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

根据 `reduce_ops.h` 和 `aic-ascend910b-ops-info-legacy.json`，内置 `ReduceStdWithMean` 支持：

- 输入 `x / mean`：`float16 / float32 / bfloat16`
- 输出 `y`：`float16 / float32 / bfloat16`
- 数据格式：`ND / NCHW / NHWC`
- 属性：
  - `dim: ListInt = []`
  - `unbiased: Bool = true`
  - `keepdim: Bool = false`
  - `invert: Bool = false`
  - `epsilon: Float = 0.001`
  - `correction: Int = 1`

##### 1.2.2.2 TBE 算子实现描述

从 `reduce_std_with_mean.py` 可以看出，TBE 的核心语义为：

1. 规范化 `dim`，支持负维和重复维去重。
2. `x` 和 `mean` 在 `float16 / bfloat16` 场景下先提升到 `float32`。
3. 计算 `x - mean`。
4. 计算平方差 `(x - mean)^2`。
5. 先对平方差乘以分母倒数，再做 `reduce_sum`。
6. `invert=false` 时对方差开方。
7. `invert=true` 时先加 `epsilon`，再做倒数和开方。
8. 最后把结果回写到输入 dtype。

TBE 逻辑的关键特征是：

- 语义上与 `ReduceStdWithMean` 原型完全一致。
- 支持动态 shape 和动态 rank。
- 核心数学路径统一以 `float32` 中间精度执行。

##### 1.2.2.3 TBE 算子实现流程图

```text
输入 x/mean/dim/attrs
        |
        v
规范化 dim
        |
        v
必要时将 x/mean 提升到 float32
        |
        v
diff = x - mean
        |
        v
square = diff * diff
        |
        v
按 unbiased/correction 计算分母倒数
        |
        v
square = square * inv_denom
        |
        v
对 dim 做 reduce_sum
        |
        +-------------------+
        |                   |
        v                   v
  invert = false       invert = true
        |                   |
        v                   v
     sqrt(var)       rsqrt(var + epsilon)
        \                   /
         \                 /
          v               v
          按输入 dtype 回写输出
```

## 二、需求分析

### 2.1 外部组件依赖

- Ascend C / GE 注册与 tiling 框架：
  - `register/op_def_registry.h`
  - `register/tilingdata_base.h`
  - `tiling/platform/platform_ascendc.h`
- 自动生成 `aclnn` 两段式接口：
  - 由 `msopgen` 基于 `build_backend/spec/ReduceStdWithMean.json` 生成
- CANN 编译工具链与 `build.sh`
- PyTorch NPU 运行时，仅用于本地验证链路，不属于最终 `ops-math` 最小依赖

### 2.2 内部适配模块

- `op_host/`：原型注册、shape 推导、dtype 推导、tiling 计算
- `op_kernel/`：Ascend C kernel 计算逻辑
- `build_backend/`：本地 `msopgen` 兼容构建后端
- `tests/local/`：本地 Python 回归、性能对比和 profiling
- `tests/ut/`：按 `op_api / op_host / op_kernel` 分层的自验证

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

当前自定义算子原型位于：

- `build_backend/spec/ReduceStdWithMean.json`

原型与内置 `ReduceStdWithMean` 对齐，仅算子名暂为 `ReduceStdWithMeanCustom`，便于当前独立工程生成 `aclnn` 接口：

- 输入：`x`、`mean`
- 输出：`y`
- 属性：`dim / unbiased / keepdim / invert / epsilon / correction`

#### 2.3.2 Ascend C 算子相关约束

相对内置 TBE 算子，当前版本存在以下裁剪：

- 不支持广播，要求 `mean` 与 `x` 同 shape
- 不支持 `int64 / double`
- 仅在 `ascend910b` 上完成构建和实测
- 当前验证链路只覆盖连续 Tensor

## 三、需求详细设计

### 3.1 使能方式

当前采用 `aclnn` 两段式接口使能，构建链路如下：

1. 通过 `build_backend/spec/ReduceStdWithMean.json` 生成 `Project_v2`
2. `BuildInstall.sh` 在构建前把根级 `op_host/`、`op_kernel/` 同步到 `build_backend/Project_v2`
3. 通过 `build_backend/Project_v2/build.sh` 编译并安装：
   - `libcust_opapi.so`
   - `aclnn_reduce_std_with_mean_custom.h`
4. 测试侧通过：
   - `tests/local/extension/custom_op.cpp`
   - `torch.ops.reduce_std_with_mean_ops.reduce_std_with_mean`
   - `torch.compile` 图模式适配
   验证 eager 和 graph 两条链路

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

Host 实现位于：

- `op_host/reduce_std_with_mean.cpp`
- `op_host/reduce_std_with_mean_tiling.h`

##### 3.2.1.1 分核策略

Host 根据 `dim` 形态和输出工作量动态选择分核方案：

- 连续后缀归约、前缀归约、中间连续区间归约优先使用 AIV 核
- 复杂 generic 路径优先使用 AIC 核
- `usedCoreNum` 上界来自 `GetCoreNumAiv()` / `GetCoreNumAic()`
- 当每核工作量不足一个 cache line 时，会主动缩减 `usedCoreNum`，避免输出切分过碎
- 小输出的 middle-contiguous 场景进一步限制分核数，避免多核同步开销大于收益

##### 3.2.1.2 数据分块和内存优化策略

Host 通过 UB 容量、dtype 字节数和中间缓冲需求动态计算 tile 大小：

$$
\mathrm{workBytesPerElem}=2 \times \mathrm{dtypeBytes} + 2 \times sizeof(float)
$$

$$
\mathrm{availableUb}=
\begin{cases}
\mathrm{ubSize}-32768, & ubSize > 32768 \\
\mathrm{ubSize}/2, & \text{otherwise}
\end{cases}
$$

$$
\mathrm{tileElems} = \mathrm{AlignDown}\left(
\min\left(\frac{\mathrm{availableUb}}{\mathrm{workBytesPerElem}}, 4096\right),
\frac{32}{\mathrm{dtypeBytes}}
\right)
$$

同时在 tiling 中记录：

- `tileElems`
- `tailElems`
- `outputElems`
- `reduceElems`
- `outerElems / innerElems`
- `workspaceStrideElems / workspaceTotalElems`

当前版本的小输出安全写回已经不再占用 GM workspace，`workspaceSize[0] = 0`。

##### 3.2.1.3 tilingKey 规划策略

虽然最终 `context->SetTilingKey(0)`，但 kernel 内部仍依据 tiling 数据字段进行路径分流。Host 侧内部规划了如下逻辑分支：

- `CONTIGUOUS_SMALL`：连续后缀归约且 `reduceElems <= tileElems`
- `CONTIGUOUS_STREAM`：连续后缀归约且 `reduceElems > tileElems`
- `PREFIX_STREAM`：前缀连续归约
- `MIDDLE_STREAM`：中间连续区间归约
- `GENERIC_TAIL`：最后一维仍连续或小规模 generic
- `GENERIC_SCALAR`：全量泛化兜底

这样做的目的不是依赖多 kernel 入口，而是把所有路径选择压缩到一套 kernel 中，降低 build 和回归复杂度。

#### 3.2.2 Kernel 侧设计

Kernel 实现位于：

- `op_kernel/reduce_std_with_mean.cpp`

##### 3.2.2.1 kernel 侧实现描述

Kernel 入口根据 tiling 数据在以下路径间分流：

- `ProcessContiguous`
- `ProcessPrefix`
- `ProcessMiddleContiguous`
- `ProcessGenericTail`
- `ProcessGeneric`

关键实现点如下：

1. `LoadLocal` 对齐主体优先使用 `DataCopy`，未对齐部分使用 `DataCopyPad` 或少量标量补尾。
2. 所有路径统一把 `float16 / bfloat16` 提升到 `float32` 进行中间计算。
3. 连续热路径统一调用官方 `ReduceSum<float>` 做向量归约。
4. `invert=false` 走 `Sqrt`。
5. `invert=true` 走 `Rsqrt`。
6. middle-contiguous + small-inner 场景单独做了 `ProcessMiddleContiguousSmallInner`，解决小输出场景多核写回抖动。
7. generic-tail 场景优先把最后一维连续段重新拉回向量路径，纯标量逻辑只保留给最复杂场景。

##### 3.2.2.2 Ascend C 实现流程图

```text
读取 tiling 数据
      |
      v
根据 isContiguous / isReducePrefix / isReduceMiddleContiguous 选择路径
      |
      +--> ProcessContiguous
      |
      +--> ProcessPrefix
      |
      +--> ProcessMiddleContiguous
      |
      +--> ProcessGenericTail
      |
      '--> ProcessGeneric
                |
                v
        x/mean 搬入 UB
                |
                v
      Cast -> Sub -> Mul -> ReduceSum
                |
                v
       invDenom / epsilon / invert 分支
                |
                v
        Sqrt 或 Rsqrt
                |
                v
            写回 y
```

##### 3.2.2.3 Ascend C 实现流程与 TBE 流程差异

语义层面，本实现与 TBE 保持一致；差异主要体现在工程化和性能路径组织方式上：

| 对比项 | TBE 实现 | 当前 Ascend C 实现 | 原因 |
| :--- | :--- | :--- | :--- |
| 中间表达 | DSL 形式表达 `vsub/vmul/vsqrt/vrec/reduce_sum` | 显式 Ascend C kernel 路径和分支函数 | Ascend C 需要显式组织搬运、向量计算和分核 |
| 分核策略 | 由 TBE 编译器和 kernel 模板综合决策 | Host 显式计算 `usedCoreNum` | 性能比赛场景需要更可控的分核策略 |
| 连续/非连续路径 | 主要由 TBE 图编译后落入不同内核实现 | 统一 kernel 内部分流 | 降低 build 管理复杂度，便于泛化回归 |
| 搬运策略 | 由 TBE 自动生成 | 手工实现 `DataCopy/DataCopyPad/标量补尾` | 解决 32B 对齐与尾块效率问题 |
| workspace 策略 | 依赖内置实现 | 当前版本将小输出安全写回优化为无 GM workspace | 降低额外内存依赖和同步复杂度 |

### 3.3 支持硬件

当前版本按任务书要求，在以下硬件范围内设计并验证：

- `Atlas A2 训练系列产品 / Atlas A2 推理系列产品`
- 本机实测：`Ascend 910B3`

### 3.4 算子约束限制

- 仅支持 `float16 / float32 / bfloat16`
- 仅支持 `ND / NCHW / NHWC`
- 当前不支持广播
- 当前验证范围内仅支持连续 Tensor
- 当前仅完成 `ascend910b` 配置
- `mean` 必须与 `x` 同 dtype、同 format、同 shape

## 四、特性交叉分析

| 特性 | 结论 |
| :--- | :--- |
| 动态 shape | 支持，原型和信息库均启用动态 shape |
| 动态 rank | 支持，信息库中 `dynamicRankSupport=true` |
| eager `aclnn` | 已完成闭环 |
| 图模式 | 已完成 custom / builtin 对照验证 |
| 精度 | 中间统一 `float32`，满足任务书精度门限 |
| 性能 | 本地 12 个代表性 case 全部达到 `>= builtin 95%` 判定线 |

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 项目 | 标准 | 当前状态 |
| :--- | :--- | :--- |
| `float32` 精度 | `1e-4` | 已满足 |
| `float16` 精度 | `1e-3` | 已满足 |
| `bfloat16` 精度 | `1e-3` | 已满足 |
| 性能 | 不低于内置 TBE 的 `95%` | 本地 12 个代表性 case 已满足 |

### 5.2 兼容性分析

- 与内置 `ReduceStdWithMean` 的输入、输出和属性语义保持一致。
- 当前自定义工程的对外接口名为 `ReduceStdWithMeanCustom` / `aclnnReduceStdWithMeanCustom`，后续迁入 `ops-math` 时再按仓内命名规范统一。
- 当前比赛环境保留了 `tests/local/` 和 `build_backend/` 两层本地兼容结构；最终迁入 `ops-math` 时，主要提交面应收敛到 `op_host/`、`op_kernel/`、`tests/ut`、`tests/st`、`docs/` 和根级 `README/CMakeLists.txt`。
