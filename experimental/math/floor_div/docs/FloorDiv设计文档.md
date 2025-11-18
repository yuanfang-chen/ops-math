# 【社区任务】FloorDiv 算子设计文档

## 提交位置

- 仓库：`ops-math`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/floordiv.py`（参考 `floordiv` 的 TBE Python 实现）。
- acLNN 接口：`ops-math/experimental/math/floor_div/op_host/op_api/aclnn_floor_divide.cpp`。
- L0 OP：`ops-math/experimental/math/floor_div/op_host/op_api/floordiv.cpp`。
- Ascend C 内核：`ops-math/experimental/math/floor_div/op_kernel/floor_div.cpp` / `ops-math/experimental/math/floor_div/op_kernel/floor_div.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

---

## 一、需求背景

### 1.1 需求来源

FloorDiv 算子是深度学习框架中常见的逐元素算术算子之一，广泛应用于索引计算、分桶分段、量化/反量化、步长控制以及部分自定义算子内部的离散化逻辑中。相比简单的除法，FloorDiv 要求对结果进行“向下取整”，需要在浮点与整型、多符号输入（含负数）等场景下保持与主流框架（如 PyTorch / TensorFlow）一致的数值行为。

现网图模式中已存在 TBE 版本 `floordiv`，但在 L0 场景中，需要一套对齐 PyTorch 等主流框架行为的 acLNN 接口与 Ascend C 内核，实现端到端训练与推理链路的一致性和高性能。

本次算子开发来自社区任务需求，目标是：

- 在 **不改变框架调用语义** 的前提下，实现 `aclnnFloorDiv` 接口；
- 复用并对齐 **TBE `floordiv` 源码** 的数值实现（包括广播与向下取整规则），保证精度与行为一致；
- 提供 L0 端专用的 **FloorDiv Ascend C 内核 + Host 封装**；
- 形成完整的设计文档，便于社区后续维护与性能优化。

### 1.2 背景介绍

#### 1.2.1 FloorDiv 算子实现优化

在深度学习和数值计算场景下，FloorDiv 主要出现在以下场合：

- 基于张量索引的“分桶 / 分段”逻辑（例如 `bucket_idx = floor_div(index, bucket_size)`）；
- 量化或步长控制中，将连续量映射到整数网格；
- 部分自定义算子中，用于计算 block id / tile id 等离散调度索引；
- 与其他整型算子（`mod` / `remainder` 等）组合使用，实现“商 + 余数”的整数分解。

FloorDiv 是 **高频调用的基础算术算子**，其行为一旦与上层框架不一致，就容易在控制流、索引计算等位置引入潜在 bug，导致结果错位甚至访问越界。因此，FloorDiv 在实现上需要重点关注：

- 对 **负数参与运算时的向下取整规则**（与 C 语言截断不同，应对齐 Python / TensorFlow 的 floor 语义）；
- 对 **整型与浮点输入** 的统一语义；
- 对 **广播、多维输入** 的支持与性能表现；
- 对 **除零场景** 的处理与上层框架约定保持一致。

TBE 版本已有较成熟实现，但偏向图模式与 TBE 调度。本次 L0 开发需要在继承 TBE 公式与行为的前提下，结合 L0 的运行时模型与 Ascend C 编程范式，对 FloorDiv 的 Host 封装与 AICore 内核进行重新设计。

#### 1.2.2 FloorDiv 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

结合 `floor_div` TBE 源码，可以明确看到其能力范围由 `check_list` 和 `check_shape` 等接口决定，具体如下：

- **数据类型（dtype）**
  - 在 `floor_div` 封装函数中，`check_list = ('int8', 'uint8', 'int32', 'float16', 'float32')`；
  - `input_x`、`input_y` 的 dtype 必须完全相同，否则会通过 `raise_err_inputs_dtype_not_equal` 抛错；
  - 计算阶段当输入 dtype 不是 `float16` 且 `vdiv` 支持 `float32` 时，会先将输入提升到 `float32` 进行除法和 `floor` 运算，最后再 cast 回原始 dtype。

- **数据格式（format）**
  - 源码中仅对 shape 做了 `para_check.check_shape`、`shape_util.broadcast_shapes` 和 `refine_shapes_for_broadcast` 处理，没有对 `format` 做显式分支；
  - 因此 TBE `floor_div` 按 CANN 通用 ND 语义工作，输入通常被视作标准 ND 张量，格式相关的转换由上层框架或算子注册侧处理，本实现不在算子内部区分 `NCHW`/`NHWC` 等专用格式。

- **广播与形状能力**
  - 通过 `shape_util.broadcast_shapes(shape_x, shape_y, ...)` 计算广播后的形状列表 `shape_list`；
  - 再用 `shape_util.refine_shapes_for_broadcast` 得到 `shape_x`、`shape_y` 的真实 placeholder 形状，计算时统一广播到 `shape_list[2]` 所代表的最终 shape，在该 shape 上逐元素执行 `floor(x / y)`。

##### 1.2.2.2 TBE 算子实现描述

TBE `floor_div` 的核心数学公式为：

\[
  \mathrm{y} = \left\lfloor \frac{\mathrm{x}}{\mathrm{y}} \right\rfloor
\]

其中 floor 运算为向负无穷取整，需与前端框架语义保持一致。结合源码，整体实现可以分为两层：

1. **封装函数 `floor_div`（dict 版接口）**

   - 通过 `input_x.get("dtype")`、`input_y.get("dtype")` 获取输入 dtype，并使用：

     ```python
     check_list = ('int8', 'uint8', 'int32', 'float16', 'float32')
     para_check.check_dtype(input_dtype_x, check_list, param_name="input_x")
     ```

     校验 `input_x`、`input_y` 的 dtype 是否在白名单中，且两者完全一致；

   - 调用 `para_check.check_shape` 校验 `shape_x`、`shape_y`，并调用

     ```python
     shape_list = shape_util.broadcast_shapes(shape_x, shape_y,
                                              param_name_input1="input_x",
                                              param_name_input2="input_y")
     ```

     得到广播后的形状信息；

   - 通过 `shape_util.refine_shapes_for_broadcast` 得到真实 placeholder 形状 `shape_x`、`shape_y`，据此创建 `data_x`、`data_y` 两个 TVM placeholder；

   - 调用 `floor_div_compute(data_x, data_y, output_z, kernel_name)` 构建计算图，并使用 `auto_schedule` + `build` 生成最终内核。

2. **核心计算函数 `floor_div_compute`（TVM 图构建）**

   - 从 `input_x`、`input_y` 的 `shape` 属性取出 `input_x_shape`、`input_y_shape`；

   - 再次调用 `shape_util.broadcast_shapes` 得到 `shape_list`，其中 `shape_list[2]` 为最终广播后的目标 shape；

   - 根据输入 dtype 决定是否提升精度：

     ```python
     if input_x.dtype != 'float16' and              tbe_platform.api_check_support("te.lang.cce.vdiv", "float32"):
         cast_x = tbe.cast_to(input_x, 'float32')
         cast_y = tbe.cast_to(input_y, 'float32')
         broadcast_x = tbe.broadcast(cast_x, shape_list[2])
         broadcast_y = tbe.broadcast(cast_y, shape_list[2])
     else:
         broadcast_x = tbe.broadcast(input_x, shape_list[2])
         broadcast_y = tbe.broadcast(input_y, shape_list[2])
     ```

     即：只要当前平台支持 `float32` 的 `vdiv`，且输入不是 `float16`，就先将输入统一提升到 `float32`，在广播后的 shape 上进行运算；

   - 使用 `tbe.vdiv(broadcast_x, broadcast_y)` 逐元素计算除法结果 `div_res`；

   - 对 `div_res` 调用 `tbe.floor(div_res)` 得到向下取整结果 `floor_res`；

   - 最后通过 `tbe.cast_to(floor_res, input_x.dtype)` 将结果 cast 回原始输入 dtype，并作为整个算子的输出。

可以看到，TBE 实现中没有“整型直接做整数除法”的分支，而是通过“必要时提升到 `float32` → 浮点除法 → floor → cast 回原 dtype”的统一路径，确保 `int8` / `uint8` / `int32` 等整数类型也能复用同一套数值逻辑。

##### 1.2.2.3 TBE 算子实现流程图

下图按照源码中的实际控制流，对 `floor_div` 的 TBE 实现进行了流程整理，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TD
    A0["输入：input_x(dict), input_y(dict), output_z, kernel_name"] --> A1["检查 dtype & shape\ncheck_dtype / check_shape"]
    A1 --> A2["shape_list = broadcast_shapes(shape_x, shape_y)"]
    A2 --> A3["shape_x, shape_y = refine_shapes_for_broadcast(shape_list[0], shape_list[1])"]
    A3 --> A4["创建 placeholder data_x, data_y"]
    A4 --> B0["调用 floor_div_compute(data_x, data_y, output_z, kernel_name)"]

    subgraph floor_div_compute
        B0 --> B1["input_x_shape, input_y_shape = shape_to_list(...)"]
        B1 --> B2["shape_list = broadcast_shapes(input_x_shape, input_y_shape)"]
        B2 --> B3{"input_x.dtype != 'float16' 且\n平台支持 vdiv(float32) ?"}
        B3 -- 是 --> B4["cast_x = cast_to(input_x, float32)\ncast_y = cast_to(input_y, float32)"]
        B4 --> B5["broadcast_x = broadcast(cast_x, shape_list[2])"]
        B4 --> B6["broadcast_y = broadcast(cast_y, shape_list[2])"]
        B3 -- 否 --> B7["broadcast_x = broadcast(input_x, shape_list[2])"]
        B3 -- 否 --> B8["broadcast_y = broadcast(input_y, shape_list[2])"]
        B5 --> B9["div_res = vdiv(broadcast_x, broadcast_y)"]
        B6 --> B9
        B7 --> B9
        B8 --> B9
        B9 --> B10["floor_res = floor(div_res)"]
        B10 --> B11["res = cast_to(floor_res, input_x.dtype)"]
    end

    B11 --> A5["auto_schedule(res) + build 内核"]
```

该流程图体现了源码中的唯一分支：**是否在 `float32` 上进行计算**，以及广播始终在 TVM/TBE 图中完成的事实，不再出现“shape 是否一致直接跳过广播”的伪分支。

---

## 二、需求分析

### 2.1 外部组件依赖

FloorDiv L0 实现依赖如下外部组件和基础库：

- **CANN Runtime / ACL**
  - 依赖 ACL 运行时提供的 `aclTensor`、`aclrtStream`、workspace 分配及算子执行接口；
  - 依赖 CommonOpExecutor 相关基础设施统一管理 workspace 与中间 Tensor 生命周期。

- **acLNN 框架**
  - 通过 `aclnnFloorDivGetWorkspaceSize` 与 `aclnnFloorDiv` 接口对外暴露算子能力；
  - 承接上层框架（如 PyTorch）传入的 Tensor、广播后的 shape 与 stream 等运行时信息。

- **编译与构建工具链**
  - Ascend C 编译器，用于将 `floordiv` Ascend C 源码编译为 AICore 可执行 kernel；
  - CMake / 编译脚本，用于将 Host 侧 C++ 源码编译并链接到算子库中。

上述依赖组件均为 CANN 体系既有模块，本算子不再新增新的外部库依赖。

### 2.2 内部适配模块

围绕 FloorDiv，L0 需要适配的内部模块主要包括：

- **Tensor 适配模块**
  - `l0op::Contiguous`：将输入 `x1`、`x2` 转换为连续内存布局，屏蔽外部 format 差异；
  - `l0op::Cast`：用于将 Ascend C 中间结果转换为用户期望的输出 dtype；
  - `l0op::ViewCopy`：用于在保持 View 语义的前提下，将计算结果拷贝到最终输出 Tensor。

- **算子封装模块**
  - `l0op::FloorDiv`：封装 AICore kernel 的 Launch 参数与属性；
  - `ADD_TO_LAUNCHER_LIST_AICORE` 宏：用于将 FloorDiv kernel 加入执行队列。

- **tiling 与调度模块**
  - `FloorDivTilingData`：与 Ascend C 头文件保持一致，包含 `elemNum`（总元素个数）、`needCoreNum`（参与计算的 AICore 数量）、`tileSize`（单次处理的元素数）等字段；
  - 内核内部根据 `elemNum` 和 `needCoreNum` 动态计算每个核的起始/结束索引，不再在 tiling 结构中显式保存 `rowsPerCore` 或 `tilingKey`。

这些模块在 CANN 中已有通用实现，本算子只需按规范接入和调用。

为便于对照头文件，这里给出 acLNN 与 L0 公共接口的原型说明（与 `aclnn_floordiv.h`、`floordiv.h` 保持一致，具体命名以实际头文件为准）：

```c
// level2: acLNN 接口
ACLNN_API aclnnStatus aclnnFloorDivGetWorkspaceSize(const aclTensor* x1,
                                                    const aclTensor* x2,
                                                    aclTensor* y,
                                                    uint64_t* workspaceSize,
                                                    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnFloorDiv(void* workspace,
                                    uint64_t workspaceSize,
                                    aclOpExecutor* executor,
                                    aclrtStream stream);
```

```cpp
// level0: L0 OP 封装接口
namespace l0op {
aclTensor* FloorDiv(const aclTensor* x1,
                    const aclTensor* x2,
                    aclOpExecutor* executor);
} // namespace l0op
```

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

Ascend C 内核的原型如下（简化后的逻辑形式）：

```cpp
__aicore__ inline void floordiv(
    GM_ADDR    x1_gm,
    GM_ADDR    x2_gm,
    GM_ADDR    y_gm,
    GM_ADDR    workspace_gm,
    GM_ADDR    tiling_data_gm)
{
    // 1. 从 tiling_data_gm 读取 FloorDivTilingData（elemNum、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 FloorDivKernel<half/float/bfloat16_t/int32/int64>
    // 3. 在 [start, end) 区间内逐元素执行 y = floor(x1 / x2) 并写回
}
```

内部通过模板类 `FloorDivKernel<T>` 针对不同数据类型分别实例化，`FloorDivTilingData` 则描述逻辑上展平后的一维视图以及每个核负责的元素区间。

#### 2.3.1 AscendC 算子相关约束

Ascend C 内核在设计上有以下关键约束：

- **维度约束**
  - 通过 `OP_CHECK_MAX_DIM` 将 Tensor 维度数限制在不超过 8 维；
  - 内核逻辑在 Host 侧将任意 ND Tensor 展平为一维数组，总元素个数记为 `elemNum`。

- **形状约束**
  - 经广播后的 `x1`、`x2` 和输出 `y` 形状必须完全一致；
  - 广播逻辑在 Host 侧完成，Ascend C 内核仅处理展平后的等长一维数组，不再直接处理形状推断。

- **dtype 约束**
  - 内核至少支持：`float16`、`float32`、`bfloat16`（如硬件支持）、`int32`、`int64`；
  - BF16 仅在 Ascend 910B~910E 等支持 BF16 的 SoC 上启用；
  - 对整型输入需保证 floor 语义，不能简单使用 C 语言向 0 截断的除法规则。

- **除零行为约束**
  - 对被除数为 0 的场景，本算子遵循框架和任务书约定，通常交由硬件指令产生相应的 Inf/NaN 或饱和值；
  - Ascend C 内核本身不引入额外的分支判断，以避免性能退化，仅在 Host 层通过单元测试验证与参考实现的一致性。

---

## 三、需求详细设计

### 3.1 使能方式

FloorDiv 在 L0 端主要通过 acLNN 框架使能，整体调用关系如下：

- 上层框架（如 PyTorch 前端）调用 `aclnnFloorDiv`；
- acLNN 接口内部构建 `aclOpExecutor`，完成参数检查、广播后的 shape 解析、Contiguous 处理与中间 Tensor 分配；
- 通过 `l0op::FloorDiv` 将算子封装为 AICore kernel 任务，并加入执行队列；
- 由 Runtime 在指定 `aclrtStream` 上调度执行。

当前主要使能方式为 **ACLNN + L0 + Ascend C** 链路，不再依赖图模式下的 TBE 调度。

### 3.2 需求总体设计

FloorDiv L0 实现整体采用“三层结构”：

1. acLNN 接口层：负责 API 对接与通用参数检查；
2. L0 OP 封装层：负责构造 AICore kernel 调用、Contiguous/Cast/ViewCopy 等辅助算子调用；
3. Ascend C 内核层：负责具体的逐元素除法与 floor 运算，实现核心数学公式。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

与 SoftmaxGrad 等归约类算子不同，FloorDiv 为逐元素算子，不涉及轴向归约，核数策略更为简洁：

- 在编译 / Tiling 阶段，根据 `elemNum`（广播后总元素个数）、数据类型与 AICore 数量综合评估，填充 `FloorDivTilingData` 中的：
  - `elemNum`：展开后的一维元素总数；
  - `needCoreNum`：参与计算的 AICore 数量；
  - `tileSize`：每核单次加载/计算的元素数量（向量长度的整数倍）。
- Host 侧不再区分 N、D 维，也无需保存 `rowStart/rowEnd`，而是在 Ascend C 内核内部通过核 ID 与 `needCoreNum` 对区间 `[0, elemNum)` 做切分。

##### 3.2.1.2 数据分块和内存优化策略

Host 侧与 LocalMemory 相关的优化主要体现在：

- **Contiguous 规整**
  - 通过 `l0op::Contiguous` 将 `x1`、`x2`、`y` 对应的输出张量规整为连续内存布局；
  - 避免在 Ascend C 内核中处理复杂 stride 逻辑，仅采用线性地址访问，提升访存效率。

- **workspace 与中间 Tensor 管理**
  - FloorDiv 本身不需要复杂中间 Tensor，但仍通过 `aclOpExecutor` 统一管理 workspace；
  - 保留 `workspace_gm` 参数以支持未来可能的扩展（如与其他算子融合或复用缓存）。

- **数据分块策略**
  - 内部通过 tiling 将 `[elemNum]` 切分为多个 `tileSize` 大小的块；
  - Ascend C 内核在 UB 中以 tile 为单位进行加载和计算，从而提高带宽利用率；
  - 对最后一个不足 `tileSize` 的尾块，通过向量掩码或标量路径进行处理，保证不越界。

##### 3.2.1.3 tilingKey 规划策略

当前版本的 Ascend C 头文件中不再显式保存 `tilingKey` 字段，而是通过模板参数 `T` 和简单 tiling 结构实现多类型复用：

- 编译阶段分别生成 `FloorDivKernel<half>`、`FloorDivKernel<float>`、`FloorDivKernel<bfloat16_t>`、`FloorDivKernel<int32_t>`、`FloorDivKernel<int64_t>` 等内核实现；
- Host 侧在调用时根据输入/输出 dtype 选择对应的模板实例，无需在 `FloorDivTilingData` 中传递 `tilingKey`；
- 如后续需要引入更复杂的 tiling 场景（例如针对不同 dtype 采用不同的 `tileSize`），可以在保持现有接口不变的前提下，在 tiling 结构或编译期宏中扩展类似 `tilingKey` 的标识位。

这种设计兼顾了接口的简洁性和后续扩展空间，与当前 L0 框架的整体设计保持一致。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

Ascend C 内核的核心目标是在展平的一维视图 `[elemNum]` 上实现如下公式：

\[
  \mathrm{y}[i] = \left\lfloor \frac{\mathrm{x1}[i]}{\mathrm{x2}[i]} \right\rfloor,\quad i \in [0, \mathrm{elemNum})
\]

实现流程为单遍扫描，按核 ID 和 `tileSize` 对总元素区间进行切分，同时在计算精度上对齐 TBE 的“尽量在 `float32` 上计算”的规则：

1. **核内区间划分**
   - 从 `FloorDivTilingData` 中读取 `elemNum`、`needCoreNum`、`tileSize`；
   - 当前核根据 `GetBlockIdx()` 计算负责的区间 `[start, end)`，通常采用均匀切分或负载均衡策略。

2. **逐 tile 计算与精度选择**
   - 对于区间 `[start, end)`，以 `tileSize` 为步长进行遍历：
     - 从 GM 加载一段连续的 `x1_tile`、`x2_tile` 至 UB；
     - 根据输入 dtype 和平台能力，选择计算精度：
       - 当输入 dtype 不是 `float16` 且硬件支持 `vdiv(float32)` 时，将 `x1_tile`、`x2_tile` 先 cast 到 `float32`，在 `float32` 上执行 `vdiv` 和 `floor`；
       - 否则，在当前 dtype 上直接执行 `vdiv` 和 `floor`；
     - 将 `floor` 结果再 cast 回输出 dtype（通常等于原始输入 dtype），写回到 GM 对应位置。

3. **尾块处理**
   - 当 `(end - start)` 不是 `tileSize` 的整数倍时，通过向量掩码或标量循环处理最后一个尾 tile；
   - 确保不会访问越界，同时保证每个元素都参与计算。

由于广播逻辑已在 Host 侧完成，Ascend C 内核只需在展平的一维等长数组上执行上述逐元素运算，不再关心原始 ND 形状与 format。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    K0["读取 FloorDivTilingData\n(elemNum, needCoreNum, tileSize)\n读取输入 dtype"] --> K1["根据 blockIdx 计算当前核负责的\n[start, end) 区间"]
    K1 --> K2{"遍历 offset ∈ [start, end)\n步长 tileSize"}
    K2 --> K3["GM→UB 加载一段 x1_tile, x2_tile"]
    K3 --> K4{"input_dtype ≠ FP16 且\n硬件支持 vdiv(FP32) ?"}
    K4 -- 是 --> K5["将 x1_tile, x2_tile\ncast 到 FP32 作为 compute_dtype"]
    K4 -- 否 --> K6["保持原始 dtype 作为 compute_dtype"]
    K5 --> K7["div_tmp = vdiv(x1_tile, x2_tile)\n(在 compute_dtype 上计算)"]
    K6 --> K7
    K7 --> K8["floor_tmp = floor(div_tmp)"]
    K8 --> K9["将 floor_tmp cast 回输出 dtype"]
    K9 --> K10["UB→GM 写回对应区间 y"]
    K10 --> K2
    K2 --> KEND["当前核处理完成，等待 Runtime 汇总"]
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下差异：

1. **广播处理位置不同**
   - TBE 将广播与计算逻辑紧耦合，在 TBE 计算图中显式使用 `broadcast` 算子；
   - L0 实现将广播能力下沉至 Host 侧与 acLNN 接口，在 Ascend C 内核中仅处理展平后一维等长数组，减少内核内部的 shape 逻辑。

2. **数据布局处理方式不同**
   - TBE 内部需要兼容多种 format 的 shape 转换与广播；
   - L0 实现依赖 Host 侧的 `Contiguous` 将输入规整为连续 ND 布局，Ascend C 内核只需处理线性地址访问。

3. **dtype 支持与派发方式不同**
   - TBE 通过统一的计算图和类型推导实现多 dtype 支持；
   - Ascend C 内核通过模板类 `FloorDivKernel<T>` 与多实例派发，不再依赖 `tilingKey` 字段，而是由 Host 在 Launch 时选择具体模板版本。

4. **除零行为处理粒度不同**
   - TBE 在某些场景可结合框架做额外检查或裁剪；
   - L0 Ascend C 内核为保证性能，在内核内部不额外插入分支，通常直接使用硬件除法指令，将除零行为交由硬件/框架约定进行处理。

整体而言，Ascend C 实现以 **对齐数值公式和广播语义** 为前提，采用更轻量的内核逻辑和更简单的访存模式，以获得更好的性能和更易维护的实现结构。

### 3.3 支持硬件

FloorDiv L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 / INT32 / INT64 计算路径；
- Ascend 910B~910E 系列：在上述基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

FloorDiv L0 算子具有如下约束：

- 经广播后，输入 `x1`、`x2` 与输出 `y` 的 shape 必须完全一致；
- 不涉及轴向归约，也不依赖 `dim` 参数，所有计算为逐元素运算；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16（视硬件而定）/ INT32 / INT64；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算；
- 对除零行为遵循框架与任务书约定，本算子不额外定义特例。

---

## 四、特性交叉分析

从系统整体角度看，FloorDiv L0 算子主要与以下模块存在交叉影响：

- **其他算术算子与广播机制**
  - FloorDiv 与 `add` / `sub` / `mul` / `div` / `mod` 等算术算子共同构成基础算术运算集合；
  - 需要与框架的广播语义完全一致，确保同一组输入在不同二元算子间组合使用时不会产生 shape 不一致或广播行为差异。

- **索引与控制流相关模块**
  - FloorDiv 在索引计算（如分桶、分组、步长计算）中广泛使用，任何语义差异都会导致索引错位；
  - 与 `gather`、`scatter`、`reshape` 等涉及索引或形状变换的算子协同时，需要保证 floor 规则与上层业务期望一致。

- **自动求导与训练链路**
  - FloorDiv 通常视为 **非连续可导或不可导算子**，在训练场景中多用于辅助索引或离散化，不直接参与梯度计算；
  - 需确认自动求导系统中对 FloorDiv 的处理逻辑（例如视为常数或不传导梯度），确保 L0 实现不会因为缺失反向算子而影响训练。

综合来看，FloorDiv 主要作用于 **前向计算与索引/控制流相关逻辑**，不会改变网络的连续部分前向推理结果，但会对整体图的控制路径与数据布局产生重要影响。

---

## 五、可测试分析

### 5.1 精度标准 / 性能标准

**精度标准**

- 与 CPU 参考实现（或高精度浮点实现）对齐：
  - 浮点输入（FP32）：最大绝对误差 `max_abs_err ≤ 1e-4`；
  - 浮点输入（FP16/BF16）：最大绝对误差 `max_abs_err ≤ 1e-3`；
  - 整型输入：输出应与参考实现完全一致（`max_abs_err = 0`），特别是在负数与混合符号场景下的 floor 行为。
- 在与 TBE `floordiv` 对比测试中，随机输入数据下的输出差异需满足上述阈值，确保 L0 实现 **精度不低于 TBE**。

**性能标准**

- 在典型使用场景下（如大规模张量上的分桶/分段计算），FloorDiv L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[batch, channels, height, width]` 上的逐元素运算、以及长向量 `[N]` 上的大规模分桶计算）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（elements/s 或 samples/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，FloorDiv L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch / TensorFlow 前端在相同输入、相同 dtype、相同广播规则下，输出结果逐元素比对一致；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或广播语义冲突；
   - 与 CPU 参考实现（例如使用 Python `torch.floor_divide` 或 `tf.math.floordiv`）在典型与极端测试样例（包含负数与 0）下保持一致。

2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试，确保算子在升级过程中行为稳定。

3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 FloorDiv 与其他精度转换算子（如 Cast、Quant/Dequant）协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上兼容性分析与测试，确保 FloorDiv L0 算子在不同框架、不同硬件平台和不同训练策略下均能稳定运行。
