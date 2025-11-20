# 【社区任务】FloorDiv 算子设计文档

## 提交位置

- 仓库：`ops-math`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/floordiv.py`（参考 `floordiv` 的 TBE Python 实现）。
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

结合 TBE 源码，`check_list = ['int8','uint8','int32','float16','float32','bfloat16']`，若平台 `api_check_support("vdiv","int64")` 则 **追加** `int64`。`input_x` 与 `input_y` 的 dtype 必须一致，否则抛错；形状经 `variable_shape` 与 `broadcast_shapes` 处理后在广播形状上计算。TBE 端并未在算子内部区分布局格式，按 ND 视图工作（format 处理由外层系统完成）。

##### 1.2.2.2 TBE 算子实现描述

TBE `floordiv` 的核心数学公式为：

\[
  \mathrm{y} = \left\lfloor rac{\mathrm{x1}}{\mathrm{x2}} 
ight
floor
\]

其中 floor 运算为向负无穷取整，需与前端框架语义保持一致。其实现流程概括如下：

1. **输入检查与广播**
   - 校验 `x1`、`x2` 的 dtype、format；
   - 通过 `shape_util.broadcast_shapes` 得到公共 shape `shape_max`；
   - 将 `x1`、`x2` 广播到 `shape_max` 上，得到 `x1_broadcast`、`x2_broadcast`。

2. **精度提升与类型处理**
   - 当输入为 `float16` 时，在计算阶段可统一提升为 `float32`，减少除法和取整的舍入误差；
   - 整型输入可根据实现选择：
     - 直接使用整型除法并结合符号修正得到 floor 结果，或
     - 把整型 cast 为 `float32` 后执行除法与 floor，再 cast 回整型；
   - 若输出 dtype 与内部计算 dtype 不一致，在结果阶段再 cast 回输出类型。

3. **逐元素除法与 floor 计算**
   - 计算 `div_tmp = x1_broadcast / x2_broadcast`；
   - 对浮点计算结果执行向下取整 `y_tmp = floor(div_tmp)`；
   - 对整型路径则根据 floor 语义对结果进行符号修正或截断。

4. **最终输出**
   - 将 `y_tmp` cast 为用户指定的输出 dtype（若有需要），得到最终 `y`；
   - 将结果写回 GM，对外返回。

对于除数为 0 的情况，TBE 一般遵循底层硬件或框架约定（如产生 Inf/NaN 或特定饱和值），本设计文档不强行重新定义，以算子任务书与实际实现为准。

##### 1.2.2.3 TBE 算子实现流程图

下图按照源码中的实际控制流，对 `floor_div` 的 TBE 实现进行了流程整理（对齐 FloorDiv 的 TBE 源码）：

```mermaid
flowchart TD
    A0["输入：input_x input_y output_z kernel_name"] --> A1["检查dtype&shape"]
    A1 --> A2["(x_shape,y_shape)=variable_shape"]
    A2 --> A3["shape_list=broadcast_shapes"]
    A3 --> A4["创建占位符tensor_x tensor_y"]
    A4 --> B0["调用floor_div_compute"]
    
    B0 --> B1["计算shape_broad=广播后形状.third"]
    B1 --> B2{"dtype_x是int64？"}
    B2 -- 是 --> B3["广播到shape_broad"]
    B3 --> B4["res=vdiv(int64,int64)"]
    B4 --> BEND["返回res"]
    
    B2 -- 否 --> B5{"需转float32？"}
    B5 -- 是 --> B6["转换→float32"]
    B6 --> B7["广播到shape_broad"]
    B5 -- 否 --> B8["直接广播"]
    
    B7 --> C0["res=vdiv(广播后x,y)"]
    B8 --> C0
    
    C0 --> C1["Ascend310且非float16？"]
    C1 -- 是 --> C2["转换→float16"]
    C1 -- 否 --> C3["保持不变"]
    
    C2 --> C4["支持floor(f32→f32)？"]
    C3 --> C4
    
    C4 -- 是 --> C5["转f32→floor→转原dtype"]
    C4 -- 否 --> C6["floor→转原dtype"]
    C5 --> BEND
    C6 --> BEND
    
    BEND --> A5["auto_schedule + build"]
```

##### 1.2.2.4 算子原型表

结合算子信息库中 `FloorDiv` 的配置，TBE 端算子原型可整理如下（仅展示与接口相关的关键信息）：

| 名称 | 方向 | 索引    | 必选 | 支持数据类型 (`dtype`)                                       | 形状 / Rank 要求                         | 其他约束                                                     |
| :--- | :--- | :------ | :--- | :----------------------------------------------------------- | :--------------------------------------- | :----------------------------------------------------------- |
| `x1` | 输入 | input0  | 是   | `float16` / `float` / `int32` / `int8` / `uint8` / `int64` / `bfloat16` | `shape: all`，支持动态 Rank / 动态 Shape | 参与广播，需与 `x2` 的 dtype 保持一致                        |
| `x2` | 输入 | input1  | 是   | `float16` / `float` / `int32` / `int8` / `uint8` / `int64` / `bfloat16` | `shape: all`，支持动态 Rank / 动态 Shape | 参与广播，需与 `x1` 的 dtype 保持一致                        |
| `y`  | 输出 | output0 | 是   | `float16` / `float` / `int32` / `int8` / `uint8` / `int64` / `bfloat16` | 与广播后结果 shape 一致                  | `op.pattern = broadcast`，`slicePattern = elemwiseBroadcast` |

算子信息库中同时声明了 `dynamicCompileStatic = true`、`dynamicRankSupport = true`、`dynamicShapeSupport = true`，表明 FloorDiv 支持静态编译场景下的动态形状与动态 Rank 能力。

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

Ascend C Kernel 侧导出入口：

```cpp
extern "C" __global__ __aicore__
void floor_div(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling);
```

模板 Kernel：

```cpp
template <typename T>
__aicore__ inline void FloorDivArrayKernel(GM_ADDR x, GM_ADDR y, GM_ADDR out, uint32_t totalLen);
```

本仓库实现为 `class Kernel<T>` 封装 `Init/Process()`，入口按 `TILING_KEY` 选择 `Kernel<float/half/bfloat16/int32/int16/int8/uint8>` 实例。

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

与归约类算子不同，FloorDiv 为逐元素算子。L0 侧 **由 tiling 决定 blockDim 与 dtype 派发 key**：

- tiling 阶段从 `GetStorageShape()->GetShapeSize()` 取得 **`totalLength`**；根据平台核数设置 **`blockDim`**；
- 通过输入 0 的 `DataType` 生成 **`tilingKey`**（FP32/FP16/BF16/INT32/INT16/INT8/UINT8）；
- 同时按 dtype 计算 **`alignNum`**（以 32 字节为块：FP32/BF16/INT32 为 8 元素对齐，FP16/INT16 为 16，INT8/UINT8 为 32）；
- Kernel 内依据 `GetBlockIdx/Num()` 做等分切片，每核处理 `[start,end)`，并按固定 tile（如 1024）遍历。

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

本算子 **启用 tilingKey**：在 tiling 中按输入 dtype 生成 KEY（`KEY_FP32/FP16/BF16/INT32/INT16/INT8/UINT8`），Kernel 入口通过 `TILING_KEY_IS(...)` 分支派发到 `Kernel<T>` 模板实例。`FloorDivTilingData` 字段为：

- `totalLength`：广播与展平后总元素数；
- `alignNum`：按 dtype 推导的 32B 对齐粒度。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

Kernel 在展平视图 `[0,totalLength)` 上逐元素执行 `FloorDivScalar<T>`：

- **浮点类型（float/half/bfloat16）**：按 `floor( (double)x / (double)y )` 计算并回写为 `T`；
- **有符号整型（int32/int16/int8）**：先做向 0 截断的整除 `q=x/y`，再根据余数 `r=x-q*y` 与被除数 `y` 的符号修正 `q`，得到 floor 结果；
- **无符号整型（uint8）**：`y==0` 返回 0，否则做无符号整除。

每核流程：

1) 依据 `blockIdx` 均分区间，按固定 `TILE`（如 1024）从 GM→UB 读入 `x_tile/y_tile`；
2) 在 UB 上调用 `FloorDivArray<T>(x, y, out, cur)` 完成逐元素计算；
3) UB→GM 写回 `out_tile`，处理最后尾块时做边界保护。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    K0["GET_TILING_DATA → totalLength, alignNum"] --> K1["根据 blockIdx/Num 计算 [start,end)"]
    K1 --> K2{"off ∈ [start,end) 以 TILE 递增"}
    K2 -- 是 --> K3["GM→UB 读 x_tile / y_tile"]
    K3 --> K4["调用 FloorDivArray<T>(x_tile, y_tile, out_tile, curLen)"]

    subgraph FloorDivArray<T>
        K4 --> S0["for i in [0,curLen): out[i] = FloorDivScalar<T>(x[i], y[i])"]
        S0 --> S1{"is_float_like<T> ?\\n(float / half / bfloat16)"}
        S1 -- 是 --> F1["xf=(float)x; yf=(float)y; qf=floor(xf / yf); 返回 (T)qf"]
        S1 -- 否 --> S2{"是无符号整数 ?"}        
        S2 -- 是 --> U1["若 y==0 返回 0；否则 x / y"]
        S2 -- 否 --> S3{"是有符号整数 ?"}        
        S3 -- 是 --> I1["q=x / y; r=x - q * y; 若 r!=0 且 sign(r)≠sign(y) 则 q--"]
        S3 -- 否 --> O1["其他类型：返回 0（理论上不会走到）"]
    end

    K4 --> K5["UB→GM 写回 out_tile"]
    K5 --> K2
    K2 -- 否 --> Kend["核完成"]
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下更具体的差异：

1. **广播与 shape 处理位置不同**
   - TBE 在 `floor_div` / `floor_div_compute` 中通过 `variable_shape` 和 `broadcast_shapes` 得到广播后的形状，并在计算图里显式插入 `broadcast`、`vdiv`、`floor` 等算子；
   - L0 / AscendC 在 Host 侧完成广播和展平，只把一维 `totalLength` 以及 `{x, y, out}` 的线性视图传给 Kernel，内核只需要在 `[0, totalLength)` 上逐元素计算，不再关心 ND 维度和 format。

2. **计算组织方式不同**
   - TBE 采用“图级算子链路”：在 TVM 图中串联 `cast → broadcast → vdiv → floor → cast`，并用 `auto_schedule + build` 生成内核；
   - AscendC 采用“块式循环 + 标量核心”的方式：Kernel 负责 tile 级别的 GM↔UB 搬运和遍历，真正的数学逻辑全部收敛到 `FloorDivArray<T>` / `FloorDivScalar<T>`，通过普通 C++ 控制流实现。

3. **dtype 处理与派发方式不同**
   - TBE 在图中根据 `dtype_x` 决定是否走 `int64` 专门路径、是否提升到 `float32` 做 `vdiv`，以及是否使用 `f322f32` 的 `floor` 路径，最后再 cast 回原 dtype；
   - AscendC 通过 tiling 中的 `TILING_KEY` 选择 `Kernel<T>` 模板实例，在 Kernel 内部统一调用 `FloorDivScalar<T>`：
     - 对浮点类型使用高精度中间结果实现 `floor(x / y)`；
     - 对有符号整型使用“向 0 截断 + 余数符号修正”的 floor 语义；
     - 对无符号整型使用“`y == 0 → 0`，否则无符号整除”的规则。

4. **除零行为控制粒度不同**
   - TBE 更依赖底层 `vdiv` 和 `floor` 的行为以及上层框架对异常值（Inf/NaN）的处理策略；
   - AscendC 在无符号整型分支上显式约定了 `y == 0` 时返回 0，其余类型遵循底层除法实现，不在内核中增加额外的分支控制。

总体而言，TBE 更偏向“图级算子”的统一实现，而 AscendC 则是围绕 `FloorDivArray<T>` / `FloorDivScalar<T>` 搭建的块式循环实现，在保持 FloorDiv 语义与 TBE 对齐的前提下，更适合 L0 场景下的 tiling、对齐和多 dtype Kernel 复用。

### 3.3 支持硬件

FloorDiv L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 / INT32 / INT64 计算路径；
- Ascend 910B~910E 系列：在上述基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

- 经广播后，输入 `x1`、`x2` 与输出 `y` 的 shape 必须完全一致；
- 不涉及轴向归约，也不依赖 `dim` 参数，所有计算为逐元素运算；
- `FloorDivTilingData` 字段为 `{ totalLength, alignNum }`；
- L0 支持 dtype：**FP32 / FP16 / BF16 / INT32 / INT16 / INT8 / UINT8**（当前实现 **不含 INT64**）；
- 输入 Tensor 需满足 L0 的连续性要求，不满足时通过 `Contiguous` 规整；
- 除零：无符号整型分支返回 0；其余类型遵循底层除法与平台行为。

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
