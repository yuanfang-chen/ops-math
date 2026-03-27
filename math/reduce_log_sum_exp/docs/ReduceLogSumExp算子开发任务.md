# ReduceLogSumExp 算子开发任务

# 任务说明

技术标签：算子开发

# 任务描述

参考版本内置算子的TBE实现，在昇腾NPU上使用Ascend C编程语言实 现相同功能的算子。要求完成算子设计，算子开发及算子测试任务。验收 后需将该算子提交到算子开源仓。

# 任务详情

1. 参考内置算子实现，需实现相同功能，包含相同数据类型和相同数据格式，其 中int64，double数据类型可暂不支持，广播操作可暂不支持。
2. 算子性能要求持平原有 TBE实现算子，当前可暂只支持在使用所有核进行计 算时性能需不低于原有TBE算子 $9 5 \%$ 。
3. 算子设计文档需根据模板填写规范，并通过华为评审。
4. TBE参考实现：
 kernel 实现：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opbuilt-in/op_impl/ai_core/tbe/impl/dynamic/ 
```

 算子原型：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op Proto/inc/ 
```

 算子信息库：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b 
```

# 验收规则

1. 提交验收申请：联系昇腾小助手，提交以下三个交付件进行验收：
1、 开源算子仓 fork 的个人代码仓链接，每个算子含算子工程代码、算子 README文档、多个aclnn调用测试代码和多个图模式调用测试代码。
2、 测试用例文档（根据算子输入输出自行设计，覆盖所有场景，可先提交华 为检视）、测试自验证报告（参考 xxx算子自验证报告，包括每个算子多 个aclnn测试用例和图模式测试用例执行的打屏日志或截图以证明自验证 通过，整体测试通过截图，性能数据截图）。
3、 算子设计文档，参考模板。
2. 验收结果反馈：验收以提交验收申请时的代码为准，72小时内反馈验收结果， 如代码更新请重新提交验收申请，验收时间同步刷新。
3. PR 申请合入：验收通过后在算子开源仓提交 PR 申请合入。
4. 自验证用例
参考提供的 TBE 算子自行设计，验收时会使用泛化数据进行验收。

# 验收标准

精度：
float：1e-4
float16:1e-3
bfloat16:1e-3
其他数据类型无精度误差
性能：持平TBE算子性能

# 【特别注意】

1、需实现泛化功能；

# 开发环境要求

Atlas A2 训练系列产品。
如需环境请联系昇腾小助手
CANN 版本：开源仓指定 CANN 版本

# 参考内容

文档： Ascend C 算子开发文档
文档： TBE 算子开发文档
文档：算子开发接口文档
课程： Ascend C 在线课程

# TBE 整体计算流程图

```mermaid
flowchart TD
    A[输入 x / axes / keep_dims] --> B[解析 axes: 空轴转全维, 负轴转正, 重复轴去重]
    B --> C[检查输入 shape / dtype / format]
    C --> D{输入是否连续 / ND}
    D -->|否| E[执行 Contiguous 与格式规整]
    D -->|是| F[直接进入计算]
    E --> G{是否需要升精度}
    F --> G
    G -->|fp16 / bf16| H[Cast 到 fp32]
    G -->|fp32| I[保留原 dtype]
    H --> J[ReduceMax over axes]
    I --> J
    J --> K[Broadcast max 到输入形状]
    K --> L[Sub: x - max]
    L --> M[Exp]
    M --> N[ReduceSum over axes]
    N --> O[Ln]
    O --> P[Add: max + ln(sum)]
    P --> Q{keep_dims 与全维规约}
    Q -->|false 且全维规约| R[输出标量]
    Q -->|其他| S[按 keep_dims 整理输出 shape]
    R --> T[必要时 ViewCopy 到目标输出]
    S --> T
```

TBE 参考链路说明：

1. 前处理阶段负责把输入整理到通用复合算子容易处理的连续布局。
2. 数值主体采用 `max + log(sum(exp(x - max)))` 稳定公式，避免直接 `exp(x)` 时在大值输入上溢出。
3. 后处理阶段根据 `keep_dims` 决定是否保留规约轴，并把中间结果回写到用户输出。

# AscendC 整体计算流程图

```mermaid
flowchart TD
    A[Host: 读取 storage shape / axes tensor / keep_dims] --> B[axes 归一化: 空轴转全维, 负轴转正, 重复轴去重]
    B --> C[填充 dims[16] / strides[16]]
    C --> D[推导 total_numel / output_count / reduce_count / outer_size / inner_size]
    D --> E[构造 reduced_mask]
    E --> F{模式选择}
    F -->|全部维度规约| G[mode = AllReduce]
    F -->|连续规约轴且 inner_size = 1| H[mode = ConsecutiveLastAxis]
    F -->|连续规约轴且 inner_size > 1| I[mode = ConsecutiveInnerAxis]
    F -->|其余泛化场景| J[mode = Generic]
    G --> K[依据 mode / output_count / reduce_count 决定 blockDim]
    H --> K
    I --> K
    J --> K
    K --> L[保存 tiling, 设置 workspaceSize, 下发 blockDim]
    L --> M[Kernel Init: 绑定 GM, 推导逻辑 block, 初始化 TPipe/TBuf]
    M --> N{mode_key}

    subgraph AllReduce[AllReduce 路径]
        N --> O[每个核处理 total_numel 的一个连续 chunk]
        O --> P[对 chunk 做稳定规约, 产出 partial_max / partial_sum]
        P --> Q[通过 workspace + WaitPreBlock / NotifyNextBlock 串行合并]
        Q --> R[最后一个参与核写回标量输出]
    end

    subgraph LastAxis[ConsecutiveLastAxis 路径]
        N --> S[按输出 row 切核]
        S --> T[每轮取一批 row, 对每个 row 扫描 reduce_count]
        T --> U[连续加载 tile]
        U --> V[ReduceMax -> x-max -> Exp -> ReduceSum]
        V --> W[Ln(sum) + max]
        W --> X[按对齐情况 DataCopy 或标量尾写回]
    end

    subgraph InnerAxis[ConsecutiveInnerAxis 路径]
        N --> Y[按 output_linear 连续区间切核]
        Y --> Z[由 output_linear 反解 row_idx / inner_offset]
        Z --> AA[逐 reduce slice 加载连续 inner tile]
        AA --> AB[第一遍: max_local = max(max_local, current_slice)]
        AB --> AC[第二遍: sum_local += exp(current_slice - max_local)]
        AC --> AD[Ln(sum_local) + max_local]
        AD --> AE[cast 到目标 dtype 并写回]
    end

    subgraph Generic[Generic 泛化路径]
        N --> AF[按 output_linear 解码所有非规约坐标]
        AF --> AG[对每个 reduce_linear 反解规约坐标]
        AG --> AH[利用 strides 计算输入偏移]
        AH --> AI[执行稳定规约 UpdateStableLogSumExp]
        AI --> AJ[FinalizeStableLogSumExp 后写回]
    end
```

AscendC 设计要点：

1. Host 侧不直接依赖输入是否为连续 `ND`，而是把规约拓扑浓缩成 `mode_key + dims/strides + 计数信息`，让 Kernel 只关心执行形态。
2. Kernel 侧将热路径拆成 `AllReduce / ConsecutiveLastAxis / ConsecutiveInnerAxis` 三类专门实现，同时保留 `Generic` 兜底，以兼顾性能和泛化。
3. `ConsecutiveInnerAxis` 采用按输出线性区间切核，而不是仅按 `outer_size` 切分；这对 `outer_size` 较小但 `inner_size * output_count` 较大的场景更有利。

# 当前实现对齐点

1. Host 侧显式完成 axes 归一化、模式判定和 blockDim/workspace 规划，避免 kernel 内部承担过多标量密集逻辑。
2. Kernel 侧把连续热路径拆为 `AllReduce / ConsecutiveLastAxis / ConsecutiveInnerAxis` 三类专门实现，并保留 `Generic` 泛化兜底。
3. `profile` 与 `compare_tbe` 场景要求实际解析到自定义 `libcust_opapi.so`，否则测到的是系统 `libopapi.so` 所对应的内置复合链路，不能作为自定义算子性能结论。
