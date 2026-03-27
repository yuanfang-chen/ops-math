# aclnnLogSumExp

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :------: |
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品 | √ |

当前版本已在 Ascend 910B3 本地环境完成调用验证。

## 功能说明

- 接口功能：返回输入 Tensor 在指定维度上的指数求和对数结果，即 `log(sum(exp(x)))`。
- 计算方式：内部采用稳定形式 `max + log(sum(exp(x - max)))`，降低大范围输入时的溢出风险。
- 轴语义：
  - `dim` 为空时表示对全部维度做规约。
  - 支持负轴，内部会归一化到 `[0, rank)`。
  - 重复轴会自动去重。

## 整体流程图

### aclnn 两段式流程

```mermaid
flowchart TD
    A[aclnnLogSumExpGetWorkspaceSize] --> B[空指针检查]
    B --> C[dtype / shape / axes / keepDim 合法性检查]
    C --> D[推导期望输出 shape]
    D --> E{输入是否为空 Tensor}
    E -->|是| F[构造填充 -inf 的执行器]
    E -->|否| G[将 self 规整为连续 ND 临时张量]
    G --> H[调用 l0op::ReduceLogSumExp]
    H --> I[校验中间结果与 out 的 shape、标量语义一致]
    I --> J[必要时执行 ViewCopy 回写到 out]
    F --> K[返回 workspaceSize 与 executor]
    J --> K
    K --> L[aclnnLogSumExp]
    L --> M[从 executor 取出 kernel / tiling / workspace]
    M --> N[CommonOpExecutorRun 提交到 stream]
```

### TBE 参考链路

```mermaid
flowchart LR
    A[self] --> B[解析 axes, keepDim]
    B --> C{输入是否连续 / ND}
    C -->|否| D[Contiguous + Format Canonicalize]
    C -->|是| E[直接使用原输入]
    D --> F{是否需要升精度}
    E --> F
    F -->|fp16/bf16| G[Cast 到 fp32]
    F -->|fp32| H[保留原 dtype]
    G --> I[ReduceMax over dim]
    H --> I
    I --> J[Broadcast max 到原张量 shape]
    J --> K[Sub: x - max]
    K --> L[Exp]
    L --> M[ReduceSum over dim]
    M --> N[Ln]
    N --> O[Add: max + ln(sum)]
    O --> P{keepDim / 全维规约}
    P -->|false 且全维规约| Q[压成标量]
    P -->|其他| R[保持或压缩规约维]
    Q --> S[必要时 ViewCopy 到 out]
    R --> S
```

### AscendC 自定义链路

```mermaid
flowchart TD
    A[Host: 读取 storage shape / axes tensor / keep_dims] --> B[轴归一化: 负轴转正, 重复轴去重, 空轴转全维]
    B --> C[构造 reduced_mask]
    C --> D[推导 dims / strides / total_numel]
    D --> E[计算 output_count / reduce_count / outer_size / inner_size]
    E --> F{模式判定}
    F -->|rank 全部被规约| G[mode = AllReduce]
    F -->|连续轴且 inner_size = 1| H[mode = ConsecutiveLastAxis]
    F -->|连续轴且 inner_size > 1| I[mode = ConsecutiveInnerAxis]
    F -->|非连续轴| J[mode = Generic]
    G --> K[按 output_count 与模式修正 blockDim]
    H --> K
    I --> K
    J --> K
    K --> L[生成 tiling 数据并下发 blockDim]
    L --> M[Kernel Dispatch]

    subgraph Kernel[AscendC Kernel]
        M --> N[Init: 绑定 GM, 解析逻辑 block, 申请 TPipe/TBuf]
        N --> O{mode_key}

        O -->|AllReduce| P[每核处理 total_numel 的一段连续区间]
        P --> Q[对本段执行稳定规约, 得到 partial_max / partial_sum]
        Q --> R[通过 workspace + 核间同步串行合并稳定对]
        R --> S[最后一个参与核写回标量输出]

        O -->|ConsecutiveLastAxis| T[按输出 row 切核]
        T --> U[分 tile 加载连续尾轴]
        U --> V[ReduceMax -> x-max -> Exp -> ReduceSum -> Ln -> Add]
        V --> W[cast/store 到 y]

        O -->|ConsecutiveInnerAxis| X[按 output_linear 区间切核]
        X --> Y[根据 row_idx / inner_offset 映射到输入起点]
        Y --> Z[逐 reduce slice 加载连续 inner tile]
        Z --> AA[第一遍求 tile max]
        AA --> AB[第二遍求 shifted exp sum]
        AB --> AC[Ln(sum) + max]
        AC --> AD[cast/store 到 y]

        O -->|Generic| AE[按 output_linear 解码非规约坐标]
        AE --> AF[遍历 reduce_linear, 反解每个规约坐标]
        AF --> AG[按 strides 访问输入并做稳定规约]
        AG --> AH[写回目标输出]
    end
```

## 函数原型

`aclnnLogSumExp` 使用标准两段式接口，先获取工作区大小与执行器，再发起执行。

```cpp
aclnnStatus aclnnLogSumExpGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dim,
    bool keepDim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnLogSumExp(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 参数说明

### aclnnLogSumExpGetWorkspaceSize

| 参数名 | 输入/输出 | 说明 |
| ---- | ---- | ---- |
| `self` | 输入 | 待规约输入 Tensor。当前实现支持 `FLOAT16 / FLOAT / BFLOAT16`；推荐直接传入连续 `ND` 张量，非 `ND`/非连续输入会先被规整为连续 `ND` 临时张量。 |
| `dim` | 输入 | 规约维度，类型为 `aclIntArray`。支持空轴、负轴和重复轴去重。 |
| `keepDim` | 输入 | 是否保留被规约维度，保留时对应维度大小置为 `1`。 |
| `out` | 输出 | 输出 Tensor，数据类型必须与 `self` 完全一致，shape 必须与 `self + dim + keepDim` 推导结果一致。 |
| `workspaceSize` | 输出 | 返回运行所需的 Device 侧 workspace 大小。 |
| `executor` | 输出 | 返回包含执行流程的算子执行器。 |

### aclnnLogSumExp

| 参数名 | 输入/输出 | 说明 |
| ---- | ---- | ---- |
| `workspace` | 输入 | Device 侧 workspace 首地址。 |
| `workspaceSize` | 输入 | 第一段接口返回的 workspace 大小。 |
| `executor` | 输入 | 第一段接口返回的执行器。 |
| `stream` | 输入 | 执行该算子的流。 |

## 约束说明

- `self` 与 `out` 的数据类型必须相同，当前仅支持 `FLOAT16 / FLOAT / BFLOAT16`。
- 标量输入仅支持空 `dim`。
- `dim` 中每个轴的取值范围为 `[-rank, rank - 1]`。
- 当 `keepDim=false` 且所有维度都被规约时，输出为标量。
- 当前实现会先将非连续或非 `ND` 输入整理为连续 `ND` Tensor，再执行规约并回写到目标视图，因此功能上支持这类输入，但会引入额外搬运开销。
- 性能评估时必须确认 `aclnnLogSumExp` 实际解析到自定义 `libcust_opapi.so`；若解析到系统 `libopapi.so`，采到的是内置 TBE 复合调用链，不代表本仓自定义实现。

## 返回值

- `ACLNN_SUCCESS`：调用成功。
- `ACLNN_ERR_PARAM_NULLPTR`：`self`、`dim`、`out`、`workspaceSize` 或 `executor` 为非法空指针。
- `ACLNN_ERR_PARAM_INVALID`：输入/输出 dtype、format、轴范围或输出 shape 不符合约束。
- 其他返回码：参见 CANN `aclnn` 通用错误码定义。

## 调用示例

最小调用样例见 [examples/test_aclnn_logsumexp.cpp](../examples/test_aclnn_logsumexp.cpp)。

典型流程如下：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus ret = aclnnLogSumExpGetWorkspaceSize(
    self, dim, keepDim, out, &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY);
}

ret = aclnnLogSumExp(workspace, workspaceSize, executor, stream);
```
