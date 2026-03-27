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

以下流程图均使用 Graphviz 绘制，渲染产物与源文件一并放在 [figures](./figures/) 目录中。

### aclnn 两段式流程

图 1 `aclnnLogSumExp` 两段式执行流程
源文件：[aclnn_log_sum_exp_two_stage_flow.dot](./figures/aclnn_log_sum_exp_two_stage_flow.dot)

![aclnnLogSumExp 两段式执行流程图](./figures/aclnn_log_sum_exp_two_stage_flow.svg)

### TBE 参考链路

图 2 TBE 参考链路整体流程
源文件：[reduce_log_sum_exp_tbe_flow.dot](./figures/reduce_log_sum_exp_tbe_flow.dot)

![ReduceLogSumExp TBE 参考链路流程图](./figures/reduce_log_sum_exp_tbe_flow.svg)

### AscendC 自定义链路

图 3 AscendC 自定义实现整体流程
源文件：[reduce_log_sum_exp_ascendc_flow.dot](./figures/reduce_log_sum_exp_ascendc_flow.dot)

![ReduceLogSumExp AscendC 自定义链路流程图](./figures/reduce_log_sum_exp_ascendc_flow.svg)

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
