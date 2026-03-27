# aclnnReduceStdWithMeanCustom

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Ascend 910B3</term> 本机实测环境 | √ |
| 其他产品 | × |

## 功能说明

- 接口功能：对输入 `x` 在指定 `dim` 上计算标准差或倒标准差。
- `mean` 由上层预先计算并扩展为与 `x` 同 shape 的张量。
- 当 `keepdim=true` 时，输出保留归约维且相应维度长度为 `1`；当 `keepdim=false` 时，输出移除归约维。

计算过程如下：

$$
\mathrm{diff}=x-mean
$$

$$
\mathrm{var\_sum}=\sum_{\text{dim}}(\mathrm{diff}^2)
$$

$$
\mathrm{denom}=
\begin{cases}
\max(\mathrm{reduceElems}-\mathrm{correction},1), & unbiased=true \\
\mathrm{reduceElems}, & unbiased=false
\end{cases}
$$

$$
\mathrm{variance}=\frac{\mathrm{var\_sum}}{\mathrm{denom}}
$$

$$
y=
\begin{cases}
\sqrt{\mathrm{variance}}, & invert=false \\
\mathrm{rsqrt}(\mathrm{variance}+\epsilon), & invert=true
\end{cases}
$$

## 函数原型

当前算子使用两段式接口，必须先调用 `aclnnReduceStdWithMeanCustomGetWorkspaceSize` 获取执行器和 workspace 大小，再调用 `aclnnReduceStdWithMeanCustom` 执行计算。

```cpp
aclnnStatus aclnnReduceStdWithMeanCustomGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *mean,
    const aclIntArray *dimOptional,
    bool unbiased,
    bool keepdim,
    bool invert,
    double epsilon,
    int64_t correction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnReduceStdWithMeanCustom(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnReduceStdWithMeanCustomGetWorkspaceSize

- **参数说明**

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `x` | 输入 | 原始输入张量。 | 仅支持连续 Tensor。 | `FLOAT16`、`FLOAT`、`BFLOAT16` | `ND`、`NCHW`、`NHWC` | rank `1~16` | × |
| `mean` | 输入 | 与 `x` 同 shape 的均值张量。 | 仅支持连续 Tensor；dtype、format、shape 必须与 `x` 一致。 | `FLOAT16`、`FLOAT`、`BFLOAT16` | `ND`、`NCHW`、`NHWC` | 与 `x` 相同 | × |
| `dimOptional` | 输入 | 需要做 reduce 的维度列表。 | 支持空列表、负维、重复维；host 侧会规范化去重排序。 | `INT64` | - | 长度 `0~rank` | - |
| `unbiased` | 输入 | 是否启用修正分母。 | `true` 时分母为 `max(reduceElems-correction, 1)`。 | `BOOL` | - | - | - |
| `keepdim` | 输入 | 是否保留归约维。 | `true` 时输出 rank 不变，归约维长度置为 `1`。 | `BOOL` | - | - | - |
| `invert` | 输入 | 是否输出倒标准差。 | `false` 输出 `sqrt(variance)`；`true` 输出 `rsqrt(variance + epsilon)`。 | `BOOL` | - | - | - |
| `epsilon` | 输入 | 数值稳定项。 | 主要在 `invert=true` 时生效。 | `DOUBLE` | - | - | - |
| `correction` | 输入 | 修正值。 | 支持正数、零和负数。 | `INT64` | - | - | - |
| `out` | 输出 | 标准差或倒标准差输出张量。 | dtype、format 与 `x` 一致；shape 需与 `dim/keepdim` 推导结果一致。 | `FLOAT16`、`FLOAT`、`BFLOAT16` | `ND`、`NCHW`、`NHWC` | 由 `x/dim/keepdim` 决定 | × |
| `workspaceSize` | 输出 | 需要在 Device 侧申请的 workspace 大小。 | 当前版本通常为 `0`。 | - | - | - | - |
| `executor` | 输出 | 执行器。 | 第二段接口执行时直接复用。 | - | - | - | - |

- **返回值**

  `aclnnStatus`：返回状态码。

  第一段接口会完成入参校验，以下场景会返回参数错误：

| 返回值 | 错误码 | 描述 |
| :--- | :---: | :--- |
| `ACLNN_ERR_PARAM_NULLPTR` | `161001` | `x`、`mean`、`out`、`workspaceSize` 或 `executor` 是空指针。 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `x/mean/out` 的 dtype 或 format 不在支持范围内。 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `x` 与 `mean` 的 rank 或 shape 不一致。 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `dimOptional` 中存在越界维度。 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `out` 的 shape 与 `x/dimOptional/keepdim` 推导结果不一致。 |

## aclnnReduceStdWithMeanCustom

- **参数说明**

| 参数名 | 输入/输出 | 描述 |
| :--- | :--- | :--- |
| `workspace` | 输入 | Device 侧 workspace 地址。 |
| `workspaceSize` | 输入 | Device 侧 workspace 大小，由第一段接口获取。 |
| `executor` | 输入 | 第一段接口返回的执行器。 |
| `stream` | 输入 | 执行算子的 ACL Stream。 |

- **返回值**

  `aclnnStatus`：返回状态码。

## 约束说明

- 当前版本只支持 `float16 / float32 / bfloat16`。
- 当前版本只支持 `ND / NCHW / NHWC`。
- 当前版本要求 `mean` 已由上层扩展到与 `x` 同 shape，不支持广播。
- 当前版本只验证了连续 Tensor。
- 当前版本实测硬件为 `Ascend 910B3`，构建配置为 `ascend910b`。
- 输出 dtype 与输入 `x` 保持一致，中间累加统一提升到 `float32`。

## 调用示例

以下示例展示两段式接口的典型调用流程，示例仅用于说明调用顺序。

```cpp
#include "acl/acl.h"
#include "aclnn_reduce_std_with_mean_custom.h"

aclnnStatus RunReduceStdWithMeanCustom(const aclTensor *x,
                                       const aclTensor *mean,
                                       const aclIntArray *dim,
                                       bool unbiased,
                                       bool keepdim,
                                       bool invert,
                                       double epsilon,
                                       int64_t correction,
                                       aclTensor *out,
                                       aclrtStream stream) {
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    aclnnStatus ret = aclnnReduceStdWithMeanCustomGetWorkspaceSize(
        x, mean, dim, unbiased, keepdim, invert, epsilon, correction,
        out, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        auto aclRet = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (aclRet != ACL_SUCCESS) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    ret = aclnnReduceStdWithMeanCustom(workspace, workspaceSize, executor, stream);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    return ret;
}
```

当前工程中更完整的调用与验证链路可参考：

- `tests/local/test_op.py`
- `tests/local/test_graph.py`
- `tests/local/extension/custom_op.cpp`
