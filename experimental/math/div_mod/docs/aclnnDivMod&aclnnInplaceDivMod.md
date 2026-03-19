# aclnnDivMod&aclnnInplaceDivMod

<!--
目的：aclnn 接口说明文档。
原因：提供调用入口与约束说明，便于集成。
时间：2026-01-23。
-->

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练/推理系列（ascend910b）</term> | √ |
| 其他平台 | 未验证 |

## 功能说明

- 算子功能：计算输入张量的商与余数（Floor Division 语义）。
- 计算公式：

$$
q_i = \lfloor \frac{x_i}{y_i} \rfloor,\quad r_i = x_i - q_i \times y_i
$$

## 函数原型

- 当前仅提供 `aclnnDivMod` 两段式接口，`aclnnInplaceDivMod` 暂未实现。
- 每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用 `aclnnDivModGetWorkspaceSize` 获取 workspace 大小和执行器，再调用 `aclnnDivMod` 执行计算。

```Cpp
aclnnStatus aclnnDivModGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    aclTensor* q,
    aclTensor* r,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```Cpp
aclnnStatus aclnnDivMod(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

> 说明：`aclnnInplaceDivMod` 目前未提供 inplace 版本实现，后续可补充。

## aclnnDivModGetWorkspaceSize

- **参数说明：**
  - `x`（`aclTensor*`，输入）：被除数张量，支持 `FLOAT`、`FLOAT16`，数据格式 `ND`。
  - `y`（`aclTensor*`，输入）：除数张量，支持 `FLOAT`、`FLOAT16`，数据格式 `ND`。
  - `q`（`aclTensor*`，输出）：商输出张量，数据类型与格式需与输入约束匹配。
  - `r`（`aclTensor*`，输出）：余数输出张量，数据类型与格式需与输入约束匹配。
  - `workspaceSize`（`uint64_t*`，输出）：返回需要在 Device 侧申请的 workspace 大小。
  - `executor`（`aclOpExecutor**`，输出）：返回算子执行器，包含算子执行信息。

- **返回值：**
  - `aclnnStatus`：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。
  - 第一段接口会进行入参校验，典型报错场景包括：
    - `ACLNN_ERR_PARAM_NULLPTR`（161001）：输入/输出 tensor 或输出参数为空指针。
    - `ACLNN_ERR_PARAM_INVALID`（161002）：数据类型、数据格式不支持；`x` 与 `y` shape 不一致；输出 shape 与期望不匹配。

## aclnnDivMod

- **参数说明：**
  - `workspace`（`void*`，输入）：Device 侧申请的 workspace 地址。
  - `workspaceSize`（`uint64_t`，输入）：workspace 大小，需与第一段接口返回值一致。
  - `executor`（`aclOpExecutor*`，输入）：第一段接口返回的算子执行器。
  - `stream`（`aclrtStream`，输入）：执行算子的 stream。

- **返回值：**
  - `aclnnStatus`：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 仅支持同 shape 输入：`x.shape == y.shape`，不支持广播（Broadcasting）。
- float16 路径使用 float32 中间计算以提升精度。
- 除数为 0 时，结果遵循硬件浮点行为（可能出现 Inf/NaN）。

## 调用示例

示例代码请参考：`examples/test_aclnn_div_mod.cpp`。完整编译与运行流程可参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。
