# aclnnFloorDiv

## 1. 产品支持情况

| 产品                                                         | 是否支持 |
| ------------------------------------------------------------ | -------- |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     | √        |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √        |

## 2. 功能说明

- **算子功能**：执行输入张量的逐元素除法，并对每个结果进行向下取整。

- **计算公式**：

  out=⌊xy⌋out = \left\lfloor \frac{x}{y} \right\rfloorout=⌊yx⌋

  其中 `x` 和 `y` 为输入张量，`out` 为输出张量。

## 3. 函数原型

`FloorDiv` 算子通过两段式接口调用。必须先调用 `aclnnFloorDivGetWorkspaceSize` 获取计算所需的 `workspace` 大小和包含算子计算流程的执行器，再调用 `aclnnFloorDiv` 执行计算。

```c++
aclnnStatus aclnnFloorDivGetWorkspaceSize(
  const aclTensor *x, 
  const aclTensor *y, 
  aclTensor       *out, 
  uint64_t        *workspaceSize, 
  aclOpExecutor  **executor)

```

```c++
aclnnStatus aclnnFloorDiv(
  void              *workspace, 
  uint64_t           workspaceSize, 
  aclOpExecutor     *executor, 
  const aclrtStream  stream)

```

## 4. aclnnFloorDivGetWorkspaceSize

| 参数名          | 输入/输出 | 描述                         | 数据类型                                                   | 数据格式 | 维度(shape) | 非连续Tensor |
| --------------- | --------- | ---------------------------- | ---------------------------------------------------------- | -------- | ----------- | ------------ |
| `x`             | 输入      | 待除数张量                   | `FLOAT16`, `FLOAT32`, `BFLOAT16`, `INT32`, `INT8`, `UINT8` | ND       | 0-8         | √            |
| `y`             | 输入      | 除数张量                     | `FLOAT16`, `FLOAT32`, `BFLOAT16`, `INT32`, `INT8`, `UINT8` | ND       | 0-8         | √            |
| `out`           | 输出      | 结果张量                     | `FLOAT16`, `FLOAT32`, `BFLOAT16`, `INT32`, `INT8`, `UINT8` | ND       | 0-8         | √            |
| `workspaceSize` | 输出      | 返回需要申请的工作空间大小   | -                                                          | -        | -           | -            |
| `executor`      | 输出      | 返回执行器，包含算子计算流程 | -                                                          | -        | -           | -            |

**返回值：**
 返回 `aclnnStatus`，详细的错误码请参考aclnn返回码

## 5. aclnnFloorDiv

- **参数说明：**

| 参数名          | 输入/输出 | 描述                                                    |
| --------------- | --------- | ------------------------------------------------------- |
| `workspace`     | 输入      | 在设备侧申请的工作空间内存地址                          |
| `workspaceSize` | 输入      | 工作空间大小，通过 `aclnnFloorDivGetWorkspaceSize` 获取 |
| `executor`      | 输入      | 执行器，包含算子计算流程                                |
| `stream`        | 输入      | 执行任务的 `stream`                                     |

## 6. 约束说明

- **数据类型支持**：
   当前版本支持的数据类型包括 `float16`, `float32`, `bf16`, `int32`, `int16`, `int8`, `uint8`，不支持 `int64` 类型。
- **除零处理**：
   对于 **无符号整数类型**（`uint8`），若 `y == 0`，则直接返回 `0`。
   对于其他数据类型，按标准的 `floor(x/y)` 计算。
- **广播**：
   当前版本默认不支持广播，输入张量 `x` 和 `y` 必须具有相同的形状。如果需要广播支持，需要在 Host 侧接口中处理并回落到 AICPU。

## 7. 调用说明

### 7.1 `aclnnFloorDivGetWorkspaceSize`

| 调用方式       | 调用样例                                                     | 说明                                                         |
| -------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **AICPU 调用** | `aclnnFloorDivGetWorkspaceSize(x, y, out, workspaceSize, executor)` | 用于获取计算所需的工作空间大小和执行器，确保内存与执行器的准备完毕。 |

```c++
aclnnStatus aclnnFloorDivGetWorkspaceSize(
  const aclTensor *x, 
  const aclTensor *y, 
  aclTensor       *out, 
  uint64_t        *workspaceSize, 
  aclOpExecutor  **executor)
{
    // 实现获取工作空间大小并设置执行器的代码
}

```

### 7.2 `aclnnFloorDiv`

| 调用方式       | 调用样例                                                    | 说明                                                         |
| -------------- | ----------------------------------------------------------- | ------------------------------------------------------------ |
| **AICPU 调用** | `aclnnFloorDiv(workspace, workspaceSize, executor, stream)` | 调用 `aclnnFloorDiv` 执行实际的算子计算任务。确保之前通过 `aclnnFloorDivGetWorkspaceSize` 获取的工作空间、执行器和 stream 已经准备好。 |

```c++
aclnnStatus aclnnFloorDiv(
  void              *workspace, 
  uint64_t           workspaceSize, 
  aclOpExecutor     *executor, 
  const aclrtStream  stream)
{
    // 实现算子计算的代码
}

```