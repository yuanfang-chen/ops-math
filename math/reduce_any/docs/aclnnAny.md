# aclnnAny

## 1. 接口说明

为与 `ops-math/math/reduce_any` 的文档和目录约定保持一致，根目录 `op_api/` 提供了 `aclnnAny` 命名接口：

```cpp
aclnnStatus aclnnAnyGetWorkspaceSize(
    const aclTensor *x,
    const aclIntArray *axes,
    bool keepDims,
    aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnAny(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

## 2. 当前独立工程 ABI 说明

当前独立工程真正部署到 vendor 目录中的自动生成 ABI 仍是：

```cpp
aclnnStatus aclnnReduceAnyGetWorkspaceSize(
    const aclTensor *x,
    const aclIntArray *axes,
    bool keepDims,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnReduceAny(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

根目录 [aclnn_any.cpp](/workspace/ReduceAny/op_api/aclnn_any.cpp) 的作用是：

- 为后续迁入 `ops-math` 提前补齐 `aclnnAny` 命名入口。
- 在当前独立工程中把 `aclnnAny*` 透明转发到本地 `aclnnReduceAny*`。

## 3. 参数说明

| 参数名 | 输入/输出 | 说明 | 当前实现类型 |
| --- | --- | --- | --- |
| `x` | 输入 | 输入布尔 Tensor | `aclTensor(bool, ND)` |
| `axes` | 输入 | 归约轴数组 | `aclIntArray(int64)` |
| `keepDims` | 输入 | 是否保留归约维度 | `bool` |
| `out` | 输出 | 输出 Tensor | `aclTensor(bool, ND)` |
| `workspaceSize` | 输出 | 需要申请的 workspace 字节数 | `uint64_t` |
| `executor` | 输出 | 执行器对象 | `aclOpExecutor*` |
| `workspace` | 输入 | Device 侧 workspace 地址 | `void*` |
| `stream` | 输入 | 运行流 | `aclrtStream` |

## 4. 当前约束

- 当前独立工程仅支持 `x: bool`。
- 当前 `aclnnAny/aclnnReduceAny` 正式接口按 `aclIntArray(int64)` 组织 `axes`。
- 根目录提交面仍保留 `int32/int64` 的 `axes` 定义以对齐 `ops-math`，本地 Python 测试桥接会先把 `int32/int64` 统一归一化成 `int64` 再调用 `aclnnReduceAny`。
- 当前独立工程仅支持 `ND` 格式。
- `axes` 为空时返回输入副本。
- `axes` 支持负轴和重复轴，host 侧会在推导阶段归一化并去重。

## 5. 调用流程

标准二段式调用流程：

1. 构造 `aclTensor` 输入和输出。
2. 构造 `aclIntArray` 类型的 `axes`。
3. 调用 `aclnnAnyGetWorkspaceSize` 获取 `workspaceSize` 与 `executor`。
4. 在 Device 侧申请 `workspace`。
5. 调用 `aclnnAny` 执行算子。
6. 同步 `stream` 并将结果回拷到 Host。

完整样例见 [test_aclnn_any.cpp](/workspace/ReduceAny/examples/test_aclnn_any.cpp)。

## 6. 相关源码

- [aclnn_any.cpp](/workspace/ReduceAny/op_api/aclnn_any.cpp)
- [aclnn_any.h](/workspace/ReduceAny/op_api/aclnn_any.h)
- [reduce_any.cpp](/workspace/ReduceAny/op_api/reduce_any.cpp)
- [reduce_any.h](/workspace/ReduceAny/op_api/reduce_any.h)
- [test_aclnn_any.cpp](/workspace/ReduceAny/examples/test_aclnn_any.cpp)

## 7. 本地验证入口

- eager correctness：[test_op.py](/workspace/ReduceAny/Tests/test_op.py)
- graph correctness：[test_graph.py](/workspace/ReduceAny/Tests/test_graph.py)
- 随机压测：[test_random.py](/workspace/ReduceAny/Tests/test_random.py)
- 构建安装：[BuildInstall.sh](/workspace/ReduceAny/BuildInstall.sh)
- 统一测试入口：[runtests.sh](/workspace/ReduceAny/runtests.sh)
