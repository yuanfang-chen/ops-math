# aclnnAll

## 1. 接口说明

`math/reduce_all/op_api/` 提供了 `aclnnAll` 命名接口：

```cpp
aclnnStatus aclnnAllGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dim,
    bool keepdim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnAll(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);
```

## 2. 当前实现范围

| 参数名 | 输入/输出 | 说明 | 当前实现类型 |
| --- | --- | --- | --- |
| `self` | 输入 | 输入布尔 Tensor | `aclTensor(bool, ND)` |
| `dim` | 输入 | 归约轴数组 | `aclIntArray(int32/int64)` |
| `keepdim` | 输入 | 是否保留归约维度 | `bool` |
| `out` | 输出 | 输出 Tensor | `aclTensor(bool, ND)` |
| `workspaceSize` | 输出 | 需要申请的 workspace 大小 | `uint64_t` |
| `executor` | 输出 | 执行器对象 | `aclOpExecutor*` |
| `workspace` | 输入 | Device 侧 workspace 地址 | `void*` |
| `stream` | 输入 | 执行流 | `aclrtStream` |

## 3. 当前约束

- 当前实现按 `BOOL + ND` 进行验证。
- `dim` 支持负轴；host 侧会先做归一化、越界检查和重复轴检查，重复轴直接报错。
- `dim=[]` 时返回输入副本。
- 当前最大 rank 约束为 `25`。
- 当运行时无法在一阶段直接得到 `dim` 实值时，host 会回退到运行时轴的 generic 路径。

## 4. 调用流程

标准两段式调用流程：

1. 构造 `aclTensor` 输入和输出。
2. 构造 `aclIntArray` 类型的 `dim`。
3. 调用 `aclnnAllGetWorkspaceSize` 获取 `workspaceSize` 与 `executor`。
4. 在 Device 侧申请 `workspace`。
5. 调用 `aclnnAll` 执行计算。
6. 同步 `stream` 并回读输出。

完整样例见 [test_aclnn_all.cpp](../examples/test_aclnn_all.cpp)。

## 5. 相关源码

- [aclnn_all.cpp](../op_api/aclnn_all.cpp)
- [aclnn_all.h](../op_api/aclnn_all.h)
- [reduce_all.cpp](../op_api/reduce_all.cpp)
- [reduce_all.h](../op_api/reduce_all.h)
- [test_aclnn_all.cpp](../examples/test_aclnn_all.cpp)

## 6. 提交面验证入口

- `aclnn` C++ UT：[test_aclnn_all.cpp](../tests/ut/op_api/test_aclnn_all.cpp)
- `aclnn` ST JSON：[all_aclnnAll.json](../tests/st/aclnnAll/all_aclnnAll.json)

## 7. 说明

比赛阶段的独立工程还保留了更完整的 PyTorch 扩展与 profiling 验证入口；当前 `ops-math` 提交面只保留必须的接口、样例和 `ut/st` 文件。
