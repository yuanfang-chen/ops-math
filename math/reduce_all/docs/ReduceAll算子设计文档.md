# ReduceAll 算子设计文档

## 1. 设计目标

按照 [ReduceAll算子开发任务.md](/workspace/ReduceAll/ReduceAll算子开发任务.md) 要求，实现与内置 `ReduceAll` 对齐的 Ascend C 算子工程，并在 910B3 环境下具备：

- 正确的原型定义
- 完整的 host tiling 和 kernel 实现
- 完整的 aclnn 调用验证
- 可扩展的性能 profiling 能力

## 2. 原型设计

### 2.1 内置对齐

对齐内置原型：

- `x: TensorType({DT_BOOL})`
- `axes: TensorType::IndexNumberType()`
- `y: TensorType({DT_BOOL})`
- `keep_dims: Bool = false`

对应本工程：

- [ReduceAll.json](/workspace/ReduceAll/ReduceAll.json)
- [reduce_all.cpp](/workspace/ReduceAll/op_host/reduce_all.cpp)

### 2.2 值依赖输入

`axes` 在 `InferShape/Tiling` 中都参与结果形状与路径选择，因此注册为：

```cpp
.ValueDepend(REQUIRED)
```

这保证 host 侧可以根据 `axes` 的真实值计算：

- 输出 shape
- 归约 mask
- fast path / generic path 选择
- block dim 与 tile 参数

### 2.3 TBE 算子实现描述

当前内置 `ReduceAll` 的参考路径为：

- 动态 TBE：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/reduce_all.py`
- 内置 Ascend C：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/reduce_all/reduce_all.cpp`
- 算子原型：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h`
- 算子信息库：
  - `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`

从 `dynamic/reduce_all.py` 可以看出，TBE 的核心语义为：

1. 规范化 `axes`，支持空轴、负维和动态输入。
2. 将 `bool` 输入按 `int8` 口径接入。
3. 先将输入转成 `float16`。
4. 对输入做 `abs`。
5. 在指定轴上执行 `reduce_min`。
6. 将结果回写为原始 dtype。

这种实现等价于逻辑“全为真”判定：

- 只要规约范围内存在 `0/False`，`reduce_min(abs(x))` 就会得到 `0`
- 只有所有元素都为真时，结果才保持为 `1`

因此 TBE 的数学本质虽然是逻辑与，但在实现上落成了“类型转换 + 绝对值 + 最小值归约”。

### 2.4 TBE 算子实现流程图

```text
输入 x / axes / keep_dims
         |
         v
规范化 axes
         |
         v
bool/int8 输入转为 float16
         |
         v
对输入执行 abs
         |
         v
沿 axes 执行 reduce_min
         |
         v
结果 cast 回输出 dtype
         |
         v
输出 y
```

## 3. Host 侧设计

## 3.1 元信息构建

[reduce_all.cpp](/workspace/ReduceAll/op_host/reduce_all.cpp) 中构建 `ReduceAllMeta`，统一描述：

- rank / dims / strides
- 归约轴集合
- 输出维度
- `outer / reduce_numel / inner`
- 路径类型
- 多核 `block_dim`
- fast path tile 参数

## 3.2 路径划分

当前划分为三类：

1. `copy`
- `axes=[]` 时不做归约，直接搬运

2. `contiguous`
- 归约轴连续
- 按 `inner == 1` 进一步区分 tail / generic contiguous
- 优先走 UB 分块 + 向量逻辑与

3. `generic`
- 非连续归约
- 以泛化正确性优先

## 3.3 tiling 关键策略

- 基于 UB 容量动态选择 `rows_tile/reduce_tile/inner_tile`
- 基于输出工作量与 cache line 粒度选择 `block_dim`
- 通过 `AscendC::GetReduceAllMaxMinTmpSize` 查询归约临时空间

## 4. Kernel 侧设计

[reduce_all.cpp](/workspace/ReduceAll/op_kernel/reduce_all.cpp) 当前实现思路：

- 对 `bool` 数据按 `uint16` 视角组织
- 连续归约热路径使用 `AscendC::And`
- 搬运侧对齐主体走 `DataCopy`
- 尾块走少量标量修正
- 二维批量搬运场景引入整批 `GM -> UB`

设计目标是先建立“安全多核基线 + 连续归约优化路径”，再持续向内置 TBE 性能逼近。

## 5. 单算子 API 设计

### 5.1 生成物

最终对外导出：

- `aclnnReduceAllGetWorkspaceSize`
- `aclnnReduceAllTensorGetWorkspaceSize`
- `aclnnReduceAll`

### 5.2 工具链兼容层

CANN 8.5.1 下，`IndexNumberType + ValueDepend` 会导致 `opbuild` 自动生成物损坏。为保证工程可构建、可安装、可测试，引入本地后处理：

- [func.cmake](/workspace/ReduceAll/cmake/func.cmake)
- [postprocess_reduceall_autogen.py](/workspace/ReduceAll/cmake/util/postprocess_reduceall_autogen.py)

兼容层职责：

- 修复 `ops-info.ini`
- 修复 `op_proto`
- 修复 `aclnn` 头/源签名
- 保证二进制编译配置可继续走通

## 6. 测试工程设计

测试目录位于 [Tests](/workspace/ReduceAll/Tests)。

覆盖维度：

- `op_host` 脚手架验证
- `op_kernel` 产物验证
- `op_api` 符号与 eager smoke
- 固定 correctness case
- 随机 correctness case
- 非法输入 case
- 图模式 case
- 性能基线与 msprof

### 6.1 tensor axes 的测试策略

由于 `axes` 是 `ValueDepend` 输入，host 一阶段必须能直接读取其值。测试侧对 NPU `axes` 采用“保留 tensor 入口，但先镜像到 CPU 再做 `TensorGetWorkspaceSize`”的策略，以保证：

- 仍覆盖 tensor 入口
- 不退化为 `IntArray` 入口
- 避免 host 侧直接解引用 device 地址

## 7. 当前结论

当前工程已经满足：

- 原型对齐
- 工程可构建/安装
- 正确性链路完整
- profiling 链路完整

当前尚未完全满足：

- “所有核下性能不低于内置 TBE 95%”

后续优化重点：

- 连续归约场景进一步做更强的 UB 分块与向量化
- 降低小 shape 与单轴场景的固定开销
- 针对比值明显劣化的 case 做专项 profiling
