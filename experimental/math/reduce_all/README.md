# ReduceAll 算子

## 概述

ReduceAll 算子沿指定轴对布尔张量执行**逻辑与（AND）归约**操作。当指定轴上所有元素均为 True 时，输出 True；否则输出 False。

本算子使用 **Ascend C** 实现，支持 Ascend 910B 平台。


## 计算公式

$$y = \bigwedge_{axes} x$$

其中 $\bigwedge$ 表示逻辑与操作。

## 实现原理

由于硬件不直接支持布尔类型的 reduce_all 操作，采用等价的数值计算方式：

```
1. 将 int8 (bool) 转换为 float16
2. 取绝对值 (确保 True=1, False=0 都为非负)
3. 沿指定轴求最小值 (reduce_min)
4. 将结果转回 int8

原理：如果所有值都是 1 (True)，最小值为 1；如果有任何 0 (False)，最小值为 0
```

## 支持的平台

- Ascend 910B

## 编译

```bash
# 编译 reduce_all 算子
bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=reduce_all --experimental
```

编译产物位于 `build_out/` 目录。

## 安装

```bash
# 安装算子包
./build_out/cann-ops-math-custom_linux-aarch64.run --install-path=$ASCEND_OPP_PATH
```

## 使用示例

### C++ ACLNN 接口

```cpp
#include "aclnnop/aclnn_reduce_all.h"

// 1. 准备输入数据
std::vector<int8_t> xData = {1, 1, 1, 1, 0, 1};  // shape [2, 3]
std::vector<int32_t> axesData = {-1};             // 沿最后一维归约

// 2. 创建 aclTensor
aclTensor* x = ...;      // int8 类型
aclTensor* axes = ...;   // int32 类型
aclTensor* y = ...;      // 输出，int8 类型

// 3. 获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
bool keepDims = false;

aclnnReduceAllGetWorkspaceSize(x, axes, keepDims, y, &workspaceSize, &executor);

// 4. 执行算子
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnReduceAll(workspace, workspaceSize, executor, stream);

// 5. 同步等待结果
aclrtSynchronizeStream(stream);
```

### 示例说明

```
输入 x (shape [2, 3]):
  [1, 1, 1]  // 第一行全为 True
  [1, 0, 1]  // 第二行有一个 False

axes = [-1]  // 沿最后一维归约
keep_dims = false

输出 y (shape [2]):
  [1, 0]
  
  // 第一行: 1 AND 1 AND 1 = 1 (True)
  // 第二行: 1 AND 0 AND 1 = 0 (False)
```

## 设计特点

### 访存模式

根据数据在内存中的实际布局，支持三类访存模式：

| 模式 | 适用场景 | 特点 |
|------|---------|------|
| CONTIGUOUS | axes 包含最后若干连续维度 | burst 传输，效率最高 |
| STRIDED | axes 为中间连续维度 | 硬件处理规则跳步 |
| ARBITRARY | axes 不连续 | 灵活但开销大 |

### 计算模式

根据 reduceSize 与 tile 容量的关系：

| 模式 | 条件 | 处理方式 |
|------|------|---------|
| BATCH | reduceSize ≤ tileCapacity | 一次处理多个完整归约 |
| LARGE_SINGLE | reduceSize > tileCapacity | 分块处理大归约 |


## 性能指标

- 目标：性能不低于 TBE 算子的 95%
