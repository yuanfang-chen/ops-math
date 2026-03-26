# Real

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |


## 功能说明

- 算子功能：提取复数张量的实部（real part）。对于实数类型输入，输出等于输入（恒等操作）。

- 计算公式：

$$
output_i=\text{real}(input_i)=\begin{cases}
\text{Re}(input_i), & \text{if } input_i \text{ is complex} \\
input_i, & \text{if } input_i \text{ is real}
\end{cases}
$$

- 与PyTorch对应：`torch.real()`
- 与NumPy对应：`np.real()`

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>待提取实部的输入张量。</td>
      <td>COMPLEX32, COMPLEX64, COMPLEX128, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>提取出的实部张量。</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>Tout</td>
      <td>属性</td>
      <td>可选属性，指定输出数据类型。默认值为DT_FLOAT(float32)。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 数据类型映射

| 输入类型 | 输出类型 | Tiling Key | Tout值 | 说明 |
|---------|---------|-----------|--------|------|
| COMPLEX128 | DOUBLE | - | - | 提取复数实部 (AICPU only) |
| COMPLEX32 | FLOAT16 | 1 | 1 | 提取复数实部 |
| COMPLEX64 | FLOAT | 2 | 0 | 提取复数实部 |
| FLOAT16 | FLOAT16 | 4 | 1 | 恒等操作 |
| FLOAT | FLOAT | 5 | 0 | 恒等操作 |

**注：**
- COMPLEX128 类型仅支持 AICPU 实现（其他芯片），ascend910b 的 AICore 不支持该类型。
- Tout值为数据类型枚举值（DT_FLOAT=0, DT_FLOAT16=1, DT_DOUBLE=11），可通过Tout属性可选指定输出类型。

## 约束说明

- 输入张量的shape必须与输出张量的shape相同
- 支持动态shape和动态rank
- 输入数据不能为空

## 实现说明

### 目录结构
```
real/
├── op_host/                    # Host侧实现
│   ├── real_def.cpp           # 算子定义
│   ├── real_tiling.h          # Tiling数据结构
│   ├── real_tiling.cpp        # Tiling计算实现
│   └── config/
│       └── ascend910b/
│           └── real_binary.json  # 二进制编译配置
├── op_kernel/                  # Kernel侧实现
│   ├── real.cpp               # Kernel入口
│   ├── real_kernel.h          # Kernel模板类实现
│   └── real_tiling_data.h     # Tiling数据结构定义
└── tests/ut/                   # 单元测试
    ├── op_host/
    │   └── test_real_tiling.cpp
    └── op_kernel/
        └── test_real.cpp
```

### Tiling参数说明

**优化后的TilingData结构**（精简版，减少参数传递开销）：
- `totalLength`: 输入数据的总长度
- `usedCoreNum`: 实际使用的核数
- `ubOneLoopNum`: 单次循环UB可处理元素个数上限（128字节对齐向下取整）
- `perOfCore`: 每核每次循环处理元素个数
- `loopOfCore`: 每核的循环次数
- `tailOfCore`: 每核最后一次循环处理元素个数
- `tailCoreLength`: 尾核处理的总元素个数（0表示所有核负载相同）
- `tilingKey`: 算子类型标识（1=complex32, 2=complex64, 4=float16, 5=float）

**注**：物理总核数(totalCoreNum)和总UB大小(totalUbSize)在运行时从平台信息获取，不再包含在TilingData中。

### 多核处理策略
1. **分核策略**（参考range/lin_space算子）：
   - 数据量 ≤ 128：使用1核
   - 数据量 > 128：多核并行，`numOfPerCore = Align128CeilSize(totalLength / totalCoreNum)`
   - `usedCoreNum = min(AlignUp(totalLength / numOfPerCore), totalCoreNum)`

2. **分块循环策略**：
   - 根据`ubOneLoopNum`将每个核的数据分成多个loop处理
   - 每个核处理 `perOfPerCore` 个元素，循环 `loopOfPerCore` 次
   - 最后一个loop处理 `tailOfPerCore` 个元素

3. **偏移计算**：
   - 非尾核：`blockOffset = blockIdx * numOfPerCore`
   - 尾核：`blockOffset = blockIdx * numOfPerCore`（使用非尾核的numOfPerCore计算）

## 调用说明

### ACLNN API调用
参见 `examples/test_aclnn_real.cpp` 示例代码：

```cpp
#include "aclnnop/aclnn_real.h"

// 1. 获取workspace大小
aclnnStatus aclnnRealGetWorkspaceSize(const aclTensor* self,
                                      aclTensor* out,
                                      uint64_t* workspaceSize,
                                      aclOpExecutor** executor);

// 2. 执行算子
aclnnStatus aclnnReal(void* workspace,
                      uint64_t workspaceSize,
                      aclOpExecutor* executor,
                      aclrtStream stream);
```

**注意：** ACLNN API使用`self`和`out`作为参数名，与图模式的`input`/`output`不同。

### 图模式调用
通过算子IR（参见 `examples/test_geir_real.cpp`）构图方式调用Real算子。

## 性能优化说明

基于 [AscendC算子性能优化最佳实践](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/opdevg/Ascendcopdevg/atlas_ascendc_best_practices_10_00010.html)，本算子实施了以下性能优化：

### 已实现的优化项

| 优化分类 | 优化项 | 实现说明 |
|---------|--------|----------|
| **Tiling策略** | 核间负载均衡 | 根据数据量动态调整使用的核数，确保各核负载均衡 |
| **头尾开销优化** | 设置合适的核数和算子Kernel类型 | 根据数据大小和UB容量自动选择最优核数和分块策略 |
| | 限制TilingData结构大小 | 优化TilingData结构，减少字段数量，降低参数传递开销 |
| | 避免TPipe在对象内创建和初始化 | 使用静态TPipe引用，避免每次调用时的初始化开销 |
| | 核函数内删除Workspace相关冗余操作 | 标记workspace参数为未使用，避免冗余操作 |
| **流水编排** | 使能DoubleBuffer | 在ComplexTiling和RealIdentity处理中都实现了DoubleBuffer模式，实现数据传输与计算重叠 |
| **内存访问** | 尽量一次搬运较大的数据块 | 设置MIN_TRANSFER_BLOCK_ELEMENTS最小传输块大小，通过调整核数确保每次传输足够大的数据块 |
| | 设置合理的L2 CacheMode | 配置输入为只读缓存模式，输出为写穿透缓存模式 |
| | 算子与高阶API共享临时Buffer | 对于实数类型的恒等操作，使用TQueBind复用VECIN和VECOUT缓冲区 |
| | 纯搬运类算子VECIN和VECOUT建议复用 | RealIdentity模式下使用TQueBind复用缓冲区 |

### 性能优化细节

1. **DoubleBuffer实现**：
   - ComplexTiling: 在处理当前数据块的同时预取下一块数据
   - RealIdentity: 在复制当前数据块的同时预取下一块数据
   - 使用DOUBLE_BUFFER_NUM=2启用双缓冲模式

2. **TilingData结构优化**：
   - 原结构包含14个字段，优化后减少到9个字段
   - 移除了totalCoreNum和totalUbSize（可在运行时从平台信息获取）
   - 合并了尾核参数，使用tailCoreLength统一表示

3. **数据块传输优化**：
   - 最小传输块大小为512字节
   - 通过动态调整使用的核数来保证每次传输足够大的数据块
   - 所有数据块都按128字节对齐，确保高效传输

4. **缓存优化**：
   - 输入数据使用只读缓存策略
   - 输出数据使用写穿透缓存策略
   - 减少不必要的缓存一致性开销

## 参考文献

- [PyTorch torch.real](https://pytorch.org/docs/stable/generated/torch.real.html)
- [NumPy np.real](https://numpy.org/doc/stable/reference/generated/numpy.real.html)
- [AscendC编程指南](https://www.hiascend.com/document)
- [AscendC算子性能优化最佳实践](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/opdevg/Ascendcopdevg/atlas_ascendc_best_practices_10_00010.html)
