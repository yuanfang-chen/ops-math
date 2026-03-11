# Real

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    √     |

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
- `totalCoreNum`: 物理总核数
- `totalUbSize`: 总UB可用大小
- `totalLength`: 输入数据的总长度
- `usedCoreNum`: 实际使用的核数
- `ubOneLoopNum`: 单次循环UB可处理元素个数上限（128字节对齐向下取整）
- `numOfPerCore`: 非尾核处理元素个数（128字节对齐向上取整）
- `loopOfPerCore`: 非尾核中loop次数
- `perOfPerCore`: 非尾核中非尾loop每次处理元素个数
- `tailOfPerCore`: 非尾核中尾loop处理元素个数
- `numOfTailCore`: 尾核处理元素个数
- `loopOfTailCore`: 尾核中loop次数
- `perOfTailCore`: 尾核中非尾loop每次处理元素个数
- `tailOfTailCore`: 尾核中尾loop处理的元素个数
- `tilingKey`: 算子类型标识（1=complex32, 2=complex64, 4=float16, 5=float）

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

## 参考文献

- [PyTorch torch.real](https://pytorch.org/docs/stable/generated/torch.real.html)
- [NumPy np.real](https://numpy.org/doc/stable/reference/generated/numpy.real.html)
- [AscendC编程指南](https://www.hiascend.com/document)
