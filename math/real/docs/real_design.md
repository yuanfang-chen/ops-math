# Real算子方案设计详情

## 1. 概述

**算子名称**：Real  
**功能描述**：从复数张量中提取实部  
**提交Hash**：dcae97de747a15bec048863c19c4fe3d6676182b  
**提交时间**：2026-03-05  
**开发者**：alfengyuan  

## 2. 功能说明

### 2.1 功能定义

Real算子用于提取复数张量的实部：

```
y = real(x)
```

其中：
- `x`: 输入复数张量（complex64 或 complex32）
- `y`: 输出实数张量（float 或 half）

### 2.2 数学表达

对于复数 `z = a + bi`，Real算子返回其实部 `a`：

```
real(a + bi) = a
```

### 2.3 支持的数据类型

| 输入类型 | 输出类型 | 说明 |
|---------|---------|------|
| complex64 | float | 双精度复数 → 单精度浮点数 |
| complex32 | half | 单精度复数 → 半精度浮点数 |

## 3. 算法设计

### 3.1 整体架构

采用 **DAG (Directed Acyclic Graph)** 框架实现，基于 `ElementwiseSch` 调度器：

```
输入 (GM) → CopyIn → 实部提取 → CopyOut → 输出 (GM)
```

### 3.2 计算流程

1. **数据搬运**：从Global Memory (GM) 搬运到Unified Buffer (UB)
2. **实部提取**：逐元素提取复数的实部
3. **数据写回**：将结果从UB写回到GM

### 3.3 Tiling策略

采用标准的 `EleBaseTilingData` 结构：

```cpp
struct RealTilingData {
    EleBaseTilingData baseTiling;
};
```

关键参数：
- `totalLength`: 总元素个数
- `tileLength`: 每个tile处理的元素个数
- `tileNum`: tile数量
- `lastTileLength`: 最后一个tile的长度

## 4. 实现细节

### 4.1 核心代码结构

#### 4.1.1 DAG定义 (`real_dag.h`)

```cpp
template <typename T1, typename T2>
struct RealDag {
    __aicore__ static void Op(LocalTensor<T2>& dst, const LocalTensor<T1>& src, uint32_t count)
    {
        if constexpr (std::is_same<T1, complex64>::value) {
            // complex64 -> float: extract real part
            for (uint32_t i = 0; i < count; i++) {
                T2 realVal = src.GetValue(i).real();
                dst.SetValue(i, realVal);
            }
        } else if constexpr (std::is_same<T1, complex32>::value) {
            // complex32 -> half: extract real part
            for (uint32_t i = 0; i < count; i++) {
                T2 realVal = src.GetValue(i).real();
                dst.SetValue(i, realVal);
            }
        }
    }
};
```

**关键点**：
- 使用 `constexpr` 实现编译期类型分发
- 通过 `GetValue()` 获取复数元素
- 使用 `.real()` 方法提取实部
- 逐元素处理，保证数据准确性

#### 4.1.2 主入口 (`real_apt.cpp`)

```cpp
extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    TPipe pipe;
    if constexpr (std::is_same<DTYPE_X, complex64>::value) {
        ElementwiseSch<0UL, RealDag<complex64, float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, complex32>::value) {
        ElementwiseSch<0UL, RealDag<complex32, half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}
```

**关键点**：
- 使用 `ElementwiseSch` 调度器自动处理tiling和流水线
- 根据 `DTYPE_X` 自动选择对应的数据类型实现
- 无需手动管理内存和流水线同步

### 4.2 数据布局

#### 4.2.1 Complex64内存布局

```
complex64: [real0, imag0, real1, imag1, ...]
每个complex64占16字节（8字节real + 8字节imag）
```

#### 4.2.2 输出float布局

```
float: [real0, real1, real2, ...]
每个float占4字节
```

### 4.3 内存管理

使用 `ElementwiseSch` 自动管理：
- **输入队列**：`TQue<QuePosition::VECIN, BUFFER_NUM>`
- **输出队列**：`TQue<QuePosition::VECOUT, BUFFER_NUM>`
- **临时空间**：由框架自动分配

## 5. 性能优化

### 5.1 优化策略

1. **DAG框架优化**：
   - 自动tiling，充分利用UB空间
   - 自动流水线调度，隐藏内存延迟
   - 双缓冲机制，提高数据吞吐

2. **编译期优化**：
   - 使用 `constexpr` 进行编译期类型分发
   - 避免运行时类型判断开销

3. **内存访问优化**：
   - 连续内存访问模式
   - 对齐访问，提高带宽利用率

### 5.2 性能指标

| 指标 | 说明 |
|-----|------|
| 计算复杂度 | O(N) |
| 内存访问 | 1次读（complex） + 1次写（real） |
| 并行度 | 向量化处理，自动向量化 |

## 6. 测试验证

### 6.1 测试用例

#### 6.1.1 基础功能测试

```cpp
// Test 1: complex64 -> float
std::vector<std::complex<float>> input_data = {
    {1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}
};
std::vector<float> expected_output = {1.0f, 3.0f, 5.0f};
```

#### 6.1.2 边界测试

- 零虚部：`{1.0f, 0.0f}` → `1.0f`
- 零实部：`{0.0f, 2.0f}` → `0.0f`
- 负数：`{-1.5f, 2.3f}` → `-1.5f`

#### 6.1.3 大规模测试

- 形状：`{1024, 1024}`
- 元素个数：1M
- 数据类型：complex64 → float

### 6.2 测试脚本

```bash
#!/bin/bash
# test_real.sh

cd /mnt/workspace/gitCode/alfengyuan/ops-math
bash build.sh math/real

./build/math/real/examples/test_real_apt
```

### 6.3 验证方法

使用 PyTorch 作为基准：

```python
import torch

# PyTorch baseline
x = torch.tensor([1+2j, 3+4j, 5+6j], dtype=torch.complex64)
y_torch = torch.real(x)

# AscendC result
y_ascend = load_ascend_result()

# Compare
assert torch.allclose(y_torch, y_ascend, rtol=1e-5, atol=1e-7)
```

## 7. 使用示例

### 7.1 基本使用

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/real_dag.h"

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, 
                                            GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    TPipe pipe;
    if constexpr (std::is_same<DTYPE_X, complex64>::value) {
        ElementwiseSch<0UL, RealDag<complex64, float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
}
```

### 7.2 调用示例（ACLNN）

```cpp
// 1. 创建输入输出tensor
aclnnTensor input_tensor;
aclnnTensor output_tensor;
aclnnCreateTensor(&input_tensor, shape, dims, aclComplex64, ACL_FORMAT_ND);
aclnnCreateTensor(&output_tensor, shape, dims, aclFloat, ACL_FORMAT_ND);

// 2. 获取workspace大小
uint64_t workspace_size = 0;
aclnnRealGetWorkspaceSize(input_tensor, output_tensor, &workspace_size);

// 3. 分配workspace
void* workspace = nullptr;
aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);

// 4. 执行算子
aclnnReal(workspace, workspace_size, stream);

// 5. 同步
aclrtSynchronizeStream(stream);
```

## 8. 文件清单

```
math/real/
├── README.md                          # 算子说明文档
├── docs/
│   └── real_design.md                 # 方案设计详情（本文档）
├── examples/
│   ├── test_real_apt.cpp              # APT测试示例
│   └── test_aclnn_real.cpp            # ACLNN测试示例
├── op_kernel/
│   ├── CMakeLists.txt                 # 编译配置
│   ├── real_apt.cpp                   # 主入口实现
│   ├── real_struct.h                  # Tiling数据结构
│   └── arch35/
│       └── real_dag.h                 # DAG实现
├── tests/
│   ├── ut/
│   │   └── op_kernel/
│   │       └── test_real_simple.cpp   # UT测试用例
│   └── test_real.sh                   # 测试脚本
└── op_host/
    └── op_api/                        # ACLNN接口实现
```

## 9. 注意事项

### 9.1 限制条件

1. **数据类型限制**：
   - 仅支持 complex64 和 complex32 类型
   - 其他类型需要先转换为complex类型

2. **内存对齐**：
   - 输入地址需要32字节对齐
   - 输出地址需要32字节对齐

3. **形状限制**：
   - 输入和输出的形状必须相同（除最后一维）
   - 最后一维：输入是complex，输出是real

### 9.2 性能建议

1. **批次处理**：
   - 尽量处理大批量数据
   - 减少小kernel的调用次数

2. **内存布局**：
   - 使用连续内存布局
   - 避免stride访问

3. **数据类型**：
   - complex32 性能优于 complex64
   - 根据精度需求选择合适类型

## 10. 参考资料

1. [PyTorch Documentation - torch.real](https://pytorch.org/docs/stable/generated/torch.real.html)
2. [AscendC Programming Guide](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/apiref/aclcppdevg/aclcppdevg_03_0001.html)
3. [CANN Open Software License Agreement](../../LICENSE)
4. [ops-math Contribution Guide](../../CONTRIBUTING.md)

## 11. 变更历史

| 版本 | 日期 | 作者 | 变更说明 |
|-----|------|------|---------|
| v1.0 | 2026-03-05 | alfengyuan | 初始版本，实现Real算子 |

## 12. 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 Issue: https://gitcode.com/alfengyuan/ops-math/issues
- Pull Request: https://gitcode.com/alfengyuan/ops-math/pulls
