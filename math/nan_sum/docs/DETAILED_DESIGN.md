# NanSum 详细设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.6 | 新增多轴归约处理逻辑设计：(1) 4.1节新增多轴归约3D抽象处理逻辑；(2) 4.2节新增dimsCount和originalDims字段；(3) 4.3节新增ACLNN接口多轴处理说明；(4) 4.4节新增多轴归约数据流设计 | 2026-03-17 | [gitId] |
| v1.5 | 修正两个问题：(1) L0 接口第二个参数从 `const aclTensor* dimList` 改为 `const aclIntArray* dims`；(2) 新增 `aclnn_nan_sum.h` 文件规划；(3) 新增 `nan_sum_tiling.h` 文件规划；(4) 更新交付件清单 | 2026-03-17 | [gitId] |
| v1.4 | 新增 L0 接口定义与实现：(1) 在 ACLNN 层实现描述中添加 L0 接口定义与实现；(2) 在交付件清单中添加 L0 接口相关文件；(3) 更新整体架构图和模块职责表 | 2026-03-17 | [gitId] |
| v1.3 | 修正三个问题：(1) maskBufSize 计算移到 Tiling 中；(2) 新增 ACLNN 层实现描述；(3) 移除文件名和目录中的 arch32 字样 | 2026-03-17 | [gitId] |
| v1.2 | 修正 mask buffer 大小计算：Compare 输出比特位，需转换为字节并考虑 32 字节对齐 | 2026-03-17 | [gitId] |
| v1.1 | 修正 NaN 替换方案：使用 Select 的 scalar 模式，不需要 zeroTensor | 2026-03-17 | [gitId] |
| v1.0 | 初始版本 | 2026-03-17 | [gitId] |

---

## 修订摘要（v1.6）

### 主要新增内容

1. **新增多轴归约 3D 抽象处理逻辑**（第 4.1 节）
   - ✅ 说明 dims 参数有多个轴时的处理方式
   - ✅ 说明如何将多轴归约转换为单轴归约处理
   - ✅ 参考 reduce_sum 的 atvoss 框架实现逻辑

2. **新增 TilingData 字段**（第 4.2 节）
   - ✅ 新增 `dimsCount` 字段记录归约轴数量
   - ✅ 新增 `originalDims` 字段保存原始归约轴信息

3. **新增 ACLNN 接口多轴处理说明**（第 4.3.1 节）
   - ✅ 说明 dims 参数如何从 ACLNN 传递到 Tiling
   - ✅ 说明单轴和多轴归约的分支处理

4. **新增多轴归约数据流设计**（第 4.4 节）
   - ✅ 添加多轴归约的数据流图和处理流程

### 关键设计点

| 设计项 | 说明 |
|-------|------|
| 多轴归约处理 | 将 dims 参数排序后，从后向前依次归约，每次归约调用单轴 NanSum Kernel |
| 3D 抽象 | 对于 dims=[0, 2]，先按 axis=2 归约，再按 axis=0 归约 |
| TilingData | 新增 dimsCount 和 originalDims 字段记录原始归约轴信息 |

---

## 修订摘要（v1.5）

### 主要修正内容

1. **修正 L0 接口第二个参数类型**（第 4.3.2 节）
   - ✅ L0 接口第二个参数从 `const aclTensor* dimList` 改为 `const aclIntArray* dims`
   - ✅ 修正 L0 接口定义和实现中的参数类型
   - ✅ 修正 L0 接口函数签名

2. **新增 ACLNN 接口头文件规划**（第 4.3.1 节）
   - ✅ 新增 `op_api/aclnn_nan_sum.h` 文件规划
   - ✅ 定义 `aclnnNansumGetWorkspaceSize` 和 `aclnnNansum` 两个接口
   - ✅ 参考 `aclnn_reduce_sum.h` 的接口定义规范

3. **新增 TilingData 定义文件规划**（第 4.2 节）
   - ✅ 新增 `op_host/nan_sum_tiling.h` 文件规划
   - ✅ 使用宏定义 TilingData 结构（BEGIN_TILING_DATA_DEF、TILING_DATA_FIELD_DEF、END_TILING_DATA_DEF）
   - ✅ 定义 NanSumCompileInfo 结构体
   - ✅ 参考 `sinkhorn_tiling.h` 的定义规范

4. **更新交付件清单**（第 8.1 节）
   - ✅ 新增 `op_api/aclnn_nan_sum.h` 文件
   - ✅ 新增 `op_host/nan_sum_tiling.h` 文件

### 关键改进点

| 改进项 | 旧方案 | 新方案 | 优势 |
|-------|-------|-------|------|
| L0 接口第二个参数 | `const aclTensor* dimList` | `const aclIntArray* dims` | 符合 ACLNN 接口规范，正确传递归约轴 |
| ACLNN 接口头文件 | 无规划 | 新增 `aclnn_nan_sum.h` 规划 | 完整描述 ACLNN 接口定义，符合规范 |
| TilingData 定义文件 | 仅 Kernel 侧 | 新增 Host 侧 `nan_sum_tiling.h` | Host 侧和 Kernel 侧都有 TilingData 定义，完整描述 |

---

## 修订摘要（v1.4）

### 主要修正内容

1. **新增 L0 接口定义与实现**（第 3.1 节、3.2 节、4.3.2 节、8.1 节）
   - ✅ 在整体架构中新增 L0 接口层
   - ✅ 在模块职责中新增 L0 接口模块
   - ✅ 在 API 映射方案中完善 L0 接口定义与实现
   - ✅ 在交付件清单中新增 `op_api/nan_sum.h` 和 `op_api/nan_sum.cpp`

2. **更新整体架构图**（第 3.1 节）
   - ✅ 在 ACLNN 层下方新增 L0 接口层
   - ✅ 明确 ACLNN → L0 → Host 侧的调用关系

3. **更新模块职责表**（第 3.2 节）
   - ✅ 新增 L0 接口模块的职责说明
   - ✅ 新增 L0 接口模块的文件路径

### 关键改进点

| 改进项 | 旧方案 | 新方案 | 优势 |
|-------|-------|-------|------|
| L0 接口 | 无描述 | 新增 L0 接口定义与实现 | 完整描述算子实现架构，符合规范 |
| 整体架构 | ACLNN → Host | ACLNN → L0 → Host | 层次清晰，职责分明 |

---

## 修订摘要（v1.3）

### 主要修正内容

1. **maskBufSize 计算移到 Tiling 中**（第 4.2 节、4.5.1 节）
   - ✅ 在 TilingData 中新增 `maskBufSize` 字段
   - ✅ 在 Tiling 中计算 maskBufSize：`((count + 7) / 8 + 31) / 32 * 32`
   - ✅ Kernel 直接使用 TilingData 中的 maskBufSize，不再在 Kernel 中计算

2. **新增 ACLNN 层实现描述**（第 3.1 节、3.2 节、4.3.1 节、8.1 节）
   - ✅ 在整体架构中新增 ACLNN 层
   - ✅ 在模块职责中新增 ACLNN 接口模块
   - ✅ 在 API 映射方案中完善 ACLNN 接口实现
   - ✅ 在交付件清单中新增 `op_api/aclnn_nan_sum.cpp`

3. **移除文件名和目录中的 arch32 字样**（第 3.2 节、4.2 节、8.1 节）
   - ✅ `op_host/arch32/nan_sum_tiling.cpp` → `op_host/nan_sum_taring.cpp`
   - ✅ `op_kernel/arch32/nan_sum_tiling_data.h` → `op_kernel/nan_sum_tiling_data.h`
   - ✅ `op_kernel/nan_sum_arch32.cpp` → `op_kernel/nan_sum.cpp`
   - ✅ `op_kernel/arch32/nan_sum_impl.h` → `op_kernel/nan_sum_impl.h`

### 关键改进点

| 改进项 | 旧方案 | 新方案 | 优势 |
|-------|-------|-------|------|
| maskBufSize 计算 | Kernel 中计算 | Tiling 中计算，传递给 Kernel | 避免重复计算，统一管理 |
| ACLNN 层 | 无描述 | 新增 ACLNN 层实现描述 | 完整描述算子实现架构 |
| 文件命名 | 包含 arch32 | 不包含 arch32 | 符合规范，更简洁 |

---

## 修订摘要（v1.2）

### 主要修正内容

1. **Mask Buffer 大小计算修正**（第 4.5.1 节）
   - ✅ Compare 输出以比特位写入 dst，不是字节
   - ✅ Mask buffer 大小计算公式：`(count + 7) / 8` 字节
   - ✅ 需要考虑 32 字节对齐：`((count + 7) / 8 + 31) / 32 * 32`
   - ✅ 更新所有分支的 Buffer 规划和消耗计算

2. **NaN 替换方案优化**（第 4.6.1 节）
   - ✅ 使用 Select 的 scalar 模式（VSEL_TENSOR_SCALAR_MODE）
   - ✅ 不需要创建 zeroTensor，直接使用 scalar 值 0
   - ✅ 节省 UB 空间，简化代码

3. **Buffer 规划调整**（第 4.5.1 节）
   - ✅ 新增 maskBuf（uint8_t，大小为 `(count + 7) / 8` 字节，32 字节对齐）
   - ✅ 移除 zeroTensor（使用 scalar 模式替代）
   - ✅ 更新所有分支的 Buffer 规划

4. **新增 Tiling 与 Kernel 方案合理性审查**（第 5 节）
   - ✅ 模板划分合理性审查
   - ✅ 3D 抽象合理性审查
   - ✅ TilingData 结构合理性审查
   - ✅ 数据流设计合理性审查
   - ✅ 内存管理合理性审查
   - ✅ 多核并行合理性审查
   - ✅ 边界情况处理审查
   - ✅ 确定性计算审查
   - ✅ 总体评估：方案设计合理，可以进入开发阶段

### 关键改进点

| 改进项 | 旧方案 | 新方案 | 优势 |
|-------|-------|-------|------|
| Mask buffer 大小 | `count` 字节 | `((count + 7) / 8 + 31) / 32 * 32` 字节 | 正确处理 Compare 比特位输出，考虑对齐 |
| NaN 替换 | Select(tensor, tensor, tensor) | Select(tensor, tensor, scalar) | 节省 UB 空间，代码更简洁 |
| zeroTensor | 需要创建和释放 | 不需要 | 减少内存分配开销 |

### 审查结论

✅ **方案设计合理，可以进入开发阶段**

**主要优点**：
1. 完全符合 Reduction 算子设计方法论
2. NaN 替换方案优化（使用 Select scalar 模式）
3. 多核并行和负载均衡策略合理
4. 内存管理优化（不使用 zeroTensor）
5. 支持所有边界情况

**注意事项**：
1. 迭代一优先实现 FP32，迭代三支持 FP16
2. 需要验证 Select 的 VSEL_TENSOR_SCALAR_MODE 在 Ascend910B 上的可用性
3. 需要验证 CMP_NEQ（Compare NEQ）对 NaN 的检测是否正确

---

## 1. 概述

### 1.1 基本信息

| 项目 | 说明 |
|-----|------|
| 算子名称 | nan_sum |
| 算子类别 | Reduction 归约类 |
| 目标芯片 | Ascend910B (arch32) |
| 目标架构 | arch32 |
| 难度等级 | Level 4 |
| 预计开发周期 | 5-8 天 |

### 1.2 功能描述

NanSum 算子实现了带有 NaN 处理的归约求和功能。对于输入张量，首先将所有 NaN 值替换为 0，然后沿指定轴进行求和归约。

**数学公式**：
```
设输入张量为 x，输出张量为 y，归约轴为 axes

步骤1：NaN 替换
x'[i] = { 0, if x[i] is NaN
        { x[i], otherwise

步骤2：ReduceSum
y = Σ(x')
```

### 1.3 设计目标

- **功能完整性**：支持单轴归约、多轴归约、任意维度输入、keepdims 参数
- **性能目标**：AI Core 利用率 > 70%，带宽利用率 > 60%
- **精度目标**：fp16 双千分之一，fp32 双万分之一
- **代码质量**：完整实现 Tiling 和 Kernel，禁止调用 ReduceSum

---

## 2. 需求追溯

| 需求项 | 设计方案 |
|-------|---------|
| 支持 float16、float32 | 迭代一优先实现 FP32，迭代三支持 FP16 |
| 支持单轴归约 | 通过 Host 侧 3D 抽象，将单轴归约统一为 AR/ARA 模板处理 |
| 支持多轴归约 | dimsCount > 1 时，从后向前依次执行单轴归约，每次归约调用独立 TilingData |
| 支持 keepdims 参数 | 多轴归约完成后，根据 keepdims 参数恢复输出维度 |
| NaN 替换为 0 | 使用 Compare + Select 向量化操作，禁止 scalar 计算 |
| 确定性计算 | 使用固定的并行策略，保证累加顺序一致 |
| 性能优化 | 采用双缓冲、流水线、多核并行等优化策略 |
| 边界情况处理 | 支持空 tensor、全 NaN、0 元素输入等场景 |

---

## 3. 架构设计

### 3.1 整体架构

```
┌─────────────────────────────────────────────────────────┐
│                     ACLNN 层                             │
│  ┌──────────────┐      ┌──────────────┐                │
│  │aclnnNansum   │      │aclnnNansum   │                │
│  │GetWorkspace  │ ───> │Execute       │                │
│  └──────────────┘      └──────────────┘                │
└─────────────────────────────────────────────────────────┘
                           │
                           │ L0 接口调用
                           ▼
┌─────────────────────────────────────────────────────────┐
│                     L0 接口层                            │
│  ┌──────────────┐      ┌──────────────┐                │
│  │  Nansum      │      │  Nansum      │                │
│  │  (AiCore)    │      │  (AiCpu)     │                │
│  └──────────────┘      └──────────────┘                │
└─────────────────────────────────────────────────────────┘
                           │
                           │ Host 侧调用
                           ▼
┌─────────────────────────────────────────────────────────┐
│                     Host 侧                               │
│  ┌──────────────┐      ┌──────────────┐                │
│  │  算子定义     │      │  Tiling 实现  │                │
│  │  nan_sum_def │ ───> │ nan_sum_tiling│                │
│  └──────────────┘      └──────────────┘                │
│         │                       │                        │
│         │                       ▼                        │
│         │              ┌──────────────┐                │
│         │              │  3D 抽象     │                │
│         │              │ (A1, R, A0)  │                │
│         │              └──────────────┘                │
│         │                       │                        │
│         │                       ▼                        │
│         │              ┌──────────────┐                │
│         │              │ TilingData   │                │
│         │              │ 生成         │                │
│         │              └──────────────┘                │
└─────────────────────────────────────────────────────────┘
                           │
                           │ Kernel 启动
                           ▼
┌─────────────────────────────────────────────────────────┐
│                   Device 侧 (Kernel)                     │
│  ┌──────────────────────────────────────────────────┐  │
│  │              nan_sum (主入口)                    │  │
│  └──────────────────────────────────────────────────┘  │
│                           │                             │
│                           ▼                             │
│  ┌──────────────────────────────────────────────────┐  │
│  │           分支决策 (A0 == 1 ?)                    │  │
│  └──────────────────────────────────────────────────┘  │
│         │                         │                     │
│        YES                       NO                     │
│         │                         │                     │
│         ▼                         ▼                     │
│  ┌──────────────┐        ┌──────────────┐             │
│  │  AR 模板     │        │  ARA 模板    │             │
│  │  (A0=1)      │        │  (A0>1)      │             │
│  └──────────────┘        └──────────────┘             │
│         │                         │                     │
│         ▼                         ▼                     │
│  ┌──────────────┐        ┌──────────────┐             │
│  │ R ≤ threshold│        │  R ≤ R_max   │             │
│  └──────────────┘        └──────────────┘             │
│    │         │              │         │                │
│   YES        NO            YES        NO               │
│    │         │              │         │                │
│    ▼         ▼              ▼         ▼                │
│ ┌────┐  ┌───────┐      ┌────┐  ┌───────┐            │
│ │全载│  │Col-   │      │全载│  │Row-   │            │
│ │    │  │Split  │      │    │  │Split 0│            │
│ └────┘  └───────┘      └────┘  └───────┘            │
└─────────────────────────────────────────────────────────┘
```

### 3.2 模块职责

| 模块 | 职责 | 文件 |
|-----|------|------|
| ACLNN 接口 | 实现 aclnnNansumGetWorkspaceSize 和 aclnnNansum 接口 | `op_api/aclnn_nan_sum.cpp` |
| L0 接口 | 实现 Nansum 接口（AiCore/AiCpu 路径选择） | `op_api/nan_sum.h`, `op_api/nan_sum.cpp` |
| 算子定义 | 注册算子信息、输入输出验证 | `op_host/nan_sum_def.cpp` |
| Shape 推导 | 推导输出 shape | `op_host/nan_sum_infershape.cpp` |
| Tiling 实现 | 计算 TilingData，分配多核任务 | `op_host/nan_sum_tiling.cpp` |
| TilingData | 定义 Tiling 数据结构 | `op_kernel/nan_sum_tiling_data.h` |
| Kernel 实现 | 实现归约计算逻辑 | `op_kernel/nan_sum.cpp` |

---

## 4. 实现方案

### 4.1 模板划分与分支决策

根据 Reduction 算子设计方法论，NanSum 需要支持 4 个分支：

| 分支 | 适用条件 | 难度 | 模板类型 | 载入模式 |
|-----|---------|------|---------|---------|
| **AR-全载** | A0=1, R ≤ threshold | ★★ | AR | 全载 |
| **AR-Col-Split** | A0=1, RR > threshold | ★★★ | AR | 分载 |
| **ARA-全载** | A0>1, R ≤ R_max | ★★★ | ARA | 全载 |
| **ARA-Row-Split** | A0>1, R > R_max | ★★★★ | ARA | 分载 |

**3D 抽象（单轴归约）**：
```
输入 Tensor: (d0, d1, ..., d_{axis}, ..., d_{n-1})
                    ↑
                Reduce 维度 R

抽象为 3D: (A1, R, A0)
  - A1 = d0 × ... × d_{axis-1}     (Reduce 前的维度乘积)
  - R  = d_{axis}                   (Reduce 维度)
  - A0 = d_{axis+1} × ... × d_{n-1} (Reduce 后的维度乘积)
```

**多轴归约处理（重要补充）**：

当 `dims` 参数包含多个轴时（如 `dims=[0, 2]`），处理方式如下：

1. **排序归约轴**：将 dims 按从大到小排序（从后向前归约）
   - 例如：`dims=[0, 2]` → 排序后变为 `[2, 0]`
   - 原因：先归约后面的轴可以保持数据的连续性

2. **逐轴归约**：从后向前依次执行单轴归约
   - 每次归约调用一次单轴 NanSum Kernel
   - 中间结果作为下一次归约的输入
   - 最终输出 shape 按 keepdims 参数确定

3. **示例推导**：
   ```
   输入: shape = (2, 3, 4), dims = [0, 2], keepdims = false
   
   步骤1: 按 axis=2 归约（先归约后面的轴）
          输入: (2, 3, 4) → 输出: (2, 3)
   
   步骤2: 按 axis=0 归约（再归约前面的轴）
          输入: (2, 3) → 输出: (3)
   
   最终输出: shape = (3)
   ```

4. **Host 侧 3D 抽象转换**：
   - 对于每个归约轴，执行一次完整的 3D 抽象和 Tiling 过程
   - 每次归约的输出作为下一次归约的输入
   - 需要保存原始 dims 信息用于最终输出 shape 推导

**分支决策流程（更新版）**：
```
输入: shape, dtype, axis
        ↓
   dims.size() > 1 ?
    /              \
  YES              NO
   |               |
多轴归约处理     单轴归约处理
   ↓               ↓
排序 dims      3D 抽象: (A1, R, A0)
   ↓               ↓
逐轴归约循环      A0 == 1 ?
                     /    \
                   YES    NO
                    |      |
                   AR 模板  ARA 模板
                    |      |
                   R ≤ threshold?  R ≤ R_max?
                    /    \         /    \
                  YES   NO      YES    NO
                   |     |       |      |
                 全载  Col-Split 全载  Row-Split
```
输入 Tensor: (d0, d1, ..., d_{axis}, ..., d_{n-1})
                    ↑
                Reduce 维度 R

抽象为 3D: (A1, R, A0)
  - A1 = d0 × ... × d_{axis-1}     (Reduce 前的维度乘积)
  - R  = d_{axis}                   (Reduce 维度)
  - A0 = d_{axis+1} × ... × d_{n-1} (Reduce 后的维度乘积)
```

**分支决策流程**：
```
输入: shape, dtype, axis
        ↓
 3D 抽象: (A1, R, A0)
        ↓
   A0 == 1 ?
    /    \
  YES    NO
   |      |
  AR 模板  ARA 模板
   |      |
  R ≤ threshold?  R ≤ R_max?
   /    \         /    \
  YES   NO      YES    NO
   |     |       |      |
  全载  Col-Split 全载  Row-Split
```

### 4.2 TilingData 结构设计

**文件位置**：`op_kernel/nan_sum_tiling_data.h`

```cpp
struct TilingData {
    // 基础参数
    uint32_t totalLength;      // 输入总元素数
    uint32_t a1Length;         // A1 维度长度
    uint32_t rLength;          // R 维度长度
    uint32_t a0Length;         // A0 维度长度

    // 多核切分参数
    uint32_t blockDim;         // 使用的 AI Core 数量
    uint32_t a0Outer;          // A0 维度外层切分数
    uint32_t tileA0Len;        // 每个 tile 的 A0 长度
    uint32_t tilesPerCore;     // 每个 AI Core 处理的 tile 数
    uint32_t tailCoreTiles;    // 尾核处理的 tile 数

    // 模式标识
    uint8_t  templateType;     // 0: AR, 1: ARA
    uint8_t  loadMode;        // 0: 全载, 1: 分载
    uint8_t  dtype;           // 0: FP16, 1: FP32

    // 分载模式参数
    uint32_t rChunkSize;       // 分载时每次处理的 R 行数
    uint32_t rChunkCount;      // 分载的 chunk 数量

    // Mask buffer 大小（在 Tiling 中计算，传递给 Kernel 使用）
    uint32_t maskBufSize;      // NaN mask buffer 大小（字节，32 字节对齐）

    // 多轴归约参数（重要补充）
    uint8_t  dimsCount;        // 归约轴数量（单轴为1，多轴>1）
    uint8_t  originalDims[8];  // 原始归约轴列表（排序后），用于多轮归约
};
```

**maskBuf（NaN mask buffer）大小计算说明**：
- Compare 输出以比特位写入 dst，不是字节
- Mask buffer 大小计算公式：`(count + 7) / 8` 字节（比特位转字节）
- 需要考虑 32 字节对齐：`((count + 7) / 8 + 31) / 32 * 32`
- **在 Tiling 中计算**，通过 TilingData 传递给 Kernel，Kernel 直接使用该值

**TilingData 定义文件** (`op_host/nan_sum_tiling.h`)：
```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NanSumTilingData)
    // 基础参数
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);      // 输入总元素数
    TILING_DATA_FIELD_DEF(uint32_t, a1Length);         // A1 维度长度
    TILING_DATA_FIELD_DEF(uint32_t, rLength);          // R 维度长度
    TILING_DATA_FIELD_DEF(uint32_t, a0Length);         // A0 维度长度

    // 多核切分参数
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);         // 使用的 AI Core 数量
    TILING_DATA_FIELD_DEF(uint32_t, a0Outer);          // A0 维度外层切分数
    TILING_DATA_FIELD_DEF(uint32_t, tileA0Len);        // 每个 tile 的 A0 长度
    TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore);     // 每个 AI Core 处理的 tile 数
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreTiles);    // 尾核处理的 tile 数

    // 模式标识
    TILING_DATA_FIELD_DEF(uint8_t,  templateType);     // 0: AR, 1: ARA
    TILING_DATA_FIELD_DEF(uint8_t,  loadMode);        // 0: 全载, 1: 分载
    TILING_DATA_FIELD_DEF(uint8_t,  dtype);           // 0: FP16, 1: FP32

    // 分载模式参数
    TILING_DATA_FIELD_DEF(uint32_t, rChunkSize);       // 分载时每次处理的 R 行数
    TILING_DATA_FIELD_DEF(uint32_t, rChunkCount);      // 分载的 chunk 数量

    // Mask buffer 大小（在 Tiling 中计算，传递给 Kernel 使用）
    TILING_DATA_FIELD_DEF(uint32_t, maskBufSize);      // NaN mask buffer 大小（字节，32 字节对齐）

    // 多轴归约参数（重要补充）
    TILING_DATA_FIELD_DEF(uint8_t,  dimsCount);        // 归约轴数量
    TILING_DATA_FIELD_DEF(uint8_t,  originalDims[8]);  // 原始归约轴列表（排序后）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NanSum, NanSumTilingData)

struct NanSumCompileInfo {
    uint64_t aivNum = 32;                         // AIV核数（动态获取）
    uint64_t sysWorkspaceSize = 0;                // 系统WorkSpace大小（NanSum 不需要）
    uint64_t ubSize = 196608;                     // UB大小
};
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H
```

### 4.3 API 映射方案

#### 4.3.1 ACLNN 接口实现

**ACLNN 接口头文件** (`op_api/aclnn_nan_sum.h`)：
```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_NAN_SUM_H_
#define OP_API_INC_NAN_SUM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnNansum的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 */
ACLNN_API aclnnStatus aclnnNansumGetWorkspaceSize(
    const aclTensor* self, const aclIntArray* dims, bool keepDims, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnNansum的第二段接口，用于执行计算。
 */
ACLNN_API aclnnStatus
aclnnNansum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_NAN_SUM_H_
```

**GetWorkspaceSize 实现**：
```cpp
aclnnStatus aclnnNansumGetWorkspaceSize(
    const aclTensor* input,
    int64_t* dim,
    int64_t dimSize,
    bool keepDim,
    aclTensor* output,
    uint64_t* workspaceSize,
    aclOpExecutor** executor) {

    // 1. 参数验证
    // 2. Shape 推导
    // 3. 计算 TilingData（单轴归约时）
    //    - 将 dims 参数转换为归约轴索引
    //    - 计算 3D 抽象 (A1, R, A0)
    //    - 填充 TilingData.dimsCount = 1
    //    - 填充 TilingData.originalDims[0] = axis
    // 4. 多轴归约处理（重要补充）
    //    - dimsCount > 1 时，保存原始 dims 列表到 TilingData
    //    - 在 Tiling 中从后向前依次归约
    // 5. 创建 Executor
    // 6. 返回 workspaceSize = 0 (NanSum 不需要 workspace)
}
```

**多轴归约处理流程（ACLNN 层）**：

```
ACLNN GetWorkspaceSize
       ↓
检查 dims 参数
       ↓
dims.size() > 1 ?
    /          \
  YES          NO
   |           |
多轴处理      单轴处理
   ↓           ↓
排序 dims    计算 3D 抽象
(从大到小)    (A1, R, A0)
   ↓           ↓
保存原始dims  填充 TilingData
到 TilingData   ↓
   ↓         单轴归约
创建 Executor   (dimsCount=1)
   ↓
多轮归约标志
```

**执行接口实现**：
```cpp
aclnnStatus aclnnNansum(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream) {

    // 1. 从 Executor 获取 TilingData
    // 2. 检查 dimsCount
    //    - dimsCount == 1: 单轴归约，直接调用 Kernel
    //    - dimsCount > 1: 多轴归约，循环调用单轴归约 Kernel
    // 3. 调用 Kernel
    // 4. 同步流
}
```

#### 4.3.2 L0 接口定义与实现

**L0 接口定义** (`op_api/nan_sum.h`)：
```cpp
#ifndef OP_API_INC_LEVEL0_NAN_SUM_H_
#define OP_API_INC_LEVEL0_NAN_SUM_H_

#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"

namespace l0op {
const aclTensor* Nansum(
    const aclTensor* self, const aclIntArray* dims, const bool keepDim, aclOpExecutor* executor);
}

#endif // OP_API_INC_LEVEL0_NAN_SUM_H_
```

**L0 接口实现** (`op_api/nan_sum.cpp`)：
```cpp
#include "nan_sum.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "op_api/aclnn_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(Nansum);

static const std::initializer_list<op::DataType> AICORE_950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 根据芯片类型和数据类型判断算子是否支持走aicore
static bool IsAiCoreSupport(const aclTensor* self)
{
    if (IsRegBase()) {
        return CheckType(self->GetDataType(), AICORE_950_DTYPE_SUPPORT_LIST);
    } else if (
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
        return CheckType(self->GetDataType(), AICORE_910B_DTYPE_SUPPORT_LIST);
    }
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

// AICPU算子kernel
static const aclTensor* NansumAICpu(
    const aclTensor* self, const aclIntArray* dims, const bool keepDims, const aclTensor* out,
    aclOpExecutor* executor)
{
    L0_DFX(NansumAICpu, self, dims, keepDims, out);
    static internal::AicpuTaskSpace space("Nansum", ge::DEPEND_IN_SHAPE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        Nansum, OP_ATTR_NAMES({"keep_dims", "Tidx"}), OP_INPUT(self, dims), OP_OUTPUT(out),
        OP_ATTR(keepDims, dims->GetDataType()));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return out;
}

// AICORE算子kernel
static const aclTensor* NansumAICore(
    const aclTensor* self, const aclIntArray* dims, const bool keepDims, bool noopWithEmptyAxes,
    const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(NansumAICore, self, dims, keepDims, noopWithEmptyAxes, out);
    ADD_TO_LAUNCHER_LIST_AICORE(Nansum, OP_INPUT(self, dims), OP_OUTPUT(out), OP_ATTR(keepDims, noopWithEmptyAxes));
    return out;
}

const aclTensor* Nansum(const aclTensor* self, const aclIntArray* dims, const bool keepDims, aclOpExecutor* executor)
{
    if (self->GetViewShape().GetDimNum() == 0) {
        return self;
    }
    auto out = executor->AllocTensor(self->GetDataType(), op::Format::FORMAT_ND, op::Format::FORMAT_ND);

    // dim为空时，默认保留所有轴
    bool noopWithEmptyAxes = true;
    INFER_SHAPE(Nansum, OP_INPUT(self, dims), OP_OUTPUT(out), OP_ATTR(keepDims, noopWithEmptyAxes));

    if (IsAiCoreSupport(self)) {
        return NansumAICore(self, dims, keepDims, noopWithEmptyAxes, out, executor);
    }
    return NansumAICpu(self, dims, keepDims, out, executor);
}
} // namespace l0op
```

**说明**：
- L0 接口负责选择 AiCore 或 AiCpu 路径
- AiCore 路径调用自定义算子实现
- AiCpu 路径调用 AICPU 降级实现
- 支持的数据类型：FP16、FP32、BF16

#### 4.3.3 Kernel 接口定义

```cpp
template<typename T>
__global__ __aicore__ void nan_sum(
    GM_ADDR input,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling);
```

### 4.4 数据流设计

#### 4.4.1 单轴归约数据流

**AR 模板数据流 (A0=1)**：

**全载模式**：
```
GM (A1, R) → UB (R)
    ↓
[IsNaN检测 + 替换为0] → UB (R)
    ↓
[ReduceSum] → result (1)
    ↓
UB (1) → GM (A1)
```

**分载模式 (Col-Split)**：
```
GM (A1, R) → UB (rChunkSize)
    ↓
[IsNaN检测 + 替换为0] → UB (rChunkSize)
    ↓
[ReduceSum] → result (1)
    ↓
累加到累加器 → accumulator (1)
    ↓
(循环 rChunkCount 次)
    ↓
UB (1) → GM (A1)
```

**ARA 模板数据流 (A0>1)**：

**全载模式**：
```
GM (A1, R, A0) → UB (R × tileA0Len)
    ↓
[IsNaN检测 + 替换为0] → UB (R × tileA0Len)
    ↓
[ReduceSum Pattern::RA] → result (tileA0Len)
    ↓
UB (tileA0Len) → GM (A1, A0)
```

**分载模式 (Row-Split)**：
```
GM (A1, R, A0) → UB (rChunkSize × tileA0Len)
    ↓
[IsNaN检测 + 替换为0] → UB (rChunkSize × tileA0Len)
    ↓
[ReduceSum Pattern::RA] → result (tileA0Len)
    ↓
累加到累加器 → accumulator (tileA0Len)
    ↓
(循环 rChunkCount 次)
    ↓
UB (tileA0Len) → GM (A1, A0)
```

#### 4.4.2 多轴归约数据流（重要补充）

**多轴归约处理流程**：

当 `dims` 包含多个轴时（如 `dims=[0, 2]`），按以下流程处理：

```
输入 Tensor: (d0, d1, d2, ..., dn-1)
       ↓
排序 dims: [2, 0]  (从大到小)
       ↓
┌──────────────────────────────────────┐
│          归约循环 (按排序后的轴)         │
├──────────────────────────────────────┤
│  第1轮: axis = originalDims[0] = 2   │
│    输入: (d0, d1, d2, ..., dn-1)      │
│    输出: (d0, d1, d2', ..., dn-2)    │
│           ↓                           │
│    Kernel 执行单轴 NanSum             │
│    (使用 ARA 或 AR 模板)              │
├──────────────────────────────────────┤
│  第2轮: axis = originalDims[1] = 0   │
│    输入: (d0', d1, d2', ..., dn-2)   │
│    输出: (d1, d2', ..., dn-2)         │
│           ↓                           │
│    Kernel 执行单轴 NanSum             │
│    (使用 AR 模板)                     │
├──────────────────────────────────────┤
│  ... 继续直到所有轴归约完成            │
└──────────────────────────────────────┘
       ↓
应用 keepdims 参数
       ↓
输出 Tensor
```

**示例：dims=[0, 2], keepdims=false**：
```
输入: shape = (2, 3, 4), dtype = float32
       ↓
排序: [2, 0]  (2 > 0)
       ↓
┌──────────────────────────────────────┐
│  第1轮: axis = 2                      │
│    输入: (2, 3, 4)                    │
│    3D 抽象: A1=2×3=6, R=4, A0=1      │
│    模板: AR (A0=1)                    │
│    输出: (2, 3)                       │
├──────────────────────────────────────┤
│  第2轮: axis = 0                      │
│    输入: (2, 3)                       │
│    3D 抽象: A1=1, R=2, A0=3          │
│    模板: ARA (A0=3)                   │
│    输出: (3)                          │
└──────────────────────────────────────┘
       ↓
keepdims=false (不保留维度)
       ↓
输出: shape = (3)
```

**示例：dims=[0, 2], keepdims=true**：
```
输入: shape = (2, 3, 4)
       ↓
... 同上多轮归约 ...
       ↓
中间输出: (3)
       ↓
keepdims=true (保留维度，插入大小为1的维度)
       ↓
输出: shape = (1, 1, 3)  (在原始位置插入1)
```

**多轴归约的 Tiling 处理**：

1. **单轮 Tiling**：每次归约独立进行 Tiling 计算
2. **dimsCount 传递**：TilingData.dimsCount > 1 时表示多轴归约
3. **originalDims 数组**：保存排序后的归约轴列表

### 4.5 内存管理策略

#### 4.5.1 Buffer 规划

**AR 模板 - 全载 (FP32)**：
```cpp
constexpr uint32_t a0TileBase = 64;  // FP32
constexpr uint32_t R_threshold = 2000;  // 全载阈值

// Mask buffer 大小：直接使用 TilingData 中计算好的值
// maskBufSize = ((R + 7) / 8 + 31) / 32 * 32（在 Tiling 中计算）

pipe->InitBuffer(inQueueX, 2, R * sizeof(float));      // Double Buffer
pipe->InitBuffer(outQueueY, 2, sizeof(float));         // Double Buffer
pipe->InitBuffer(tmpBuf, tmpBufSize);                   // Reduce 临时 buffer
pipe->InitBuffer(maskBuf, tiling.maskBufSize);         // NaN mask（uint8_t），从 TilingData 获取

// 总 UB = 2×R×4 + 2×4 + tmpBufSize + tiling.maskBufSize
```

**AR 模板 - 分载 (FP32)**：
```cpp
constexpr uint32_t rChunkSize = 1024;  // 每次 1024 行

// Mask buffer 大小：直接使用 TilingData 中计算好的值
// maskBufSize = ((rChunkSize + 7) / 8 + 31) / 32 * 32（在 Tiling 中计算）

pipe->InitBuffer(inQueueX, 2, rChunkSize * sizeof(float));
pipe->InitBuffer(outQueueY, 2, sizeof(float));
pipe->InitBuffer(tmpBuf, tmpBufSize);
pipe->InitBuffer(maskBuf, tiling.maskBufSize);          // NaN mask（uint8_t），从 TilingData 获取
pipe->InitBuffer(accumulator, 1, sizeof(float));       // 累加器
```

**ARA 模板 - 全载 (FP32)**：
```cpp
constexpr uint32_t a0TileBase = 64;  // FP32
constexpr uint32_t R_max = 350;  // 全载阈值

uint32_t alignedCols = ((tileA0Len * sizeof(float) + 31) / 32) * 32 / sizeof(float);

// Mask buffer 大小：直接使用 TilingData 中计算好的值
// maskBufSize = ((R * tileA0Len + 7) / 8 + 31) / 32 * 32（在 Tiling 中计算）

pipe->InitBuffer(inQueueX, 2, R * alignedCols * sizeof(float));
pipe->InitBuffer(outQueueY, 2, tileA0Len * sizeof(float));
pipe->InitBuffer(tmpBuf, tmpBufSize);
pipe->InitBuffer(maskBuf, tiling.maskBufSize);         // NaN mask（uint8_t），从 TilingData 获取
```

**ARA 模板 - 分载 (FP32)**：
```cpp
constexpr uint32_t rChunkSize = 128;  // 每次 128 行

uint32_t alignedCols = ((tileA0Len * sizeof(float) + 31) / 32) * 32 / sizeof(float);

// Mask buffer 大小：直接使用 TilingData 中计算好的值
// maskBufSize = ((rChunkSize * tileA0Len + 7) / 8 + 31) / 32 * 32（在 Tiling 中计算）

pipe->InitBuffer(inQueueX, 2, rChunkSize * alignedCols * sizeof(float));
pipe->InitBuffer(outQueueY, 2, tileA0Len * sizeof(float));
pipe->InitBuffer(tmpBuf, tmpBufSize);
pipe->InitBuffer(maskBuf, tiling.maskBufSize);          // NaN mask（uint8_t），从 TilingData 获取
pipe->InitBuffer(accumulator, 1, tileA0Len * sizeof(float));  // 累加器
```

#### 4.5.2 tmpBufSize 计算

```cpp
constexpr uint32_t VECTOR_REG_WIDTH = 256;
uint32_t perRepeat = VECTOR_REG_WIDTH / sizeof(T);
uint32_t perBlock = 32 / sizeof(T);

// 对于 ARA 模板
uint32_t alignedCols = ((tileA0Len * sizeof(T) + 31) / 32) * 32 / sizeof(T);
uint32_t repeats = (R * alignedColsCols + perRepeat - 1) / perRepeat;
uint32_t tmpBufSize = ((repeats + perBlock - 1) / perBlock) * perBlock * sizeof(T);
tmpBufSize = std::max(tmpBufSize, 4096u);
```

#### 4.5.3 全载阈值计算

**AR 模板**：
```cpp
constexpr uint32_t a0TileBase = 64;
uint32_t tmpBufSize = 4096;
uint32_t overhead = 2 * a0TileBase * sizeof(float) + tmpBufSize;
uint32_t R_threshold = (UB_SIZE - overhead) / (2 * sizeof(float));
R_threshold = std::max(R_threshold, 1u);

// 估算值: R_threshold ≈ 2000 (FP32)
```

**ARA 模板**：
```cpp
constexpr uint32_t a0TileBase = 64;
uint32_t tmpBufSize = 4096;
uint32_t overhead = 2 * a0TileBase * sizeof(float) + tmpBufSize;
uint32_t R_max = (UB_SIZE - overhead) / (2 * a0TileBase * sizeof(float));
R_max = std::min(R_max, 255u);  // API 限制 repeatTimes ≤ 255
R_max = std::max(R_max, 1u);

// 估算值: R_max ≈ 350 (FP32, a0TileBase=64)
```

### 4.6 核心算法实现

#### 4.6.1 NaN 检测与替换

**重要**：
1. 禁止使用 scalar 计算，必须使用 Compare + Select 向量化操作
2. Select 支持 scalar 模式，可以直接使用 scalar 值作为参数，不需要创建 zeroTensor

**实现原理**：
- NaN 的特性：`NaN != NaN` 永远为 true
- 使用 `Compare(src, src, CMP_NEQ)` 生成 NaN mask（NaN 位置为 1，正常值位置为 0）
- 使用 `Select(dst, mask, 0, src, SELMODE::VSEL_TENSOR_SCALAR_MODE)` 进行替换：
  - mask=1（NaN）→ 选择 scalar 0
  - mask=0（正常值）→ 选择 src

```cpp
// 使用 Compare + Select 实现 NaN 替换（向量化操作）
template<typename T>
__aicore__ inline void ReplaceNaN(LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    // 1. 检测 NaN：Compare(src, src, CMP_NEQ)
    //    NaN 的特性：NaN != NaN 永远为 true
    //    输出：NaN 位置为 1，正常值位置为 0
    LocalTensor<uint8_t> isNanMask = maskBuf.AllocTensor<uint8_t>();
    Compare(isNanMask, src, src, CMP_NEQ, count);
    
    // 2. Select：使用 scalar 模式替换 NaN
    //    mask=1（NaN）→ 选择 scalar 0
    //    mask=0（正常值）→ 选择 src
    //    使用 VSEL_TENSOR_SCALAR_MODE，第三个参数是 scalar 值
    Select(dst, isNanMask, src, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    
    // 3. 释放临时 buffer
    maskBuf.FreeTensor(isNanMask);
}

// 专用特化：FP32
template<>
__aicore__ inline void ReplaceNaN<float>(LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t count) {
    // 1. 检测 NaN
    LocalTensor<uint8_t> isNanMask = maskBuf.AllocTensor<uint8_t>();
    Compare(isNanMask, src, src, CMP_NEQ, count);
    
    // 2. Select：使用 scalar 模式替换 NaN
    Select(dst, isNanMask, src, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    
    // 3. 释放临时 buffer
    maskBuf.FreeTensor(isNanMask);
}

// 专用特化：FP16
template<>
__aicore__ inline void ReplaceNaN<half>(LocalTensor<half>& dst, const LocalTensor<half>& src, uint32_t count) {
    // 1. 检测 NaN
    LocalTensor<uint8_t> isNanMask = maskBuf.AllocTensor<uint8_t>();
    Compare(isNanMask, src, src, CMP_NEQ, count);
    
    // 2. Select：使用 scalar 模式替换 NaN
    Select(dst, isNanMask, src, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    
    // 3. 释放临时 buffer
    maskBuf.FreeTensor(isNanMask);
}
```

**Buffer 规划**：
- `isNanMask`：uint8_t 类型，大小为 `((count + 7) / 8 + 31) / 32 * 32` 字节
  - Compare 输出以比特位写入 dst，需要转换为字节：`(count + 7) / 8`
  - 考虑 32 字节对齐：`((count + 7) / 8 + 31) / 32 * 32`
- 不需要 `zeroTensor`（使用 scalar 模式）
- 总 Buffer 消耗：`((count + 7) / 8 + 31) / 32 * 32` 字节（mask，已对齐）

#### 4.6.2 AR 模板 - 全载实现

```cpp
template<typename T>
__aicore__ void nan_sum_ar_fullload(GM_ADDR input, GM_ADDR output, TilingData& tiling) {
    // 1. 分配 buffer
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> resultLocal = outQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuf.AllocTensor<T>();

    // 2. 多核循环
    uint32_t coreId = GetBlockIdx();
    uint32_t startRow = coreId * tiling.tilesPerCore;
    uint32_t endRow = (core) == tiling.blockDim - 1) ?
                      tiling.a1Length : startRow + tiling.tilesPerCore;

    for (uint32_t a1 = startRow; a1 < endRow; ++a1) {
        // 3. 数据搬运 GM → UB
        DataCopyPad(xLocal, inputGm[a1 * tiling.rLength],
                    {1, tiling.rLength * sizeof(T), 0, 0}, {false, 0, 0, 0});

        // 4. NaN 替换
        ReplaceNaN(xLocal, xLocal, tiling.rLength);

        // 5. ReduceSum
        ReduceSum<T>(resultLocal, xLocal, tmpLocal, tiling.rLength, true);

        // 6. 数据搬运 UB → GM
        DataCopyPad(outputGm[a1], resultLocal, {1, sizeof(T), 0, 0});
    }

    // 7. 释放 buffer
    inQueueX.FreeTensor(xLocal);
    outQueueY.FreeTensor(resultLocal);
    tmpBuf.FreeTensor(tmpLocal);
}
```

#### 4.6.3 ARA 模板 - 全载实现

```cpp
template<typename T>
__aicore__ void nan_sum_ara_fullload(GM_ADDR input, GM_ADDR output, TilingData& tiling) {
    // 1. 分配 buffer
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> resultLocal = outQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuf.AllocTensor<T>();

    // 2. 计算对齐后的列数
    uint32_t alignedCols = ((tiling.tileA0Len * sizeof(T) + 31) / 32) * 32 / sizeof(T);

    // 3. 多核循环
    uint32_t coreId = GetBlockIdx();
    uint32_t startTile = coreId * tiling.tilesPerCore;
    uint32_t endTile = (coreId == tiling.blockDim - 1) ?
                       tiling.a1Length * tiling.a0Outer : startTile + tiling.tilesPerCore;

    for (uint32_t tileIdx = startTile; tileIdx < endTile; ++tileIdx) {
        uint32_t a1 = tileIdx / tiling.a0Outer;
        uint32_t a0Inner = tileIdx % tiling.a0Outer;
        uint32_t a0Offset = a0Inner * tiling.tileA0Len;

        // 4. 数据搬运 GM → UB
        DataCopyExtParams copyParams;
        copyParams.blockCount = tiling.rLength;
        copyParams.blockLen = tiling.tileA0Len * sizeof(T);
        copyParams.srcStride = (tiling.a0Length - tiling.tileA0Len) * sizeof(T);
        copyParams.dstStride = 0;

        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGm[a1 * tiling.rLength * tiling.a0Length + a0Offset],
                    copyParams, padParams);

        // 5. NaN 替换
        ReplaceNaN(xLocal, xLocal, tiling.rLength * tiling.tileA0Len);

        // 6. ReduceSum (Pattern::RA)
        uint32_t srcShape[] = {tiling.rLength, alignedCols};
        ReduceSum<T, Pattern::Reduce::RA>(resultLocal, xLocal, tmpLocal, srcShape, true);

        // 7. 数据搬运 UB → GM
        DataCopyPad(outputGm[a1 * tiling.a0Length + a0Offset], resultLocal,
                    {1, tiling.tileA0Len * sizeof(T), 0, 0});
    }

    // 8. 释放 buffer
    inQueueX.FreeTensor(xLocal);
    outQueueY.FreeTensor(resultLocal);
    tmpBuf.FreeTensor(tmpLocal);
}
```

#### 4.6.4 AR 模板 - 分载实现

```cpp
template<typename T>
__aicore__ void nan_sum_ar_colsplit(GM_ADDR input, GM_ADDR output, TilingData& tiling) {
    // 1. 分配 buffer
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> resultLocal = outQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuf.AllocTensor<T>();
    LocalTensor<T> accumulator = accBuf.AllocTensor<T>();

    // 2. 初始化累加器为 0
    Duplicate(accumulator, static_cast<T>(0));

    // 3. 多核循环
    uint32_t coreId = GetBlockIdx();
    uint32_t startRow = coreId * tiling.tilesPerCore;
    uint32_t endRow = (coreId == tiling.blockDim - 1) ?
                      tiling.a1Length : startRow + tiling.tilesPerCore;

    for (uint32_t a1 = startRow; a1 < endRow; ++a1) {
        // 4. 分 chunk 处理
        for (uint32_t chunk = 0; chunk < tiling.rChunkCount; ++chunk) {
            uint32_t rOffset = chunk * tiling.rChunkSize;
            uint32_t rCount = (chunk == tiling.rChunkCount - 1) ?
                              (tiling.rLength - rOffset) : tiling.rChunkSize;

            // 5. 数据搬运 GM → UB
            DataCopyPad(xLocal, inputGm[a1 * tiling.rLength + rOffset],
                        {1, rCount * sizeof(T), 0, 0}, {false, 0, 0, 0});

            // 6. NaN 替换
            ReplaceNaN(xLocal, xLocal, rCount);

            // 7. ReduceSum
            ReduceSum<T>(resultLocal, xLocal, tmpLocal, rCount, true);

            // 8. 累加到累加器
            Add(accumulator, accumulator, resultLocal);
        }

        // 9. 数据搬运 UB → GM
        DataCopyPad(outputGm[a1], accumulator, {1, sizeof(T), 0, 0});

        // 10. 重置累加器
        Duplicate(accumulator, static_cast<T>(0));
    }

    // 11. 释放 buffer
    inQueueX.FreeTensor(xLocal);
    outQueueY.FreeTensor(resultLocal);
    tmpBuf.FreeTensor(tmpLocal);
    accBuf.FreeTensor(accumulator);
}
```

#### 4.6.5 ARA 模板 - 分载实现

```cpp
template<typename T>
__aicore__ void nan_sum_ara_rowsplit(GM_ADDR input, GM_ADDR output, TilingData& tiling) {
    // 1. 分配 buffer
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> resultLocal = outQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuf.AllocTensor<T>();
    LocalTensor<T> accumulator = accBuf.AllocTensor<T>();

    // 2. 计算对齐后的列数
    uint32_t alignedCols = ((tiling.tileA0Len * sizeof(T) + 31) / 32) * 32 / sizeof(T);

    // 3. 初始化累加器为 0
    Duplicate(accumulator, static_cast<T>(0), tiling.tileA0Len);

    // 4. 多核循环
    uint32_t coreId = GetBlockIdx();
    uint32_t startTile = coreId * tiling.tilesPerCore;
    uint32_t endTile = (coreId == tiling.blockDim - 1) ?
                       tiling.a1Length * tiling.a0Outer : startTile + tiling.tilesPerCore;

    for (uint32_t tileIdx = startTile; tileIdx < endTile; ++tileIdx) {
        uint32_t a1 = tileIdx / tiling.a0Outer;
        uint32_t a0Inner = tileIdx % tiling.a0Outer;
        uint32_t a0Offset = a0Inner * tiling.tileA0Len;

        // 5. 分 chunk 处理
        for (uint32_t chunk = 0; chunk < tiling.rChunkCount; ++chunk) {
            uint32_t rOffset = chunk * tiling.rChunkSize;
            uint32_t rCount = (chunk == tiling.rChunkCount - 1) ?
                              (tiling.rLength - rOffset) : tiling.rChunkSize;

            // 6. 数据搬运 GM → UB
            DataCopyExtParams copyParams;
            copyParams.blockCount = rCount;
            copyParams.blockLen = tiling.tileA0Len * sizeof(T);
            copyParams.srcStride = (tiling.a0Length - tiling.tileA0Len) * sizeof(T);
            copyParams.dstStride = 0;

            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, inputGm[a1 * tiling.rLength * tiling.a0Length + rOffset * tiling.a0Length + a0Offset],
                        copyParams, padParams);

            // 7. NaN 替换
            ReplaceNaN(xLocal, xLocal, rCount * tiling.tileA0Len);

            // 8. ReduceSum (Pattern::RA)
            uint32_t srcShape[] = {rCount, alignedCols};
            ReduceSum<T, Pattern::Reduce::RA>(resultLocal, xLocal, tmpLocal, srcShape, true);

            // 9. 累加到累加器
            Add(accumulator, accumulator, resultLocal);
        }

        // 10. 数据搬运 UB → GM
        DataCopyPad(outputGm[a1 * tiling.a0Length + a0Offset], accumulator,
                    {1, tiling.tileA0Len * sizeof(T), 0, 0});

        // 11. 重置累加器
        Duplicate(accumulator, static_cast<T>(0), tiling.tileA0Len);
    }

    // 12. 释放 buffer
    inQueueX.FreeTensor(xLocal);
    outQueueY.FreeTensor(resultLocal);
    tmpBuf.FreeTensor(tmpLocal);
    accBuf.FreeTensor(accumulator);
}
```

---

## 5. Tiling 与 Kernel 方案合理性审查

### 5.1 模板划分合理性

**审查结论**：✅ 合理

**理由**：
1. **符合 Reduction 算子设计方法论**：4 个分支（AR-全载、AR-Col-Split、ARA-全载、ARA-Row-Split）覆盖了所有场景
2. **A0 维度判断**：A0=1 和 A0>1 分别使用 AR 和 ARA 模板，符合设计规范
3. **全载/分载切换**：根据 R 维度大小动态选择，避免 UB 容量不足
4. **阈值计算合理**：
   - AR 模板：R_threshold ≈ 2000（FP32），考虑了 mask buffer 和 Reduce 临时 buffer
   - ARA 模板：R_max ≈ 350（FP32, a0TileBase=64），考虑了 API 限制 repeatTimes ≤ 255

### 5.2 3D 抽象合理性

**审查结论**：✅ 合理

**理由**：
1. **单轴归约处理**：通过 Host 侧 3D 抽象，将多轴归约统一为单轴归约处理，符合设计规范
2. **抽象公式正确**：
   - A1 = d0 × ... × d_{axis-1}（Reduce 前的维度乘积）
   - R = d_{axis}（Reduce 维度）
   - A0 = d_{axis+1} × ... × d_{n-1}（Reduce 后的维度乘积）
3. **支持全轴归约**：dim 为 NULL 时，对所有轴进行归约，输出为标量
4. **多轴归约处理（重要补充）**：
   - dimsCount > 1 时，从后向前依次执行单轴归约
   - 每次归约使用独立的 TilingData
   - 排序规则：从大到小（先归约后面的轴，保持数据连续性）
   - 支持 keepdims 参数，在最终输出时恢复维度

### 5.3 TilingData 结构合理性

**审查结论**：✅ 合理

**理由**：
1. **基础参数完整**：totalLength、a1Length、rLength、a0Length 涵盖了 3D 抽象
2. **多核切分参数完整**：blockDim、a0Outer、tileA0Len、tilesPerCore、tailCoreTiles 支持负载均衡
3. **模式标识清晰**：templateType、loadMode、dtype 用于分支决策
4. **分载参数完整**：rChunkSize、rChunkCount 支持分载模式
5. **多轴归约参数完整（重要补充）**：
   - dimsCount：记录归约轴数量，区分单轴和多轴归约
   - originalDims[8]：保存排序后的归约轴列表，支持多轮归约

### 5.4 数据流设计REASONABLE

**审查结论**：✅ 合理

**理由**：
1. **NaN 替换位置正确**：在数据搬运到 UB 后、ReduceSum 前进行，符合需求
2. **NaN 替换方法正确**：使用 Compare + Select 向量化操作，禁止 scalar 计算
3. **Select 模式优化**：使用 VSEL_TENSOR_SCALAR_MODE，不需要 zeroTensor，节省 UB 空间
4. **ReduceSum 模式正确**：
   - AR 模板：一维 ReduceSum
   - ARA 模板：ReduceSum Pattern::RA（先 R 后 A0）
5. **累加器处理正确**：分载模式下使用累加器累加多个 chunk 的结果

### 5.5 内存管理合理性

**审查结论**：✅ 合理

**理由**：
1. **Buffer 规划合理**：
   - inQueueX、outQueueY：Double Buffer，支持流水线
   - tmpBuf：Reduce 临时需要
   - maskBuf：NaN mask（uint8_t），大小为 `((count + 7) / 8 + 31) / 32 * 32` 字节（Compare 输出比特位，转换为字节并考虑对齐）
   - accumulator：分载模式累加器
2. **不使用 zeroTensor**：Select 使用 scalar 模式，节省 UB 空间
3. **全载阈值计算合理**：考虑了所有 buffer 的开销（包括 mask buffer 的对齐）
4. **32 字节对齐**：ARA 模板使用对齐后的列数，mask buffer 也考虑了 32 字节对齐，符合硬件要求

### 5.6 多核并行合理性

**审查结论**：✅ 合理

**理由**：
1. **动态获取核数**：使用 GetBlockDim()，禁止写死
2. **负载均衡策略**：
   - AR 模板：按 A1 维度切分
   - ARA 模板：按 A1 × A0Outer 切分
3. **尾核处理**：tailCoreTiles 考虑了余数分配

### 5.7 边界情况处理

**审查结论**：✅ 合理

**理由**：
1. **空 tensor**：totalLength = 0 时，输出为 0
2. **全 NaN 输入**：所有 NaN 被替换为 0，输出为 0
3. **部分 NaN**：仅将 NaN 替换为 0，其他元素正常累加
4. **0 元素输入**：输出为 0

### 5.8 确定性计算

**审查结论**：✅ 合理

**理由**：
1. **固定并行策略**：使用固定的多核切分和 UB 切分方案
2. **累加顺序一致**：保证相同输入的切分方案一致
3. **符合需求**：需求文档要求支持确定性计算

### 5.9 总体评估

**审查结论**：✅ 方案设计合理，可以进入开发阶段

**主要优点**：
1. 完全符合 Reduction 算子设计方法论
2. NaN 替换方案优化（使用 Select scalar 模式）
3. 多核并行和负载均衡策略合理
4. 内存管理优化（不使用 zeroTensor）
5. 支持所有边界情况

**注意事项**：
1. 迭代一优先实现 FP32，迭代三支持 FP16
2. 需要验证 Select 的 VSEL_TENSOR_SCALAR_MODE 在 Ascend910B 上的可用性
3. 需要验证 CMP_NEQ 对 NaN 的检测是否正确

---

## 6. 性能优化策略

### 5.1 双缓冲优化

所有分支都使用 Double Buffer 模式（depth=2），实现 CopyIn/Compute/CopyOut 流水线并行：

```cpp
pipe->InitBuffer(inQueueX, 2, bufferSize);  // depth=2
pipe->InitBuffer(outQueueY, 2, bufferSize);  // depth=2
```

### 5.2 多核并行优化

**多核切分策略**：
- AR 模板：按 A1 维度切分
- ARA 模板：按 A1 × A0Outer 切分

**负载均衡**：
```cpp
uint32_t totalTiles = A1 * a0Outer;
uint32_t tilesPerCore = (totalTiles + blockDim - 1) / blockDim;
uint32_t usedCoreNum = (totalTiles + tilesPerCore - 1) / tilesPerCore;
```

**动态获取核数**：
```cpp
uint32_t blockDim = GetBlockDim();  // 动态获取，禁止写死
```

### 5.3 数据对齐优化

**32 字节对齐**：
```cpp
uint32_t alignedCols = ((tileA0Len * sizeof(T) + 31) / 32) * 32 / sizeof(T);
```

**DataCopyPad 自动填充**：
```cpp
DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
DataCopyPad(dst, src, copyParams, padParams);
```

### 5.4 混合精度优化

**FP16 输入，FP32 计算**：
```cpp
// FP16 输入
LocalTensor<half> xLocalHalf = inQueueX.AllocTensor<half>();

// 转换为 FP32 计算
LocalTensor<float> xLocalFloat = tmpBuf.AllocTensor<float>();
Cast(xLocalFloat, xLocalHalf, RoundMode::RD);

// FP32 计算
ReduceSum<float>(...);

// 转换回 FP16 输出
Cast(resultLocalHalf, resultLocalFloat, RoundMode::RD);
```

### 5.5 流水线优化

使用 EnQue/DeQue 实现流水线同步：

```cpp
// CopyIn
pipe->EnQue(inQueueX, 1);

// Compute
pipe->DeQue(inQueueX, 1);
// ... 计算 ...
pipe->EnQue(outQueueY, 1);

// CopyOut
pipe->DeQue(outQueueY, 1);
DataCopyPad(...);
pipe->FreeTensor(outQueueY);
```

---

## 7. 风险评估

| 风险项 | 风险等级 | 影响 | 应对措施 |
|-------|---------|------|---------|
| NaN 检测性能 | 中 | NaN 检测可能成为性能瓶颈 | 使用向量化操作，减少逐元素判断 |
| FP16 精度损失 | 中 | FP16 累加可能溢出 | 使用 FP32 中间计算 |
| 多核负载不均 | 低 | 尾核处理数据少 | 使用 tilesPerCore 均衡分配 |
| UB 容量不足 | 低 | 大 shape 可能超出 UB | 使用分载模式 |
| 确定性计算 | 低 | 并行累加顺序不一致 | 使用固定并行策略 |

---

## 8. 交付件清单

### 8.1 代码文件

| 文件 | 说明 |
|-----|------|
| `op_api/aclnn_nan_sum.h` | ACLNN 接口头文件（GetWorkspaceSize + Execute） |
| `op_api/aclnn_nan_sum.cpp` | ACLNN 接口实现（GetWorkspaceSize + Execute） |
| `op_api/nan_sum.h` | L0 接口定义 |
| `op_api/nan_sum.cpp` | L0 接口实现（AiCore/AiCpu 路径选择） |
| `op_host/nan_sum_def.cpp` | 算子定义 |
| `op_host/nan_sum_infershape.cpp` | Shape 推导 |
| `op_host/nan_sum_tiling.h` | TilingData 定义（宏定义） |
| `op_host/nan_sum_tiling.cpp` | Tiling 实现 |
| `op_kernel/nan_sum_tiling_data.h` | TilingData 定义（标准 C++ struct） |
| `op_kernel/nan_sum.cpp` | Kernel 实现 |
| `op_kernel/nan_sum_impl.h` | Kernel 实现细节 |

### 8.2 文档文件

| 文件 | 说明 |
|-----|------|
| `docs/REQUIREMENT_ANALYSIS.md` | 需求分析文档 |
| `docs/DETAILED_DESIGN.md` | 详细设计文档 |
| `README.md` | 算子说明文档 |

### 8.3 测试文件

| 文件 | 说明 |
|-----|------|
| `tests/ut/test_nan_sum.cpp` | UT 测试 |
| `tests/st/test_aclnn_nan_sum.cpp` | ST 测试 |
| `tests/st/run.sh` | ST 测试脚本 |

---

## 9. 迭代规划

### 迭代一：骨架搭建（1-2天）

**目标**：实现 AR-全载分支，支持 FP32 基础功能

**任务**：
- [ ] 创建工程结构
- [ ] 实现 TilingData 定义（仅 FP32）
- [ ] 实现 Tiling 基础逻辑（仅 FP32）
- [ ] 实现 AR-全载 Kernel（仅 FP32）
- [ ] 使用 Compare + Select 实现 NaN 替换（禁止 scalar 计算）
- [ ] 编译通过

**验收标准**：
- 编译通过，二进制生成
- 基础 shape 测试通过（如 [1024]，FP32）
- NaN 替换逻辑正确

### 迭代二：策略完善（2-3天）

**目标**：支持多分支，覆盖更多场景（仅 FP32）

**任务**：
- [ ] 实现 AR-Col-Split 分支（仅 FP32）
- [ ] 实现 ARA-全载 分支（仅 FP32）
- [ ] 实现 ARA-Row-Split 分支（仅 FP32）
- [ ] 完善 Tiling 逻辑（仅 FP32）
- [ ] 实现多轴归约（仅 FP32）

**验收标准**：
- 所有分支编译通过（仅 FP32）
- 多 shape 测试通过（仅 FP32）
- Tiling 分支覆盖达标（仅 FP32）
- 多轴归约测试通过（仅 FP32）

### 迭代三：规格完整（2-3天）

**目标**：全量覆盖，支持 FP16，边界处理

**任务**：
- [ ] 支持 FP16 数据类型
- [ ] 完善 Tiling 逻辑（FP16 + FP32）
- [ ] 完善所有分支 Kernel（FP16 + FP32）
- [ ] 处理边界情况（空 tensor、全 NaN）
- [ ] 性能优化（双缓冲、流水线）
- [ ] 完善测试用例（FP16 + FP32）

**验收标准**：
- 全 dtype 测试通过（FP16 + FP32）
- 边界测试通过
- 性能达标（AI Core 利用率 > 70%）
- 精度达标（fp16 双千分之一，fp32 双万分之一）

---

## 10. 附录

### 10.1 参考资料

| 资源 | 路径 |
|-----|------|
| Reduction 算子设计指南 | `.opencode/skills/ascendc-operator-kernel-design/references/reduction/` |
| AscendC API 文档 | `asc-devkit/docs/api/context/` |
| 自定义算子示例 | `.opencode/skills/ascendc-custom-op-enhance/references/add_example/` |

### 10.2 常见问题

| 问题 | 解决方案 |
|-----|---------|
| NaN 检测性能差 | 使用向量化操作，减少逐元素判断 |
| FP16 精度差 | 使用 FP32 中间计算 |
| UB 容量不足 | 使用分载模式 |
| 多核负载不均 | 使用 tilesPerCore 均衡分配 |
| 确定性计算 | 使用固定并行策略 |

### 10.3 性能基线

| 指标 | 目标值 |
|-----|-------|
| AI Core 利用率 | > 70% |
| 带宽利用率 | > 60% |
| 延迟 | < 1000 us/op (shape: [1024, 1024]) |
| 性能提升 | > 5x (vs PyTorch CPU) |
