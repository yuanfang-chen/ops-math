# MyApplyAdamW 详细设计文档

## 1. 文档概述

### 1.1 文档信息

| 项目 | 内容 |
|-----|------|
| **算子名称** | MyApplyAdamW |
| **文档版本** | v1.0 |
| **创建日期** | 2026-03-02 |
| **目标芯片** | Ascend910B |
| **仓规划** | ops-math/math/MyApplyAdamW |

### 1.2 参考文档

- 需求文档：`docs/MyApplyAdamW_REQUIREMENT_ANALYSIS.md`
- 算子开发指南：`ops-math/docs/aicore_develop_guide.md`
- 参考样例：`ops-math/examples/add_example/`

---

## 2. 算子功能设计

### 2.1 数学公式

MyApplyAdamW 实现标准 AdamW 优化器更新公式：

```math
m_{t} = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t
```

```math
v_{t} = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2
```

```math
var_{t} = var_{t-1} - lr \cdot \left(\frac{m_t}{\sqrt{v_t} + \epsilon} + \lambda \cdot var_{t-1}\right)
```

其中：
- **var**：模型参数（待更新）
- **m**：一阶矩估计（梯度动量）
- **v**：二阶矩估计（梯度平方动量）
- **grad**：梯度
- **lr**：学习率
- **beta1**：一阶矩衰减率（默认 0.9）
- **beta2**：二阶矩衰减率（默认 0.999）
- **epsilon**：数值稳定性常数（默认 1e-8）
- **weight_decay**：权重衰减系数（默认 0.01）

### 2.2 输入输出规格

#### 输入张量

| 参数 | 类型 | 形状 | 数据类型 | 说明 |
|-----|------|------|---------|------|
| var | 输入/输出 | [N] | fp16, fp32, bf16 | 模型参数 |
| m | 输入/输出 | [N] | fp16, fp32, bf16 | 一阶矩估计 |
| v | 输入/输出 | [N] | fp16, fp32, bf16 | 二阶矩估计 |
| grad | 输入 | [N] | fp16, fp32, bf16 | 梯度 |

#### 标量参数

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| lr | 标量 | 必需 | 学习率 |
| beta1 | 标量 | 0.9 | 一阶矩衰减率 |
| beta2 | 标量 | 0.999 | 二阶矩衰减率 |
| epsilon | 标量 | 1e-8 | 数值稳定性常数 |
| weight_decay | 标量 | 0.01 | 权重衰减系数 |

#### 输出张量

| 参数 | 类型 | 形状 | 数据类型 | 说明 |
|-----|------|------|---------|------|
| var | 输出 | [N] | 同输入 var | 更新后的参数 |
| m | 输出 | [N] | 同输入 m | 更新后的一阶矩 |
| v | 输出 | [N] | 同输入 v | 更新后的二阶矩 |

**注意**：var、m、v 采用原地更新方式，既是输入也是输出。

---

## 3. Tiling 策略设计

### 3.1 TilingKey 设计

根据数据规模和数据类型，设计 **9 个特化 Kernel**（3种规模 × 3种数据类型）：

#### 数据规模划分

| 规模等级 | 数据规模 | 特点 |
|---------|---------|------|
| SMALL | total_elements < 1024 | 单核处理，无尾块 |
| MEDIUM | 1024 ≤ total_elements < 1048576 | 多核处理，简单切分 |
| LARGE | total_elements ≥ 1048576 | 多核处理，优化切分 |

#### 特化 Kernel 映射表

| TilingKey | Kernel 名称 | 数据类型 | 数据规模 |
|-----------|------------|---------|---------|
| 0 | my_apply_adam_w_small_f16 | fp16 | 小数据量 |
| 1 | my_apply_adam_w_small_f32 | fp32 | 小数据量 |
| 2 | my_apply_adam_w_small_b16 | bf16 | 小数据量 |
| 3 | my_apply_adam_w_medium_f16 | fp16 | 中数据量 |
| 4 | my_apply_adam_w_medium_f32 | fp32 | 中数据量 |
| 5 | my_apply_adam_w_medium_b16 | bf16 | 中数据量 |
| 6 | my_apply_adam_w_large_f16 | fp16 | 大数据量 |
| 7 | my_apply_adam_w_large_f32 | fp32 | 大数据量 |
| 8 | my_apply_adam_w_large_b16 | bf16 | 大数据量 |

> **设计说明**：采用编译时特化方式，为每种规模+数据类型组合生成独立的 Kernel，避免运行时分支判断，提升性能。

### 3.2 多核切分策略

#### 核心原则

1. **按元素数量均分**：将总元素数 `total_elements` 均分到多个核
2. **最大核数限制**：最多使用 24 核（Ascend910B）
3. **动态核数分配**：根据数据规模动态确定使用核数

#### 切分公式

```
block_length = ceil(total_elements / used_core_num)
used_core_num = min(core_num, ceil(total_elements / min_block_length))
```

其中：
- `core_num`：平台可用核数（最大 24）
- `min_block_length`：最小块大小（1024 元素）
- `block_length`：每个核处理的元素数量

#### 核间数据分布

```
核 i 处理范围：[i * block_length, min((i + 1) * block_length, total_elements))
```

### 3.3 UB 切分策略

#### UB 内存分配

每个核的 UB 大小为 128KB，需要同时容纳 4 个张量的数据块：

```
┌─────────────────────────────────────────┐
│                  UB (128KB)              │
├─────────────┬─────────────┬─────────────┤
│  var_block  │   m_block   │   v_block   │
│  (32KB)     │  (32KB)     │  (32KB)     │
├─────────────┼─────────────┼─────────────┤
│ grad_block  │ temp_block  │  reserved   │
│  (32KB)     │  (16KB)     │  (16KB)     │
└─────────────┴─────────────┴─────────────┘
```

#### UB 切分参数

| 参数 | 计算公式 | 说明 |
|-----|---------|------|
| ub_size | 128KB | 单核 UB 总大小 |
| tensor_num | 4 | 需要同时处理的张量数 |
| ub_block_size | ub_size / (tensor_num * 2) | 单张量块大小（考虑双缓冲） |
| ub_factor | ub_block_size / dtype_size | 单次处理的元素数量 |

#### UB Factor 计算

```cpp
int64_t ub_factor = ub_block_size / dtype_size;
// fp32: 16KB / 4 = 4096 元素
// fp16: 16KB / 2 = 8192 元素
// bf16: 16KB / 2 = 8192 元素
```

### 3.4 尾块处理

#### 尾块识别

```cpp
int64_t tail_elements = total_elements % ub_factor;
bool has_tail = (tail_elements > 0);
```

#### 尾块处理策略

1. **正常块处理**：`floor(total_elements / ub_factor)` 个完整块
2. **尾块处理**：剩余 `tail_elements` 个元素单独处理

---

## 4. Kernel 模板设计

### 4.1 模板选择

选择 **Elementwise 模板**，因为：
- 每个元素的计算相互独立
- 无归约操作
- 适合向量化并行处理

### 4.2 数据类型模板化

```cpp
template <typename T>
class MyApplyAdamW {
public:
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessPerBlock(int64_t offset, int64_t length);
    __aicore__ inline void CopyIn(int64_t offset, int64_t length);
    __aicore__ inline void Compute(int64_t length);
    __aicore__ inline void CopyOut(int64_t offset, int64_t length);
};
```

### 4.3 流水线设计

采用 **三阶段流水线**：

```
阶段1: CopyIn    - 从 GM 搬运数据到 UB
阶段2: Compute   - 在 UB 中完成计算
阶段3: CopyOut   - 从 UB 搬运结果到 GM
```

---

## 5. API 映射方案

### 5.1 数据搬运 API

| 操作 | API | 说明 |
|-----|-----|------|
| GM → UB | `DataCopy(ub_tensor, gm_tensor, copy_params)` | 搬运输入数据 |
| UB → GM | `DataCopy(gm_tensor, ub_tensor, copy_params)` | 写回更新结果 |

### 5.2 计算 API

| 操作 | API | 说明 |
|-----|-----|------|
| 加法 | `Add(dst, src1, src2)` | 一阶矩更新 |
| 乘法 | `Mul(dst, src1, src2)` | 动量更新 |
| 平方 | `Mul(dst, src, src)` | 梯度平方 |
| 平方根 | `Sqrt(dst, src)` | 二阶矩开方 |
| 除法 | `Div(dst, src1, src2)` | 归一化 |
| 精度转换 | `Cast(dst, src, RoundMode::CAST_ROUND)` | fp16/fp32 转换 |

### 5.3 内存管理 API

| 操作 | API | 说明 |
|-----|-----|------|
| UB 缓冲区 | `TBuf<TPosition::VECTOR>` | UB 内存分配 |
| 队列管理 | `TQue<TPosition::VECTOR, BUFFER_NUM>` | 双缓冲队列 |

---

## 6. 数据流设计

### 6.1 计算流程

```
┌─────────────────────────────────────────────────────────┐
│                   计算流程（单块）                        │
└─────────────────────────────────────────────────────────┘
          │
          ▼
    ┌─────────┐
    │ CopyIn  │  搬运 var, m, v, grad 到 UB
    └─────────┘
          │
          ▼
    ┌─────────┐
    │ Compute │  计算 m_new, v_new, var_new
    └─────────┘
          │
          ▼
    ┌─────────┐
    │ CopyOut │  写回 m_new, v_new, var_new 到 GM
    └─────────┘
```

### 6.2 Compute 详细流程

```
步骤1: m_new = beta1 * m + (1 - beta1) * grad
       - Cast(grad, grad_fp32)        // fp16 → fp32
       - Cast(m, m_fp32)              // fp16 → fp32
       - Mul(tmp1, beta1, m_fp32)     // beta1 * m
       - Mul(tmp2, one_minus_beta1, grad_fp32)  // (1-beta1)*grad
       - Add(m_new, tmp1, tmp2)       // m_new = ...

步骤2: v_new = beta2 * v + (1 - beta2) * grad^2
       - Mul(grad_sq, grad_fp32, grad_fp32)  // grad^2
       - Cast(v, v_fp32)              // fp16 → fp32
       - Mul(tmp3, beta2, v_fp32)     // beta2 * v
       - Mul(tmp4, one_minus_beta2, grad_sq)  // (1-beta2)*grad^2
       - Add(v_new, tmp3, tmp4)       // v_new = ...

步骤3: var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
       - Cast(var, var_fp32)          // fp16 → fp32
       - Sqrt(v_sqrt, v_new)          // sqrt(v_new)
       - Add(v_sqrt_eps, v_sqrt, epsilon)  // sqrt(v_new) + epsilon
       - Div(m_div_v, m_new, v_sqrt_eps)   // m_new / (sqrt(v_new) + epsilon)
       - Mul(wd_var, weight_decay, var_fp32)  // weight_decay * var
       - Add(tmp5, m_div_v, wd_var)   // m_new/(sqrt(v_new)+eps) + weight_decay*var
       - Mul(lr_tmp5, lr, tmp5)       // lr * (...）
       - Sub(var_new, var_fp32, lr_tmp5)  // var_new = var - ...
       - Cast(var_out, var_new)       // fp32 → fp16
```

### 6.3 原地更新方案

var、m、v 采用原地更新：

1. **读取旧值**：从 GM 读取 var_old, m_old, v_old
2. **计算新值**：在 UB 中计算 var_new, m_new, v_new
3. **写回新值**：将新值写回 GM 的同一位置

---

## 7. 内存管理策略

### 7.1 UB 内存布局

```
┌──────────────────────────────────────────────────────────┐
│                     UB 内存布局                           │
├──────────────────────────────────────────────────────────┤
│  偏移 0:    var_in[ub_factor]     (输入)                 │
│  偏移 N:    m_in[ub_factor]       (输入)                 │
│  偏移 2N:   v_in[ub_factor]       (输入)                 │
│  偏移 3N:   grad_in[ub_factor]    (输入)                 │
│  偏移 4N:   m_out[ub_factor]      (输出)                 │
│  偏移 5N:   v_out[ub_factor]      (输出)                 │
│  偏移 6N:   var_out[ub_factor]    (输出)                 │
│  偏移 7N:   temp[ub_factor]       (临时)                 │
└──────────────────────────────────────────────────────────┘
```

其中 `N = ub_factor`

### 7.2 临时缓冲区

需要临时缓冲区存储中间计算结果：

| 缓冲区 | 大小 | 用途 |
|--------|------|------|
| tmp1 | ub_factor | beta1 * m |
| tmp2 | ub_factor | (1-beta1) * grad |
| grad_sq | ub_factor | grad^2 |
| v_sqrt | ub_factor | sqrt(v) |
| m_div_v | ub_factor | m / (sqrt(v) + eps) |

### 7.3 内存复用策略

为节省 UB 空间，采用内存复用：

```
tmp1 和 tmp2 可以复用
grad_sq 在步骤2后不再需要，可复用为其他临时缓冲区
```

---

## 8. 性能优化策略

### 8.1 双缓冲优化

#### 双缓冲原理

```
时间片1: CopyIn_Block0
时间片2: CopyIn_Block1 + Compute_Block0
时间片3: CopyIn_Block2 + Compute_Block1 + CopyOut_Block0
时间片4: CopyIn_Block3 + Compute_Block2 + CopyOut_Block1
...
```

#### 双缓冲实现

```cpp
TQue<TPosition::VECTOR, 2> inQueue;  // 双缓冲队列

// 并行搬运和计算
for (int64_t i = 0; i < block_num; ++i) {
    // 搬运下一块数据
    if (i + 1 < block_num) {
        CopyInAsync(offset + (i + 1) * ub_factor, ub_factor);
    }
    // 计算当前块数据
    Compute(ub_factor);
    // 等待搬运完成
    if (i + 1 < block_num) {
        inQueue.EnQue(in_tensor);
    }
}
```

### 8.2 流水线并行

#### 三级流水线

```
Stage1: Vector 单元 - 数据搬运（GM ↔ UB）
Stage2: Vector 单元 - 计算操作
Stage3: Vector 单元 - 数据搬运（UB ↔ GM）
```

#### 流水线同步

```cpp
// 使用 pipe_barrier 实现流水线同步
pipe_barrier(PIPE_V);
```

### 8.3 向量化优化

#### 确保向量化操作

- 所有计算使用 Vector API（Add, Mul, Div, Sqrt）
- 避免标量操作
- 数据对齐（32 字节对齐）

#### 数据对齐要求

```cpp
int64_t aligned_length = FloorAlign(length, 32 / sizeof(T));
```

### 8.4 内存访问优化

#### 合并访问

- 连续内存访问模式
- 避免 bank conflict

#### 访问模式

```
var[i], m[i], v[i], grad[i] 同时访问
```

---

## 9. 文件组织结构

### 9.1 目录结构

```
ops-math/math/MyApplyAdamW/
├── op_kernel/
│   ├── my_apply_adam_w.cpp          # Kernel 入口
│   ├── my_apply_adam_w.h            # Kernel 头文件
│   ├── my_apply_adam_w_tiling_data.h  # Tiling 数据结构
│   └── my_apply_adam_w_tiling_key.h   # TilingKey 定义
├── op_host/
│   ├── my_apply_adam_w_tiling.cpp   # Tiling 实现
│   ├── my_apply_adam_w_def.cpp      # 算子定义
│   └── my_apply_adam_w_infershape.cpp  # Shape 推导
├── op_graph/
│   └── my_apply_adam_w_graph_infer.cpp  # 图推导
├── tests/
│   ├── ut/                          # 单元测试
│   │   ├── op_kernel/
│   │   ├── op_host/
│   │   └── op_graph/
│   └── st/                          # 系统测试
│       └── test_my_apply_adam_w.py
├── docs/
│   ├── MyApplyAdamW_REQUIREMENT_ANALYSIS.md
│   ├── MyApplyAdamW_DETAILED_DESIGN.md
│   └── MyApplyAdamW_TEST_DESIGN.md
├── CMakeLists.txt
└── README.md
```

### 9.2 关键文件说明

| 文件 | 功能 |
|-----|------|
| `op_kernel/my_apply_adam_w.cpp` | Kernel 实现入口，包含 TilingKey 分发逻辑 |
| `op_kernel/my_apply_adam_w.h` | Kernel 类定义，包含 Init、Process 等方法 |
| `op_host/my_apply_adam_w_tiling.cpp` | Tiling 策略实现，包含核切分、UB 切分逻辑 |
| `op_host/my_apply_adam_w_def.cpp` | 算子原型定义，包含输入输出描述 |

---

## 10. 代码实现要点

### 10.1 Kernel 入口示例

```cpp
enum class MyApplyAdamWTilingKey : uint32_t {
    TILING_KEY_FP16 = 0,
    TILING_KEY_FP32 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void my_apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamWTilingKey::TILING_KEY_FP16)) {
        NsMyApplyAdamW::MyApplyAdamW<half> op;
        op.Init(var, m, v, grad, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamWTilingKey::TILING_KEY_FP32)) {
        NsMyApplyAdamW::MyApplyAdamW<float> op;
        op.Init(var, m, v, grad, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamWTilingKey::TILING_KEY_BF16)) {
        NsMyApplyAdamW::MyApplyAdamW<bfloat16_t> op;
        op.Init(var, m, v, grad, workspace, &tilingData);
        op.Process();
    }
}
```

### 10.2 Tiling 数据结构

```cpp
struct MyApplyAdamWTilingData {
    int64_t total_num;      // 总元素数
    int64_t block_factor;   // 每个核处理的元素数
    int64_t ub_factor;      // 每次UB处理的元素数
    float lr;               // 学习率
    float beta1;            // 一阶矩衰减率
    float beta2;            // 二阶矩衰减率
    float epsilon;          // 数值稳定性常数
    float weight_decay;     // 权重衰减系数
};
```

### 10.3 Kernel 类框架

```cpp
template <typename T>
class MyApplyAdamW {
public:
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<TPosition::VECTOR> var_in, m_in, v_in, grad_in;
    TBuf<TPosition::VECTOR> m_out, v_out, var_out;
    TBuf<TPosition::VECTOR> tmp1, tmp2, grad_sq, v_sqrt, m_div_v;
    
    GlobalTensor<T> var_gm, m_gm, v_gm, grad_gm;
    int64_t block_offset = 0;
    int64_t block_length = 0;
    int64_t ub_factor = 0;
    float lr = 0.0f;
    float beta1 = 0.0f;
    float beta2 = 0.0f;
    float epsilon = 0.0f;
    float weight_decay = 0.0f;
    
    __aicore__ inline void CopyIn(int64_t offset, int64_t length);
    __aicore__ inline void Compute(int64_t length);
    __aicore__ inline void CopyOut(int64_t offset, int64_t length);
};
```

---

## 11. 风险评估

### 11.1 技术风险

| 风险项 | 风险等级 | 描述 | 缓解措施 |
|--------|---------|------|---------|
| 数值精度 | 中 | fp16 累加可能损失精度 | 内部计算使用 fp32 |
| 内存带宽 | 中 | 四张量同时访问 | 双缓冲 + 流水线优化 |
| 动态 Shape | 低 | 需支持动态 shape | 按实际 shape 分核 |
| UB 空间 | 低 | 四张量同时占用 UB | 优化 UB 内存布局 |

### 11.2 性能风险

| 风险项 | 风险等级 | 描述 | 缓解措施 |
|--------|---------|------|---------|
| 计算密集 | 低 | 每元素多次运算 | 充分向量化 |
| 内存密集 | 中 | 多次内存访问 | 流水线并行 |
| 启动开销 | 低 | 核启动开销 | 合并计算 |

### 11.3 精度风险

| 风险项 | 风险等级 | 描述 | 缓解措施 |
|--------|---------|------|---------|
| 除零风险 | 中 | epsilon 过小可能除零 | 设置最小 epsilon |
| 数值溢出 | 低 | grad 过大可能溢出 | 梯度裁剪（可选） |
| 累加误差 | 中 | 多次累加误差累积 | fp32 累加 |

---

## 12. 开发计划

### 12.1 Phase 规划

| Phase | 任务 | 核心目标 | 预计时间 |
|-------|------|---------|---------|
| Phase 1 | 基础功能开发 | 单 TilingKey，fp32，功能正确 | 2-3 天 |
| Phase 2 | 功能完善开发 | 多数据类型，边界处理 | 2-3 天 |
| Phase 3 | 性能优化开发 | 双缓冲，流水线，性能达标 | 1-2 天 |

### 12.2 Phase 1 详细任务

- [ ] 创建算子目录结构
- [ ] 实现算子定义（op_host/my_apply_adam_w_def.cpp）
- [ ] 实现 Tiling 策略（op_host/my_apply_adam_w_tiling.cpp）
- [ ] 实现 Kernel 主体（op_kernel/my_apply_adam_w.cpp, .h）
- [ ] 实现 aclnn 接口
- [ ] 开发 UT 测试用例
- [ ] 开发 ST 测试用例
- [ ] 验证基础功能正确性

### 12.3 Phase 2 详细任务

- [ ] 支持 fp16 数据类型
- [ ] 支持 bf16 数据类型
- [ ] 完善边界处理（尾块、对齐）
- [ ] 扩展 UT 测试覆盖
- [ ] 扩展 ST 测试覆盖
- [ ] 验证精度达标

### 12.4 Phase 3 详细任务

- [ ] 实现双缓冲机制
- [ ] 优化流水线并行
- [ ] 优化内存访问模式
- [ ] 性能测试和调优
- [ ] 验证性能达标

---

## 13. 验收标准

### 13.1 功能验收标准

- ✅ 支持 fp16, fp32, bf16 三种数据类型
- ✅ 支持任意 ND shape
- ✅ 支持动态 shape
- ✅ 原地更新正确

### 13.2 精度验收标准

- ✅ fp16: diff_thd ≤ 0.001, pct_thd ≤ 0.001
- ✅ fp32: diff_thd ≤ 0.0001, pct_thd ≤ 0.0001
- ✅ bf16: diff_thd ≤ 0.004, pct_thd ≤ 0.004

### 13.3 性能验收标准

- ✅ AI Core 利用率 > 80%
- ✅ 内存带宽利用率 > 70%
- ✅ 无性能回归

---

**文档版本**：v1.0
**创建时间**：2026-03-02
**最后更新**：2026-03-02
**作者**：ascendc-operator-module-designer