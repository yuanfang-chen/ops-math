# MyApplyAdamw 详细设计文档

## 文档信息

| 项目 | 内容 |
|------|------|
| **算子名称** | MyApplyAdamw |
| **版本号** | v1.0 |
| **创建时间** | 2026-03-03 |
| **目标架构** | arch32 (DAV_2201) |
| **目标芯片** | Ascend910B 系列（910B1/B2/B3/B4） |
| **算子仓** | ops-math/math/my_apply_adamw/ |

---

## 1. 概述

### 1.1 算子功能

MyApplyAdamw 实现 **AdamW 优化器** 的参数更新逻辑，是深度学习训练中最常用的优化器之一。

**核心特性**：
- **解耦权重衰减（Decoupled Weight Decay）**：将权重衰减与梯度更新分离，直接作用于参数
- **自适应学习率**：根据一阶和二阶动量自动调整每个参数的学习率
- **偏差修正**：修正初始化偏差，提高训练初期的稳定性
- **原地更新**：var、exp_avg、exp_avg_sq 采用 in-place 更新，节省内存

### 1.2 数学公式

对于参数 θ 在第 t 步的更新：

#### Step 1: 动量更新
```
m_t = β_1 * m_{t-1} + (1 - β_1) * g_t
v_t = β_2 * v_{t-1} + (1 - β_2) * g_t^2
```

#### Step 2: 权重衰减（解耦机制）
```
θ_t = θ_{t-1} - γ * λ * θ_{t-1}
```

#### Step 3: 偏差修正
```
m̂_t = m_t / (1 - β_1^t)
v̂_t = v_t / (1 - β_2^t)
step_size = γ / (1 - β_1^t)
```

#### Step 4: 参数更新
```
θ_t = θ_t - step_size * m̂_t / (√v̂_t + ε)
```

**参数说明**：
- γ (learning_rate)：学习率
- λ (weight_decay)：权重衰减系数
- β_1 (beta1)：一阶动量衰减系数，通常 0.9
- β_2 (beta2)：二阶动量衰减系数，通常 0.999
- ε (epsilon)：数值稳定性项，防止除零，通常 1e-8
- t (step)：当前训练步数

**注意**：动量更新和权重衰减在数学上是独立的操作，顺序不影响最终结果。实际实现中先进行动量更新，再进行权重衰减。

### 1.3 算子类别

| 类别 | 归属 |
|-----|------|
| **计算类型** | Elementwise + 状态更新 |
| **主要操作** | 逐元素数学运算 + 标量计算 |
| **Kernel 类型** | Vector 密集计算 |

---

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图

```
┌─────────────────────────────────────────────────────────────┐
│                        用户接口层                            │
│  aclnnMyApplyAdamw() - 单算子调用接口                       │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                        算子原型层                            │
│  ops::MyApplyAdamw (OpDef)                                  │
│  - 4个张量输入 (var, grad, exp_avg, exp_avg_sq)            │
│  - 6个标量输入 (lr, beta1, beta2, eps, wd, step)           │
│  - 3个张量输出 (var, exp_avg, exp_avg_sq)                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                     Host 侧 Tiling 层                       │
│  - 获取输入 Shape 和数据类型                                │
│  - 计算多核切分策略 (BlockDim)                              │
│  - 计算 UB 切分策略 (TileNum, TileLength)                  │
│  - 生成 TilingData                                          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    Device 侧 Kernel 层                      │
│  - GM → UB 数据搬运 (DataCopyPad)                           │
│  - 标量参数广播 (Duplicate)                                 │
│  - 逐元素计算 (Mul/Add/Sub/Div/Sqrt)                        │
│  - UB → GM 结果回写 (DataCopyPad)                           │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 进程视图

```
Host 侧 (CPU):
  1. TilingParse() - 环境信息获取（可选）
  2. TilingFunc() - Tiling 参数计算
     ├─ 获取输入 Shape 和 DataType
     ├─ 计算总元素数 totalLength
     ├─ 计算核数 blockDim
     ├─ 计算 UB 切分参数 (tileNum, tileLength)
     └─ 设置 TilingData

Device 侧 (AI Core):
  并行执行（多核）
  ┌─────────────────────────────────────┐
  │ Core 0:                             │
  │   Init() → Process()                │
  │   ├─ CopyIn (GM → UB)              │
  │   ├─ Compute (Vector 计算)         │
  │   └─ CopyOut (UB → GM)             │
  └─────────────────────────────────────┘
  ┌─────────────────────────────────────┐
  │ Core 1: 同 Core 0                   │
  └─────────────────────────────────────┘
  ...
  ┌─────────────────────────────────────┐
  │ Core N-1: 同 Core 0                 │
  └─────────────────────────────────────┘
```

### 2.3 开发视图

```
ops-math/math/my_apply_adamw/
├── op_host/
│   ├── my_apply_adamw_def.cpp           # 算子原型定义
│   ├── my_apply_adamw_tiling.cpp        # Tiling 实现
│   └── my_apply_adamw_infershape.cpp    # Shape 推导
├── op_kernel/
│   ├── my_apply_adamw.cpp               # Kernel 入口
│   ├── my_apply_adamw_tiling_key.h      # Tiling Key 定义
│   ├── my_apply_adamw_tiling_data.h     # Tiling Data 结构
│   └── arch32/
│       └── my_apply_adamw_impl.h        # Kernel 实现
├── op_graph/
│   ├── my_apply_adamw_proto.h           # 图模式原型
│   └── my_apply_adamw_graph_infer.cpp   # 类型推导
├── op_api/
│   ├── aclnn_my_apply_adamw.cpp         # aclnn 实现
│   └── aclnn_my_apply_adamw.h           # aclnn 头文件
├── examples/
│   └── test_aclnn_my_apply_adamw.cpp    # 调用示例
├── tests/
│   ├── ut/                               # 单元测试
│   └── st/                               # 系统测试
└── CMakeLists.txt                        # 构建配置
```

### 2.4 物理视图

```
硬件资源映射:
┌──────────────────────────────────────────────────────────┐
│                    Ascend910B (24 AI Cores)              │
│                                                          │
│  AI Core 0:                 AI Core 1:         ...       │
│  ┌────────────┐            ┌────────────┐                │
│  │ UB (1.5MB) │            │ UB (1.5MB) │                │
│  │  ├─Input Q │            │  ├─Input Q │                │
│  │  ├─Work Buf│            │  ├─Work Buf│                │
│  │  └─Output Q│            │  └─Output Q│                │
│  │            │            │            │                │
│  │  Vector    │            │  Vector    │                │
│  └────────────┘            └────────────┘                │
│                                                          │
│  Global Memory (HBM 64GB)                                │
│  ├─ var (input/output)                                   │
│  ├─ grad (input)                                         │
│  ├─ exp_avg (input/output)                               │
│  ├─ exp_avg_sq (input/output)                            │
│  └─ workspace (临时空间)                                 │
└──────────────────────────────────────────────────────────┘
```

### 2.5 场景视图

#### 场景1：标准训练更新

```
输入：
  - var: [4096, 4096] FP32 (参数矩阵)
  - grad: [4096, 4096] FP32 (梯度矩阵)
  - exp_avg: [4096, 4096] FP32 (一阶动量)
  - exp_avg_sq: [4096, 4096] FP32 (二阶动量)
  - 标量参数: lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-2, step=100

Tiling:
  - totalLength = 16,777,216
  - blockDim = 24 (使用全部 AI Core)
  - tileNum = 8 (每个核分8块)
  - tileLength = 87,381 (每块元素数)

执行：
  - 24 核并行，每核处理 699,050 个元素
  - 每核分 8 次循环，每次处理 87,381 个元素
  - 双缓冲流水线并行

输出：
  - var: 更新后的参数
  - exp_avg: 更新后的一阶动量
  - exp_avg_sq: 更新后的二阶动量
```

---

## 3. 实现方案

### 3.1 API 映射方案

#### 3.1.1 数学公式到 Ascend C API 映射

| 数学操作 | Ascend C API | 说明 |
|---------|-------------|------|
| **权重衰减** | | |
| `lr * wd * var` | `Muls(varTmp, varLocal, lr * wd, tileLength)` | 标量乘法 |
| `var = var - lr*wd*var` | `Sub(varLocal, varLocal, varTmp, tileLength)` | 逐元素减法 |
| **动量更新** | | |
| `beta1 * exp_avg` | `Muls(tmp1, expAvgLocal, beta1, tileLength)` | 标量乘法 |
| `(1 - beta1) * grad` | `Muls(tmp2, gradLocal, 1 - beta1, tileLength)` | 标量乘法 |
| `exp_avg = beta1*m + (1-beta1)*g` | `Add(expAvgLocal, tmp1, tmp2, tileLength)` | 逐元素加法 |
| `grad^2` | `Mul(tmp3, gradLocal, gradLocal, tileLength)` | 逐元素平方 |
| `beta2 * exp_avg_sq` | `Muls(tmp4, expAvgSqLocal, beta2, tileLength)` | 标量乘法 |
| `(1 - beta2) * grad^2` | `Muls(tmp5, tmp3, 1 - beta2, tileLength)` | 标量乘法 |
| `exp_avg_sq = beta2*v + (1-beta2)*g^2` | `Add(expAvgSqLocal, tmp4, tmp5, tileLength)` | 逐元素加法 |
| **偏差修正** | | |
| `1 / (1 - beta1^step)` | Host 侧计算 `invBiasCorrection1` | 标量计算 |
| `1 / (1 - beta2^step)` | Host 侧计算 `invBiasCorrection2` | 标量计算 |
| `step_size = lr / (1 - beta1^step)` | Host 侧计算 `stepSize` | 标量计算 |
| `exp_avg_hat = exp_avg * invBiasCorrection1` | `Muls(tmp, expAvgLocal, invBiasCorrection1, tileLength)` | 标量乘法 |
| `exp_avg_sq_hat = exp_avg_sq * invBiasCorrection2` | `Muls(tmp, expAvgSqLocal, invBiasCorrection2, tileLength)` | 标量乘法 |
| **参数更新** | | |
| `sqrt(exp_avg_sq_hat)` | `Sqrt(tmp7, tmp6, tileLength)` | 逐元素开方 |
| `sqrt(v_hat) + eps` | `Adds(tmp8, tmp7, eps, tileLength)` | 标量加法 |
| `exp_avg_hat / (sqrt(v_hat) + eps)` | `Div(tmp9, expAvgLocal, tmp8, tileLength)` | 逐元素除法 |
| `stepSize * (m_hat / (sqrt(v_hat) + eps))` | `Muls(tmp10, tmp9, stepSize, tileLength)` | 标量乘法 |
| `var = var - stepSize * ...` | `Sub(varLocal, varLocal, tmp10, tileLength)` | 逐元素减法 |

#### 3.1.2 数据类型支持方案

| 输入 dtype | 内部计算 dtype | 输出 dtype | 实现策略 |
|-----------|---------------|-----------|---------|
| **float32** | float32 | float32 | 直接计算，最高精度 |
| **float16** | float32 | float16 | 混合精度：FP16 输入 → FP32 计算 → FP16 输出 |
| **bfloat16** | float32 | bfloat16 | 混合精度：BF16 输入 → FP32 计算 → BF16 输出 |

**混合精度实现**：
```cpp
// FP16/BF16 模式：需要额外的 FP32 buffer
template <typename T>
__aicore__ inline void ComputeWithCast(int64_t tileLength) {
    // Step 1: 转换到 FP32
    Cast(varFp32, varLocal, RoundMode::CAST_NONE, tileLength);
    Cast(gradFp32, gradLocal, RoundMode::CAST_NONE, tileLength);
    Cast(expAvgFp32, expAvgLocal, RoundMode::CAST_NONE, tileLength);
    Cast(expAvgSqFp32, expAvgSqLocal, RoundMode::CAST_NONE, tileLength);
    
    // Step 2: 在 FP32 上计算 AdamW
    ComputeAdamWFp32(tileLength);
    
    // Step 3: 转换回原类型
    Cast(varLocal, varFp32, RoundMode::CAST_ROUND, tileLength);
    Cast(expAvgLocal, expAvgFp32, RoundMode::CAST_ROUND, tileLength);
    Cast(expAvgSqLocal, expAvgSqFp32, RoundMode::CAST_ROUND, tileLength);
}
```

### 3.2 数据流设计

#### 3.2.1 数据流图

```
GM (Global Memory)                        UB (Unified Buffer)
┌─────────────────────┐                   ┌─────────────────────┐
│ var (input/output)  │ ──DataCopyPad──→ │ inQueueVar (TQue)   │
│ grad (input)        │ ──DataCopyPad──→ │ inQueueGrad (TQue)  │
│ exp_avg (in/out)    │ ──DataCopyPad──→ │ inQueueExpAvg (TQue)│
│ exp_avg_sq (in/out) │ ──DataCopyPad──→ │ inQueueExpAvgSq     │
└─────────────────────┘                   └─────────────────────┘
                                                    ↓
                                          ┌─────────────────────┐
                                          │  Vector 计算        │
                                          │  - 权重衰减         │
                                          │  - 动量更新         │
                                          │  - 偏差修正         │
                                          │  - 参数更新         │
                                          └─────────────────────┘
                                                    ↓
┌─────────────────────┐                   ┌─────────────────────┐
│ var (output)        │ ←─DataCopyPad──  │ outQueueVar (TQue)  │
│ exp_avg (output)    │ ←─DataCopyPad──  │ outQueueExpAvg      │
│ exp_avg_sq (output) │ ←─DataCopyPad──  │ outQueueExpAvgSq    │
└─────────────────────┘                   └─────────────────────┘
```

#### 3.2.2 流水线并行（Double Buffer）

```
时间线：
Tile 0: [MTE2-B0][Vector-B0][MTE3-B0]
Tile 1:          [MTE2-B1][Vector-B1][MTE3-B1]
Tile 2:                   [MTE2-B0][Vector-B0][MTE3-B0]
                                      ↑ MTE2 与 Vector 并行！
```

### 3.3 Tiling 策略

#### 3.3.1 多核切分策略

**原则**：
1. **充分利用多核**：blockDim = min(可用核数, 总元素数 / 最小元素数)
2. **负载均衡**：每核处理元素数尽量相同
3. **尾核处理**：最后可能不足一个完整 tile

**Tiling 参数计算**：

```cpp
// Host 侧 Tiling 实现
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);
    
    // 2. 获取输入信息
    auto inputShape = context->GetInputShape(0)->GetStorageShape();
    int64_t totalNum = inputShape.GetShapeSize();
    
    // 3. 计算多核切分
    int64_t blockFactor = Ops::Base::CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalNum, blockFactor);
    
    // 4. 计算 UB 切分
    auto dtype = context->GetInputDesc(0)->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;  // FP32=4, FP16/BF16=2
    
    // FP16/BF16 需要额外的 FP32 buffer
    int64_t bufferNum = (dtype == ge::DT_FLOAT) ? 24 : 28;
    
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    int64_t ubFactor = Ops::Base::FloorAlign(
        Ops::Base::FloorDiv((ubCanUse / typeSize), bufferNum),
        ubBlockSize);
    
    // 5. 设置 TilingData
    auto tiling = context->GetTilingData<MyApplyAdamwTilingData>();
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    
    // 6. 设置标量参数（Host 侧预计算）
    float lr = GetAttrFloat(context, "learning_rate", 1e-3f);
    float beta1 = GetAttrFloat(context, "beta1", 0.9f);
    float beta2 = GetAttrFloat(context, "beta2", 0.999f);
    float eps = GetAttrFloat(context, "epsilon", 1e-8f);
    float wd = GetAttrFloat(context, "weight_decay", 1e-2f);
    int64_t step = GetAttrInt(context, "step", 1);
    
    // 偏差修正系数（Host 侧计算，避免 Device 侧 pow 计算）
    float biasCorrection1 = 1.0f - std::pow(beta1, step);
    float biasCorrection2 = 1.0f - std::pow(beta2, step);
    float stepSize = lr / biasCorrection1;
    float invBiasCorrection1 = 1.0f / biasCorrection1;
    float invBiasCorrection2 = 1.0f / biasCorrection2;
    
    tiling->lr = lr;
    tiling->beta1 = beta1;
    tiling->beta2 = beta2;
    tiling->eps = eps;
    tiling->wd = wd;
    tiling->stepSize = stepSize;
    tiling->invBiasCorrection1 = invBiasCorrection1;
    tiling->invBiasCorrection2 = invBiasCorrection2;
    
    // 7. 设置 BlockDim
    context->SetBlockDim(usedCoreNum);
    
    // 8. 设置 TilingKey（根据 dtype）
    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_2);
    }
    context->SetTilingKey(tilingKey);
    
    return ge::GRAPH_SUCCESS;
}
```

#### 3.3.2 UB 切分策略

**UB 空间分配（以 FP32 为例，UB = 1.5MB）**：

| Buffer 类型 | 数量 | 深度 | 单个大小 | 总大小 |
|------------|------|------|---------|--------|
| `TQue<VECIN>` (输入) | 4 | 2 | tileLength * 4B | 8 * tileLength * 4B |
| `TQue<VECOUT>` (输出) | 3 | 2 | tileLength * 4B | 6 * tileLength * 4B |
| `TBuf<VECCALC>` (临时) | 10 | 1 | tileLength * 4B | 10 * tileLength * 4B |
| **总计** | - | - | - | **24 * tileLength * 4B** |

**注意**：实际实现中输出队列仅 3 个（var、exp_avg、exp_avg_sq），因为 grad 不需要输出。

**计算 ubFactor**：
```
ubFactor = (UB大小 - 预留空间) / (bufferCount * typeSize)
         = (1.5MB - 32KB) / (24 * 4B)
         = 1474560 / 96
         = 15,360 元素
```

**FP16/BF16 模式**：
- 需要额外的 FP32 buffer（4个）
- bufferCount 增加到 24 + 4 = 28
- ubFactor = 1474560 / (28 * 4) = 13,168 元素

### 3.4 内存管理策略

#### 3.4.1 UB 缓冲区分配

```cpp
template <typename T>
class MyApplyAdamwKernel {
public:
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR grad, 
                                 GM_ADDR exp_avg, GM_ADDR exp_avg_sq,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    // 流水线管理
    AscendC::TPipe pipe;
    
    // 输入队列 (Double Buffer)
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueueVar;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueueGrad;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueueExpAvg;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueueExpAvgSq;
    
    // 输出队列 (Double Buffer)
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueueVar;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueueExpAvg;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueueExpAvgSq;
    
    // 临时计算 buffer (单 buffer)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf1;  // lr*wd*var
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf2;  // (1-beta1)*grad
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf3;  // grad^2
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf4;  // (1-beta2)*grad^2
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf5;  // sqrt(v_hat)+eps
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf6;  // m_hat/(sqrt+eps)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf7;  // stepSize*...
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf8;  // intermediate
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf9;  // intermediate
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf10; // intermediate
    
    // FP16/BF16 专用：FP32 计算 buffer
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32BufVar;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32BufGrad;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32BufExpAvg;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32BufExpAvgSq;
    
    // GM 地址
    AscendC::GlobalTensor<T> varGm;
    AscendC::GlobalTensor<T> gradGm;
    AscendC::GlobalTensor<T> expAvgGm;
    AscendC::GlobalTensor<T> expAvgSqGm;
    
    // Tiling 参数
    int64_t blockLength;
    int64_t ubLength;
    
    // 标量参数
    float lr;
    float beta1;
    float beta2;
    float eps;
    float wd;
    float stepSize;
    float invBiasCorrection1;
    float invBiasCorrection2;
};
```

#### 3.4.2 初始化代码

```cpp
template <typename T>
__aicore__ inline void MyApplyAdamwKernel<T>::Init(
    GM_ADDR var, GM_ADDR grad, GM_ADDR exp_avg, GM_ADDR exp_avg_sq,
    GM_ADDR workspace, GM_ADDR tiling) {
    
    // 1. 获取 Tiling 参数
    REGISTER_TILING_DEFAULT(MyApplyAdamwTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamwTilingData, tilingData, tiling);
    
    int64_t blockIdx = AscendC::GetBlockIdx();
    blockLength = tilingData.blockFactor;
    ubLength = tilingData.ubFactor;
    
    // 计算当前核实际处理的元素数（处理尾核）
    int64_t remainderLength = tilingData.totalNum - tilingData.blockFactor * blockIdx;
    blockLength = (remainderLength > tilingData.blockFactor) ? tilingData.blockFactor : remainderLength;
    
    // 标量参数
    lr = tilingData.lr;
    beta1 = tilingData.beta1;
    beta2 = tilingData.beta2;
    eps = tilingData.eps;
    wd = tilingData.wd;
    stepSize = tilingData.stepSize;
    invBiasCorrection1 = tilingData.invBiasCorrection1;
    invBiasCorrection2 = tilingData.invBiasCorrection2;
    
    // 2. 初始化 GM 地址（偏移到当前核的数据）
    int64_t offset = blockIdx * blockLength;
    varGm.SetGlobalBuffer((__gm__ T*)var + offset, blockLength);
    gradGm.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength);
    expAvgGm.SetGlobalBuffer((__gm__ T*)exp_avg + offset, blockLength);
    expAvgSqGm.SetGlobalBuffer((__gm__ T*)exp_avg_sq + offset, blockLength);
    
    // 3. 初始化队列和 buffer
    // 输入队列（Double Buffer）
    pipe.InitBuffer(inQueueVar, 2, ubLength * sizeof(T));
    pipe.InitBuffer(inQueueGrad, 2, ubLength * sizeof(T));
    pipe.InitBuffer(inQueueExpAvg, 2, ubLength * sizeof(T));
    pipe.InitBuffer(inQueueExpAvgSq, 2, ubLength * sizeof(T));
    
    // 输出队列（Double Buffer）
    pipe.InitBuffer(outQueueVar, 2, ubLength * sizeof(T));
    pipe.InitBuffer(outQueueExpAvg, 2, ubLength * sizeof(T));
    pipe.InitBuffer(outQueueExpAvgSq, 2, ubLength * sizeof(T));
    
    // 临时 buffer（单 buffer）
    pipe.InitBuffer(tmpBuf1, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf3, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf4, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf5, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf6, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf7, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf8, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf9, ubLength * sizeof(float));
    pipe.InitBuffer(tmpBuf10, ubLength * sizeof(float));
    
    // FP16/BF16 专用：FP32 buffer
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(fp32BufVar, ubLength * sizeof(float));
        pipe.InitBuffer(fp32BufGrad, ubLength * sizeof(float));
        pipe.InitBuffer(fp32BufExpAvg, ubLength * sizeof(float));
        pipe.InitBuffer(fp32BufExpAvgSq, ubLength * sizeof(float));
    }
}
```

---

## 4. Kernel 模板选择

### 4.1 模板选择

**选择模板**：**Elementwise 逐元素模板**

**理由**：
1. **计算特性**：AdamW 的每个元素独立计算，无跨元素依赖
2. **输入输出 Shape**：4 个输入张量 Shape 相同，3 个输出张量 Shape 也相同
3. **流水线模式**：适合 Double Buffer + CopyIn/Compute/CopyOut 三段式流水线
4. **性能优化**：支持向量化计算、多核并行

### 4.2 模板参数设计

```cpp
// op_kernel/my_apply_adamw_tiling_key.h
#include "ascendc/host_api/tiling/template_argument.h"

// 模板参数定义
ASCENDC_TPL_ARGS_DECL(MyApplyAdamw,
    ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(TILE_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1)
);

// 模板参数组合
ASCENDC_TPL_SEL(
    // FP32 模式
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TILE_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
    // FP16 模式
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TILE_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
    // BF16 模式
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TILE_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    )
);
```

### 4.3 TilingData 结构定义

```cpp
// op_kernel/my_apply_adamw_tiling_data.h
struct MyApplyAdamwTilingData {
    // 数据切分参数
    int64_t totalNum;           // 总元素数
    int64_t blockFactor;        // 每核处理的元素数
    int64_t ubFactor;           // 每次 UB 处理的元素数
    
    // 标量参数（Host 侧预计算）
    float lr;                   // 学习率
    float beta1;                // 一阶动量系数
    float beta2;                // 二阶动量系数
    float eps;                  // 数值稳定性项
    float wd;                   // 权重衰减
    float stepSize;             // lr / (1 - beta1^step)
    float invBiasCorrection1;   // 1 / (1 - beta1^step)
    float invBiasCorrection2;   // 1 / (1 - beta2^step)
};
```

---

## 5. 性能优化策略

### 5.1 流水线优化

**Double Buffer 流水线**：
- **目的**：掩盖 GM ↔ UB 搬运延迟
- **实现**：所有输入输出队列 depth=2
- **效果**：MTE2/MTE3 与 Vector 计算并行

### 5.2 内存访问优化

**数据搬运优化**：
1. **批量搬运**：使用 DataCopyPad 批量搬运 tileLength 个元素
2. **对齐访问**：确保 tileLength 为 8 的倍数（32 字节对齐）
3. **连续访问**：GM 地址连续，充分利用带宽

### 5.3 计算优化

**向量化计算**：
1. **Vector API**：使用 Mul/Add/Sub/Div/Sqrt 等向量化 API
2. **批量计算**：一次处理 tileLength 个元素
3. **避免标量循环**：所有操作向量化

**标量参数优化**：
1. **Host 侧预计算**：stepSize、invBiasCorrection2 在 Host 侧计算
2. **避免 Device 侧 pow**：pow 函数在 Device 侧开销大
3. **广播标量**：使用 Muls/Adds 等标量广播 API

### 5.4 精度优化

**混合精度策略**：
1. **FP16/BF16 输入**：转 FP32 计算，保证精度
2. **累加操作**：在 FP32 上进行，避免精度损失
3. **输出转换**：使用 CAST_ROUND，保证舍入正确

**数值稳定性**：
1. **epsilon 保护**：sqrt(v_hat) + eps，防止除零
2. **FP32 累加**：动量更新在 FP32 上进行
3. **偏差修正**：Host 侧计算，避免精度问题

---

## 6. 构建命令

### 6.1 环境准备

```bash
# 1. 配置环境变量
source /usr/local/Ascend/cann/set_env.sh

# 2. 进入项目根目录
cd ops-math
```

### 6.2 编译算子

```bash
# 编译单个算子（推荐）
bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=my_apply_adamw -j16

# 编译所有算子
bash build.sh --pkg --soc=ascend910b --vendor_name=custom -j16
```

**参数说明**：
- `--pkg`：生成安装包
- `--soc=ascend910b`：目标芯片（910B 系列）
- `--vendor_name=custom`：厂商名称
- `--ops=my_apply_adamw`：指定算子名称
- `-j16`：使用 16 线程编译

### 6.3 安装算子包

```bash
# 安装生成的 run 包
./build_out/cann-ops-math-custom_linux-x86_64.run

# 验证安装
ls -la /usr/local/Ascend/opp/vendors/custom_math/
```

### 6.4 运行测试

```bash
# UT 测试
cd tests/ut
bash run_ut.sh my_apply_adamw

# ST 测试
cd tests/st
bash run_st.sh my_apply_adamw

# aclnn 调用示例
cd examples
./test_aclnn_my_apply_adamw
```

---

## 7. 风险评估

### 7.1 技术风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|-------|---------|------|---------|
| **FP16/BF16 精度损失** | 中 | 累积误差可能导致训练不稳定 | 内部使用 FP32 计算，提高精度 |
| **数值溢出** | 低 | exp_avg_sq 可能溢出 FP16 | 使用 FP32 累加，添加溢出检测 |
| **大 Shape 性能** | 低 | 超大参数更新耗时长 | 优化 Tiling 策略，充分利用多核 |
| **非对齐数据** | 低 | tileLength 不对齐导致错误 | 使用 DataCopyPad，自动处理对齐 |

### 7.2 功能风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|-------|---------|------|---------|
| **偏差修正精度** | 中 | beta1^step、beta2^step 计算精度 | Host 侧使用高精度计算 |
| **step=0 异常** | 低 | 除零错误 | 输入校验，step 必须 > 0 |
| **极端参数** | 低 | lr/eps 过大或过小 | 参数范围检查 |

### 7.3 性能风险

| 风险项 | 风险等级 | 影响 | 缓解措施 |
|-------|---------|------|---------|
| **UB 空间不足** | 低 | tileLength 过小，性能下降 | 合理的 Tiling 策略，动态调整 |
| **核数不均衡** | 低 | 尾核处理元素少 | 负载均衡策略 |
| **流水线停顿** | 低 | MTE2/MTE3/Vector 不均衡 | Double Buffer 优化 |

---

## 8. 交付件清单

### 8.1 核心交付件

| 文件 | 路径 | 说明 | 状态 |
|-----|------|------|------|
| **算子原型** | `op_host/my_apply_adamw_def.cpp` | 算子输入输出定义 | ✅ 必需 |
| **Tiling 实现** | `op_host/my_apply_adamw_tiling.cpp` | Tiling 参数计算 | ✅ 必需 |
| **Tiling Data** | `op_kernel/my_apply_adamw_tiling_data.h` | Tiling 结构体定义 | ✅ 必需 |
| **Tiling Key** | `op_kernel/my_apply_adamw_tiling_key.h` | 模板参数定义 | ✅ 必需 |
| **Kernel 入口** | `op_kernel/my_apply_adamw.cpp` | 核函数入口 | ✅ 必需 |
| **Kernel 实现** | `op_kernel/arch32/my_apply_adamw_impl.h` | 计算逻辑实现 | ✅ 必需 |
| **CMakeLists** | `CMakeLists.txt` | 构建配置 | ✅ 必需 |

### 8.2 可选交付件

| 文件 | 路径 | 说明 | 状态 |
|-----|------|------|------|
| **Shape 推导** | `op_host/my_apply_adamw_infershape.cpp` | Shape 推导（图模式） | 🔄 图模式必需 |
| **图模式原型** | `op_graph/my_apply_adamw_proto.h` | 图模式原型定义 | 🔄 图模式必需 |
| **类型推导** | `op_graph/my_apply_adamw_graph_infer.cpp` | 类型推导 | 🔄 图模式必需 |
| **aclnn 接口** | `op_api/aclnn_my_apply_adamw.cpp` | aclnn 实现 | 🔄 单算子调用必需 |
| **aclnn 头文件** | `op_api/aclnn_my_apply_adamw.h` | aclnn 头文件 | 🔄 单算子调用必需 |

### 8.3 测试交付件

| 文件 | 路径 | 说明 | 状态 |
|-----|------|------|------|
| **UT 测试** | `tests/ut/test_my_apply_adamw.cpp` | 单元测试 | ✅ 必需 |
| **ST 测试** | `tests/st/test_my_apply_adamw.py` | 系统测试 | ✅ 必需 |
| **调用示例** | `examples/test_aclnn_my_apply_adamw.cpp` | aclnn 调用示例 | 📋 推荐 |

### 8.4 文档交付件

| 文件 | 路径 | 说明 | 状态 |
|-----|------|------|------|
| **算子说明** | `README.md` | 算子功能说明 | ✅ 必需 |
| **API 文档** | `docs/aclnnMyApplyAdamw.md` | aclnn API 文档 | 📋 推荐 |

---

## 9. 开发计划

### 9.1 Phase 1：基础功能（2-3 天）

**目标**：实现 FP32 单核基础版本

**任务**：
1. ✅ 算子原型定义（`_def.cpp`）
2. ✅ Tiling 实现（`_tiling.cpp`）
3. ✅ Kernel 基础实现（FP32，单核）
4. ✅ UT 基础测试（FP32，小 Shape）
5. ✅ ST 精度验证（对比 PyTorch）

**验收标准**：
- FP32 精度达标（相对误差 < 1e-5）
- 小 Shape 测试通过（< 10K 元素）
- UT 覆盖率 > 80%

### 9.2 Phase 2：功能完善（2-3 天）

**目标**：支持多核并行 + FP16/BF16

**任务**：
1. ✅ 多核并行实现（Tiling 策略）
2. ✅ FP16 混合精度支持
3. ✅ BF16 混合精度支持
4. ✅ 大 Shape 测试（> 1M 元素）
5. ✅ 边界条件测试（零值、极值）

**验收标准**：
- 多核加速比 > 10x（24 核）
- FP16/BF16 精度达标（相对误差 < 1e-3）
- 大 Shape 测试通过
- UT 覆盖率 > 90%

### 9.3 Phase 3：性能优化（2-3 天）

**目标**：性能达标，优化流水线

**任务**：
1. ✅ Double Buffer 流水线优化
2. ✅ 内存访问优化
3. ✅ 计算向量化优化
4. ✅ 性能基准测试
5. ✅ 性能对比分析（vs PyTorch）

**验收标准**：
- AI Core 利用率 > 80%
- 性能达到 PyTorch CPU 的 5x 以上
- 无性能回归

---

## 10. 附录

### 10.1 PyTorch 参考实现

```python
import torch

def my_apply_adamw(
    var, grad, exp_avg, exp_avg_sq,
    lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2, step=1
):
    """
    AdamW 优化器参数更新
    
    Args:
        var: 参数张量 (in-place 更新)
        grad: 梯度张量
        exp_avg: 一阶动量 (in-place 更新)
        exp_avg_sq: 二阶动量 (in-place 更新)
        lr: 学习率
        beta1: 一阶动量系数
        beta2: 二阶动量系数
        eps: 数值稳定性项
        weight_decay: 权重衰减
        step: 当前步数
    
    Returns:
        var, exp_avg, exp_avg_sq (原地更新)
    """
    # Step 1: 权重衰减（解耦）
    var.add_(var, alpha=-lr * weight_decay)
    
    # Step 2: 动量更新
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    
    # Step 3: 偏差修正
    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step
    step_size = lr / bias_correction1
    
    # Step 4: 参数更新
    exp_avg_sq_hat = exp_avg_sq / bias_correction2
    var.addcdiv_(exp_avg, exp_avg_sq_hat.sqrt().add_(eps), value=-step_size)
    
    return var, exp_avg, exp_avg_sq
```

### 10.2 测试用例示例

```python
import torch
import numpy as np

def test_my_apply_adamw():
    # 测试参数
    shape = (1024, 1024)
    dtype = torch.float32
    device = 'cpu'
    
    # 初始化输入
    var = torch.randn(shape, dtype=dtype, device=device)
    grad = torch.randn(shape, dtype=dtype, device=device)
    exp_avg = torch.zeros(shape, dtype=dtype, device=device)
    exp_avg_sq = torch.zeros(shape, dtype=dtype, device=device)
    
    # 保存原始值用于对比
    var_ref = var.clone()
    exp_avg_ref = exp_avg.clone()
    exp_avg_sq_ref = exp_avg_sq.clone()
    
    # 标量参数
    lr = 1e-3
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 1e-2
    step = 100
    
    # PyTorch 参考
    var_ref, exp_avg_ref, exp_avg_sq_ref = my_apply_adamw(
        var_ref, grad, exp_avg_ref, exp_avg_sq_ref,
        lr, beta1, beta2, eps, weight_decay, step
    )
    
    # Ascend C 实现（通过 aclnn 调用）
    # var, exp_avg, exp_avg_sq = aclnn_my_apply_adamw(...)
    
    # 精度验证
    rtol = 1e-5
    atol = 1e-6
    
    assert torch.allclose(var, var_ref, rtol=rtol, atol=atol), "var mismatch"
    assert torch.allclose(exp_avg, exp_avg_ref, rtol=rtol, atol=atol), "exp_avg mismatch"
    assert torch.allclose(exp_avg_sq, exp_avg_sq_ref, rtol=rtol, atol=atol), "exp_avg_sq mismatch"
    
    print("✅ Test passed!")
```

### 10.3 常见问题

**Q1：为什么需要在 Host 侧计算偏差修正系数？**

A：pow 函数在 Device 侧开销大，且可能精度不足。在 Host 侧预计算 stepSize 和 invBiasCorrection2，Device 侧直接使用，提高性能和精度。

**Q2：FP16/BF16 模式为什么需要额外的 FP32 buffer？**

A：FP16/BF16 的数值范围和精度有限，累加操作容易产生精度损失。使用 FP32 进行中间计算，保证数值稳定性。

**Q3：如何处理 tileLength 非 32 字节对齐的情况？**

A：使用 DataCopyPad API，自动处理非对齐数据，无需手动填充。

**Q4：如何验证算子正确性？**

A：
1. UT 测试：小 Shape，逐元素对比
2. ST 测试：大 Shape，统计误差（均值、方差、最大值）
3. 对比 PyTorch AdamW，确保相对误差 < 1e-5（FP32）

---

### 10.3 实现与设计差异说明

**Q1：为什么实际实现的计算顺序与部分资料不同？**

A：AdamW 的动量更新和权重衰减在数学上是独立的操作，顺序不影响最终结果。实际实现采用：动量更新 → 权重衰减 → 偏差修正 → 参数更新，这样更符合代码逻辑的清晰性。

**Q2：为什么 TilingData 字段名与设计初稿不同？**

A：实际实现采用了更简洁的字段名：
- `totalNum` 替代 `totalLength` - 更符合元素计数语义
- `blockFactor` 替代 `elementsPerCore` - 表示每核处理因子
- `ubFactor` 替代 `tileLength` - 表示 UB 处理因子

**Q3：为什么需要两个偏差修正系数？**

A：实际实现中计算了 `invBiasCorrection1` 和 `invBiasCorrection2`：
- `invBiasCorrection1 = 1 / (1 - beta1^step)` - 用于修正一阶动量
- `invBiasCorrection2 = 1 / (1 - beta2^step)` - 用于修正二阶动量
- `stepSize = lr * invBiasCorrection1` - 学习率修正

这样避免在 Kernel 中进行除法操作，提高性能。

**Q4：Buffer 数量为什么是 24/28？**

A：实际计算如下：
- FP32 模式：4输入队列×2 + 3输出队列×2 + 10临时buffer = 24
- FP16/BF16 模式：24 + 4个FP32转换buffer = 28

设计初稿误算为 18/52，实际输出队列仅 3 个（grad 不需要输出）。

**Q5：为什么临时 buffer 使用 FP32 类型？**

A：即使输入是 FP16/BF16，临时计算 buffer 也使用 FP32 类型，原因：
1. 提高数值稳定性，避免累加误差
2. 统一 buffer 管理，简化代码
3. FP16/BF16 模式下，会先将数据转换到 FP32 再计算

---

**文档版本**：v1.1  
**创建时间**：2026-03-03  
**最后更新**：2026-03-07  
**作者**：CANNBot  
**审核状态**：已更新（根据实际实现同步）
