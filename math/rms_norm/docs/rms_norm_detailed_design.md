# RmsNorm 算子详细设计

## 1. 设计概述

### 1.1 设计目标
- 支持Ascend 910B平台
- 支持FLOAT32/FLOAT16/BFLOAT16三种数据类型
- 实现高性能的RmsNorm计算
- 满足精度要求的同时优化性能

### 1.2 设计原则
- **分阶段计算**: 将计算分解为多个阶段，便于流水线优化
- **内存高效**: 充分利用UB空间，减少GM访问
- **并行优化**: 多核并行+流水线并行

## 2. 整体架构

### 2.1 算子层次结构

```
┌─────────────────────────────────────────┐
│           aclnnRmsNorm (API层)           │
├─────────────────────────────────────────┤
│         op_host (Host端)                 │
│  ┌─────────────────────────────────────┐│
│  │  - InferShape                       ││
│  │  - Tiling计算                       ││
│  │  - 算子选择器                       ││
│  └─────────────────────────────────────┘│
├─────────────────────────────────────────┤
│         op_kernel (Kernel层)             │
│  ┌─────────────────────────────────────┐│
│  │  - RmsNormKernel (Vector计算)       ││
│  │  - 数据搬运                         ││
│  │  - 流水线调度                       ││
│  └─────────────────────────────────────┘│
└─────────────────────────────────────────┘
```

### 2.2 目录结构

```
rms_norm/
├── op_api/
│   ├── rms_norm.cpp              # API实现
│   ├── rms_norm.h                # API头文件
│   └── aclnn_rms_norm.cpp        # aclnn接口
├── op_host/
│   ├── rms_norm_def.cpp          # 算子定义
│   ├── rms_norm_tiling.cpp       # Tiling计算
│   └── config/
│       └── rms_norm_config.h     # 配置文件
├── op_kernel/
│   ├── rms_norm.cpp              # Kernel主文件
│   ├── rms_norm_tiling_data.h    # Tiling数据结构
│   └── rms_norm_tiling_key.h     # Tiling Key定义
├── op_graph/
│   ├── rms_norm_proto.h          # 算子原型
│   └── rms_norm_graph_infer.cpp  # 图推理
├── examples/
│   └── test_aclnn_rms_norm.cpp   # 测试样例
├── tests/
│   └── ut/                       # 单元测试
└── docs/                         # 文档
```

## 3. 算法设计

### 3.1 算法流程

```
输入: x[*, n], gamma[n], epsilon
输出: y[*, n]

步骤1: 计算平方和
  sum_sq = Σ(x[i]²), i=0..n-1

步骤2: 计算均值
  mean_sq = sum_sq / n

步骤3: 计算归一化因子
  rms = 1 / sqrt(mean_sq + epsilon)

步骤4: 归一化并缩放
  y[i] = x[i] * rms * gamma[i], i=0..n-1
```

### 3.2 Kernel实现算法

```
Kernel流程 (单行处理):
1. 从GM加载x[row]到UB (x_local)
2. 从GM加载gamma到UB (gamma_local)
3. 计算 x² 并累加得到 sum_sq
4. 计算 rms = 1 / sqrt(sum_sq / n + epsilon)
5. 计算 y = x * rms * gamma
6. 将 y 写回GM
```

### 3.3 Tiling策略

#### 3.3.1 行切分策略
- **切分维度**: 按行切分，每行由一个block处理
- **切分公式**:
  ```
  rows_per_core = total_rows / num_cores
  剩余行分配给前几个core
  ```

#### 3.3.2 列切分策略
- **触发条件**: norm_size > UB容量限制
- **切分方式**: 将norm_size切分为多个块
- **UB空间计算**:
  ```
  每块大小 = (UB_SIZE - 预留空间) / 4 (输入+输出+gamma+临时)
  ```

#### 3.3.3 Tiling数据结构

```cpp
struct RmsNormTilingData {
    int64_t totalRowNum;      // 总行数
    int64_t colNum;           // 列数(norm_size)
    int64_t rowBlockFactor;   // 每个block处理的行数
    int64_t colUbFactor;      // UB中每块的列数
    float epsilon;            // epsilon值
};
```

## 4. Kernel详细设计

### 4.1 数据类型处理

#### 4.1.1 FLOAT32实现
```cpp
// 直接使用FP32计算
// x: FP32, gamma: FP32, output: FP32
// sum使用FP32累加
```

#### 4.1.2 FLOAT16实现
```cpp
// 输入输出为FP16，中间计算使用FP32
// x: FP16 -> FP32 (计算)
// gamma: FP16 -> FP32
// sum: FP32
// output: FP32 -> FP16
```

#### 4.1.3 BFLOAT16实现
```cpp
// 输入输出为BF16，中间计算使用FP32
// x: BF16 -> FP32 (计算)
// gamma: BF16 -> FP32
// sum: FP32
// output: FP32 -> BF16
```

### 4.2 内存布局

#### 4.2.1 UB布局
```
┌─────────────────────────────────────┐
│  x_local (输入buffer)               │ ← colUbFactor elements
├─────────────────────────────────────┤
│  gamma_local (gamma buffer)         │ ← colUbFactor elements
├─────────────────────────────────────┤
│  temp_local (临时buffer)            │ ← colUbFactor elements
├─────────────────────────────────────┤
│  y_local (输出buffer)               │ ← colUbFactor elements
└─────────────────────────────────────┘
```

#### 4.2.2 双缓冲设计
```
Ping-Pong Buffer结构:
┌──────────────────┬──────────────────┐
│   Ping Buffer    │   Pong Buffer    │
│  (正在计算)       │  (正在搬运)       │
└──────────────────┴──────────────────┘

流水线:
时刻T:   计算Ping   | 搬运Pong
时刻T+1: 搬运Ping   | 计算Pong
```

### 4.3 核函数设计

#### 4.3.1 主Kernel入口

```cpp
template <typename T, typename U = float>
__aicore__ inline void RmsNormKernel(
    GM_ADDR x_gm,        // 输入GM地址
    GM_ADDR gamma_gm,    // gamma GM地址
    GM_ADDR y_gm,        // 输出GM地址
    GM_ADDR tiling_gm,   // Tiling数据地址
    GM_ADDR workspace_gm // 工作空间地址
)
```

#### 4.3.2 计算步骤分解

```cpp
// 步骤1: 加载数据
DataCopy(x_local, x_gm[row_start], colNum);
DataCopy(gamma_local, gamma_gm, colNum);

// 步骤2: 计算平方和
for (int i = 0; i < colNum; ++i) {
    temp_local[i] = x_local[i] * x_local[i];
}
ReduceSum(sum_local, temp_local, colNum);

// 步骤3: 计算rms
// rms = 1 / sqrt(sum / colNum + epsilon)
Div(mean_local, sum_local, colNum_local);
Adds(mean_local, mean_local, epsilon);
Sqrt(rms_local, mean_local);
Reciprocal(rms_local, rms_local);

// 步骤4: 归一化并缩放
Mul(y_local, x_local, rms_local);
Mul(y_local, y_local, gamma_local);

// 步骤5: 写回结果
DataCopy(y_gm[row_start], y_local, colNum);
```

### 4.4 流水线设计

#### 4.4.1 单缓冲模式
```
适用于: norm_size较大，UB空间紧张
执行顺序:
Load → Compute → Store (串行)
```

#### 4.4.2 双缓冲模式
```
适用于: norm_size较小，UB空间充足
并行执行:
┌────────┬────────┬────────┐
│ Load-0 │ Load-1 │ Load-2 │
├────────┼────────┼────────┤
│        │Comp-0  │Comp-1  │
├────────┼────────┼────────┤
│        │        │Store-0 │
└────────┴────────┴────────┘
```

## 5. Host端设计

### 5.1 InferShape实现

```cpp
ge::graphStatus RmsNormInferShape(
    ge::Operator& op,
    std::vector<ge::TensorDesc>& input_desc,
    std::vector<ge::TensorDesc>& output_desc
) {
    // 1. 获取输入shape
    auto x_shape = input_desc[0].GetShape();
    
    // 2. 获取gamma shape
    auto gamma_shape = input_desc[1].GetShape();
    
    // 3. 获取normalized_shape属性
    std::vector<int64_t> normalized_shape;
    op.GetAttr("normalized_shape", normalized_shape);
    
    // 4. 校验shape一致性
    // gamma的shape必须等于normalized_shape
    // normalized_shape必须等于x的后几维
    
    // 5. 输出shape与输入shape相同
    output_desc[0].SetShape(x_shape);
    
    return ge::GRAPH_SUCCESS;
}
```

### 5.2 Tiling计算

```cpp
ge::graphStatus RmsNormTiling(
    ge::Operator& op,
    TilingContext& context
) {
    // 1. 获取输入信息
    auto x_shape = context.GetInputShape(0);
    int64_t total_rows = 计算总行数(x_shape);
    int64_t col_num = normalized_shape[0];
    
    // 2. 获取硬件信息
    uint32_t core_num = context.GetCoreNum();
    uint32_t ub_size = context.GetUBSize();
    
    // 3. 计算切分策略
    // 3.1 计算每个core处理的行数
    int64_t row_block_factor = (total_rows + core_num - 1) / core_num;
    
    // 3.2 计算UB中的列块大小
    // 预留输入+输出+gamma+临时，共4个buffer
    int64_t col_ub_factor = col_num;
    size_t required_ub = col_num * sizeof(float) * 4;
    if (required_ub > ub_size * 0.9) {  // 留10%余量
        col_ub_factor = (ub_size * 0.9) / (sizeof(float) * 4);
    }
    
    // 4. 填充Tiling数据
    RmsNormTilingData tiling;
    tiling.totalRowNum = total_rows;
    tiling.colNum = col_num;
    tiling.rowBlockFactor = row_block_factor;
    tiling.colUbFactor = col_ub_factor;
    tiling.epsilon = epsilon;
    
    // 5. 写入Tiling
    context.SetTiling(tiling);
    
    // 6. 设置block dim
    context.SetBlockDim(core_num);
    
    return ge::GRAPH_SUCCESS;
}
```

### 5.3 算子选择器

```cpp
// 根据数据类型选择合适的kernel
int SelectRmsNormKernel(
    const ge::TensorDesc& x_desc,
    const ge::TensorDesc& gamma_desc
) {
    auto dtype = x_desc.GetDataType();
    
    switch (dtype) {
        case ge::DT_FLOAT:
            return RMS_NORM_SCH_MODE_FP32;
        case ge::DT_FLOAT16:
            return RMS_NORM_SCH_MODE_FP16;
        case ge::DT_BFLOAT16:
            return RMS_NORM_SCH_MODE_BF16;
        default:
            return -1;  // 不支持的类型
    }
}
```

## 6. API设计

### 6.1 aclnn接口

```cpp
// 非原地操作
aclnnStatus aclnnRmsNorm(
    aclTensor* x,
    aclTensor* gamma,
    double epsilon,
    aclIntArray* normalized_shape,
    aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);

aclnnStatus aclnnRmsNormWorkspace(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor
);

// 原地操作（可选）
aclnnStatus aclnnInplaceRmsNorm(
    aclTensor* x_ref,
    aclTensor* gamma,
    double epsilon,
    aclIntArray* normalized_shape,
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);
```

### 6.2 Graph接口

```cpp
// 算子原型
REG_OP(RmsNorm)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BFLOAT16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BFLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BFLOAT16}))
    .ATTR(epsilon, Float, 1e-6)
    .ATTR(normalized_shape, ListInt, {})
    .OP_END();
```

## 7. 性能优化设计

### 7.1 指令优化

#### 7.1.1 向量化指令
- 使用`Mul`、`Add`等Vector指令批量计算
- 避免标量计算

#### 7.1.2 Reduce优化
- 使用高精度累加器进行ReduceSum
- 利用硬件Reduce指令

#### 7.1.3 倒数优化
- 使用`Reciprocal`指令代替除法
- 减少除法指令开销

### 7.2 内存优化

#### 7.2.1 UB复用
- gamma常量可缓存在UB中（多行复用）
- 临时buffer可与其他buffer复用

#### 7.2.2 GM访问优化
- 连续访问，提高带宽利用率
- 对齐访问，避免bank conflict

### 7.3 流水线优化

#### 7.3.1 数据预取
- 提前加载下一行数据
- 隐藏访存延迟

#### 7.3.2 双缓冲流水线
```
流水线时序图:
┌──────────┬──────────┬──────────┬──────────┐
│  Load-0  │  Load-1  │  Load-2  │  Load-3  │
├──────────┼──────────┼──────────┼──────────┤
│          │ Compute-0│ Compute-1│ Compute-2│
├──────────┼──────────┼──────────┼──────────┤
│          │          │  Store-0 │  Store-1 │
└──────────┴──────────┴──────────┴──────────┘
```

## 8. 精度保障设计

### 8.1 中间精度

| 数据类型 | 输入精度 | 累加精度 | 输出精度 |
|---------|---------|---------|---------|
| FLOAT32 | FP32 | FP32 | FP32 |
| FLOAT16 | FP16 | FP32 | FP16 |
| BFLOAT16 | BF16 | FP32 | BF16 |

### 8.2 Kahan求和（可选）
对于超大norm_size场景，使用Kahan求和减少累加误差：
```cpp
float sum = 0.0f;
float compensation = 0.0f;
for (int i = 0; i < n; ++i) {
    float y = x[i] * x[i] - compensation;
    float t = sum + y;
    compensation = (t - sum) - y;
    sum = t;
}
```

## 9. 错误处理设计

### 9.1 参数校验

```cpp
// Host端校验
ge::graphStatus ValidateParams(
    const ge::TensorDesc& x_desc,
    const ge::TensorDesc& gamma_desc,
    float epsilon,
    const std::vector<int64_t>& normalized_shape
) {
    // 1. 检查数据类型
    if (!IsSupportedDtype(x_desc.GetDataType())) {
        return ge::GRAPH_FAILED;
    }
    
    // 2. 检查shape一致性
    if (!IsShapeMatch(gamma_desc, normalized_shape)) {
        return ge::GRAPH_FAILED;
    }
    
    // 3. 检查epsilon
    if (epsilon <= 0) {
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}
```

### 9.2 运行时错误

| 错误码 | 含义 | 处理方式 |
|-------|------|---------|
| 0 | 成功 | - |
| 1 | 参数无效 | 返回错误，不执行 |
| 2 | Shape不匹配 | 返回错误，不执行 |
| 3 | 内存不足 | 返回错误，不执行 |
| 4 | 数据类型不支持 | 返回错误，不执行 |

## 10. 测试策略

### 10.1 功能测试
- 基本功能: 正常输入输出
- 边界值: 最小/最大shape
- 特殊值: NaN, Inf

### 10.2 精度测试
- 与PyTorch结果对比
- 多数据类型精度验证

### 10.3 性能测试
- 不同shape的性能
- 带宽利用率
- AI Core利用率

## 11. 风险与对策

| 风险 | 影响 | 对策 |
|-----|------|------|
| UB容量不足 | 大shape无法处理 | 列切分策略 |
| 精度损失 | FP16精度不达标 | 使用FP32累加 |
| 性能不达标 | 效率低 | 优化流水线 |

## 12. 后续优化方向

1. **FP8支持**: 添加FP8数据类型支持
2. **动态Shape**: 支持动态shape输入
3. **融合优化**: 与前后算子融合
4. **多Stream**: 支持多Stream并行

## 附录

### A. Tiling Key定义

```cpp
#define RMS_NORM_SCH_MODE_FP32 0
#define RMS_NORM_SCH_MODE_FP16 1
#define RMS_NORM_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(
    RmsNorm,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, 
        RMS_NORM_SCH_MODE_FP32, 
        RMS_NORM_SCH_MODE_FP16, 
        RMS_NORM_SCH_MODE_BF16));
```

### B. 寄存器分配

| 寄存器 | 用途 |
|-------|------|
| x_local | 输入buffer |
| gamma_local | gamma buffer |
| temp_local | 临时计算buffer |
| y_local | 输出buffer |
