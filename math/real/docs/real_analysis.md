# Real 算子现状分析

## 1. 算子概述

**算子名称**：Real  
**功能**：从复数张量中提取实部  
**分类**：逐元素计算（Elementwise）  
**计算模式**：单输入单输出（Unary）  

---

## 2. 输入输出数据类型支持

### 2.1 TBE 版本支持类型

| 输入类型 | 输出类型 | 是否支持 | 说明 |
|---------|---------|---------|------|
| float16 | float16 | ✅ | 实数输入直接返回 |
| float32 | float32 | ✅ | 实数输入直接返回 |
| complex32 | float16 | ✅ | 提取复数实部 |
| complex64 | float32 | ✅ | 提取复数实部 |
| int32 | - | ❌ | 不支持 |
| int64 | - | ❌ | 不支持 |
| uint8 | - | ❌ | 不支持 |

### 2.2 AscendC 版本支持类型

| 输入类型 | 输出类型 | 是否支持 | 说明 |
|---------|---------|---------|------|
| complex64 | float | ✅ | 提取复数实部 |
| complex32 | half | ✅ | 提取复数实部 |

**对比**：
- TBE 版本支持实数类型直接返回
- AscendC 版本仅支持复数类型
- 两者都支持 complex32/complex64

---

## 3. 广播机制分析

### 3.1 是否涉及广播？

**❌ 不涉及广播**

Real 算子是逐元素计算，输入和输出的形状完全相同：

```
输入形状: [N, C, H, W]
输出形状: [N, C, H, W]
```

### 3.2 形状要求

- **输入形状**：任意形状
- **输出形状**：必须与输入形状完全一致
- **约束**：不支持形状广播或自动扩展

### 3.3 示例

```python
# ✅ 正确用法
x = torch.complex64([...])  # shape: [2, 3, 4]
y = torch.real(x)           # shape: [2, 3, 4]

# ❌ 错误用法（不支持）
x = torch.complex64([...])  # shape: [2, 3, 4]
y = torch.real(x)           # shape: [2, 3] ← 形状不匹配
```

---

## 4. 计算公式

### 4.1 数学表达

对于复数 z：
```
z = a + bi
real(z) = a
```

其中：
- `a` 是实部（real part）
- `b` 是虚部（imaginary part）

### 4.2 张量运算

对于输入张量 `x`，输出张量 `y`：
```
y[i] = real(x[i])
```

### 4.3 具体示例

#### 示例 1：单元素
```python
x = complex(3.0, 4.0)  # 3 + 4i
y = real(x)            # 3.0
```

#### 示例 2：向量
```python
x = [complex(1, 2), complex(3, 4), complex(5, 6)]
   # [1+2i, 3+4i, 5+6i]
y = real(x)
   # [1.0, 3.0, 5.0]
```

#### 示例 3：矩阵
```python
x = [[complex(1, 2), complex(3, 4)],
     [complex(5, 6), complex(7, 8)]]
   
y = real(x)
   # [[1.0, 3.0],
   #  [5.0, 7.0]]
```

---

## 5. 条件分支分析

### 5.1 TBE 版本分支逻辑

```python
def real(raw_tensor):
    # 分支 1: 类型检查
    if raw_tensor.dtype not in ["float16", "float32", "complex32", "complex64"]:
        raise RuntimeError("Unsupported dtype")
    
    # 分支 2: 实数输入
    if raw_tensor.dtype in ["float16", "float32"]:
        # 实数直接返回（加0避免引用）
        return elewise_single_VS_add(raw_tensor, 0)
    
    # 分支 3: 复数输入
    if raw_tensor.dtype in ["complex32", "complex64"]:
        # 提取实部
        return elewise_single_real(raw_tensor)
```

### 5.2 AscendC 版本分支逻辑

```cpp
void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    // 编译期类型判断
    if constexpr (std::is_same<DTYPE_X, complex64>::value) {
        // 分支 1: complex64 -> float
        RealDag<complex64, float> sch;
        sch.Process();
    } 
    else if constexpr (std::is_same<DTYPE_X, complex32>::value) {
        // 分支 2: complex32 -> half
        RealDag<complex32, half> sch;
        sch.Process();
    }
}
```

### 5.3 分支总结

| 条件 | TBE 行为 | AscendC 行为 |
|-----|---------|-------------|
| float16 输入 | 直接返回 | ❌ 不支持 |
| float32 输入 | 直接返回 | ❌ 不支持 |
| complex32 输入 | 提取实部 | 提取实部 |
| complex64 输入 | 提取实部 | 提取实部 |
| 其他类型 | 报错 | 编译失败 |

---

## 6. 流程图

### 6.1 TBE 版本完整流程图

```mermaid
graph TD
    Start[开始: real算子调用] --> CheckInput{检查输入类型}
    
    CheckInput -->|float16| FloatPath[实数路径]
    CheckInput -->|float32| FloatPath
    CheckInput -->|complex32| ComplexPath[复数路径]
    CheckInput -->|complex64| ComplexPath
    CheckInput -->|其他类型| Error1[抛出异常: 不支持的类型]
    
    FloatPath --> AddZero[y = x + 0]
    AddZero --> ReturnFloat[返回实数张量]
    
    ComplexPath --> Classify[形状分类 Classify]
    Classify --> LoopShape{遍历所有形状实例}
    
    LoopShape --> CreatePlaceholder[创建 TVM Placeholder]
    CreatePlaceholder --> ComputeReal[调用 tbe.real API]
    ComputeReal --> AutoSchedule[自动调度 Auto Schedule]
    AutoSchedule --> BuildKernel[编译生成内核]
    BuildKernel --> CheckLoop{是否还有形状实例?}
    
    CheckLoop -->|是| LoopShape
    CheckLoop -->|否| ReturnComplex[返回复数实部张量]
    
    Error1 --> End[结束]
    ReturnFloat --> End
    ReturnComplex --> End
    
    style Start fill:#e1f5ff
    style End fill:#ffe1e1
    style FloatPath fill:#fff4e1
    style ComplexPath fill:#e1ffe1
    style Error1 fill:#ffcccc
```

### 6.2 AscendC 版本完整流程图

```mermaid
graph TD
    Start[开始: real算子调用] --> GetTiling[获取 Tiling 参数]
    GetTiling --> CheckType{编译期类型判断}
    
    CheckType -->|complex64| Branch1[分支 1: complex64]
    CheckType -->|complex32| Branch2[分支 2: complex32]
    CheckType -->|其他类型| CompileError[编译期错误]
    
    Branch1 --> InitSch1[初始化 ElementwiseSch<br/>complex64, float]
    InitSch1 --> Init1[Init: x, y]
    Init1 --> Process1[Process: 数据处理]
    
    Branch2 --> InitSch2[初始化 ElementwiseSch<br/>complex32, half]
    InitSch2 --> Init2[Init: x, y]
    Init2 --> Process2[Process: 数据处理]
    
    Process1 --> CopyIn[CopyIn: GM → UB]
    CopyIn --> ExtractReal1[提取实部: GetValue.real]
    ExtractReal1 --> CopyOut1[CopyOut: UB → GM]
    
    Process2 --> CopyIn
    CopyIn --> ExtractReal2[提取实部: GetValue.real]
    ExtractReal2 --> CopyOut2[CopyOut: UB → GM]
    
    CopyOut1 --> Return1[返回 float 结果]
    CopyOut2 --> Return2[返回 half 结果]
    
    CompileError --> End[结束]
    Return1 --> End
    Return2 --> End
    
    style Start fill:#e1f5ff
    style End fill:#ffe1e1
    style Branch1 fill:#fff4e1
    style Branch2 fill:#e1ffe1
    style CompileError fill:#ffcccc
```

### 6.3 DAG 内部详细流程图

```mermaid
graph TD
    Start[开始处理] --> CopyIn[数据搬入: GM → UB]
    
    CopyIn --> CheckCount{检查元素个数}
    CheckCount --> InitLoop[初始化循环变量 i=0]
    
    InitLoop --> LoopCondition{i < repeatTimes?}
    LoopCondition -->|否| ProcessTail[处理尾块数据]
    LoopCondition -->|是| ExtractLoop[循环提取实部]
    
    ExtractLoop --> LoadData[加载数据到向量寄存器]
    LoadData --> GetValue[GetValue 获取复数元素]
    GetValue --> GetReal[.real 提取实部]
    GetReal --> SetValue[SetValue 写入输出张量]
    SetValue --> UpdateCounter[i++]
    
    UpdateCounter --> LoopCondition
    
    ProcessTail --> CheckTail{尾块大小 > 0?}
    CheckTail -->|否| CopyOut[数据搬出: UB → GM]
    CheckTail -->|是| ProcessTailBlock[处理尾块元素]
    ProcessTailBlock --> CopyOut
    
    CopyOut --> Barrier[内存屏障同步]
    Barrier --> End[结束]
    
    style Start fill:#e1f5ff
    style End fill:#ffe1e1
    style CopyIn fill:#fff4e1
    style CopyOut fill:#fff4e1
    style ExtractLoop fill:#e1ffe1
```

---

## 7. 文字说明

### 7.1 TBE 版本执行流程

#### 阶段 1: 输入验证
1. **类型检查**：验证输入数据类型是否在支持列表中
2. **参数验证**：检查 shape、format 等参数合法性
3. **模式分类**：根据输入形状进行 OpPatternMode.ELEWISE 分类

#### 阶段 2: 计算图构建
1. **实数路径**：
   - 输入为 float16/float32
   - 执行 `VS_add(x, 0)` 操作
   - 直接返回原数据（避免引用）

2. **复数路径**：
   - 输入为 complex32/complex64
   - 创建 TVM placeholder
   - 调用 `tbe.real(input)` API
   - 生成 `elewise_single_real` IR 指令

#### 阶段 3: 调度优化
1. **自动调度**：调用 `tbe.auto_schedule(res)`
2. **多形状处理**：循环处理所有形状实例
3. **内核编译**：生成可执行二进制

#### 阶段 4: 执行
1. **数据搬入**：GM → UB
2. **向量计算**：提取实部
3. **数据搬出**：UB → GM

### 7.2 AscendC 版本执行流程

#### 阶段 1: 编译期准备
1. **类型分发**：使用 `if constexpr` 进行编译期类型判断
2. **DAG 实例化**：根据类型实例化对应的 DAG 模板

#### 阶段 2: 运行时初始化
1. **获取 Tiling**：从 GM 读取 tiling 数据
2. **初始化调度器**：创建 `ElementwiseSch` 对象
3. **设置内存缓冲**：初始化输入输出队列

#### 阶段 3: 数据处理
1. **分块处理**：
   ```cpp
   for (tileIdx = 0; tileIdx < tileNum; tileIdx++) {
       CopyIn(tileOffset);     // GM → UB
       Compute(tileLength);    // 提取实部
       CopyOut(tileOffset);    // UB → GM
   }
   ```

2. **尾块处理**：
   ```cpp
   if (lastTileLength > 0) {
       ProcessTail(lastTileLength);
   }
   ```

3. **实部提取**：
   ```cpp
   for (i = 0; i < count; i++) {
       complex_val = src.GetValue(i);
       real_val = complex_val.real();
       dst.SetValue(i, real_val);
   }
   ```

#### 阶段 4: 流水线同步
1. **内存屏障**：确保数据一致性
2. **队列同步**：等待所有计算完成

### 7.3 关键技术点

#### 1. 数据对齐
- **UB 对齐**：32 字节对齐
- **向量长度**：VL = 64 (float32) / 128 (float16)
- **块大小**：32 字节（8 个 float32）

#### 2. 性能优化
- **双缓冲**：减少内存延迟
- **流水线**：隐藏数据搬运开销
- **向量化**：充分利用向量计算单元

#### 3. 内存管理
- **输入队列**：`TQue<QuePosition::VECIN, 2>`
- **输出队列**：`TQue<QuePosition::VECOUT, 2>`
- **临时缓冲**：根据需要动态分配

---

## 8. 对比分析

### 8.1 TBE vs AscendC

| 特性 | TBE 版本 | AscendC 版本 |
|-----|---------|-------------|
| **开发语言** | Python | C++ |
| **类型检查** | 运行时 | 编译期 |
| **实数输入** | ✅ 支持 | ❌ 不支持 |
| **复数输入** | ✅ 支持 | ✅ 支持 |
| **性能** | 较高 | 最高 |
| **灵活性** | 高 | 中 |
| **调试难度** | 低 | 高 |
| **开发效率** | 高 | 中 |

### 8.2 优缺点分析

#### TBE 版本优点
- ✅ 支持更多数据类型（包括实数）
- ✅ 开发调试简单
- ✅ 自动优化能力强
- ✅ 错误提示友好

#### TBE 版本缺点
- ❌ 运行时开销
- ❌ 依赖 Python 环境
- ❌ 编译时间较长

#### AscendC 版本优点
- ✅ 性能最优
- ✅ 编译期类型安全
- ✅ 内存控制精确
- ✅ 无运行时开销

#### AscendC 版本缺点
- ❌ 开发复杂度高
- ❌ 不支持实数输入
- ❌ 调试困难
- ❌ 需要手动管理内存

---

## 9. 使用建议

### 9.1 选择 TBE 版本的场景
- 原型开发和验证
- 需要快速迭代
- 输入可能是实数类型
- 对性能要求不高

### 9.2 选择 AscendC 版本的场景
- 生产环境部署
- 对性能有极致要求
- 输入确定是复数类型
- 资源受限场景

### 9.3 最佳实践
```python
# 推荐做法：根据输入类型动态选择
if input.dtype in [torch.complex32, torch.complex64]:
    # 使用 AscendC 版本（如果已实现）
    output = aclnn_real(input)
else:
    # 使用 TBE 版本（支持实数）
    output = tbe_real(input)
```

---

## 10. 总结

Real 算子是一个相对简单的逐元素计算算子：
- **不涉及广播**：输入输出形状完全一致
- **条件分支清晰**：根据输入类型选择不同路径
- **实现方式多样**：TBE 和 AscendC 各有优劣
- **性能优化充分**：向量化、流水线、双缓冲

对于大多数场景，TBE 版本已经足够；对于高性能场景，推荐使用 AscendC 版本。
