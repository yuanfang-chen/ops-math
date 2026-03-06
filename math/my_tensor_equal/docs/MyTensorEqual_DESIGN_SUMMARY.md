# MyTensorEqual 设计要求与经验总结

## 1. 算子功能描述

### 1.1 核心功能
- **数学公式**: `out = (x == y) ? True : False`
- **返回值**: 如果两个张量的形状相同且所有元素值相等，返回True；否则返回False

### 1.2 与其他算子的区别
| 算子 | 功能 | 输出类型 | 输出形状 |
|------|------|---------|---------|
| torch.equal | 整体比较，返回布尔标量 | bool | 标量 |
| torch.eq | 逐元素比较 | bool | 与输入相同 |
| torch.allclose | 允许误差范围的比较 | bool | 标量 |

## 2. API 约束分析

### 2.1 Compare API 约束（核心）

**256字节对齐要求**：
```
Compare API 要求: count * sizeof(T) 必须是 256 的倍数
```

**阈值计算**：
```cpp
// 阈值 = 256 / sizeof(T)
constexpr int64_t FP16_THRESHOLD = 128;   // 256 / 2
constexpr int64_t FP32_THRESHOLD = 64;    // 256 / 4
constexpr int64_t BF16_THRESHOLD = 128;   // 256 / 2
constexpr int64_t INT32_THRESHOLD = 64;   // 256 / 4
```

**问题案例**：
- Test Case 6: (2,3) FP16 = 6元素 = 12字节
- 12字节 < 256字节，不满足对齐要求
- Compare API 行为未定义，可能产生错误结果

### 2.2 DataCopyPad API 约束

**非对齐数据处理**：
```cpp
DataCopyPadExtParams<T> padParams = { 
    false,      // isPad = false: 框架自动填充
    0,          // leftPadding
    0,          // rightPadding
    0           // paddingValue (未使用)
};
```

**填充行为**：
- isPad = false 时，填充值为**第一个元素值**
- 不影响后续计算（只处理有效 dataLen 个元素）

### 2.3 GetValue API 约束

**特点**：
- 无对齐要求
- 逐元素读取，性能较低
- 适合小数据量处理

## 3. 多核切分策略

### 3.1 数据切分原则

```
总数据量: inputShapeSize 个元素
┌─────────────────────────────────────────────────────────────┐
│   Core 0     │   Core 1     │   Core 2     │   Core N-1    │
│  [0, len0)   │  [len0, len1)│ [len1, len2) │ [lenN-2, end] │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 核数计算公式

```cpp
// 1. 计算每核最小处理量
int64_t MIN_CORE_PROCESS = 2048;

// 2. 计算理想核数
int64_t perCoreProcessTemp = ceilDiv(inputShapeSize, totalCoreNum);
int64_t perCoreProcess = max(perCoreProcessTemp, MIN_CORE_PROCESS);
int64_t usedCoreNum = ceilDiv(inputShapeSize, perCoreProcess);

// 3. 限制最大核数
usedCoreNum = min(usedCoreNum, MAX_CORE_NUM);  // 64
```

### 3.3 向量寄存器对齐

```cpp
// VREG_SIZE = 256 bytes
int64_t vRegFactor = VREG_SIZE / sizeof(dtype);

// 每核处理量需要对齐到 vRegFactor
perCoreProcess = ceilAlign(perCoreProcess, vRegFactor);
```

### 3.4 UB Factor 计算

```cpp
// UB 可用空间计算
int64_t platformUbFactor = (ubSize / DOUBLE_BUFFER) 
                         - RESERVED_UB_SIZE * DOUBLE_INPUT;
int64_t maxUbAvailable = platformUbFactor / DOUBLE_INPUT / dtypeSize;

// UB Factor 限制
ubFactor = min(maxUbAvailable, perCoreProcess);
ubFactor = max(ubFactor, MIN_UB_FACTOR);  // 256
```

### 3.5 循环参数计算

```cpp
// 非尾核
perCoreLoopTimes = ceilDiv(perCoreProcess, ubFactor);
perCoreTailFactor = perCoreProcess - (perCoreLoopTimes - 1) * ubFactor;

// 尾核
tailCoreLoopTimes = ceilDiv(tailCoreProcess, ubFactor);
tailCoreTailFactor = tailCoreProcess - (tailCoreLoopTimes - 1) * ubFactor;
```

## 4. Kernel 实现策略

### 4.1 计算路径选择

```cpp
// 根据数据量选择计算路径
if (dataLen >= alignThreshold) {
    // 路径A：使用 Compare API（满足256字节对齐）
    Compare(cmpLocal, xLocal, yLocal, CMPMODE::NE, dataLen);
} else {
    // 路径B：使用标量比较（避免对齐问题）
    for (int64_t i = 0; i < dataLen; i++) {
        if (xLocal.GetValue(i) != yLocal.GetValue(i)) {
            diffCount++;
        }
    }
}
```

### 4.2 核间通信

**Workspace 布局**：
```
Workspace: [Core0结果][Core1结果]...[CoreN-1结果]
每核占用: 8 bytes (WORKSPACE_SIZE_PER_CORE)
```

**汇总逻辑**：
```cpp
// 每核写入结果
if (diffCount > 0) {
    workspace.SetValue(blockIdx, 1);  // 标记发现差异
}

// 核0汇总
if (blockIdx == 0) {
    for (int64_t i = 0; i < usedCoreNum; i++) {
        if (workspace.GetValue(i) != 0) {
            // 发现差异，输出False
            outputZ.SetValue(0, 0);
            break;
        }
    }
}
```

### 4.3 多核同步

```cpp
// 核间同步
CrossCoreSetFlag<0x0, 0xF>(PIPE_S, EVENT_ID0);
CrossCoreWaitFlag<0x0, 0xF>(PIPE_S, EVENT_ID0);
```

## 5. TilingKey 划分

| TilingKey | 值 | 触发条件 | 处理方式 |
|-----------|-----|---------|---------|
| EMPTY_SHAPE | 101 | inputShapeSize == 0 | 直接返回 True |
| DIFFER_SHAPE | 111 | inputXShape != inputYShape | 直接返回 False |
| NORMAL_SHAPE | 121 | 正常情况 | 多核比较 |

## 6. 常量定义

```cpp
// 核数限制
constexpr int64_t SINGLE_CORE = 1;
constexpr int64_t MAX_CORE_NUM = 64;
constexpr int64_t MIN_CORE_PROCESS = 2048;

// UB 限制
constexpr int64_t MIN_UB_FACTOR = 256;
constexpr int64_t MAX_UB_FACTOR = 32768;
constexpr int64_t RESERVED_UB_SIZE = 512;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t DOUBLE_INPUT = 2;

// 向量寄存器
constexpr int64_t VREG_SIZE = 256;

// Workspace
constexpr int64_t WORKSPACE_SIZE_PER_CORE = 8;
```

## 7. 经验总结

### 7.1 API 使用最佳实践

1. **Compare API**：
   - 确保数据量满足 256 字节对齐
   - 不满足时使用标量比较替代
   - 输出按 bit 存储，使用 GetValue 读取

2. **DataCopyPad API**：
   - 非对齐数据使用 isPad=false
   - 填充值不影响结果（只处理有效元素）

3. **GetValue API**：
   - 适合小数据量处理
   - 性能较低，避免在大数据量场景使用

### 7.2 多核开发经验

1. **切分策略**：
   - 每核处理量至少 MIN_CORE_PROCESS (2048)
   - 处理量需对齐到向量寄存器大小
   - 尾核单独处理，避免数据越界

2. **核间通信**：
   - 使用 Workspace 存储中间结果
   - 核0负责汇总和最终输出
   - 必须使用同步原语确保数据一致性

3. **边界条件**：
   - 空张量直接返回 True
   - 形状不同直接返回 False
   - 小张量使用标量比较避免 API 约束

### 7.3 调试技巧

1. **问题定位**：
   - 分离 CopyIn/Compute 逻辑
   - 分别验证数据搬运和计算
   - 添加日志打印 Tiling 参数

2. **对齐问题**：
   - 检查数据量是否满足 API 约束
   - 使用阈值判断选择正确的计算路径

3. **多核调试**：
   - 先验证单核正确性
   - 再验证多核切分逻辑
   - 最后验证核间通信

## 8. 参考资源

- Compare API 文档: `asc-devkit/docs/api/context/Compare.md`
- ReduceMax API 文档: `asc-devkit/docs/api/context/ReduceMax.md`
- DataCopyPad API 文档: `asc-devkit/docs/api/context/DataCopyPad.md`
- 参考算子: `ops-math/math/tensor_equal`
- 对标算子: PyTorch torch.equal

---

*文档创建时间: 2026-02-28*
*最后更新: 2026-02-28*
