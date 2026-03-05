---
name: code-review
description: AscendC算子代码检视，检查UB分配、Workspace、地址偏移、同步机制等关键点。当用户需要检视AscendC算子代码、进行代码审查、检查UB内存布局、验证同步机制时使用此skill。触发场景包括：用户提到"代码检视"、"审查代码"、"review代码"、"检查UB"、"同步问题"等，或者在算子开发完成后、提交代码前进行质量检查。
---

# AscendC 算子代码检视

## 执行流程

### Step 1: 收集检视材料

```
□ 读取算子目录结构，确定检视范围
□ 读取 DESIGN.md（如有），理解算子设计意图
□ 读取 op_host/*_tiling.cpp，理解Tiling策略
□ 读取 op_kernel/*.cpp 和 *.h，理解Kernel实现
```

### Step 2: 识别执行分支

从 tiling 代码提取所有 tilingKey 及其触发条件：

```
| tilingKey | 触发条件 | Kernel 分支 |
|-----------|---------|------------|
| ... | ... | ... |
```

### Step 3: 逐项检查

## 一、UB分配检查

### 1.1 容量计算

```cpp
// 检查 InitBuffers 中所有 buffer 的总大小
pipe.InitBuffer(que_, DOUBLE_BUFFER, bufferSize * sizeof(T));

// 总大小 = 所有buffer之和 × DoubleBuffer倍数
// 必须 ≤ ubSize_（预留系统空间）
```

**检查清单**：
- [ ] 所有 buffer 总大小 ≤ UB 限制
- [ ] Double Buffer 场景已乘以 2
- [ ] 预留足够的系统空间

### 1.2 对齐检查

```cpp
// 32字节对齐 = 8个int32 或 按字节对齐
uint64_t alignedNum = (size + 7) & ~7;      // 元素数对齐
uint64_t alignedBytes = (bytes + 31) & ~31; // 字节对齐
```

**检查清单**：
- [ ] 每个 buffer 起始地址 32 字节对齐
- [ ] Tiling 中计算的对齐长度正确

### 1.3 布局检查

- [ ] 多分支场景共用buffer时布局一致
- [ ] 绘制UB布局图，检查buffer地址是否重叠

## 二、Workspace检查

### 2.1 Host侧计算

```cpp
// 检查 workspace 计算是否覆盖所有场景
size_t CalcWorkSpaceSize(...) {
    size_t totalWorkspace = sysWorkspaceSize;
    // 检查所有分支的 workspace 需求
    return totalWorkspace;
}
```

**检查清单**：
- [ ] 所有 tilingKey 分支的 workspace 需求都已计算
- [ ] 非排序场景若 kernel 使用 workspace，host 必须分配

### 2.2 Kernel侧使用

```cpp
// 检查 workspace 访问
GM_ADDR user = AscendC::GetUserWorkspace(workSpace);
bufferGm_.SetGlobalBuffer((__gm__ T*)user);
bufferGm_.SetGlobalBuffer((__gm__ T*)user + offset);  // 检查偏移
```

**检查清单**：
- [ ] Workspace 偏移计算正确
- [ ] 多个 buffer 在 workspace 中布局不重叠

## 三、地址偏移检查

### 3.1 尾块处理

```cpp
// 正确：尾块偏移 = 完整块数量 * 块长度
uint64_t offset = isTail ? (blockNum_ * blockLength_) : (process * blockLength_);

// 错误示例：累加方式会导致偏移错误
```

**检查清单**：
- [ ] 尾块偏移计算正确
- [ ] 分块偏移用 `tileIdx * tileLength`

## 四、同步机制检查

### 4.1 流水线同步

```cpp
// GM→UB 后同步
DataCopyPad(localTensor, gmTensor, ...);
PipeMte2ToS();

// UB→GM 后同步
DataCopyPad(gmTensor, localTensor, ...);
PipeMte3ToS();

// Vector 操作间同步
Op1(dst, src, ...);
PipeBarrier<PIPE_V>();
Op2(dst, src, ...);
```

**检查清单**：
- [ ] 每次 DataCopyPad 后都有对应的同步
- [ ] event_t 方式时正确获取和等待

### 4.2 多核同步

```cpp
// 阶段性任务完成后同步
kernel1.Process();
AscendC::SyncAll();
kernel2.Process();
```

## 五、数据类型检查

- [ ] 类型转换（如 int64→int32）使用正确的 Cast 方式
- [ ] 大索引场景使用足够位宽的标量计算
- [ ] 模板类型正确传递

## 六、边界条件检查

### 6.1 空输入处理

```cpp
// Kernel 入口检查
if (workSpace == nullptr) return;
GM_ADDR user = AscendC::GetUserWorkspace(workSpace);
if (user == nullptr) return;
```

**检查清单**：
- [ ] 空输入（如 indexRow=0）时的处理
- [ ] 空指针检查

### 6.2 边界值

从 tiling 代码提取边界阈值，确认测试覆盖：
- threshold - 1（刚好不触发）
- threshold（边界值）
- threshold + 1（刚好触发）

## 七、确定性逻辑检查

```cpp
// 重复索引处理（如有）
if (curIdxValue == lastProcessedIdx_) continue;
lastProcessedIdx_ = curIdxValue;
```

**检查清单**：
- [ ] 重复数据处理逻辑一致
- [ ] 排序/非排序模式结果一致性

## 输出格式

```markdown
# <算子名> 代码检视报告

## 检视概述
- 检视日期：YYYY-MM-DD
- 检视范围：op_host/*.cpp, op_kernel/*.cpp, op_kernel/*.h
- tilingKey 覆盖：...

## 问题列表

### 问题1：<问题描述>（严重/中等/轻微）
**位置**: `<文件路径>:<行号>`
**代码**: <相关代码片段>
**分析**: <为什么这是个问题>
**修复**: <修复建议>
**影响场景**: <受影响的tilingKey>

## 检查清单结果
- [x] UB容量检查
- [x] 对齐检查
- [ ] Workspace检查（问题：...）
- [x] 地址偏移检查
- [x] 同步机制检查
- [x] 边界条件检查
- [x] 确定性逻辑检查

## 测试建议
| 场景 | 关键参数 | 预期 tilingKey |
|-----|---------|---------------|
| ... | ... | ... |
```
