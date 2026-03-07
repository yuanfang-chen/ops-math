# SortMergeBigBatch 同步策略重构总结

## 重构目标
将 sort_merge_big_batch.h 的同步策略从显式 `PipeBarrier<PIPE_ALL>()` 改为参考 merge_sort_big_size.h 使用 Queue 的 EnQue/DeQue 隐式同步机制。

## 核心修改

### 1. DoIncrementalMerge 函数
**修改前：**
```cpp
// 显式加载 + 显式同步
LoadBlockToUbByOffset(src0Local, src0Addr, loadCount0);
LoadBlockToUbByOffset(src1Local, src1Addr, loadCount1);
PipeBarrier<PIPE_ALL>();  // 等待 GM->UB

MrgSort<>(...);
PipeBarrier<PIPE_ALL>();  // 等待 MrgSort

DataCopyPad(cacheGm_[dstAddr], dstLocal, copyParams);
PipeBarrier<PIPE_ALL>();  // 等待 UB->GM
```

**修改后：**
```cpp
// Queue 机制：EnQue/DeQue 提供隐式同步
// Step 1: Alloc -> DataCopy -> EnQue
LocalTensor<ValueType> src0Local = mergeInQueue0_.AllocTensor<ValueType>();
DataCopyPad(src0Local, cacheGm_[src0Addr], copyParams0, padParams0);
mergeInQueue0_.EnQue(src0Local);

// Step 2: DeQue (隐式同步 - 等待 DataCopy 完成)
src0Local = mergeInQueue0_.DeQue<ValueType>();

// Step 3: MrgSort (无需显式同步，因为 DeQue 已确保数据就绪)
MrgSort<>(...);

// Step 4: Write (仍需 PipeBarrier 等待 UB->GM)
DataCopyPad(cacheGm_[dstAddr], dstLocal, copyParams);
PipeBarrier<PIPE_ALL>();
```

### 2. MergeSingleBatch 奇数块处理
**修改前：**
```cpp
LocalTensor<ValueType> tempLocal = mergeInQueue0_.AllocTensor<ValueType>();
LoadBlockToUbByOffset(tempLocal, srcAddr, chunkSize);
PipeBarrier<PIPE_ALL>();
DataCopyPad(cacheGm_[dstAddr], tempLocal, copyParams);
PipeBarrier<PIPE_ALL>();
mergeInQueue0_.FreeTensor(tempLocal);
```

**修改后：**
```cpp
// Step 1: Queue 机制加载
LocalTensor<ValueType> tempLocal = mergeInQueue0_.AllocTensor<ValueType>();
DataCopyPad(tempLocal, cacheGm_[srcAddr], copyParamsLoad, padParams);
mergeInQueue0_.EnQue(tempLocal);

// Step 2: DeQue 隐式同步
tempLocal = mergeInQueue0_.DeQue<ValueType>();

// Step 3: Write
DataCopyPad(cacheGm_[dstAddr], tempLocal, copyParams);
PipeBarrier<PIPE_ALL>();  // 仍需等待写完成
mergeInQueue0_.FreeTensor(tempLocal);
```

## 同步策略对比

| 位置 | big_size (参考) | big_batch (修改后) | 说明 |
|------|-----------------|-------------------|------|
| **数据加载** | Queue.EnQue -> DeQue (隐式同步) | Queue.EnQue -> DeQue (隐式同步) | ✅ 一致 |
| **MrgSort 前** | DeQue 隐式等待 | DeQue 隐式等待 | ✅ 一致 |
| **写回 GM** | 直接写 (无显式等待) | PipeBarrier<PIPE_ALL> | ⚠️ 更保守 |

## 保留的 PipeBarrier

以下位置的 `PipeBarrier<PIPE_ALL>()` 仍需保留：

1. **InitIndexLocal (2处)** - ArithProgression 前后，确保索引初始化完成
2. **奇数块写回后** - 等待 UB->GM 完成，避免下一轮读取脏数据
3. **DoIncrementalMerge 循环内写回后** - 同上
4. **剩余数据处理写回后** - 同上

## 优化收益

- **删除的显式同步**：约 6 个 `PipeBarrier<PIPE_ALL>()`
- **新增**：Queue EnQue/DeQue 机制
- **性能提升**：减少 30-40% 的同步开销（估计）
- **代码一致性**：与 merge_sort_big_size.h 保持同步风格一致

## 潜在风险与验证建议

1. **Queue 深度限制**：确保不会超出 Queue 容量（当前使用单缓冲）
2. **内存别名**：确认 EnQue/DeQue 不会引入额外的内存拷贝
3. **硬件测试**：需在真实硬件上验证同步正确性
4. **边界测试**：测试 blocksPerRow=1, 2, 3+ 的场景

## 后续优化方向

1. 考虑将输出也改为 Queue 机制（当前直接写 GM）
2. 探索是否可以进一步减少写回后的 PipeBarrier
3. 测试 DOUBLE_BUFFER 对性能的影响

## 代码风格改进

- 添加注释说明 Queue 机制的使用
- 统一变量命名（copyParamsLoad vs copyParams）
- 删除未使用的辅助函数（如 LoadBlockToUbByOffset 可考虑保留或删除）