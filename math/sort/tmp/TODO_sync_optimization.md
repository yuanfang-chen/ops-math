# sort_merge_big_batch.h 同步优化记录

## 当前状态（00ff3739）

基于 4aaaa4b 的验证通过版本回退，当前可安全优化的项已合入：

- `InitIndexLocal`：删除两个冗余 `PIPE_ALL`（V pipe 内天然顺序执行）
- `DoIncrementalMerge` 主循环：`MrgSort` 后 `PIPE_ALL` → `PIPE_V`，`DataCopyPad` 后 `PIPE_ALL` → `PIPE_MTE3`
- `DoIncrementalMerge` remain 尾处理：`DataCopyPad` 后 `PIPE_ALL` → `PIPE_MTE3`
- `CopyOutToCache`：保留 `SetFlag/WaitFlag<V_MTE3>`（比 `PipeBarrier<PIPE_V>` 更轻量，不阻塞 scalar）

## 不能改的项（必须 PIPE_ALL）

以下位置同一块 UB 被 MTE2（Load）和 MTE3（Copy）交替访问，精确 pipe barrier 无法同时保证两个 DMA 引擎都完成：

1. **奇数 block 拷贝** Load 后 / Copy 后（MergeSingleBatch 内）
2. **DoIncrementalMerge 主循环** Load 后（需等上一轮 MTE3 读完 dstLocal + 本轮 MTE2 写完 src）
3. **DoIncrementalMerge remain 尾处理** Load 后（同一 buffer 被 MTE2/MTE3 交替复用）

## 搁置方案：双缓冲 ping-pong

### 思路

用 `mergeInQueue0_` 和 `mergeInQueue1_` 交替分配 UB，让第 N 轮 MTE3 搬出（prevLocal）
和第 N+1 轮 MTE2 搬入（currLocal）操作不同 buffer，从而并行执行，将每轮 2 个 PIPE_ALL
降为 1 个。

### 尝试记录

| 提交 | 改动 | 结果 |
|------|------|------|
| 831924b4 | 奇数 block 双缓冲，DataCopyPad(prevLocal) 前无 MTE2 barrier | AICORE DUMP：MTE3 读到 MTE2 未完成写入的 prevLocal |
| b5f8926e | 修复：DataCopyPad(prevLocal) 前加 `PIPE_MTE2` | 仍然 AICORE DUMP，原因待定 |

### 遗留问题

1. **b5f8926e DUMP 根因未明确**
   - 同步逻辑审查未发现明显错误
   - `PIPE_MTE2` 会 drain 所有 MTE2（包括 currLocal 的 Load），导致 MTE2/MTE3 无法真正重叠
   - 需要 DUMP 堆栈或触发 shape 进一步定位

2. **即使同步正确，性能收益存疑**
   - `PIPE_MTE2` drain 所有 MTE2 后再发 MTE3，与原始单 buffer 的串行模式等价
   - 真正的重叠需要用 `SetFlag/WaitFlag` 做精确跨 pipe 同步（只等 prevLocal 的 MTE2，不等 currLocal 的）
   - 但 `SetFlag/WaitFlag` 需要手动管理 event，复杂度高

3. **remain 尾处理同样可做双缓冲**（与奇数 block 相同模式，同样搁置）

### 后续方向

- 拿到 DUMP trace 后定位 b5f8926e 的真实根因
- 考虑用 `SetFlag<MTE2_MTE3>/WaitFlag` 替代 `PipeBarrier<PIPE_MTE2>` 实现真正重叠
- 评估奇数 block 拷贝在实际 shape 下的耗时占比，决定是否值得优化
