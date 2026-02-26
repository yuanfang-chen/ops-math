# CANN Sort 算子 Batch数≥核数场景实现方案

> **适用场景**：`batch_num >= core_num`，即待排序行数不少于可用AI Core数量  
> **Pattern类型**：`SORT_MERGE` (pattern=1)  
> **典型输入**：`(1024, 8192)`, `(96, 152064)`, `(40, 4096)` 等

---

## 1. 场景定义与约束

### 1.1 输入参数定义

| 参数 | 符号 | 说明 | 示例值 |
|------|------|------|--------|
| Batch数量 | `B` | axis=0维度大小 | 1024 |
| 每行元素数 | `N` | axis=1维度大小 | 8192 |
| 可用核数 | `C` | 硬件AI Core数量 | 40 |
| UB可用空间 | `UB_avail` | 扣除索引/常量后的可用空间 | ~3500 (fp16) |
| 数据类型字节 | `dtype_size` | fp16=2, fp32=4, bf16=2 | 2 |
| Proposal结构大小 | `prop_num` | fp16=8字节, fp32=8字节 | 8字节 |
| UB对齐粒度 | `UB_ALIGN` | 固定2048 | 2048 |

### 1.2 进入条件

```cpp
// 核心判断逻辑
int64_t fuse_factor = C / B;  // 核数/batch数

if (fuse_factor <= 1) {
    // B >= C，进入本方案
    pattern = SORT_MERGE;
    mode = (N <= UB_avail * prop_num) ? DB : NORMAL;
}
```

**进入条件**：`B >= C`（batch数不少于核数）

---

## 2. Tiling策略详细推导

### 2.1 Block维度分块（Batch轴）

**目标**：将 B 个 batch 均匀分配到 C 个核上

```cpp
// 计算每核处理的batch数（向上取整）
block_factor = ceil_div(B, C) = (B + C - 1) / C;

// 实际使用的核数（处理尾部）
block_dims = ceil_div(B, block_factor);

// 尾部处理
full_core_num = B / block_factor;        // 满负载核数
tail_batch = B % block_factor;           // 尾部batch数（最后一个核）
```

**示例计算** `(B=1024, C=40)`：**

| 参数 | 计算 | 值 |
|------|------|-----|
| `block_factor` | `(1024+40-1)/40` | 26 |
| `block_dims` | `(1024+26-1)/26` | 40 |
| 满负载核数 | `1024/26` | 39核 |
| 最后一个核 | `1024%26` | 10 batch |

**调度结果**：
- Core 0~38：每核处理 26 batch（共 1014 batch）
- Core 39：处理 10 batch（尾部）

### 2.2 UB维度分块（元素轴）

**目标**：将每行的 N 个元素分块，适配 UB 容量

```cpp
// UB单块大小（对齐到2048）
ub_factor_0 = (UB_avail / UB_ALIGN) * UB_ALIGN;

// 每行需要的块数
blocks_per_row = ceil_div(N, ub_factor_0);

// 对齐后的行长度（用于workspace分配）
N_align = blocks_per_row * ub_factor_0;
```

**示例计算** `(N=8192, UB_avail=4096)`：**

| 参数 | 计算 | 值 |
|------|------|-----|
| `ub_factor_0` | `(4096/2048)*2048` | 4096 |
| `blocks_per_row` | `(8192+4096-1)/4096` | 2 |
| `N_align` | `2*4096` | 8192 |

### 2.3 完整 Tiling 参数汇总

```cpp
struct SortTilingData {
    // Block维度
    int64_t block_factor;      // 每核batch数
    int64_t block_dims;        // 实际使用核数
    int64_t block_axis;        // 固定0（axis=0）
    
    // UB维度  
    int64_t ub_factor_0;       // UB单块大小
    int64_t ub_factor_1;       // SORT_MERGE下未使用
    int64_t ub_axis;           // 固定1（axis=1）
    
    // 模式标记
    int64_t mode;              // 0=NORMAL, 1=DB
    int64_t pattern;           // 1=SORT_MERGE
};
```

---

## 3. Workspace 设计与计算

### 3.1 Workspace 类型定义

```cpp
enum WorkspaceIndex {
    TMP_VAL = 0,      // 排序值临时存储
    TMP_IDX = 1,      // 索引临时存储  
    TMP_CACHE = 2,    // UB分块排序中间结果（结构化数据）
    TMP_CONV = 3,     // vreducev2转换缓冲
    WORKSPACE_NUM = 4
};
```

### 3.2 各 Workspace 大小计算

#### Workspace[0]: TMP_VAL - 排序值临时区

**用途**：存储每行排序后的值（降序排列，可能含填充值）

```cpp
size_val = B * N_align * dtype_size;
```

**示例** `(B=1024, N=8192, fp16)`：**
```
size_val = 1024 * 8192 * 2 = 16 MB
```

#### Workspace[1]: TMP_IDX - 索引临时区

**用途**：存储每行排序后的索引

```cpp
size_idx = B * N_align * sizeof(int32_t);  // 固定int32
```

**示例**：
```
size_idx = 1024 * 8192 * 4 = 32 MB
```

#### Workspace[2]: TMP_CACHE - 排序缓存（关键）

**用途**：UB分块排序后，存储到GM的中间结构化数据，供后续归并使用

**结构**：每个排序元素占用 `prop_num * dtype_size` 字节（8字节结构）

```cpp
// 每行对齐后的元素数
N_align = ceil_div(N, ub_factor_0) * ub_factor_0;

// 按核数分配（双缓冲策略）
if (C <= B) {
    size_cache = C * N_align * prop_num * dtype_size;
} else {
    size_cache = B * N_align * prop_num * dtype_size;
}
```

**示例** `(C=40, B=1024, N=8192, fp16, prop_num=4)`：**
```
N_align = 8192
size_cache = 40 * 8192 * 4 * 2 = 2.5 MB
```

**说明**：按核数分配而非batch数，是因为每核串行处理自己的batch，可以复用同一块缓存。

#### Workspace[3]: TMP_CONV - 转换缓存

**用途**：`vreducev2` 指令提取值时的临时转换区

```cpp
SORT_BYTES = 8;  // 910B sort struct长度
size_conv = B * ub_factor_0 * SORT_BYTES;  // 每行最大块大小
```

**示例**：
```
size_conv = 1024 * 4096 * 8 = 32 MB
```

### 3.3 Workspace 总览

| Workspace | 大小公式 | 示例值 (1024,8192,fp16) |
|-----------|---------|------------------------|
| TMP_VAL[0] | `B * N_align * dtype_size` | 16 MB |
| TMP_IDX[1] | `B * N_align * 4` | 32 MB |
| TMP_CACHE[2] | `C * N_align * prop_num * dtype_size` | 2.5 MB |
| TMP_CONV[3] | `B * ub_factor_0 * 8` | 32 MB |
| **总计** | | **~82.5 MB** |

---

## 4. Kernel 实现方案

### 4.1 整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Sort Kernel (SORT_MERGE)                    │
├─────────────────────────────────────────────────────────────────────┤
│  Host端 (Tiling)                                                    │
│  ├── 计算 block_factor, block_dims                                  │
│  ├── 计算 ub_factor_0, blocks_per_row                               │
│  └── 分配 4 个 Workspace                                            │
├─────────────────────────────────────────────────────────────────────┤
│  Device端 (每个AI Core)                                              │
│  ├── 获取 global_core_id                                            │
│  ├── 计算本核负责的 batch 范围 [start_batch, end_batch)              │
│  └── 对每个 batch 调用 sort_single_batch()                          │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.2 单核处理流程

```cpp
// 每个AI Core的执行入口
void sort_kernel_per_core(...) {
    // 1. 计算本核负责的batch范围
    int core_id = GetBlockIdx();
    int start_batch = core_id * block_factor;
    int end_batch = min(start_batch + block_factor, B);
    
    // 2. 循环处理每个batch
    for (int batch_idx = start_batch; batch_idx < end_batch; batch_idx++) {
        sort_single_batch(batch_idx, input, output_val, output_idx, 
                         workspace_cache[core_id]);
    }
}
```

### 4.3 单 Batch 排序流程

```cpp
void sort_single_batch(int batch_idx, Tensor input, Tensor out_val, 
                       Tensor out_idx, Tensor cache) {
    // 输入偏移
    int64_t input_offset = batch_idx * N;
    int64_t cache_offset = batch_idx * N_align * prop_num;  // 结构化数据偏移
    
    // Phase 1: UB分块排序 → GM Cache
    for (int block_id = 0; block_id < blocks_per_row; block_id++) {
        int elem_offset = block_id * ub_factor_0;
        int num_elem = min(ub_factor_0, N - elem_offset);
        
        // 1.1 数据搬入UB
        data_move(UB_val, input[input_offset + elem_offset]);
        
        // 1.2 初始化索引
        init_indices(UB_idx, elem_offset);
        
        // 1.3 填充对齐（如果尾部不足ub_factor_0）
        if (num_elem < ub_factor_0) {
            pad_with_minmax(UB_val, num_elem, ub_factor_0, descending);
        }
        
        // 1.4 vsort32基础排序（32路并行）
        vsort32(UB_sorted, UB_val, UB_idx, ub_factor_0 / 32);
        
        // 1.5 vms4多路归并（UB内归并成一块）
        vms4_merge(UB_sorted);
        
        // 1.6 写入GM Cache（结构化数据：[idx, val]交错）
        int64_t cache_block_offset = cache_offset + block_id * ub_factor_0 * prop_num;
        data_move(cache[cache_block_offset], UB_sorted);
    }
    
    // Phase 2: GM级归并（如果 blocks_per_row > 1）
    if (blocks_per_row > 1) {
        gm_merge_sort(batch_idx, cache, blocks_per_row, ub_factor_0);
    }
    
    // Phase 3: 提取结果到输出
    extract_result(batch_idx, cache, out_val, out_idx);
}
```

### 4.4 GM 级归并实现

```cpp
void gm_merge_sort(int batch_idx, Tensor cache, int num_blocks, int block_size) {
    // 使用UB做双缓冲，两两归并
    Tensor UB_buf0(prop_num * block_size);  // 当前块
    Tensor UB_buf1(prop_num * block_size);  // 下一个块
    
    int src_idx = 0;    // 源缓冲索引
    int dst_idx = 1;    // 目标缓冲索引
    
    // 迭代归并，直到只剩一块
    while (num_blocks > 1) {
        int new_num_blocks = 0;
        
        for (int i = 0; i < num_blocks; i += 2) {
            if (i + 1 < num_blocks) {
                // 加载两块到UB
                load_block_to_UB(cache, batch_idx, i, UB_buf0);
                load_block_to_UB(cache, batch_idx, i+1, UB_buf1);
                
                // vmrgsort归并（输出到cache的新位置）
                vmrgsort(cache_new, UB_buf0, UB_buf1, block_size, block_size);
                
                new_num_blocks++;
            } else {
                // 奇数块，直接复制
                copy_block(cache, batch_idx, i, cache_new, new_num_blocks);
                new_num_blocks++;
            }
        }
        
        num_blocks = new_num_blocks;
        swap(cache, cache_new);  // 交换源目标
    }
}
```

### 4.5 结果提取（tune阶段）

```cpp
void extract_result(int batch_idx, Tensor cache, Tensor out_val, Tensor out_idx) {
    int64_t out_offset = batch_idx * N;
    int64_t cache_offset = batch_idx * N_align * prop_num;
    
    // 计算实际搬运的block数（排除填充）
    int move_blocks = (N + block_size - 1) / block_size;
    
    // 从结构化数据中提取值和索引
    for (int i = 0; i < move_blocks; i++) {
        int elem_start = i * block_size;
        int elem_count = min(block_size, N - elem_start);
        
        // 加载到UB
        data_move(UB_struct, cache[cache_offset + i * block_size * prop_num]);
        
        // vreducev2提取值（pattern=3 for fp16, pattern=1 for fp32）
        vreducev2(None, UB_val, UB_struct, pattern_val, elem_count / 32, 1, 8, 0);
        
        // 提取索引（从结构化数据的idx字段）
        extract_indices(UB_idx, UB_struct, elem_count);
        
        // 搬出到GM输出
        data_move(out_val[out_offset + elem_start], UB_val);
        data_move(out_idx[out_offset + elem_start], UB_idx);
    }
}
```

---

## 5. 关键指令使用

### 5.1 vsort32 - 基础排序

```cpp
// 对val和idx进行32路并行排序
vsort32(dst_sorted_struct, src_val, src_idx, repeat_times);
// repeat_times = block_size / 32
```

### 5.2 vmrgsort - 多路归并

```cpp
// 两路归并
vmrgsort(dst, src_list[2], src_lengths[2], if_exhausted_suspension=False, repeat_times=1);

// 四路归并（旧版本用vmrgsort4）
vmrgsort4(dst, src_list[4], src_lengths[4], valid_bit="1111", ...);
```

### 5.3 vms4 - UB内递归归并

```cpp
// 归并vsort32产生的32元素块，直到成一块有序
vms4(input_ub, dest_pos_ub) {
    // while num_list > 1:
    //   merge4/merge3/merge2 递归归并
}
```

### 5.4 vreducev2 - 结果提取

```cpp
// fp16: pattern=3, 提取第4个元素（value）
vreducev2(None, dst_val, src_struct, 3, repeat_times, 1, 8, 0);

// fp32: pattern=1, 提取第2个元素（value）
vreducev2(None, dst_val, src_struct, 1, repeat_times, 1, 8, 0);
```

---

## 6. 数据流图

```
输入 GM: (B, N)
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Core 0 处理 batch 0~block_factor-1                                 │
│  ┌───────────────────────────────────────────────────────────────┐ │
│  │ batch 0:                                                      │ │
│  │   ┌──────────┐  ┌──────────┐       ┌──────────┐              │ │
│  │   │ Block 0  │  │ Block 1  │  ...  │ Block M  │  M=blocks_per_row│
│  │   │(UB排序)  │  │(UB排序)  │       │(UB排序)  │              │ │
│  │   └────┬─────┘  └────┬─────┘       └────┬─────┘              │ │
│  │        └─────────────┴───────────────────┘                    │ │
│  │                      ↓                                         │ │
│  │               GM Cache (结构化)                                │ │
│  │                      ↓                                         │ │
│  │               GM两两归并 → 整行有序                            │ │
│  │                      ↓                                         │ │
│  │               vreducev2提取 → 输出GM                            │ │
│  └───────────────────────────────────────────────────────────────┘ │
│  batch 1...                                                       │
└─────────────────────────────────────────────────────────────────────┘
    │
Core 1~C-1 并行处理各自的batch范围
    │
    ▼
输出 GM: out_val(B, N), out_idx(B, N)
```

---

## 7. 边界情况处理

### 7.1 尾部batch不足（最后一个核）

```cpp
// 最后一个核可能处理少于block_factor个batch
int actual_batches = (core_id == block_dims - 1) ? 
                     (B - core_id * block_factor) : block_factor;
```

### 7.2 每行尾部元素不足（最后一块）

```cpp
// 计算实际元素数
int actual_elem = (block_id == blocks_per_row - 1) ? 
                  (N - block_id * ub_factor_0) : ub_factor_0;

// 填充min/max值到对齐边界
if (actual_elem < ub_factor_0) {
    fill_value = descending ? DTYPE_MIN : DTYPE_MAX;
    for (int i = actual_elem; i < ub_factor_0; i++) {
        UB_val[i] = fill_value;
    }
}
```

### 7.3 升降序处理

```cpp
// 升序：从小到大排列，升序时填充值放在末尾（MAX）
// 降序：从大到小排列，降序时填充值放在末尾（MIN）
// 最终通过move_blocks控制搬运长度，丢弃填充值
```

---

## 8. 性能优化建议

### 8.1 对齐优化

- `N` 尽量为 `ub_factor_0` 的整数倍，避免尾部填充处理
- `B` 尽量为 `C` 的整数倍，避免最后一个核负载不均衡

### 8.2 UB利用率

- `ub_factor_0` 应尽可能大（接近UB容量上限），减少GM归并轮数
- 公式：`ub_factor_0 = (UB_avail / 2048) * 2048`

### 8.3 数据类型选择

| 数据类型 | prop_num | 结构大小 | vsort32效率 | 建议 |
|---------|---------|---------|------------|------|
| fp16 | 4 | 8字节 | 高（32路） | 首选 |
| fp32 | 2 | 8字节 | 高（32路） | 次选 |
| bf16 | 4 | 8字节 | 高（32路） | 兼容 |

---

## 9. 伪代码汇总

```cpp
// Host端 Tiling
void sort_tiling_host(int B, int N, int C, int dtype_size) {
    // 1. Block分块
    int block_factor = (B + C - 1) / C;
    int block_dims = (B + block_factor - 1) / block_factor;
    
    // 2. UB分块
    int UB_avail = calculate_ub_available();
    int ub_factor_0 = (UB_avail / 2048) * 2048;
    int blocks_per_row = (N + ub_factor_0 - 1) / ub_factor_0;
    int N_align = blocks_per_row * ub_factor_0;
    
    // 3. Workspace分配
    workspace[0] = B * N_align * dtype_size;           // TMP_VAL
    workspace[1] = B * N_align * 4;                    // TMP_IDX
    workspace[2] = C * N_align * 4 * dtype_size;       // TMP_CACHE
    workspace[3] = B * ub_factor_0 * 8;                // TMP_CONV
    
    // 4. 设置BlockDim
    SetBlockDim(block_dims);
}

// Device端 Kernel
void sort_kernel_device(Tensor input, Tensor out_val, Tensor out_idx,
                       Tensor cache, int B, int N, int block_factor,
                       int ub_factor_0, int descending) {
    int core_id = GetBlockIdx();
    int start = core_id * block_factor;
    int end = min(start + block_factor, B);
    
    for (int b = start; b < end; b++) {
        // Phase 1: UB分块排序
        for (int blk = 0; blk < (N + ub_factor_0 - 1) / ub_factor_0; blk++) {
            ub_sort_block(input, cache, b, blk, descending);
        }
        
        // Phase 2: GM归并（如果需要）
        if ((N + ub_factor_0 - 1) / ub_factor_0 > 1) {
            gm_merge(cache, b);
        }
        
        // Phase 3: 提取结果
        extract_and_store(cache, out_val, out_idx, b);
    }
}
```

---

## 10. 下一代芯片设计建议

### 10.1 硬件层面

1. **增大UB容量**：当前UB限制导致长向量需要多级归并，增大UB可减少归并轮数
2. **增强vsort指令**：支持更大路数（如64路/128路），减少基础排序次数
3. **硬件归并单元**：专用归并加速单元，替代vmrgsort软件实现

### 10.2 软件层面

1. **动态tiling**：根据输入shape动态选择最优ub_factor_0，而非固定2048对齐
2. **多流并行**：不同batch的Phase 1（UB排序）和Phase 2（GM归并）流水化
3. **零拷贝优化**：减少cache到output的数据搬运，直接归并到输出位置

---

**文档版本**：v1.0  
**适用芯片**：Ascend 910B/310B 及下一代  
**最后更新**：2026-02-26
