# **SignBitsUnpack算子设计方案**

## **一、背景信息**

### **1.1 算子功能描述**

SignBitsUnpack算子用于将输入张量中每个uint8元素的8个符号位（bit）解包展开为独立的浮点数值。该算子将1维UINT8输入转换为2维FLOAT16/FLOAT输出，每个bit映射为1.0（bit=0）或-1.0（bit=1）。

**数学表达式：** 对于输入张量 *X* （shape=[N]，dtype=UINT8），输出张量 *Y* （shape=[size, (N×8)/size]，dtype=FLOAT16/FLOAT）的计算逻辑为：

$$Y[i,j] = \begin{cases} 1.0, & \text{if bit } j \text{ of } X[i] = 0 \\ -1.0, & \text{if bit } j \text{ of } X[i] = 1 \end{cases}$$

其中 *i*∈[0,N−1] ，*j*∈[0,7] ，bit 0为最低位（LSB）。

### **1.2 与TBE版本的关系**

本方案基于TBE版本SignBitsUnpack算子进行Ascend C重构，**功能完全对齐TBE实现**：

- 输入输出数据类型、格式、shape约束与TBE一致
- 采用位运算法实现符号位到浮点数的转换，功能与TBE一致，实现优化以提升性能
- 支持非连续Tensor（由框架层Contiguous/ViewCopy自动处理）

### **1.3 优化目标**

- **功能一致性**：泛化功能、数据类型、边界场景与TBE完全一致
- **性能目标**：所有核参与计算场景下性能不低于TBE的95%
- **精度目标**：绝对误差为0（1.0和-1.0在IEEE 754中可精确表示）

## **二、算子原型**

| 名称 | 类别 | dtype | format | shape | 说明 |
|------|------|-------|--------|-------|------|
| self | 输入 | UINT8 | ND | [N] | 1维张量，包含打包的符号位数据，N为元素个数 |
| size | 参数 | INT64 | - | scalar | 输出张量的第一维度（行数） |
| dtype | 参数 | - | - | scalar | 输出数据类型，支持ACL_FLOAT16、ACL_FLOAT |
| out | 输出 | FLOAT16/FLOAT | ND | [size, (N×8)/size] | 2维张量，总元素数为N×8 |

### **相关约束**

- **支持芯片**：ASCEND310P、ASCEND910B、ASCEND910\_93、Atlas A2训练系列产品
- self必须是1维，out必须是2维
- (N × 8) % size == 0，其中N为self元素个数
- size必须大于0，out的第一维度必须等于size
- 输入输出数据格式必须为ND
- 支持空tensor（N=0）场景：self={0}, out={size, 0}
- 支持非连续的Tensor输入输出（由框架自动处理）

## **三、Host侧设计方案**

### **3.1 接口使能方式**

采用aclnn两段式接口使能：

1. **第一段**：`aclnnSignBitsUnpackGetWorkspaceSize` - 计算workspace大小
2. **第二段**：`aclnnSignBitsUnpack` - 执行计算

**Workspace说明**：

本算子workspace恒为0，由框架自动处理输入输出的连续性转换。

### **3.1.1 TBE算子执行流程（参考）**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Host侧接口层                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  aclnnSignBitsUnpackGetWorkspaceSize(self, size, dtype, out,      │    │
│  │                                      &workspaceSize)               │    │
│  │                                                                     │    │
│  │  1. 参数校验（5层校验）                                            │    │
│  │     ├─ CheckNotNull: self/out非空                                  │    │
│  │     ├─ CheckDtypeValid: self=UINT8, out=FLOAT/FLOAT16            │    │
│  │     ├─ CheckValue: size>0, (N×8)%size==0                         │    │
│  │     ├─ CheckShape: self=1维, out=2维                              │    │
│  │     └─ CheckChip: 芯片支持列表                                      │    │
│  │                                                                     │    │
│  │  2. 计算Workspace大小                                               │    │
│  │     ├─ workspace_0: Contiguous转换（若输入非连续）                  │    │
│  │     │              = N × sizeof(uint8)                             │    │
│  │     ├─ workspace_1: Kernel输出buffer                              │    │
│  │     │              = N × 8 × sizeof(dtype)                        │    │
│  │     └─ workspaceSize = workspace_0 + workspace_1                   │    │
│  │                                                                     │    │
│  │  3. 返回workspaceSize                                              │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  aclnnSignBitsUnpack(workspace, workspaceSize, executor, stream)    │    │
│  │                                                                     │    │
│  │  4. 执行计算                                                        │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            框架层执行流程                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  5. 输入Contiguous转换（若需要）                                           │
│     ├─ 检查self是否连续                                                 │
│     ├─ 若非连续：分配workspace_0                                        │
│     └─ 执行data_move：非连续→连续                                        │
│                                    │                                         │
│                                    ▼                                         │
│  6. 启动TBE Kernel（多核并行）                                            │
│     ├─ 计算Tiling参数（core_num, tile_num, big_core/small_core）         │
│     └─ 分发到各AI Core执行                                               │
│                                    │                                         │
│                                    ▼                                         │
│  7. 输出ViewCopy（若需要）                                                │
│     ├─ 检查out是否连续                                                  │
│     ├─ 若非连续：从workspace_1拷贝到out                                  │
│     └─ 释放workspace                                                    │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         TBE Kernel内部执行流程                              │
│                      （单核执行，SPMD并行模式）                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  8. 初始化Tik实例                                                         │
│     ├─ 设置编程模型（Tik DSL）                                           │
│     ├─ 申请Scalar/Vector/Cube资源                                       │
│     └─ 初始化查表常量（8KB lookupTable存于UB）                          │
│                                    │                                         │
│                                    ▼                                         │
│  9. 获取Tiling参数（单核）                                               │
│     ├─ block_idx = GetBlockIdx()                                        │
│     ├─ tile_num（本核处理的tile数量）                                     │
│     ├─ tile_data_num（每tile字节数）                                      │
│     └─ totalBits（总bit数N×8，尾块边界判断用）                            │
│                                    │                                         │
│                                    ▼                                         │
│  10. 循环处理所有tiles（tile_idx < tile_num）                            │
│      ├─ 判断是否为尾块：isLastTile = (tile_idx == tile_num-1)          │
│      │                                                                     │
│      ├─ CopyIn: GM→UB_input                                            │
│      │   └─ 搬运32B对齐数据（含padding）                                  │
│      │                                                                     │
│      ├─ Compute: 查表法（标量循环实现）                                   │
│      │   ├─ 循环处理32个uint8：                                         │
│      │   │   ├─ byte = GM_input[k]                                     │
│      │   │   └─ 循环8次查表：lookupTable[byte][bit]                     │
│      │   └─ 若为尾块：仅处理有效数据范围                                  │
│      │                                                                     │
│      └─ CopyOut: UB_output→GM                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

**TBE特点**：
- workspace由TBE内部计算，包含Contiguous和ViewCopy所需空间
- 使用Tik DSL编程模型
- 查表法：lookupTable[256][8]预存1.0/-1.0常量

### **3.1.2 Ascend C算子执行流程（设计）**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Host侧接口层                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  aclnnSignBitsUnpackGetWorkspaceSize(self, size, dtype, out,      │    │
│  │                                      &workspaceSize)               │    │
│  │                                                                     │    │
│  │  1. 参数校验（5层校验）                                            │    │
│  │     ├─ CheckNotNull: self/out非空                                  │    │
│  │     ├─ CheckDtypeValid: self=UINT8, out=FLOAT/FLOAT16            │    │
│  │     ├─ CheckValue: size>0, (N×8)%size==0                         │    │
│  │     ├─ CheckShape: self=1维, out=2维                              │    │
│  │     └─ CheckChip: 芯片支持列表                                      │    │
│  │                                                                     │    │
│  │  2. 计算Workspace大小                                               │    │
│  │     └─ workspaceSize = 0（框架自动处理Contiguous/ViewCopy）         │    │
│  │                                                                     │    │
│  │  3. 返回workspaceSize = 0                                          │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  aclnnSignBitsUnpack(workspace, workspaceSize, executor, stream)    │    │
│  │                                                                     │    │
│  │  4. 执行计算                                                        │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            框架层执行流程                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  5. 输入Contiguous转换（框架自动处理）                                     │
│     ├─ 检查self是否连续                                                 │
│     ├─ 若非连续：框架自动分配临时buffer并转换                            │
│     └─ Kernel始终接收连续数据                                            │
│                                    │                                         │
│                                    ▼                                         │
│  6. 启动Ascend C Kernel（多核并行）                                      │
│     ├─ 计算Tiling参数（tileNum, M, totalBits, mask）                    │
│     └─ 分发到各AI Core执行                                               │
│                                    │                                         │
│                                    ▼                                         │
│  7. 输出ViewCopy（框架自动处理）                                         │
│     ├─ 检查out是否连续                                                  │
│     ├─ 若非连续：框架自动从连续buffer拷贝到非连续out                     │
│     └─ 释放临时buffer                                                   │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Ascend C Kernel内部执行流程                           │
│                      （单核执行，SPMD并行模式）                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  8. 初始化                                                                 │
│     ├─ 申请UB资源（Ping/Pong输入输出Buffer）                               │
│     └─ 预置矢量常量：vec_one(1.0), vec_neg_one(-1.0)                       │
│                                    │                                         │
│                                    ▼                                         │
│  9. 获取Tiling参数（TilingData）                                           │
│     ├─ blockIdx（当前核ID）                                                │
│     ├─ tileNum（本核tile数量）                                             │
│     ├─ M（每tile字节数，32对齐）                                           │
│     ├─ totalBits（总bit数N×8）                                             │
│     └─ validBytesInLastTile（尾块有效字节，0表示无尾块）                    │
│                                    │                                         │
│                                    ▼                                         │
│  10. 循环处理所有tiles（tile_idx < tileNum）                                │
│      ├─ 计算当前tile偏移：offset = blockIdx×M + tile_idx×blockNum×M        │
│      ├─ 判断是否为尾块：isLastTile = (tile_idx == tileNum-1)               │
│      │                                                                     │
│      ├─ CopyIn: GM[offset] → UB_input                                    │
│      │   └─ 搬运32B对齐数据（含padding）                                   │
│      │                                                                     │
│      ├─ Compute: 矢量化位运算                                              │
│      │   ├─ 加载32个uint8到Vec16u8寄存器                                  │
│      │   ├─ 循环8次（bit 0~7）：                                          │
│      │   │   ├─ VEXTRACT提取该bit位（32个0/1）                            │
│      │   │   ├─ VSEL选择vec_one或vec_neg_one                               │
│      │   │   └─ 写入UB_output（32个float/64个half）                        │
│      │   └─ 若为尾块：应用mask仅写入validBits                              │
│      │                                                                     │
│      └─ CopyOut: UB_output → GM[offset×8]                                 │
│          └─ 搬运256个FP16（512B）                                          │
│                                    │                                         │
│                                    ▼                                         │
│  11. 循环结束，释放UB资源                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Ascend C与TBE对比**：

| 对比项 | TBE算子 | Ascend C算子（设计） |
|--------|----------|----------------------|
| Workspace | workspace_0 + workspace_1 | **0**（框架自动处理） |
| 编程模型 | Tik DSL | Ascend C |
| 实现方式 | 查表法（8KB lookupTable） | **位运算法**（无需查表） |
| Contiguous | TBE内部处理 | **框架自动处理** |
| ViewCopy | TBE内部处理 | **框架自动处理** |
| 资源占用 | 需额外UB空间存查表 | **节省8KB UB空间** |

### **3.2 参数校验**

| 校验项 | 校验内容 | 错误码 |
|--------|----------|--------|
| 空指针 | self/out非空 | ACLNN_ERR_PARAM_NULLPTR |
| 数据类型 | self=UINT8, out=dtype指定类型 | ACLNN_ERR_PARAM_INVALID |
| 数值范围 | size>0, (N×8)%size==0 | ACLNN_ERR_PARAM_INVALID |
| 维度 | self=1维, out=2维 | ACLNN_ERR_PARAM_INVALID |
| 芯片支持 | 目标平台在支持列表内 | ACLNN_ERR_PARAM_INVALID |

### **3.3 Tiling设计策略**

#### **3.3.1 数据切分策略**

采用**SPMD（Single Program Multiple Data）**并行模型，基于Atlas A2多核架构进行数据并行切分。

**关键参数：**

- **ALIGN\_SIZE**：32字节（GM搬运对齐要求）
- **UB\_SIZE**：256KB（单核Unified Buffer容量）
- **BUFFER\_NUM**：2（Ping-Pong双Buffer）

#### **3.3.2 Tile大小计算**

采用位运算法的双Buffer机制：

**plain**

复制

```
单核UB有效空间 = UB_SIZE × 0.75（预留25%余量）

每Tile占用 = (输入Buffer + 输出Buffer) × 2
           = (M × 1 + M × 8 × sizeof(output_type)) × 2

最大输入Tile大小 M = (UB_SIZE × 0.75) / (2 × (1 + 8 × sizeof(output_type)))
```

**示例（FP16输出，sizeof=2）：**

- M = 196608 / 36 ≈ 5461
- 按32字节对齐后：M = 5440（32×170）

**峰值占用验证：**

- 输入双Buffer：约10.6KB
- 输出双Buffer：约170KB
- 总计：约180KB（占UB 71%，余量充足）

#### **3.3.3 尾块处理**

- **Padding策略**：最后一次搬运向上对齐到32字节
- **边界判断**：通过Tiling参数传递有效字节数，Compute阶段仅处理有效数据
- **输出安全**：使用掩码或条件判断确保不写入超出范围的数据

#### **3.3.4 分核策略**

- **满核原则**：优先使用所有可用AI Core
- **负载均衡**：按输入字节数均分，前部核处理较大数据块（对齐后），确保核间差异<5%
- **TilingKey**：仅区分数据类型（SIGN\_BITS\_UNPACK\_FP16 / SIGN\_BITS\_UNPACK\_FP32）

## **四、Kernel侧设计方案**

### **4.1 执行流程**

标准三段式执行模型：

1. **CopyIn**：GM→UB，搬运32字节对齐的UINT8数据
2. **Compute**：位运算法展开（通过位操作提取bit并转换为浮点值）
3. **CopyOut**：UB→GM，搬运展开后的浮点数据（8倍数据量）

### **4.2 位运算法实现**

**位运算原理：**

- 输入：uint8字节（0-255）
- 操作：判断每个bit位是否为1，决定输出1.0或-1.0
- bit 0（LSB）对应输出索引k×8，bit 7（MSB）对应输出索引k×8+7

**位运算公式：**

```
output[k*8 + m] = (input[k] & (1 << m)) ? -1.0f : 1.0f
```

**注**：功能与TBE查表法一致，实现优化为位运算，无需查表缓存。

### **4.3 索引映射关系**

**输入到输出的1D展开映射：** 对于输入索引k（0 ≤ k < N），bit索引m（0 ≤ m < 8）：

- 输出一维索引 = k × 8 + m
- 对应的2D坐标：
  - 行号 = floor((k × 8 + m) × size / (N × 8))
  - 列号 = (k × 8 + m) % ((N×8)/size)

**注**：Kernel内部仅处理1D展开数据（连续内存），2D语义由框架层维护。

### **4.4 双Buffer流水线（Ping-Pong）**

**plain**

复制

```
偶数迭代：Ping输入 → Ping计算 → Ping输出
奇数迭代：Pong输入 → Pong计算 → Pong输出
```

- 实现数据搬运与计算并行，掩盖访存延迟
- CopyOut阶段为峰值占用（Ping输出 + Pong输出）

### **4.5 矢量化策略**

- **矢量宽度**：256bit（Atlas A2）
- **输入粒度**：32个uint8（32B）
- **输出粒度**：256个FP16（512B，分2次写入）或128个FP32（512B，分2次写入）
- **展开倍数**：1字节输入 → 8个浮点输出（8倍数据膨胀）

### **4.6 带宽瓶颈分析**

**理论性能上限：**

**plain**

复制

```
总带宽需求 = 读带宽 + 写带宽
           = 1 + 8 × sizeof(output_type) 字节/输入元素

理论上限 = DDR_BW / (1/8 + sizeof(output_type))

FP16场景：DDR_BW / 2.125 ≈ 47% DDR带宽利用率
FP32场景：DDR_BW / 4.125 ≈ 24% DDR带宽利用率
```

**优化措施：**

- 连续地址访问，最大化GM带宽利用率
- 双Buffer隐藏搬运延迟
- 位运算法直接计算，无需查表缓存

## **五、精度标准与性能标准**

### **5.1 精度标准**

- **绝对误差**：0（与TBE实现bit-wise一致）
- **理论依据**：1.0和-1.0在IEEE 754 FP16/FP32中均为精确表示值，位运算法无计算误差

### **5.2 性能标准**

- **功能验收**：泛化测试用例通过率100%，与TBE结果完全一致
- **性能验收**：所有核参与场景下性能不低于TBE实现的95%
- **小Shape场景**：若<10us，差异<3us或提供性能仿真报告

## **六、边界条件处理**

| 边界条件 | 处理策略 |
|----------|----------|
| N=0（空Tensor） | 返回成功，workspaceSize=0，Kernel不启动，输出shape=[size,0] |
| size=0 | 返回ACLNN_ERR_PARAM_INVALID |
| (N×8)%size≠0 | 返回ACLNN_ERR_PARAM_INVALID（shape不匹配） |
| 非连续输入 | 框架自动Contiguous转换 |
| 非连续输出 | 框架自动ViewCopy转换 |
| 尾块（N%M≠0） | Padding读取，掩码控制写入，确保不越界 |

## **七、测试与验收**

### **7.1 功能测试**

- 常规场景：随机shape（1D输入，2D输出），FP16/FP32全覆盖
- 边界场景：最小shape（N=1）、最大shape（N=10M+）、空Tensor（N=0）
- 特殊值：全0输入、全1输入、正负混合
- 非连续场景：验证框架Contiguous/ViewCopy正确性

### **7.2 性能测试**

- 对比TBE实现，测量端到端性能
- 验证多核线性加速比
- 小shape场景单独评估

### **7.3 精度测试**

- 与TBE实现结果逐bit对比，确保绝对误差为0
- AscendOpTest工具验证

## **八、交付物清单**

1. 算子工程代码（Host侧+Kernel侧）
2. 算子设计文档（本文档）
3. 算子README（使用说明、编译安装）
4. 测试用例文档（覆盖所有功能场景）
5. 自验证报告（功能、精度、性能数据）

***

**文档版本**：v1.0\
**适配硬件**：Atlas A2训练系列产品\
**开发语言**：Ascend C\
**对齐基准**：TBE SignBitsUnpack（功能完全一致，位运算法优化实现）
