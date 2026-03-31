# SignBitsUnpack 算子设计文档

## 一、背景信息

基于SignBitsUnpack算子TBE版本使用Ascend C编程语言进行优化。

### SignBitsUnpack算子现状分析

通过对SignBitsUnpack算子TBE版本的功能分析，当前支持的能力如下：

① 输入self支持UINT8格式的输入，输出out支持FLOAT16、FLOAT两种格式的输出（由dtype参数决定），size参数支持INT64格式。

② 算子要求输入为1维，输出为2维，shape关系为：out\_shape = \[size, (N\*8)/size]，其中N为self元素个数。

③ 计算表达式（解包公式）：

对于输入的每个uint8字节，提取8个符号位（bit 0为最低位），每个符号位转换为对应的浮点数值：

$$
out_{i,j} = \begin{cases}
1.0, & \text{if bit } j \text{ of input}_i = 0 \\
-1.0, & \text{if bit } j \text{ of input}_i = 1
\end{cases}
$$

其中 $i$ 是输入元素的索引，$j \in \[0, 7]$ 是每个uint8字节内的位索引。

④ 使用查表法实现符号位到浮点数的转换，与TBE实现方式一致。

⑤ 支持空tensor场景。

⑥ 支持非连续的Tensor输入输出。

### TBE算子执行流程

![TBE算子运行流程.png](https://raw.gitcode.com/user-images/assets/9514426/3b53188a-5cde-447b-97ec-f5aa50fb6bd6/TBE算子运行流程.png 'TBE算子运行流程.png')



**TBE特点**：

- workspace_0：Contiguous临时Buffer，由executor统一管理
- workspace_1：SignBitsUnpack Kernel内部临时Buffer
- Contiguous/ViewCopy由executor内部处理，不暴露给外部框架
- 使用Tik DSL编程模型
- 查表法：lookupTable[256][8]预存1.0/-1.0常量
- 双Buffer流水线：CopyIn/Compute/CopyOut并行执行

## 二、算子接口

SignBitsUnpack算子通过aclnn两段式接口使能，框架负责处理输入输出的连续性转换。

**第一段接口（获取Workspace大小）：**

```
aclnnSignBitsUnpackGetWorkspaceSize(self, size, dtype, out, &workspaceSize)
```

**第二段接口（执行计算）：**

```
aclnnSignBitsUnpack(workspace, workspaceSize, executor, stream)
```

**Workspace说明：**

本算子workspace计算值为0，由框架负责处理输入输出的连续性转换：

- **输入非连续**：框架在内部申请临时Buffer完成Contiguous转换，所需workspace由框架层管理，不体现在算子WorkspaceSize中
- **输出非连续**：框架在Kernel完成后执行ViewCopy转换，同样由框架层管理
- **算子侧职责**：仅需返回workspaceSize=0，无需计算额外workspace

**注**：aclnn接口的Contiguous/ViewCopy转换由框架统一管理，不涉及用户显式申请workspace，不受老版本固件兼容性影响。

**Ascend C算子执行时序图：**

![Ascendc算子运行流程.png](https://raw.gitcode.com/user-images/assets/9514426/271a0e19-cbe2-45bb-ad10-8e7aa0ddadb0/Ascendc算子运行流程.png 'Ascendc算子运行流程.png')





**层级说明**：

- Host侧：调用aclnn接口获取workspace和执行算子
- 框架层：自动处理Contiguous（输入）和ViewCopy（输出），无需算子侧管理
- Device侧：Kernel执行Init→双Buffer循环三阶段

**AscendC与TBE对比**：

| 对比项 | TBE算子 | Ascend C算子（设计） |
|--------|---------|----------------------|
| Workspace | 算子内部临时Buffer（ViewCopy场景） | **0**（框架自动处理） |
| 编程模型 | Tik DSL | Ascend C |
| 查表存储 | lookupTable[256][8] | **lookupTable[8][256]（按列优先）** |
| Contiguous | executor内部自动处理 | **框架自动处理** |
| ViewCopy | executor内部处理 | **框架自动处理** |
| 资源释放 | executor统一管理 | **框架自动管理** |

## 三、算子原型

| 名称    | 类别 | dtype         | format | shape                | 介绍                               |
| ----- | -- | ------------- | ------ | -------------------- | -------------------------------- |
| self  | 输入 | UINT8         | ND     | \[N]                 | 计算输入：1D张量，包含打包的符号位数据，N为元素个数      |
| size  | 参数 | INT64         | -      | scalar               | reshape时输出张量的第一个维度               |
| dtype | 参数 | -             | -      | scalar               | 输出数据类型，支持ACL\_FLOAT16、ACL\_FLOAT |
| out   | 输出 | FLOAT16/FLOAT | ND     | \[size, (N\*8)/size] | 计算输出：解包后的float数据，2维，总元素数 = N × 8 |

**注**：dtype是函数参数（第2位），不是属性（Attribute）。

### 相关约束

- **支持芯片**：Atlas A2 训练系列产品
- **注**：当前Tiling参数（UB_SIZE=256KB、M_FP16=6016、M_FP32=3008）基于Atlas A2设计。其他芯片需根据实际UB大小独立计算Tile参数。
- self必须是1维，out必须是2维
- (N \* 8) % size == 0，其中N为self元素个数，否则返回错误
- size必须大于0，否则返回错误
- out的第一维度必须等于size
- 输入输出数据格式必须为ND
- 支持空tensor（N=0）场景：self={0}, out={size, 0}，Kernel不启动
- 支持非连续的Tensor输入输出（由框架Contiguous和ViewCopy处理）

### 算子支持型号

根据任务书要求，本算子适配硬件为 **Atlas A2 训练系列产品** 。

**注**：其他型号（Atlas 800I A2 推理产品、Atlas A3、Ascend 950PR等）未经测试验证，不在支持范围内。

## 四、Host侧设计方案

### 4.1 使能方式（两段式接口）

通过Aclnn两段式接口使能：

1. **第一段**：调用 `aclnnSignBitsUnpackGetWorkspaceSize`
   - 参数校验（5层校验）
   - 空Tensor处理
   - 判断输入输出连续性，决定是否需要Contiguous/ViewCopy
   - 计算workspace大小
   - 获取workspace大小
2. **第二段**：调用 `aclnnSignBitsUnpack`
   - 执行计算

**Host侧Tiling数据流图：**

   ![Host侧Tiling数据流图.png](https://raw.gitcode.com/user-images/assets/9514426/c07cd264-77e5-4963-ba3c-b5b8376c3574/Host侧Tiling数据流图.png 'Host侧Tiling数据流图.png')



### 4.2 参数校验（5层校验）

| 校验函数            | 校验内容                                                  | Host侧返回值                   |
| --------------- | ----------------------------------------------------- | -------------------------- |
| CheckNotNull    | self/out非空                                            | ACLNN\_ERR\_PARAM\_NULLPTR |
| CheckDtypeValid | self=UINT8, out=FLOAT/FLOAT16, dtype匹配(需与out一致), 芯片支持 | ACLNN\_ERR\_PARAM\_INVALID |
| CheckValue      | size>0, (N×8)%size==0, outDim0==size                  | ACLNN\_ERR\_PARAM\_INVALID |
| CheckShape      | self=1维, out=2维                                       | ACLNN\_ERR\_PARAM\_INVALID |

**注**：

- 无独立的CheckFormat校验，FORMAT由框架层统一处理
- dtype必须与out的数据类型一致，否则返回ACLNN\_ERR\_PARAM\_INVALID

### 4.3 任务均分

coreNum根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

批量搬运：tileBlockNum和tileDataNum计算单次搬运的数据量，通过finalSmallTileNum和finalBigTileNum确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。

### 4.4 分核策略

优先使用满核的原则，但需考虑写带宽瓶颈：

- **FP16输出**：写带宽为输入的16倍，带宽相对充足，可使用较大Tile（M=6016）提高计算密度
- **FP32输出**：写带宽为输入的32倍，是FP16的2倍，带宽压力更大，应适当减小Tile（M=3008）以：
  1. 降低单核UB占用
  2. 增加核心并行度
  3. 避免带宽瓶颈

**带宽瓶颈应对策略**：

| 数据类型 | 写放大倍数 | Tile大小策略 | 分核策略 |
| ------ | -------- | ---------- | ------ |
| FP16 | 16× | 较大Tile（M=6016） | 优先满核 |
| FP32 | 32× | 较小Tile（M=3008） | 必要时增加核心数 |

如果核间能均分，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的数据块分配到前几个核上。

### 4.5 输入数据大小计算

通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

### 4.6 UB内存大小和核心数量获取

通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

### 4.7 数据切分和内存优化策略

充分使用UB空间的原则。

需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

**Tile大小计算（双Buffer Ping-Pong机制）：**

采用Ping-Pong双Buffer机制，UB中同时存在4个Buffer：

- Ping输入Buffer + Ping输出Buffer（处理偶数块）
- Pong输入Buffer + Pong输出Buffer（处理奇数块）

**查表法实现（Ascend C设计，与TBE待核实）：**

使用查表法实现符号位到浮点数的转换：
- **Ascend C采用lookupTable[8][256]（按列优先存储，优化Bank访问）**
- **TBE采用lookupTable[256][8]（按行优先存储，与TBE一致）**
- 存储于UB（Unified Buffer）
- FP16输出：lookupTable占4KB（8×256×2B）
- FP32输出：lookupTable占8KB（8×256×4B）
- bit 0（LSB）→ 输出位置k×8，bit 7（MSB）→ 输出位置k×8+7

**注**：任务书要求"与原TBE算子核心功能完全对齐"。当前设计基于查表法实现，但TBE实际实现需核实。若TBE使用位运算（移位+比较）而非查表，则必须修改为位运算实现以保证bit-wise一致。**存储布局差异**：AscendC采用列优先[8][256]以优化Bank访问性能，属于性能优化，数学逻辑与TBE等价。

**Tile大小计算公式：**

```
单核UB有效空间 = UB_SIZE × 0.8（预留20%空间）

每Tile占用 = 输入双Buffer + 输出双Buffer + 查表
           = 2×M×sizeof(uint8) + 2×M×8×sizeof(output_type) + lookupTableSize

FP16场景: lookupTableSize = 4KB (256×8×2B)
FP32场景: lookupTableSize = 8KB (256×8×4B)

简化后：每Tile占用 = 2×M×(1 + 8×sizeof(output_type)) + lookupTableSize

FP16最大输入Tile大小 M_FP16 = (256×1024×0.8 - 4096) / (2 × (1 + 8×2)) ≈ 6047，取32对齐后 M_FP16 = 6016
FP32最大输入Tile大小 M_FP32 = (256×1024×0.8 - 8192) / (2 × (1 + 8×4)) ≈ 3053，取32对齐后 M_FP32 = 3008
```

示例（FP16输出，sizeof(output_type)=2，lookupTableSize=4KB，UB_SIZE=256KB）：
  M = (256×1024×0.8 - 4096) / (2 × (1 + 8×2))
    = (262144×0.8 - 4096) / 34
    = (209715 - 4096) / 34
    = 205619 / 34
    ≈ 6047
  6047 / 32 = 189.0（取32倍数）
  取整后 M = 6016（32×188对齐）
```

**Tiling参数定义：**

| 参数名                  | 类型        | 说明                                       |
| -------------------- | --------- | ---------------------------------------- |
| tileNum              | uint32\_t | 总共的tile数量                                |
| M                    | uint32\_t | 每个tile处理的uint8字节数（32对齐）                    |
| totalBits            | uint64\_t | 总bit数（N×8），用于尾块边界判断                      |
| validBytesInLastTile | uint32\_t | 尾块有效字节数（N % M）                           |

**注**：mask参数在当前实现中未使用。SignBitsUnpack按字节处理，每个字节的8个bit必须完整解析，不存在非完整byte的bit位场景。若输入bit总数不是8的倍数，应在Host侧参数校验时拒绝（返回ACLNN\_ERR\_PARAM\_INVALID）。

**Tile对齐要求（必须满足）：**

```
M必须满足以下对齐约束：
- M % 32 == 0（输入32B对齐，UINT8每次搬运32B）
- M × 8 × sizeof(output_type) % 32 == 0（输出32B对齐）

实际取值为：M = floor(计算值 / 32) × 32
```

**尾块处理策略（算子侧安全控制）：**

当N % M != 0时（最后一块不足M个元素）：

1. **算子侧控制**：使用DataLen参数控制GM→UB的实际搬运长度，精确读取N%M个有效字节
2. **SetMask控制**：使用SetMask指令设置有效数据长度（按输出元素个数），禁止读取超出N范围的GM内存
3. **有效数据判断**：计算时判断 `k * 8 + bit < totalBits`，超出范围的数据被忽略
4. **输出安全**：输出写入时同样判断索引边界，确保不写入超出的位置

**GM越界风险规避（算子侧负责）：**

| 场景 | 风险 | 规避措施 |
| ---- | ---- | -------- |
| N=100，M=32 | 强制读取32B会越界28B | 使用DataLen=4控制实际读取4字节，SetMask=32控制有效元素数 |

```
示例：N=100，M=32
- 正常块：处理32个uint8，输出256个float
- 尾块：N%32=4
  - 使用DataLen=4仅读取4字节有效数据
  - 计算时判断 totalBits=800，前800个bit有效
  - SetMask=32确保仅写入32个有效元素
```

**注**：本算子不依赖Host侧GM对齐，由算子侧通过DataLen/SetMask保证内存安全。

**各阶段峰值占用分析（修正）：**

```
FP16示例（M=6016，lookupTable=4KB）：
- Ping输入: 6016 × 1B = 5.9KB
- Pong输入: 5.9KB
- Ping输出: 6016 × 8 × 2B = 96256B = 93.7KB
- Pong输出: 96256B = 93.7KB
- 查表: 4KB

峰值在CopyOut阶段：Ping输出 + Pong输出 + 查表 ≈ 191KB
占UB总量256KB的75%，余量充足
FP32示例（M=3008，lookupTable=8KB）：
- Ping输入: 3008 × 1B = 2.9KB
- Pong输入: 2.9KB
- Ping输出: 3008 × 8 × 4B = 96256B = 93.7KB
- Pong输出: 96256B = 93.7KB
- 查表: 8KB

峰值在CopyOut阶段：Ping输出 + Pong输出 + 查表 ≈ 195KB
占UB总量256KB的76%，余量充足

**注**：以上为理论计算值。实际实现时需预留5-10KB给编译器生成的临时变量（如寄存器溢出临时空间）。建议开发阶段实测UB占用，确保不超过UB容量。
```

### 4.8 tilingkey规划策略

| 数据类型        | TilingKey                | 说明     |
| ----------- | ------------------------ | ------ |
| DT\_FLOAT16 | SIGN\_BITS\_UNPACK\_FP16 | FP16分支 |
| DT\_FLOAT   | SIGN\_BITS\_UNPACK\_FP32 | FP32分支 |

**注**：TilingKey仅区分数据类型，连续/非连续输出由框架的Contiguous/ViewCopy处理，不影响TilingKey。

### 4.9 边界条件处理

| 边界条件                 | 处理方式                                                              |
| -------------------- | ----------------------------------------------------------------- |
| N = 0（空tensor）       | ACL\_SUCCESS，workspaceSize=0。输出shape=\[size, 0]，需正确设置维度，Kernel不启动 |
| size = 0             | 返回ACLNN\_ERR\_PARAM\_INVALID，避免除零错误                               |
| (N × 8) % size ≠ 0   | 返回ACLNN\_ERR\_PARAM\_INVALID，shape不匹配                             |
| out的第一维度 ≠ size      | 返回ACLNN\_ERR\_PARAM\_INVALID                                      |
| 输入数据类型非UINT8         | 返回ACLNN\_ERR\_PARAM\_INVALID                                      |
| 输出数据类型非FLOAT16/FLOAT | 返回ACLNN\_ERR\_PARAM\_INVALID                                      |
| dtype ≠ out的数据类型     | 返回ACLNN\_ERR\_PARAM\_INVALID                                      |
| 芯片不支持                | 返回ACLNN\_ERR\_PARAM\_INVALID                                      |

## 五、Kernel侧设计方案

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**Kernel侧执行流程图：**

```
┌─────────────────────────────────────────────────────────────┐
│                      Kernel入口                             │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Init阶段                                                  │
│  ├─ 获取blockIdx、blockNum（核间索引）                      │
│  ├─ 计算本核处理的数据范围：[start, end)                    │
│  │   - start = blockIdx × (N / blockNum)                   │
│  │   - end = min((blockIdx + 1) × (N / blockNum), N)       │
│  ├─ 从GM读取TilingData（M、tileNum、validBytes等）          │
│  └─ 初始化GlobalTensor（输入/输出数据视图）                   │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Process阶段（循环 loopCount 次）                            │
│  │                                                          │
│  ├─ 判断当前Tile是否为尾块（tileIdx == tileNum - 1?）        │
│  │   │                                                      │
│  │   ├─ 是：设置DataLen=validBytes，SetMask=validBytes×8    │
│  │   └─ 否：设置DataLen=M，SetMask=完整写入                  │
│  │                                                          │
│  ├─ CopyIn：GM → UB_input_[Ping/Pong]                      │
│  ├─ Compute：查表法（查表 → 8路展开 → 写入UB_out）          │
│  ├─ CopyOut：UB_out_[Ping/Pong] → GM                       │
│  │                                                          │
│  └─ 循环结束判断：tileIdx++ < tileNum?                      │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
                    Kernel结束

```

### 5.1 数据类型处理策略

对于FLOAT16数据类型，直接计算；

对于FLOAT数据类型，直接计算。

无广播填充需求，直接在Compute阶段执行元素级运算。

根据tilingkey（SIGN\_BITS\_UNPACK\_FP16或SIGN\_BITS\_UNPACK\_FP32）执行不同的核函数模板实例化：

- SIGN\_BITS\_UNPACK\_FP16: 实例化 `SignBitsUnpack<half>` 处理FP16
- SIGN\_BITS\_UNPACK\_FP32: 实例化 `SignBitsUnpack<float>` 处理FP32

### 5.2 查表法实现（Ascend C设计）

使用查表法实现符号位到浮点数的转换：
- **Ascend C采用lookupTable[8][256]（按列优先存储，优化Bank访问）**
- 存储于UB（Unified Buffer）
- bit 0（LSB）→ 输出位置k×8，bit 7（MSB）→ 输出位置k×8+7

### 5.3 Bit到输出的索引映射

**问题：** 输入第k个byte的8个bit在输出1D展开数组中的具体排布。

**索引映射公式（1D展开，仅此一种）：**

Kernel输出为一维展开格式。对于输入索引k（0 ≤ k < N），bit索引m（0 ≤ m < 8）：

- 输出第m个bit的一维索引 = k × 8 + m
- bit 0（LSB）→ 输出索引k×8
- bit 7（MSB）→ 输出索引k×8+7

**示例：**

假设输入shape=\[2]，N=2，size=4，输出shape=\[4, 4]（总16元素）：

| 输入byte k | bit m | 输出一维索引 |
| -------- | ----- | ------ |
| 0        | 0     | 0      |
| 0        | 1     | 1      |
| ...      | ...   | ...    |
| 0        | 7     | 7      |
| 1        | 0     | 8      |
| 1        | 7     | 15     |

**注：** Kernel内部仅处理1D展开数据，2D reshape由框架ViewCopy在Kernel完成后处理。

### 5.4 数据流说明

**连续输出场景：**

- Kernel直接写入out（按一维展开写入）
- 无需ViewCopy

**非连续输出场景（框架处理）：**

- Kernel写入连续workspace（一维展开：\[0, N×8)）
- ViewCopy负责stride转换：将一维数据拷贝到非连续out

**注意：** Ascend C Kernel内部只处理一维连续数据，2D坐标变换由框架Contiguous/ViewCopy自动完成。

### 5.5 双Buffer流水线（Ping-Pong）

采用Ping-Pong双Buffer机制实现计算与搬运并行：

```
┌──────────────────────────────────────────────────────────────┐
│              双Buffer流水线 (loopCount次)                      │
├──────────────────────────────────────────────────────────────┤
│  iteration i (i % 2 == 0):                                  │
│    ├─ CopyIn_Ping:  GM → UB_input_Ping (等待上一次Ping CopyOut完成)│
│    ├─ Compute_Ping: 查表法 → UB_out_Ping (等待CopyIn_Ping完成)   │
│    └─ CopyOut_Ping: UB_out_Ping → GM (等待Compute_Ping完成)      │
├──────────────────────────────────────────────────────────────┤
│  iteration i+1 (i % 2 == 1):                                │
│    ├─ CopyIn_Pong:  GM → UB_input_Pong (等待上一次Pong CopyOut完成)│
│    ├─ Compute_Pong: 查表法 → UB_out_Pong (等待CopyIn_Pong完成)   │
│    └─ CopyOut_Pong: UB_out_Pong → GM (等待Compute_Pong完成)      │
└──────────────────────────────────────────────────────────────┘
```

**流水线并行时序：**

```
时间 →

迭代0:  [CopyIn_Ping]→[Compute_Ping]→[CopyOut_Ping]
迭代1:            [CopyIn_Pong]→[Compute_Pong]→[CopyOut_Pong]
迭代2:                      [CopyIn_Ping]→[Compute_Ping]→[CopyOut_Ping]

         ◄── 垂直方向（同行）可完全并行 ──►
```

**说明**：垂直方向（同一列）的操作使用不同Buffer，可并行执行；水平方向（同一行）的操作串行执行。

**同步机制（Queue vs Event）**：

Ascend C使用Queue进行流水线同步，与TBE的显式Event不同：

| 同步方式 | 机制 | 说明 |
| -------- | ---- | ---- |
| TBE | 显式Event | 通过RecordEvent/WaitEvents显式管理依赖 |
| Ascend C | Queue自动同步 | 通过EnQue/DeQue自动处理，无需显式Event |

**Ascend C Queue同步模式**：
```cpp
// Ascend C伪代码（推荐方式）
for (int i = 0; i < loopCount; i++) {
    if (i % 2 == 0) {  // Ping迭代
        // CopyIn - 使用VECIN Queue
        DataCopy(copyIdx, pingInputBuf, gmInput, dataLen);
        EnQue(QuePosition::VECIN, pingInputBuf);

        // Compute - 自动等待VECIN就绪
        DeQue(QuePosition::VECIN, pingInputBuf);
        Compute(pingComputeBuf, pingInputBuf, lookupTable);
        EnQue(QuePosition::VECOUT, pingComputeBuf);

        // CopyOut - 自动等待VECOUT就绪
        DeQue(QuePosition::VECOUT, pingComputeBuf);
        DataCopy(gmOutput, pingOutputBuf, outputLen);
    } else {  // Pong迭代（同上）
        ...
    }
}
```

**注**：
- Ascend C的EnQue/DeQue自动处理流水线同步，无需显式Event
- Ping的CopyOut与Pong的CopyIn可完全并行执行（各自使用不同Buffer），无数据竞争
- 以上为概念示例，实际实现应根据Ascend C API调整

**Buffer配置：**

- Ping输入Buffer：32B对齐，存放UINT8数据
- Pong输入Buffer：32B对齐，存放UINT8数据
- Ping输出Buffer：存放展开后的8×数据量（FP16为512B，FP32为1024B）
- Pong输出Buffer：存放展开后的8×数据量（FP16为512B，FP32为1024B）
- 查表Buffer：FP16时4KB（256×8×2B half），FP32时8KB（256×8×4B float）

### 5.6 查表法并行策略

Atlas A2矢量宽度为256B（2048bit）：

**并行策略（矢量加载+标量查表混合模式）：**

- 输入矢量宽度：256bit = 32个uint8 = 32B
- 输出矢量宽度：256bit = 128个float/64个float16 = 512B/256B
- 向量化处理倍数：32个uint8输入 → 256个float16输出（8倍膨胀）

**查表法实现流程（标量循环+指令级并行）：**

1. **矢量加载**：VLD指令一次性加载32个uint8到UB（矢量化操作）
2. **标量查表**：对32个uint8逐个查表（本质是随机内存访问，无法向量化）
   - 对每个byte：lookupTable[byte][0..7] → 8个float/half
   - 通过8路循环展开（#pragma unroll 8）利用指令级并行（ILP）
3. **矢量存储**：VST指令将展开后的数据写入GM（矢量化操作）

**数据流图：**

```
输入(32B) → 矢量加载 → 8路循环展开查表 → 数据拼接 → 矢量存储
   VLD        32个uint8    lookupTable          VST
              ↓            ↓
           矢量化操作    标量随机访问(ILP加速)
```

**lookupTable存储布局与Bank冲突：**

**查表存储布局要求（设计必须）：**

| 场景 | 存储布局 | 数据类型 | 存储大小 | 说明 |
| ---- | -------- | -------- | -------- | ---- |
| FP16输出 | lookupTable[8][256] | half | 4KB | 按列优先存储 |
| FP32输出 | lookupTable[8][256] | float | 8KB | 按列优先存储 |

**布局说明**：
- 索引顺序：`lookupTable[bit][byte_value]`（列优先）
- `lookupTable[0][255]` = byte=255时bit=0对应的值（1.0或-1.0）

**Bank冲突优化原理**：
- 8路并行查表时，每路处理一个byte（0-7）
- 同时访问：第0路访问`lookupTable[0][*]`，第1路访问`lookupTable[1][*]`，...
- 按列优先存储使8路访问不同列（不同Bank），避免冲突
- 若按行优先存储，8路同时访问同一列会触发Bank冲突

**代码示例**：
```cpp
// FP16查表实现
half lookupTable[8][256];  // 按列优先存储
for (uint32_t i = 0; i < 32; i++) {
    uint8_t byte = input[i];
    for (uint32_t bit = 0; bit < 8; bit++) {
        // 同时访问lookupTable[bit][byte]（不同列，不同Bank）
        output[i*8 + bit] = lookupTable[bit][byte];
    }
}
```

**性能考虑：**

- 查表操作本质为随机内存访问，地址依赖输入byte值
- 不同byte值访问lookupTable不同行，可能导致UB Bank冲突
- 通过8路循环展开（#pragma unroll 8）减少循环开销，提高指令级并行

**注**：本实现为混合模式（矢量加载+标量查表），而非纯矢量操作。若TBE使用纯位运算实现，可进一步矢量化为单一VMRG/VSHL组合指令，需核实TBE实现后决定是否优化。

**尾块处理（SetMask按元素个数设置）：**

**尾块处理流程图：**

```
是否尾块?
   │
   ├── 否 ──> 正常处理：DataLen=M，SetMask=完整写入
   │
   └── 是
        │
        ▼
   计算validBytes = N % M
        │
        ▼
   设置DataLen = validBytes（实际读取字节数）
        │
        ▼
   设置SetMask = validBytes × 8（输出元素个数）
        │
        ▼
   CopyIn：仅读取validBytes字节到UB
        │
        ▼
   查表计算：
   对每个byte (k=0 to validBytes-1):
       对每个bit (m=0 to 7):
           判断 k×8+m < totalBits?
               ├── 是：lookupTable[byte][m] → 输出
               └── 否：跳过（不写入）
        │
        ▼
   CopyOut：SetMask保证仅写入有效元素
```

- 使用SetMask指令设置有效输出元素个数，控制矢量写入边界
- SetMask值 = validBytesInLastTile × 8（输出元素个数），确保尾块仅写入有效元素
- 例如：N=100，M=32，尾块validBytes=4，SetMask=32

### 5.7 带宽瓶颈分析

**性能上限计算（包含读带宽）：**

```
读带宽：每输入1字节
写带宽：每输入1字节，产生8×sizeof(output_type)字节输出

总带宽需求 = 读带宽 + 写带宽
           = 1 + 8 × sizeof(output_type) 字节/输入元素

理论性能上限（输出元素/秒）= DDR_BW / (1/8 + sizeof(output_type))

示例：
  - FP16: sizeof(output_type)=2
    DDR_BW / (0.125 + 2) = DDR_BW / 2.125 ≈ 47% DDR_BW利用率

  - FP32: sizeof(output_type)=4
    DDR_BW / (0.125 + 4) = DDR_BW / 4.125 ≈ 24% DDR_BW利用率
```

## 六、精度标准/性能标准

| 验收标准 | 描述                                                                      |
| ---- | ----------------------------------------------------------------------- |
| 精度标准 | float16/float32绝对误差为0，与TBE实现bit-wise一致。因1.0和-1.0在IEEE 754中均可精确表示，理论上无误差 |
| 性能标准 | 算子整体性能与原TBE实现算子持平。理论上限为 DDR\_BW / (1/8 + sizeof(output\_type))          |

## 七、关联的Issue

暂无

## 八、测试

不涉及

## 九、文档更新

暂无

## 十、类型标签

- [x] 新特性
- [ ] Bug修复
- [ ] 性能优化
- [ ] 文档更新
- [ ] 其他

***

**文档状态**：已完成

**确认事项**：
- 索引映射stride问题：公式适用于连续ND格式，非连续由ViewCopy处理
- 空Tensor处理：已在边界条件处理中说明
- TilingKey覆盖：仅区分数据类型，连续性由框架处理

