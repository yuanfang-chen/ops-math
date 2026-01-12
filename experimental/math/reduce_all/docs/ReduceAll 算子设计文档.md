## 1. 目标
将 TBE 实现的 ReduceAll 算子用 **Ascend C** 重新实现，并提交到算子开源仓。

支持 int8 (bool)

性能不低于 TBE 算子的 95%

```plain
TBE kernel 实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/
TBE 算子原型定义：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
TBE 算子信息库（910B 配置）：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b
```

## 2. 算子概述
ReduceAll 算子沿指定轴对布尔张量执行逻辑与（AND）归约操作。当指定轴上所有元素均为 True 时，输出 True；否则输出 False。

设输入张量为 $ x $，归约轴为 $ axes $，则输出 $ y $ 的计算公式为：

$ y = \bigwedge_{axes} x $

其中 $ \bigwedge $ 表示逻辑与操作。

由于硬件不直接支持布尔类型的 reduce_all 操作，TBE 实现采用了等价的数值计算方式：

```plain
1. 将 int8 (bool) 转换为 float16
2. 取绝对值 (确保 True=1, False=0 都为非负)
3. 沿指定轴求最小值 (reduce_min)
4. 将结果转回 int8

原理：如果所有值都是 1 (True)，最小值为 1；如果有任何 0 (False)，最小值为 0
```

![](https://cdn.nlark.com/yuque/0/2026/png/27471553/1768206112515-a63c987b-45f7-4cf0-85b4-c9af2efa02d3.png)

### 算子原型
```yaml
算子名称: ReduceAll
输入:
  - name: x
    dtype: int8 (bool)
    format: ND (动态)
    shape: 动态，任意维度
    
  - name: axes
    dtype: int32, int64
    format: ND
    shape: 1D，指定归约的轴

输出:
  - name: y
    dtype: int8 (bool)
    format: ND
    shape: 根据 keepdims 决定

属性:
  - name: keep_dims
    type: bool
    default: False
    description: 是否保留归约后的维度
```

## 3. 算法设计
### 3.1 维度归约分析
ReduceAll 需要支持**任意维度张量**上的**任意轴组合**进行归约计算：

```plain
shape = [2, 3, 4, 5]
可能的 axes:
  - axes = [-1]      → 沿最后一维归约，输出 [2, 3, 4]
  - axes = [1]       → 沿第二维归约，输出 [2, 4, 5]
  - axes = [1, 2]    → 沿中间两维归约，输出 [2, 5]
  - axes = [0, 2]    → 沿不连续的维度归约，输出 [3, 5]
  - axes = [0,1,2,3] → 全归约，输出 [] 或 [1,1,1,1] (keepdims=True)
```

### 3.2 访存模式分类
根据数据在内存中的实际布局，将所有场景归纳为三类访存模式：

1. 第一类是 2D 连续访存， axes 包含最后若干个连续维度,就可以合并为连续访存。例如：axes = [-1]，axes = [-2, -1]
2. 第二类是 3D 跳步访存，axes 是中间的连续维度，抽象为 [outer, reduce, inner]，可以使用跳步访存的模式
3. 第三类是任意访存，axes 不连续，无法形成规则的跳步模式，例如axes = [0, 2]，此时选择随机访存模式





### 3.3 计算模式分类
根据 reduceSize 与 tile 容量的关系，将计算分为两种模式：

1. 如果reduceSize <= tileCapacity ，我们一次 tile 可以处理一个或多个完整的归约
2. reduceSize > tileCapacity ，就需要多次 tile 处理一个完整的归约，采用分块加载，维护 partialMin 的方式



### 3.4 模块设计
```plain
CopyIn 模块（3 种实现）                                              
├── CopyInContiguous()   // 连续数据搬运
├── CopyInStrided()      // 规则跳步数据搬运
└── CopyInArbitrary()    // 任意模式数据搬运

Compute 模块（2 种实现）
├── ReduceAllBatch()       // 批量处理完整归约
└── ReduceAllLargeSingle() // 分块处理大归约

CopyOut 模块（3 种实现）
├── CopyOutContiguous()  // 连续数据写回
├── CopyOutStrided()     // 规则跳步数据写回
└── CopyOutArbitrary()   // 任意模式数据写回
```

## 4. Tiling 策略
### 4.1 多核划分
按照输出元素数量进行多核划分，其中：

1. outputSize = outerSize * innerSize
2. 均匀分配: coreOutputNum = outputSize / coreNum
3. 尾部处理: 余数分配给前面几个核心



### 4.2 Tile 大小计算
UB 空间分配，分为三个部分：

1. 输入 buffer: tileSize × sizeof(int8)
2. 计算 buffer: tileSize × sizeof(float16) × 2    用来存放需要计算的数据和reduce工作区，reduce工作区和输入一样大
3. 输出 buffer: tileBatchNum × sizeof(int8)



分块参数：

1. 如果是一次 tile 可以处理一个或多个完整的归约（Batch 模式），
2. 使用 tileBatchNum 记录每个 tile 处理的样本数量，尽量多装几个完整的 reduceSize  

3. 如果是要多次 tile 处理一个完整的归约 （Single 模式），
4. 使用 tileReduceNum 记录每个 tile 处理的 reduce 元素数量， 尽量减少 tile 的次数



## 5. 运行流程
```plain
Process()
{
    for (tileIdx = 0; tileIdx < tileNum; tileIdx++) {

        GetTileInfo(tileIdx);

        /* CopyIn */
        CopyIn(tileIdx, memoryMode);   // 根据不同的模式访存

        /* Compute */
        if (computeMode == Batch) {
            ReduceAllBatch();
        } else {
            ReduceAllLargeSingle();
        }

        /* CopyOut */
        CopyOut(tileIdx, memoryMode);
    }
}
```

## 6. UB 布局设计
![](https://cdn.nlark.com/yuque/0/2026/png/27471553/1768210907986-85a9bb28-8f37-4422-8a12-8bfe76727a52.png)

输入 输出模块采用 Tque 开启 doublebuffer 需要两块分别  ping pong，

输入 buffer 的每块存放一个 tile 的 int8 输入数据，大小为tileSize × sizeof(int8)

输出 buffer 的每块存放一个 tile 的 int8 输出数据，大小为tileBatchNum × sizeof(int8)

workBuffer  不参与流水，仅作为计算临时区，用于向量计算与归约操作，需要两块，每块都是 tileSize × 2B 

## 7. Tile 处理设计
### 7.1 CopyIn 模块
```plain
┌─────────────────────────────────────────────────────────────────────────────┐
│  CopyInContiguous()                                                         │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：axes 为最后若干个连续维度                                             │
│  实现：                                                                     │
│    // 一次加载 N 个完整的 reduce 向量                                       │
│    dataNum = batchNum * reduceSize                                          │
│    DataCopy(xLocal, xGm_[offset], dataNum)                                  │
│  特点：burst 传输，效率最高                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  CopyInStrided()                                                            │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：axes 为中间的连续维度                                                 │
│  实现：                                                                     │
│    // 每个 reduce 向量需要跳步访问                                          │
│    DataCopyParams params;                                                   │
│    params.blockCount = reduceSize;                                          │
│    params.blockLen = 1;  // 或更大的连续块                                  │
│    params.srcStride = innerSize;                                            │
│    params.dstStride = 0;                                                    │
│    DataCopy(xLocal, xGm_[offset], params)                                   │
│  特点：硬件处理规则跳步                                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  CopyInArbitrary()                                                          │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：axes 不连续                                                          │
│  实现：                                                                     │
│    for (int i = 0; i < reduceSize; i++) {                                   │
│        srcOffset = ComputeReduceElemOffset(sampleIdx, i);                   │
│        DataCopy(xLocal[i], xGm_[srcOffset], 1)                              │
│    }                                                                        │
│  特点：灵活但开销大                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 Compute 模块
```plain
┌─────────────────────────────────────────────────────────────────────────────┐
│  ReduceAllBatch()                                                           │
│  ─────────────────────────────────────────────────────────────────────────  │
│  条件：reduceSize <= tileCapacity                                           │
│  输入：xLocal (包含 N 个完整的 reduce 向量)                                  │
│  输出：yLocal (N 个 int8 结果)                                               │
│  流程：                                                                     │
│    1. xFp16 = Cast(xLocal, float16)                                         │
│    2. xAbs = Abs(xFp16)                                                     │
│    3. for (i = 0; i < batchNum; i++) {                                      │
│           minVal[i] = ReduceMin(xAbs[i*reduceSize : (i+1)*reduceSize])      │
│       }                                                                     │
│    4. yLocal = Cast(minVal, int8)                                           │
│  特点：批量处理，向量化效率高                                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  ReduceAllLargeSingle()                                                     │
│  ─────────────────────────────────────────────────────────────────────────  │
│  条件：reduceSize > tileCapacity                                            │
│  处理：单个样本的归约分多个 tile 完成                                        │
│  流程：                                                                     │
│    // 维护跨 tile 的部分最小值                                               │
│    partialMin = FLOAT16_MAX  // 初始化为最大值                               │
│                                                                             │
│    for (chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {                   │
│        CopyIn(xChunk)  // 加载一个 chunk                                    │
│        xFp16 = Cast(xChunk, float16)                                        │
│        xAbs = Abs(xFp16)                                                    │
│        chunkMin = ReduceMin(xAbs)                                           │
│        partialMin = Min(partialMin, chunkMin)                               │
│    }                                                                        │
│                                                                             │
│    yLocal = Cast(partialMin, int8)                                          │
│    CopyOut(yLocal)                                                          │
│                                                                             │
│  优势：Min 操作可结合，只需一遍数据读取                                       │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 7.3 CopyOut 模块
```plain
┌─────────────────────────────────────────────────────────────────────────────┐
│  CopyOutContiguous()                                                        │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：输出为连续存储                                                        │
│  实现：                                                                     │
│    DataCopy(yGm_[outOffset], yLocal, batchNum)                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  CopyOutStrided()                                                           │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：输出需要跳步写入                                                      │
│  实现：                                                                     │
│    DataCopyParams params;                                                   │
│    params.blockCount = batchNum;                                            │
│    params.blockLen = 1;                                                     │
│    params.srcStride = 0;                                                    │
│    params.dstStride = outputStride;                                         │
│    DataCopy(yGm_[outOffset], yLocal, params)                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  CopyOutArbitrary()                                                         │
│  ─────────────────────────────────────────────────────────────────────────  │
│  适用：输出地址不规则                                                        │
│  实现：                                                                     │
│    for (int i = 0; i < batchNum; i++) {                                     │
│        dstOffset = ComputeOutputOffset(i);                                  │
│        DataCopy(yGm_[dstOffset], yLocal[i], 1)                              │
│    }                                                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```



