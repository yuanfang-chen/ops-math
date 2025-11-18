# AscendC Tile 算子实现文档

## 背景信息
使用 AscendC 语言对原 TBE 实现的 Tile 算子进行重构，实现 AscendC 版本 Tile 在 Atlas 800T A2 硬件上的高效适配。

## 价值与必要性
Tile 算子用于在指定维度上将输入张量按给定整数倍重复复制，常用于广播、数据批量复制、重复模式构造等场景。

## 功能描述
对齐 MindSpore 框架 `mindspore.ops.Tile` 的功能。
### 输入输出定义

**输入：**
- `input` (Tensor)：输入张量，支持的数据类型包括 float16、float32、int32 等。
- `dims` (tuple[int])：指定每个维度的复制次数，必须为编译时常量，个数不超过 8。

**输出：**
- Tensor，数据类型与 input 相同。
- 输出 shape 计算规则：
  - 若 `input.ndim == len(dims)`，返回的 shape 为 (x₁×y₁, x₂×y₂, ..., xₛ×yₛ)。
  - 若 `input.ndim < len(dims)`，在 input 的 shape 高维前面填充 1，直到长度与 dims 一致。例如将 input 的 shape 设置为 (1, ..., x₁, x₂, ..., xₛ)，然后返回的 shape 为 (1×y₁, ..., xᵣ×yᵣ, xₛ×yₛ)。
  - 若 `input.ndim > len(dims)`，在 dims 高维前面填充 1，直到长度与 input.ndim 一致。例如将 dims 设置为 (1, ..., y₁, y₂, ..., yₛ)，然后返回的 shape 为 (x₁×1, ..., xᵣ×yᵣ, xₛ×yₛ)。

### Python 接口
```python
def tile(input: mindspore.Tensor, dims: tuple[int]) -> mindspore.Tensor:
    """
    通过复制 input 张量中的元素来构建新张量。

    返回 tensor 的第 i 维长度有 input.shape[i] * dims[i] 个元素，并且 input 的值沿第 i 维被复制 dims[i] 次。

    Args:
        input (Tensor): 输入 tensor。
        dims (tuple[int]): 指定每维度的复制次数。必须为常量，个数不超过8。

    Returns:
        Tensor，复制扩展后的 tensor，数据类型与 input 一致。
    """
    pass
```

## 核心实现思路

### AscendC Tile 算子实现流程图

**TD** 开始：Host 侧准备 TilingData（TileTilingData）  
**A → B** Host 侧：计算输入/输出 4D 分量（in_n/in_c/in_h/in_w、out_n/out_c/out_h/out_w）、各维重复倍数（mul_n/mul_c/mul_h/mul_w）、总元素数 totalLength，并写入 GM tiling 区域  
**B → C** 设备初始化与内存分配  
**C → D** 核函数入口：读取 tilingData，判断是否仅 H/W 方向重复（mul_n==1 && mul_c==1）  

**分支1：高性能路径（KernelTileHwUb）**  
**D → E1** 条件满足 → 进入 KernelTileHwUb.Init  
**E1 → F1** Init：将 N×C×H 展平为 totalInRows，每行长度 = in_w；按 BlockIdx 计算本核负责的连续行区间 [rowsBegin, rowsEnd)  
**F1 → G1** Init：设置 GlobalTensor（xGm/yGm）基址与长度，初始化双缓冲队列（inQueue/outQueue，BUFFER_NUM=2）  
**G1 → H1** Process：进入行循环（rowsPerCore）  
**H1 → I1** CopyIn 任务：从 xGm 整行（in_w 个元素）Vector DataCopy → UB inLocal → EnQue  
**I1 → J1** Compute 任务（UB 内水平扩展）：DeQue inLocal → 对每个元素执行 mul_w 次重复赋值 → 生成完整 out_w 长行（outLocal）→ EnQue（编译器自动向量化 Duplicate）  
**J1 → K1** CopyOut 任务（UB 内垂直扩展）：DeQue outLocal → 连续执行 mul_h 次 Vector DataCopy 写回 yGm（每次偏移 out_w）→ 实现高度重复  
**K1 → L1** 双缓冲流水：下一行的 CopyIn 与当前行的 Compute/CopyOut 并行执行  
**L1 → M1** 所有行处理完毕 → 本核返回  
**M1 → U** Host 侧回收资源  

**分支2：通用标量路径（**  
**D → E2** 条件不满足 → 进入 ComputeTile4DScalar  
**E2 → F2** 计算本核负责的输出一维索引区间 [start, end)（totalLength 均匀分块）  
**F2 → G2** 循环遍历 oidx ∈ [start, end)  
**G2 → H2** 输出坐标逆向分解：oidx → (on, oc, oh, ow)（连续取模+除法）  
**H2 → I2** 输入坐标映射：in_n_idx = on % in_n（带边界保护），同理计算 c/h/w  
**I2 → J2** 使用预计算 NCHW stride 计算输入一维偏移 iidx  
**J2 → K2** 单元素标量复制：y[oidx] = x[iidx]  
**K2 → G2** 循环至 end  
**K2 → U** 本核返回 → Host 侧回收资源  
**W** 结束

### 详细实现步骤

该核函数采用**双路径设计**：通用路径确保功能完整性，专用路径针对最常见场景（仅 H/W 方向重复）实现极致性能。以下严格依据已有代码，逐层说明真实实现思路。

1. **Tiling 参数准备阶段**  
   Host 端已将输入张量统一规整为 4D（NCHW）形式，并填充 `TileTilingData` 结构体，包含以下关键字段：  
   - 输入各维长度：`in_n`、`in_c`、`in_h`、`in_w`  
   - 输出各维长度：`out_n`、`out_c`、`out_h`、`out_w`  
   - 各维重复倍数：`mul_n`、`mul_c`、`mul_h`、`mul_w`  
   - 输出总元素数：`totalLength`

2. **路径选择逻辑**  
   核函数入口预留完整分支：  
   - 当 `mul_n == 1 && mul_c == 1` 时（N、C 维度完全不重复），满足进入专用高速路径的条件  
   - 其余所有情况进入通用路径  
   当前因分支被注释，实际统一执行通用路径

3. **通用路径：逐元素坐标逆向映射（ComputeTile4DScalar）**  
   核心思路：将输出张量完全展平为一维序列，通过输出全局索引逆向计算对应输入坐标，实现任意重复倍数的支持。  
   - 每个 AI Core 使用 `GetBlockIdx()` 与 `GetBlockNum()` 进行负载均衡，计算负责的输出索引区间 `[start, end)`  
   - 对区间内每个输出索引 `oidx`：  
     - 通过连续整数除法与取模运算，分解得到输出 4D 坐标 `(on, oc, oh, ow)`  
     - 输入坐标采用取模方式计算：  
       `in_n_idx = (in_n > 0) ? on % in_n : 0`  
       同理计算 `in_c_idx`、`in_h_idx`、`in_w_idx`  
     - 依据预计算的 NCHW stride 计算输入一维偏移 `iidx`  
     - 执行单元素复制 `y[oidx] = x[iidx]`  
   该路径对任意合法重复倍数组合均正确，无需数据连续性假设

4. **专用高速路径：降维 + UB 广播复制（KernelTileHwUb）**  
   前提条件：`mul_n == 1 && mul_c == 1`（仅在 H/W 方向重复）  
   核心思路：将 4D Tile 问题彻底降维为“按输入行处理”，每行在 UB 内一次性完成水平与垂直两个方向的全部扩展。  
   - 将 N×C×H 三个维度整体展平为输入总行数 `totalInRows = in_n × in_c × in_h`  
   - 每个 AI Core 负责连续若干输入行（同样基于 BlockIdx 负载均衡）  
   - 对每行执行严格的三阶段双缓冲流水线（BUFFER_NUM = 2）：  
     1. **CopyIn**  
        使用 Vector `DataCopy` 指令将输入的一整行（长度 = `in_w`）从 GM 完整搬入 UB（`inLocal`）  
     2. **Compute —— UB 内水平扩展**  
        - 遍历该行 `in_w` 个元素  
        - 对每个元素在 UB 中重复赋值 `mul_w` 次（位置 i → i×mul_w 至 i×mul_w+mul_w-1）  
        - 生成完整输出行（长度 = `out_w = in_w × mul_w`，存放于 `outLocal`）  
        - 由于操作位于 UB 且高度规律，编译器自动向量化生成高效 Duplicate 指令  
     3. **CopyOut —— UB 内垂直扩展**  
        - 将同一块 `outLocal` 数据连续执行 `mul_h` 次 Vector `DataCopy` 写回 GM  
        - 每次写出地址递增 `out_w`，实现高度方向重复  
   - 通过 `inQueue` 与 `outQueue` 双缓冲队列，相邻行的 CopyIn 与前一行的 Compute/CopyOut 完全并行，最大化隐藏搬运延迟

至此，该核函数已完整具备**功能全面的通用路径**与**针对主流场景的极致向量化路径**两套机制，仅需取消入口注释即可在满足条件时自动切换至高性能模式。