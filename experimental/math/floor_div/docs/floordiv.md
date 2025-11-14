
## 描述

【CANN 训练营第二季社区任务】FloorDiv 算子开发 —— 算子设计文档 & 接口文档完善

本 PR 主要工作：

1. 参考 TBE FloorDiv 行为，给出一套 **支持多 dtype、与 TBE 语义对齐** 的 Ascend C 设计方案；
2. 完善 `aclnnFloorDiv` 的 API 文档与目录级 README，便于后续直接实现或优化内核。

---

## 背景信息

- FloorDiv（向下取整的逐元素除法）在张量算术与索引步长计算等场景中被频繁使用，需要**一致的语义**与**稳定的数值**；
- 现有 TBE 版本 FloorDiv 在产品中部署，功能包括：
  - 支持整数与浮点多种 dtype（以 TBE 实际支持为准）；
  - 一般**不涉及 axes 归约**；是否支持广播以 TBE 为准（本设计默认**不支持广播**并在 Host 侧拦截）；
  - 采用两条路径实现：
    - 浮点：`out = floor(x / y)`；
    - 整型：先做截断除法得到 `q_trunc`，按余数与符号关系做一次性修正，得到数学意义的 floor 商。

---

## TBE 源码分析（对齐能力）

通过对 FloorDiv TBE 版本的功能分析，目前能力如下：

1. **数据类型**
   - `x` 输入：`int8 / int16 / int32 / uint8 / float16 / float32 / bfloat16`（以 TBE 为准）
   - `y` 输入：同上
   - 输出 `out`：同上

2. **广播能力**
   - 本设计**默认不支持广播**；若 TBE 支持，可在后续版本放开；当前 Host 侧做形状一致性校验。

3. **计算表达式**
   - 浮点：
     \[
       out = \left\lfloor \frac{x}{y} \right\rfloor
     \]
   - 整型（数学意义的 floor 除法）：
     \[
     \begin{aligned}
     q_{\text{trunc}} &= \operatorname{trunc\_div}(x, y) \\
     r &= x - q_{\text{trunc}}\cdot y \\
     out &= \begin{cases}
       q_{\text{trunc}} - 1, & (r \neq 0)\ \land\ \operatorname{sign}(r) \neq \operatorname{sign}(y) \\
       q_{\text{trunc}}, & \text{otherwise}
     \end{cases}
     \end{aligned}
     \]

我们本次 Ascend C 设计将 **保持上述功能与语义对齐**，Host 显式建模 ND 视图并进行参数约束校验。

**TBE源码算子实现逻辑图**

```mermaid
flowchart TD
    A0["输入：x, y, attrs(format, dtype)"] --> A1["解析参数与规格校验"]
    A1 --> A2["形状一致性检查（本版本不支持广播）"]
    A2 --> A3{"选择路径<br/>format ∈ {ND, NC1HWC0, FRACTAL_NZ}?"}

    A3 -->|ND| B0["ND 路径：展平为一维视图<br/>total_num = ∏ d_i"]
    A3 -->|NC1HWC0/FRACTAL_NZ| B1["块格式路径：计算块参数<br/>(c0/hw 分块、对齐掩码)"]

    B0 --> C0["规划 tiling：elemsPerCore, tileSize, double buffer"]
    B1 --> C0

    C0 --> D0{"遍历负责的元素区间 / 块"}
    D0 --> D1["GM→UB 载入 x_tile, y_tile"]
    D1 --> D2{"dtype 为浮点？"}
    D2 -- 是 --> D3["浮点路径：tmp = x_tile / y_tile；out = floor(tmp)"]
    D2 -- 否 --> D4["整型路径：q_trunc = trunc_div(x_tile, y_tile)；r = x - q_trunc*y；按符号与余数修正"]
    D3 --> D5["按需 cast 回目标 dtype"]
    D4 --> D5
    D5 --> D6["UB→GM 写回 out_tile"]

    D6 --> E0{"是否存在尾块/不对齐通道?"}
    E0 -- 是 --> E1["应用向量掩码/标量补偿处理 tail"]
    E0 -- 否 --> E2["结束当前核/块"]
    E1 --> E2
    E2 --> Z["完成：返回 out"]
```

### 2. 任务均分与分核策略

* 根据 `N`（行数）和 `D`（每行长度）估算单核负载：

  * 按「优先满核」原则选取 `coreNum`；
  * 计算 `rowsPerCore = ceil(N / coreNum)`，为前若干核多分配 1 行，保证负载均衡。
* 将切分参数（每核起始行号、行数）封装在 `FloorDivTilingData` 结构中下发给内核。

### 3. UB 内存与 tile 规划

* 通过 `GetCoreMemSize` 获取每核 UB 容量，结合：

  * `BLOCK_SIZE`、`BUFFER_NUM`；
  * 不同 dtype（FP16/BF16/FP32）的字节数；
  * 是否启用 double buffer；
* 计算每核可容纳的 `tileSize`（一次处理的元素数），并据此完成：

  * 输入数据按 tileSize 切分；
  * 计算每核 `tileBlockNum`、尾块大小等参数；
  * 将这些参数记录到 `FloorDivTilingData` 中，供内核使用。

### 4. tilingkey 规划

* **需要 tilingkey 的场景：**

  * Host 需要根据 `D` 大小（比如是否很小）、是否启用 double buffer、dtype 等决定内核走不同分支。
* **不需要 tilingkey 的场景：**

  * Host 端处理完全通用，不影响 kernel 内部控制流。

---

## kernel 侧设计方案（Ascend C）

### 1. 整体流程

* 内核分为 `Init` 和 `Process` 两个阶段：

  * `Init`：拉取 `FloorDivTilingData`，完成局部变量/UB buffer 初始化；
  * `Process`：按核负责的 `[rowStart, rowEnd)` 行范围循环执行：

    1. **CopyIn**：GM → UB（按 tile 加载 `grad_softmax` 与 `softmax`）；
    2. **Compute**：

       * 按 tile 处理：读取 `x_tile,y_tile`，走浮点或整型路径计算；
       * 将 `out_tile` 写回 GM，循环直至区间完成；
    3. **CopyOut**：UB → GM（写回 `grad_x`）。
* 为了保证精度：

  * 对 `float16` / `bfloat16`，在 UB 中可统一提升为 `float32` 完成 `div/floor` 计算，最后再 cast 回原 dtype。

### 2. 数据分块与菱形块处理

* 针对块格式（如 `NC1HWC0`）：

  * 对 **满足菱形块对齐** 的场景，走纯向量路径，一次性 load/store，提高带宽利用率；
  * 对 **不满足菱形块** 的尾部数据，补充专门分支使用 mask 和 tail 处理，避免出现“只处理满足菱形块、不处理不满足情况”的逻辑缺口（这一点在已有 PR 评审中被指出过，本方案在设计上显式区分并覆盖两种情况）。

### 3. 精度与性能考虑

* 使用 FP32 中间精度可有效降低长向量归约误差；
* 通过：

  * 合理选择 `tileSize`；
  * 行合并策略（对小 D 场景一次加载多行）；
  * double buffer（隐藏 GM 访存延迟）；
    使得在典型大 shape 上性能可以对标甚至超过 TBE FloorDiv。

---

## 核心流程图

### Host 侧整体流程
```mermaid
flowchart TD
    K0["读取 FloorDivTilingData<br/>(total_num,dtype,elemsPerCore,tileSize)"] --> K1["计算当前核负责的<br/>start,end"]
    K1 --> K2{"idx ∈ [start,end) 迭代"}
    K2 --> K3{"以 tileSize 为步长切块"}
    K3 --> K4["GM→UB 加载 x_tile,y_tile"]
    K4 --> K5{"dtype 为浮点？"}
    K5 -- 是 --> K6["tmp = x_tile / y_tile；out = floor(tmp)"]
    K5 -- 否 --> K7["q_trunc = trunc_div(x_tile,y_tile)；r = x - q_trunc*y；按符号与余数修正"]
    K6 --> K8["(可选) cast 回目标 dtype"]
    K7 --> K8
    K8 --> K9["UB→GM 写回 out_tile"]
    K9 --> K3
    K3 --> K2
    K2 --> KEND["当前核处理完成<br/>等待 Runtime 汇总"]
```

### Ascend C 内核运算流程

```mermaid
flowchart TD
    P0["KernelInit：解析 FloorDivTilingData"] --> P1["确定 start/end, tileSize"]
    P1 --> P2{"curr < end ?"}
    P2 -- 否 --> PEND["返回"]
    P2 -- 是 --> P3["len = min(tileSize, end-curr)"]
    P3 --> P4["GM→UB 加载 x[curr:curr+len], y[...]"]
    P4 --> P5{"dtype 为浮点？"}
    P5 -- 是 --> P6["向量 vdiv → vfloor；(可选) cast"]
    P5 -- 否 --> P7["向量整除 → 余数 r → mask 修正"]
    P6 --> P8["UB→GM 写回 out[curr:curr+len]"]
    P7 --> P8
    P8 --> P9["curr += len"]
    P9 --> P2
```

---

## 测试方案

> 本 PR 主要提交设计文档与接口文档，内核实现将在后续 PR 中提交；测试计划在设计文档中同步给出，便于后续实现者直接复用。

1. **数值精度 UT 计划**

   * 覆盖 dtype：`INT8/16/32/UINT8`、`FP16/FP32/BF16`；
   * 覆盖场景：

     * 小规模：`[2,3,4]`；
     * 中等：`[32,128]`, `[8,16,64]`；
     * 大规模：`[4,1024,1024]`；
   * 验证指标：

     * 浮点：参考实现为 `floor(x/y)`，误差：`FP32 ≤ 1e-4`，`FP16/BF16 ≤ 1e-3`；
     * 整型：逐元素相等。

2. **广播与 axes 语义 UT 计划**

   * 本算子不涉及 axes；当前版本不支持广播：仅验证**形状一致**场景；
   * 若后续放开广播，再补充典型右对齐广播用例。

3. **性能测试计划（内核 PR 中实现）**

   * 在 Atlas A2 / 910B 等产品上，对典型大 shape 进行性能对比；
   * 目标：all-core 模式下，Ascend C FloorDiv ≥ TBE FloorDiv 的 95%。

---

## 文档更新

本 PR 主要文档改动如下：

1. **新增/完善算子设计文档**

   * 补充 FloorDiv TBE 分析、Host 侧设计方案、Ascend C 内核设计、tiling 策略、测试与性能计划等内容。

2. **更新 `docs/aclnnFloorDiv.md`**

   * 梳理支持规格与返回码场景；
   * 更新 C++ 调用示例，使之更易编译与复用。

3. **更新 `floordiv/README.md`**

   * 补充目录结构说明；
   * 简要说明算子功能和两段式接口调用方式；
   * 引导用户阅读 `docs/aclnnFloorDiv.md` 获取完整说明。

---

## 类型标签



* [x] 新特性
* [x] 文档更新
* [ ] 性能优化
* [ ] Bug 修复
* [ ] 其他

