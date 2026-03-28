# **需求背景**

## **需求来源**

基于Atan2算子历史TBE版本，使用Ascend C编程语言进行改造与优化，以提升算子在昇腾芯片上的执行效率和泛化能力。

## **TBE源码分析**

通过对Atan2算子TBE版本的源码（`atan2_compute`、`_atan_compute`、`_do_taylor`、`_init_atan2_mask`、`corner_case_post_process`）进行逐行分析，当前支持的能力与核心逻辑如下：

### **1. 支持的数据类型**

输入 x1（y分量）、x2（x分量）均支持 float16、float32、bfloat16 三种数据类型，两者须保持一致，输出 y 类型与输入相同。

### **2. 广播支持**

TBE 实现通过 `shape_util.broadcast_shapes(x1.shape, x2.shape, ...)` 计算 `shape_y`、`shape_x` 和广播后的 `shape_broadcast`，再调用 `tbe.broadcast(y, shape_broadcast)` 和 `tbe.broadcast(x, shape_broadcast)` 将两个输入广播为相同 shape，之后进行逐元素计算。

### **3. 精度保护机制（cast 行为）**

TBE 实现对三种 dtype 的 cast 策略**不同**：

- **float16**：在 `atan2_compute` 入口处，若平台支持 `vadd float32`，则 `y = cast_to(y, "float32")`，`x = cast_to(x, "float32")`；`_atan_compute` 内部同样对 float16 输入先 `input_x = cast_to(input_x, "float32")` 计算，完成后 `res = cast_to(res, "float16")` 再返回；`atan2_compute` 结尾同样 `res = cast_to(res, "float16")`；外层 `atan2()` 最后再执行 `res = tbe.cast_to(res, x_dtype)` 回 float16。
- **bfloat16**：TBE 代码中 cast 判断条件均为 `dtype_y == "float16"`，bfloat16 **不触发任何内部 cast 分支**。bfloat16 tensor 能直接参与 float32 运算，是因为算子注册时设置了 `support_bfp16=True`——TVM/TBE 框架识别该标志后，会在调度层面自动将 bfloat16 数据以 float32 精度运算，无需代码中手动 cast。计算全程以 float32 精度完成后，最终只由外层 `atan2()` 中 `res = tbe.cast_to(res, x_dtype)` 统一输出为 bfloat16。
- **float32**：全程无 cast，直接计算。

### **4. 数学公式**

$$\text{atan2}(y, x) = \begin{cases} \arctan(y/x) & x > 0 \\ \arctan(y/x) + \pi & x < 0,\ y \geq 0 \\ \arctan(y/x) - \pi & x < 0,\ y < 0 \\ +\pi/2 & x = 0,\ y > 0 \\ -\pi/2 & x = 0,\ y < 0 \end{cases}$$

### **TBE 整体流程图**

```mermaid
flowchart TD
    A([输入 x1=y分量 x2=x分量]) --> B["shape_y, shape_x, shape_broadcast = broadcast_shapes(x1.shape, x2.shape, ...)"]
    B --> C["y = tbe.broadcast(y, shape_broadcast)；x = tbe.broadcast(x, shape_broadcast)"]
    C --> D{"dtype_y == float16 且平台支持 vadd float32?"}
    D -- 是 --> E["y = cast_to(y, float32)；x = cast_to(x, float32)"]
    D -- 否 --> F["bfloat16/float32：跳过 cast，框架已保证以 float32 精度运算"]
    E --> G
    F --> G["mask = _init_atan2_mask(y, x)；mask[0]=x_lt_zero_y_mask，mask[1]=y_cmp_zero"]
    G --> H["res = vdiv(y, x)"]
    H --> I["res = _atan_compute(res)"]
    I --> J["y_cmp_zero = vmuls(mask[1], π/2)  即 sign(y)×π/2"]
    J --> K["res_x_lt_zero = vmuls(x_lt_zero_y_mask, π)  即 x<0 时 sign(y)×π，x>=0 时 0"]
    K --> L{"x.dtype == res.dtype 且平台支持 vcmpsel?"}
    L -- 是 --> M["res = vcmpsel(x, 0, eq, y_cmp_zero, res)  x=0 时用 y_cmp_zero 替换"]
    L -- 否 --> N["x_equal_zero = vcmp(x, 0, eq)"]
    N --> O["res = vsel(x_equal_zero, y_cmp_zero, res)  x=0 时用 y_cmp_zero 替换"]
    M --> P["res = vadd(res, res_x_lt_zero)  x<0 时加 sign(y)×π，完成象限修正"]
    O --> P
    P --> Q{"SOC 为 Ascend910B / 910_93 / 310B?"}
    Q -- 是 --> R["res = corner_case_post_process(y, x, res)"]
    R --> S["is_y_not_nan = vcmp(y, y, eq, bit)"]
    S --> T["res = vsel(is_y_not_nan, res, y)  即 y 为 NaN 时输出 NaN"]
    T --> U["is_x_not_nan = vcmp(x, x, eq, bit)"]
    U --> V["res = vsel(is_x_not_nan, res, x)  即 x 为 NaN 时输出 NaN"]
    V --> W
    Q -- 否 --> W{"dtype_y == float16?"}
    W -- 是 --> X["res = cast_to(res, float16)"]
    W -- 否 --> Y["bfloat16/float32：跳过内部 cast"]
    X --> Z
    Y --> Z["外层 atan2() 统一执行 res = tbe.cast_to(res, x_dtype) 回原始 dtype"]
    Z --> AA([输出 y])
```

```mermaid
flowchart TD
    A(["_init_atan2_mask(data_y, data_x)"])
    A --> B["构造 tensor_one, tensor_zero, tensor_na_one（与输入同 dtype）"]
    B --> C["y_me_zero = vcmpsel(data_y, 0, ge, tensor_one, tensor_na_one)"]
    C --> D["x_lt_zero_y_mask = vcmpsel(data_x, 0, lt, y_me_zero, tensor_zero)"]
    D --> E["y_cmp_zero = vcmpsel(data_y, 0, ge, tensor_one, tensor_na_one)"]
    E --> F(["返回 (x_lt_zero_y_mask, y_cmp_zero)"])
```

```mermaid
flowchart TD
    A(["_atan_compute(input_x)"])
    A --> B{"input_x.dtype == float16 且平台支持 vadd float32?"}
    B -- 是 --> C["input_x = cast_to(input_x, float32)"]
    B -- 否 --> D["bfloat16/float32：跳过 cast，直接继续"]
    C --> E
    D --> E{"input_x.dtype（cast 后）== float32?"}
    E -- 是 --> F["max_input_value = 10000000.0"]
    E -- 否 --> G["max_input_value = 65504.0（float16 或 bfloat16 均取此值）"]
    F --> H
    G --> H["input_x = vmaxs(vmins(input_x, max_val), -max_val)  clamp 防 Taylor 上溢"]
    H --> I["abs_data = vabs(input_x)"]
    I --> J["res = _do_taylor(abs_data)"]
    J --> K1["abs_data_sub_one = vsub(abs_data, tensor_one)"]
    K1 --> K2["abs_data_add_one = vadd(abs_data, tensor_one)"]
    K2 --> K3["abs_data2 = vdiv(abs_data_sub_one, abs_data_add_one)"]
    K3 --> K["abs_data2 = vabs(abs_data2)  即 abs_data2 = |(abs_data-1)/(abs_data+1)|"]
    K --> L["res_mt_one = _do_taylor(abs_data2)"]
    L --> M["res_mt_one = vadds(res_mt_one, π/4)"]
    M --> N["res = vmin(res, res_mt_one)"]
    N --> O["sign_mask = sign(input_x)"]
    O --> P["res = vmul(res, sign_mask)"]
    P --> Q{"原 input_x.dtype == float16?"}
    Q -- 是 --> R["res = cast_to(res, float16)"]
    Q -- 否 --> S["bfloat16/float32：跳过 cast，外层统一处理"]
    R --> T(["返回 atan(input_x)"])
    S --> T
```

```mermaid
flowchart TD
    A(["_do_taylor(input_data)"])
    A --> B["denominator = vmuls(input_data, tan(π/8))"]
    B --> C["denominator = vadds(denominator, 1.0)"]
    C --> D["molecule = vadds(input_data, -tan(π/8))"]
    D --> E["data = vabs(vdiv(molecule, denominator))  即 |(x-tan(π/8))/(1+x·tan(π/8))|"]
    E --> F["square_data = vmul(data, data)"]
    F --> G["Horner 展开路一（CONST_ITERTOR=6 次，TAYLOR[6] 到 TAYLOR[0]）"]
    G --> H["res = vmuls(square_data, TAYLOR[6])"]
    H --> I["res = vadds(res, TAYLOR[5])；vmul(res, square_data)；...依次到 TAYLOR[0]"]
    I --> J["res = vmul(res, data)；vadds(res, π/8)  路一结果 ≈ atan(input_data)，x 接近 tan(π/8) 时精度高"]
    J --> K["square_data2 = vmul(input_data, input_data)"]
    K --> L["Horner 展开路二（CONST_ITERTOR2=4 次，TAYLOR[4] 到 TAYLOR[0]）"]
    L --> M["res2 = vmuls(square_data2, TAYLOR[4])"]
    M --> N["res2 = vadds(res2, TAYLOR[3])；vmul(res2, square_data2)；...依次到 TAYLOR[0]"]
    N --> O["res2 = vmul(res2, input_data)  路二结果 ≈ atan(input_data)，x 接近 0 时精度高"]
    O --> P["result = vmin(res, res2)"]
    P --> Q(["返回 result"])
```

```mermaid
flowchart TD
    A(["corner_case_post_process(y, x, res)  处理 910B/910_93/310B 边界特殊值"])
    A --> B["构造常量：tensor_zero/one/inf/ne_inf，pi, -pi, pi/2, -pi/2, pi/4, -pi/4, 3pi/4, -3pi/4"]
    B --> C["分解 y=0：y_zero_index=vsel(vcmp(y,0,eq), 1, 0)；y_signbit_one=vsignbit(y)"]
    C --> D["y_negative_zero = vmul(y_signbit_one, y_zero_index)；y_positive_zero = vsub(y_zero_index, y_negative_zero)"]
    D --> E["x_signbit_one = vsignbit(x)；x_signbit_zero = vsub(1, x_signbit_one)"]
    E --> F["atan2(+0, x<0)=+π：y_pos_zero_x_sign_one==1 时 res=π"]
    F --> G["atan2(+0, x>=0)=+0：y_pos_zero_x_sign_zero==1 时 res=+0"]
    G --> H["atan2(-0, x<0)=-π：y_neg_zero_x_sign_one==1 时 res=-π"]
    H --> I["atan2(-0, x>=0)=-0：y_neg_zero_x_sign_zero==1 时 res=-0"]
    I --> J["atan2(有限负y, +inf)=-0：neg_y且y>-inf且x=+inf 时 res=-0"]
    J --> K["atan2(+inf, +inf)=+π/4：y=+inf且x=+inf 时 res=π/4"]
    K --> L["atan2(-inf, +inf)=-π/4：y=-inf且x=+inf 时 res=-π/4"]
    L --> M["atan2(+inf, -inf)=+3π/4：y=+inf且x=-inf 时 res=3π/4"]
    M --> N["atan2(-inf, -inf)=-3π/4：y=-inf且x=-inf 时 res=-3π/4"]
    N --> O["atan2(+inf, 有限x)=+π/2：y=+inf且|x|<inf 时 res=π/2"]
    O --> P["atan2(-inf, 有限x)=-π/2：y=-inf且|x|<inf 时 res=-π/2"]
    P --> Q(["返回 res（已覆盖所有边界情况）"])
```

# **需求分析**

## **外部组件依赖**

不涉及外部组件依赖。

## **内部适配模块**

适配Aclnn接口调用。

## **需求模块设计**

### **算子原型**

| **名称** | **类别** | **dtype**      | **format** | **shape**  | **介绍**                                           |
| -------- | -------- | -------------- | ---------- | ---------- | -------------------------------------------------- |
| x1       | 输入     | fp16/fp32/bf16 | ND         | all        | atan2(y,x) 中的 y 分量（x1 与 x2 的 dtype 须一致） |
| x2       | 输入     | fp16/fp32/bf16 | ND         | all        | atan2(y,x) 中的 x 分量（x1 与 x2 的 dtype 须一致） |
| y        | 输出     | fp16/fp32/bf16 | ND         | 与 x1 相同 | 逐元素计算 atan2(x1, x2) 的结果                    |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2推理产品

# **需求详细设计**

## **使能方式**

| **上层框架**     | **涉及的框架勾选** |
| ---------------- | ------------------ |
| TF训练/推理      |                    |
| Pytorch训练/推理 |                    |
| ATC推理          | √                  |
| Aclnn直调        | √                  |
| OPAT调优         |                    |
| SGAT子图切分     |                    |

# **需求总体设计**

### **host侧设计方案**

Atan2是逐元素的二元算子，在host侧将两个输入Tensor的所有元素视作一维连续数组进行处理和数据切分，不涉及规约或跨元素依赖。

**任务均分策略**：根据输入Tensor的总元素个数计算总任务量，结合硬件核数（coreNum）进行均分，确保各计算核心均匀分配数据块。

#### **1) 分核策略**

* 以32字节（BLOCK_SIZE）为最小数据粒度，将总输入字节数转换为 `blocksTotal`。
* 优先使用满核原则，`blocksTotal / coreNum` 得到每核基础 block 数（`everyCoreInputBlockNum`）。
* 若不能整除，余出的 block 数即为大核数量 `tailBlockNum`：
  * **大核（big core）**：处理 `bigCoreDataNum = (everyCoreInputBlockNum + 1) × BLOCK_SIZE / sizeof(T)` 个元素。
  * **小核（small core）**：处理 `smallCoreDataNum = everyCoreInputBlockNum × BLOCK_SIZE / sizeof(T)` 个元素。
* 核内再按 `tileDataNum` 进一步切分为多个 tile，tile 数由 `finalBigTileNum` / `finalSmallTileNum` 记录，最后一个 tile 的元素数为 `bigTailDataNum` / `smallTailDataNum`。

#### **2) 数据分块和内存优化策略**

* **UB内存大小获取**：通过 `ascendcPlatform.GetCoreMemSize(UB)` 获取平台 UB 总大小，按如下布局计算单 tile 元素数 `tileDataNum`。

* **UB布局（以 N = tileDataNum 为单位）**：

  | 用途                                    | 大小（字节）                      |
  | --------------------------------------- | --------------------------------- |
  | VECIN x1（double-buf）                  | 2 × N × sizeof(T)                 |
  | VECIN x2（double-buf）                  | 2 × N × sizeof(T)                 |
  | VECOUT y（double-buf）                  | 2 × N × sizeof(T)                 |
  | float32 scratch × 5（tmp0~tmp4）        | 5 × N × sizeof(float)             |
  | uint8_t Atan 内部临时空间（atanTmpBuf） | 8 × N × sizeof(float)（保守估算） |

  总计：对于 float32 类型，每元素占约 76 字节（UB_TOTAL_FACTOR = 19 个 float32 槽）。取 worst-case 保守值，计算公式为：

  ```
  tileDataNum = floor((ubSize / sizeof(float)) / UB_TOTAL_FACTOR)
                向下对齐至 8 的倍数（32字节 / sizeof(float)）
  ```

### **kernel侧设计方案**

Kernel侧执行 Init 和 Process 两个阶段，Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. **初始化阶段（Init）**：读取 TilingData 参数，根据核号（`GetBlockIdx()`）判断当前核为大核或小核，设置对应的 `coreDataNum`、`tileNum`、`tailDataNum`；初始化 GM 地址偏移；按 `tileDataNum` 分配 VECIN/VECOUT Queue 和5块 float32 scratch TBuf（tmp0~tmp4），以及 `atanTmpBuf`。

2. **精度保护机制**：Atan2 内部全程在 float32 精度下运算。若输入类型为 float16 **或 bfloat16**，则在 Compute 阶段首先将 VECIN 数据 Cast 到 float32（两者走相同的 cast 路径，均通过 `AscendC::Cast` + `RoundMode::CAST_NONE` 实现）；若输入为 float32，则通过 `Adds(..., 0.0f, n)` + `ReinterpretCast<float>()` 复制至 float32 scratch，复用统一的 float32 计算路径。计算完成后，float16 和 bfloat16 均通过 `AscendC::Cast(outLocal, tmp0, RoundMode::CAST_NONE, n)` cast 回原始类型。

3. **计算阶段（Compute）**，共 8 步，采用 branch-free SIMD soft-blend 实现，与 TBE 象限修正逻辑等价：

   **Scratch buffer 分配**：

   | scratch    | 用途                                                |
   | ---------- | --------------------------------------------------- |
   | tmp0       | yF → yF/xF → \|yF/xF\| → sign_x_soft → unsigned_out |
   | tmp1       | xF → \|xF\| → blend_xne0                            |
   | tmp2       | ind_xlt0 → blend×(base_atan−π/2)                    |
   | tmp3       | ind 分母过渡 → sign_y                               |
   | tmp4       | base_atan = Atan(\|yF/xF\|)                         |
   | atanTmpBuf | Atan 内部 uint8_t 临时空间                          |

4. **象限正确性验证（对应 TBE 逻辑）**：

   | 条件                 | TBE 公式            | Ascend C soft-blend          | 结果                  |
   | -------------------- | ------------------- | ---------------------------- | --------------------- |
   | x>0 (ind=0, blend≈1) | atan(y/x)           | +1×1×(base−π/2)+π/2 = base   | 乘 sign_y ✓ |
   | x<0 (ind=1, blend≈1) | atan(y/x)+sign(y)×π | −1×1×(base−π/2)+π/2 = π−base | 乘 sign_y ✓           |
   | x=0 (blend=0)        | sign(y)×π/2         | 0+π/2 = π/2                  | 乘 sign_y ✓           |

5. **输出阶段**：将 outLocal EnQue 到 VECOUT 队列，CopyOut 阶段通过 DataCopy 写回 GM。

### **Ascend C Kernel 流程图**

```mermaid
flowchart TD
    A([atan2 kernel 入口])
    A --> B{"GetBlockIdx < tailBlockNum?"}
    B -- 大核 --> C["coreDataNum=bigCoreDataNum, tileNum=finalBigTileNum"]
    B -- 小核 --> D["coreDataNum=smallCoreDataNum, tileNum=finalSmallTileNum"]
    C --> E["SetGlobalBuffer: x1 / x2 / y + 偏移"]
    D --> E
    E --> F["InitBuffer: VECIN x1, VECIN x2, VECOUT, tmp0~tmp4 float32, atanTmpBuf uint8"]
    F --> G["循环 tile: processDataNum = 末tile ? tailDataNum : tileDataNum"]
    G --> H["CopyIn: DataCopy GM 到 VECIN x1, x2"]
    H --> I{"T == half 或 bfloat16_t?"}
    I -- 是 --> J["Step1: tmp0 = Cast(x1Local→float32)=yF；tmp1 = Cast(x2Local→float32)=xF"]
    I -- 否 --> K["Step1: tmp0 = Adds(ReinterpretCast(yLocal),0)=yF；tmp1 = Adds(ReinterpretCast(xLocal),0)=xF"]
    J --> L
    K --> L["Step2: tmp2=Mins(tmp1,0)=min(xF,0)；tmp2=Abs(tmp2)=|min(xF,0)|；tmp3=tmp2+ε；tmp2=tmp2/tmp3=ind_xlt0∈{0,1}"]
    L --> M["Step3: tmp3=Abs(tmp0)=|yF|；tmp3=tmp3+ε；tmp3=tmp0/tmp3=sign_y∈(-1,+1]"]
    M --> N["Step4: tmp0=tmp0/tmp1=yF/xF；tmp0=Abs(tmp0)=|yF/xF|；tmp4=Atan(tmp0)=Atan(|yF/xF|)∈[0,π/2]"]
    N --> O["Step5: tmp1=Abs(tmp1)=|xF|；tmp0=tmp1+ε；tmp1=tmp1/tmp0=blend_xne0∈[0,1]"]
    O --> P["Step6a: tmp0=tmp2×(-2)=-2×ind_xlt0；tmp0=tmp0+1=sign_x_soft∈{+1,-1}"]
    P --> Q["Step6b: tmp2=tmp4-π/2=base_atan-π/2；tmp2=tmp1×tmp2=blend×(base_atan-π/2)"]
    Q --> R["Step6c: tmp0=tmp0×tmp2=sign_x_soft×blend×(base_atan-π/2)；tmp0=tmp0+π/2=unsigned_out"]
    R --> S["Step7: tmp0=tmp3×tmp0=sign_y×unsigned_out=out"]
    S --> T{"T == half 或 bfloat16_t?"}
    T -- 是 --> U["Step8: outLocal = Cast(tmp0→T)"]
    T -- 否 --> V["Step8: outLocal = Adds(ReinterpretCast(outLocal),tmp0,0)"]
    U --> W["CopyOut: DataCopy VECOUT 到 GM"]
    V --> W
    W -- 还有 tile --> G
    W -- 所有 tile 完成 --> X([输出 y])
```

## **支持硬件**

| **支持的芯片版本**        | **涉及勾选** |
| ------------------------- | ------------ |
| 香橙派OrangePi AIpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           | √            |

## **算子约束限制**

* 当前Ascend C版本不支持广播（x1 与 x2 必须具有相同 shape），这与 TBE 版本支持广播存在差异。
* x1 与 x2 的 dtype 须保持一致（float16、float32 或 bfloat16）。

# **特性交叉分析可维可测分析**

## **精度标准/性能标准**

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| ------------ | ------------------------ | ------------ |
| 精度标准     | 不低于TBE版本            | 历史TBE对标  |
| 性能标准     | 不低于TBE版本            | 历史TBE对标  |

## **兼容性分析**

新算子Ascend C化，不涉及对外接口的不兼容性分析。

## **关联的Issue**

暂无

## **测试**

不涉及

## **文档更新**

无

## **类型标签**

* [ ] Bug修复
* [ ] 新特性
* [ ] 性能优化
* [ ] 文档更新
* [x] 其他，请描述：社区任务算子设计文档
