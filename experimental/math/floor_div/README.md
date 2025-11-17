### FloorDiv (AscendC / AiCore) —— 完整实现说明

本目录为 **FloorDiv** 的 NPU（AiCore, AscendC）实现，接口与工程中 `angle_v2` / `add_lora` 等算子保持一致。
已提供：**AscendC 内核**、**Host 侧 Tiling**、**opc 二进制配置**、**AICPU 兜底**。

---

#### 1. 功能与语义

* **算子名**：`FloorDiv`（逐元素除法并向下取整）。
* **输入/输出**：`out = floor(x / y)`；默认 **等形状**（no-broadcast）在 AiCore 上直接计算；若存在广播，由 Host 侧接口判定并可回落 AICPU（或后续扩展 kernel 增加广播索引）。
* **整数语义**：数学 floor 除法：先趋零截断 `q = x / y`，余数 `r = x - q*y`，若 `r != 0` 且 `sign(r) != sign(y)` 则 `q--`。
* **浮点语义**：`out = floor(x / y)`。

**支持数据类型**

* 浮点：`float16`、`float32`、`bf16`
* 整数：`int32`、`int16`、`int8`、`uint8`

> 可扩展到 `int64/double`：按相同模式补 dtypeKey、模板与 `binary.json` 条目。

---

#### 2. 启用 AiCore 路径

* 在 `math/floor_div/op_host/op_api/floordiv.cpp` 中确保：

  * `IsAiCoreSupport(...)` 对以下 dtype 返回 `true`：`float16/float32/bf16/int32/int16/int8/uint8`；
  * 如需稳妥处理广播，**仅等形状走 AiCore**，其它回落 AICPU；
* 满足条件时自动通过 `ADD_TO_LAUNCHER_LIST_AICORE(FloorDiv, ...)` 启动 AscendC 内核，否则回落 AICPU。

---

#### 3. 实现与调优要点

* **扁平化 + 均匀分核**：`lenPerCore = ceil(totalLength/coreNum)`，尾部收敛。
* **UB tile**：默认 `TILE = 1024`；可按 910B UB 容量放大或加 ping-pong。
* **向量化**：当前使用标量循环保证语义可读与正确；后续可替换为向量指令以提升吞吐。
* **广播处理**：当前建议在 `IsAiCoreSupport` 阶段回落；如需 AiCore 支持广播，可扩展 tiling 传入 strides/shape，并在 kernel 做索引映射。
