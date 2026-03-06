# PadV2 算子设计方案变更总结

## 变更概览

**变更时间**: 2026-03-06  
**变更类型**: 方案重新设计（从独立实现改为复用实现）  
**变更版本**: v1.0 → v2.0

---

## 变更原因

用户要求参考 ops-math 中的 **pad 算子**实现方式，将 PadV2 设计为 **PadV3 的封装算子**，而不是独立实现。

---

## 方案对比

### 原方案（v1.0）：独立实现

**设计思路**：
- 参考 PadV3 的架构，独立实现 5 种 Kernel 模板
- 独立实现完整的 Tiling 策略
- 需要编写大量重复代码

**代码量估算**：
- Kernel 实现：~2000 行
- Tiling 实现：~1500 行
- **总计**：~3500 行

**开发周期**：14 天

---

### 新方案（v2.0）：复用 PadV3 实现

**设计思路**：
- 参考 pad 算子的封装模式
- PadV2 作为 PadV3 的轻量级封装算子
- 直接调用 PadV3 的 Tiling 和 Kernel 函数

**代码量**：
- Kernel 实现：~110 行（直接调用 PadV3）
- Tiling 实现：~25 行（直接使用 PadACTiling）
- 算子定义：~65 行
- **总计**：~200 行

**开发周期**：4.5 天

---

## 核心实现

### 1. Tiling 实现（25 行代码）

```cpp
// op_host/arch35/padv2_tiling_arch35.cpp
#include "padv2_tiling_arch35.h"
#include "conversion/pad_v3/op_host/arch35/pad_v3_tiling_arch35.h"

namespace optiling {

static ge::graphStatus Tiling4PadV2(gert::TilingContext* context) {
    // 直接使用 PadV3 的 Tiling 类
    PadACTiling tilingObject(context);
    return tilingObject.DoTiling();
}

static ge::graphStatus TilingPrepare4PadV2(gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;  
}

IMPL_OP_OPTILING(PadV2).Tiling(Tiling4PadV2).TilingParse<PadV3CompileInfo>(TilingPrepare4PadV2);

}  // namespace optiling
```

**说明**：完全复用 PadV3 的 Tiling 逻辑，无需任何修改。

---

### 2. Kernel 实现（110 行代码）

```cpp
// op_kernel/padv2_apt.cpp
#include "../pad_v3/arch35/pad_constant.h"
#include "../pad_v3/arch35/pad_slice.h"

using namespace PadV3;

extern "C" __global__ __aicore__ void padv2(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values, GM_ADDR y, 
    GM_ADDR workspace, GM_ADDR tiling)
{
    SetSysWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(SliceFakeTilingData);
    
    // 直接调用 PadV3 的 Kernel 函数
    if (TILING_KEY_IS(CONSTANT_CUT_LAST_DIM_BRANCH)) {
        PadV3::LaunchKernelPadWithHugeWidth<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    } else if (TILING_KEY_IS(CONSTANT_SIMT_BRANCH)) {
        PadV3::LaunchKernelPadSimt<DTYPE_X>(
            x, paddings, y, tiling, constant_values);
    }
    // ... 其他分支同理
}
```

**说明**：
- 直接 include PadV3 的头文件
- 调用 `PadV3::LaunchKernelPadXxx` 函数
- 唯一差异：constant_values 作为必需参数传递

---

### 3. 参数映射

| PadV2 | PadV3 | 说明 |
|-------|-------|------|
| x | x | 直接传递 |
| paddings | paddings | 直接传递 |
| **constant_values（必需）** | **constant_values（可选）** | 直接传递 |
| y | y | 直接传递 |

**关键点**：
- PadV2 的 constant_values 是**必需输入**
- PadV3 的 constant_values 是**可选输入**（可以为 nullptr）
- PadV2 直接传递 constant_values，PadV3 会正确处理

---

## 参考实现

### pad 算子（ops-math/conversion/pad/）

**Kernel 实现**：`op_kernel/pad_apt.cpp`（106 行）
```cpp
#include "../pad_v3/arch35/pad_constant.h"
#include "../pad_v3/arch35/pad_slice.h"

using namespace PadV3;

extern "C" __global__ __aicore__ void pad(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 直接调用 PadV3 的函数
    if (TILING_KEY_IS(CONSTANT_CUT_LAST_DIM_BRANCH)) {
        PadV3::LaunchKernelPadWithHugeWidth<DTYPE_X>(x, paddings, y, tiling);
    }
    // ...
}
```

**Tiling 实现**：`op_host/arch35/pad_tiling_arch35.cpp`（35 行）
```cpp
#include "pad_tiling_arch35.h"
#include "conversion/pad_v3/op_host/arch35/pad_v3_tiling_arch35.h"

namespace optiling {

static ge::graphStatus Tiling4Pad(gert::TilingContext* context) {
    PadACTiling tilingObject(context);
    return tilingObject.DoTiling();
}

IMPL_OP_OPTILING(Pad).Tiling(Tiling4Pad).TilingParse<PadCompileInfo>(TilingPrepare4Pad);

}
```

**说明**：pad 算子完全复用 PadV3，PadV2 采用相同模式。

---

## 优势分析

| 维度 | 原方案 | 新方案 | 提升 |
|-----|-------|-------|------|
| **代码量** | ~3500 行 | ~200 行 | **减少 94%** |
| **开发周期** | 14 天 | 4.5 天 | **节省 68%** |
| **维护成本** | 高（独立维护） | 低（复用维护） | **大幅降低** |
| **稳定性** | 需要充分测试 | 继承 PadV3 稳定性 | **更高** |
| **性能** | 需要优化 | 继承 PadV3 性能 | **有保障** |
| **风险** | 中等 | 低 | **显著降低** |

---

## 风险评估

| 风险项 | 影响 | 概率 | 缓解措施 |
|-------|------|------|---------|
| PadV3 接口变更 | 高 | **低** | 使用稳定 API，定期同步 |
| constant_values 传递错误 | 中 | **低** | UT 重点验证，对比测试 |
| 性能差异 | 低 | **极低** | 性能测试验证，确保一致 |
| Tiling 策略不匹配 | 低 | **极低** | 直接复用，无风险 |

**总体风险**：**低**

---

## 实施计划

### 开发阶段（4.5 天）

| 阶段 | 任务 | 工时 | 交付物 |
|-----|------|------|--------|
| Phase 1 | 算子定义 + Tiling | 0.5 天 | padv2_def.cpp + padv2_tiling_arch35.cpp |
| Phase 2 | Kernel 实现 | 0.5 天 | padv2_apt.cpp |
| Phase 3 | UT 开发 | 1 天 | UT 测试用例 |
| Phase 4 | ST 开发 | 1 天 | ST 测试用例 |
| Phase 5 | 测试与调试 | 1 天 | UT + ST 通过 |
| Phase 6 | 性能验证 | 0.5 天 | 性能达标 |

### 测试重点

1. **功能测试**：
   - 验证 constant_values 参数正确传递
   - 各种数据类型和 shape 组合
   - 边界条件（空 tensor、单元素、大 shape）

2. **性能测试**：
   - 验证性能与 PadV3 一致
   - 核利用率达标

3. **对比测试**：
   - 与 PyTorch PadV2 对比
   - 与 TensorFlow pad 对比

---

## 交付文档

1. **详细设计文档**：`docs/DESIGN_DOC.md`（已更新为 v2.0）
   - 完整的复用方案设计
   - 详细的实现代码示例
   - 与原方案的对比分析

2. **开发日志**：`DEV_LOG.md`（已更新）
   - 记录方案变更过程
   - 记录调研结果和决策依据

3. **测试设计**：`docs/TEST_DESIGN.md`（保持不变）
   - 测试用例仍然适用
   - 需增加 constant_values 专项测试

---

## 下一步行动

### 等待用户确认

**确认事项**：
1. ✅ 是否批准新的设计方案（复用 PadV3 实现）？
2. ✅ 是否同意调整开发周期（14 天 → 4.5 天）？
3. ✅ 是否对实施方案有任何疑问？

**确认后进入开发阶段**。

---

## 总结

通过参考 ops-math 中 pad 算子的成功实践，PadV2 采用复用 PadV3 的封装方案：

✅ **极简实现**：核心代码仅 ~200 行  
✅ **高复用性**：完全复用 PadV3 的成熟实现  
✅ **低风险**：继承 PadV3 的稳定性和性能  
✅ **快速交付**：开发周期从 14 天缩短至 4.5 天  
✅ **易维护**：代码量少，逻辑清晰

**推荐方案**：新方案（v2.0）

---

**文档版本**: v1.0  
**创建日期**: 2026-03-06  
**作者**: CANNBot
