# my_apply_adam_w 算子开发日志

## 开发概述
- 算子名称: my_apply_adam_w (AdamW 优化器)
- 目标平台: Ascend 910B (arch32)
- 开发阶段: 开发阶段（kernel 编译中）

---

## 开发历史

### 2026-03-06 (继续)

#### 问题 6: GM 地址读取
- **错误**: `reinterpret_cast from '__gm__ uint8_t *' to 'float *' is not allowed`
- **修复**: 使用 `GlobalTensor.GetValue()` API 读取标量值

#### 问题 7: tiling key 模板问题（当前未解决）
- **错误**: `my_apply_adam_w_0_tilingkey does not name a template`
- **状态**: 尝试了多种修复方案但仍有问题
- **原因**: CANN build 系统生成的代码尝试调用 tiling key 函数，但 tiling_key.h 已被删除

#### 已修复的文件
1. ✅ `my_apply_adam_w_def.cpp` - 只支持 FP32
2. ✅ `my_apply_adam_w_tiling.cpp` - 简化 tiling
3. ✅ `my_apply_adam_w_apt.cpp` - 使用 GlobalTensor.GetValue 读取 tiling
4. ✅ `my_apply_adam_w.h` - 修复 API 使用
5. ✅ `aclnn_my_apply_adam_w.cpp` - opapi 实现

### 当前编译状态

| 组件 | 状态 |
|------|------|
| ophost | ✅ 成功 |
| opapi | ✅ 成功 |
| kernel | ❌ 失败 (tiling key 模板问题) |
- **错误**: `Element num of DataType and Format is not aligned`
- **修复**: 修改 `my_apply_adam_w_def.cpp`，将 DataType 和 Format 数量对齐（每个参数3个：float/fp16/bf16）

#### 问题 2: Tiling 输入索引错误
- **错误**: tiling 代码引用了不存在的 `step` 和 `max_grad_norm` 参数
- **修复**: 修正索引（lr=4, beta1=5, beta2=6, eps=7, weight_decay=8, beta1_power=9, beta2_power=10）

#### 问题 3: Include 路径错误
- **错误**: `#include "ascendc/ascend_c.h"` 在 CANN 9.0.0 中不存在
- **修复**: 改为 `#include "kernel_operator.h"`

#### 问题 4: opapi 代码错误
- **错误**: `MakeOpExecutor` 不存在，`ACLNN_ERR_EXEC` 未声明
- **修复**: 参考 `aclnn_addcmul.cpp` 重写，使用 `CREATE_EXECUTOR()` 宏

#### 问题 5: Kernel API 兼容性问题（进行中）
- **问题**: 传统 Ascend C API 与 CANN 9.0.0 不兼容
- **错误列表**:
  - `reinterpret_cast` from `__gm__ uint8_t *` not allowed
  - `TQue.at()` → 需使用 `EnQue/DeQue`
  - `TPipe.GetL1Buffer()` → 需使用 `TBuf<>`
  - `Square`, `Divs`, `Subs` API 不存在
  - GlobalTensor 使用方式错误

- **修复进度**:
  - ✅ 修复了 TilingData 重复定义
  - ✅ 修复了 TQue/TBuf API 使用方式
  - ✅ 修复了标量读取方式（使用 GlobalTensor.GetValue）
  - ✅ 修复了变量名冲突（添加 this-> 前缀）
  - ⚠️ 修复了部分 API（Square→Muls, Divs→Div, Subs→Sub）
  - ⚠️ 简化只支持 FP32
  - ❌ tiling key 模板问题仍存在

---

## 当前编译状态

| 组件 | 状态 |
|------|------|
| ophost | ✅ 成功 |
| opapi | ✅ 成功 |
| kernel | ❌ 编译中 |

---

## 修复记录

### 已完成的修复
1. `my_apply_adam_w_def.cpp` - DataType/Format 对齐
2. `my_apply_adam_w_tiling.cpp` - 输入索引修正
3. `my_apply_adam_w.cpp/h` - include 路径
4. `aclnn_my_apply_adam_w.cpp` - opapi 实现重写
5. `my_apply_adam_w.h` - TQue/TBuf/GlobalTensor API 修复

### 待修复
1. tiling key 模板问题
2. GlobalTensor 结构体模板问题
3. half 精度操作问题

---

## 下一步计划
1. 继续修复 kernel 编译错误
2. 完成 UT 测试用例验证
3. 完成 ST 测试用例验证
