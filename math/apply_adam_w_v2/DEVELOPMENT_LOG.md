# ApplyAdamWV2 开发日志

**当前工作流程**: ascendc-operator-project-manager

## 基本信息
| 项目 | 内容 |
|------|------|
| **算子名称** | ApplyAdamWV2 |
| **开发开始时间** | 2026-02-26 20:55 |
| **最后更新时间** | 2026-02-27 17:30 |
| **算子目录** | ops-math/math/apply_adam_w_v2 |
| **目标芯片** | ascend910b |
| **参考算子** | ops-nn/optim/apply_adam_w/ |
| **用户原始需求** | 帮我在ops-math下生成算子ApplyAdamWV2，支持ascend910b，参考ops-nn/optim/apply_adam_w/ |

## 当前开发状态
| 项目 | 状态 |
|------|------|
| **当前阶段** | 第二阶段-开发 |
| **当前子阶段** | Phase 1 ST测试用例开发完成 |
| **当前 Phase** | Phase 1 |
| **当前任务** | 运行ST测试验证功能 |

## 开发进度跟踪

### 四阶段进度
| 阶段 | 状态 | 开始时间 | 完成时间 | 备注 |
|------|------|----------|----------|------|
| 第一阶段：设计 | ✅ 已完成 | 2026-02-26 20:55 | 2026-02-26 21:08 | |
| ├─ 1.1 开发准备 | ✅ 已完成 | 2026-02-26 20:55 | 2026-02-26 20:56 | |
| ├─ 1.2 需求分析 | ✅ 已完成 | 2026-02-26 20:56 | 2026-02-26 21:00 | |
| ├─ 1.3 方案设计 | ✅ 已完成 | 2026-02-26 21:00 | 2026-02-26 21:05 | |
| └─ 1.4 测试设计 | ✅ 已完成 | 2026-02-26 21:05 | 2026-02-26 21:08 | |
| 第二阶段：开发 | 🔄 进行中 | 2026-02-26 21:08 | - | |
| ├─ 2.1 初始化 + Phase规划 | ✅ 已完成 | 2026-02-26 21:08 | 2026-02-26 21:10 | |
| └─ Phase 1/2/3（双轨道并行） | 🔄 进行中 | 2026-02-26 21:10 | - | |
| 第三阶段：验收 | ⬜ 未开始 | - | - | |
| 第四阶段：上库 | ⬜ 未开始 | - | - | |

### 第二阶段 Phase 进度
| Phase | 状态 | 开始时间 | 完成时间 | 轨道A：算子开发 | 轨道B：ST用例 | 汇合验证 |
|-------|------|----------|----------|---------------|-------------|---------|
| Phase 1：基础功能 | ✅ 已完成 | 2026-02-26 21:10 | 2026-02-27 17:30 | ✅ 编译成功 | ✅ ST用例开发完成 | ⬜ 待验证 |
| Phase 2：功能完善 | ⬜ 未开始 | - | - | ⬜ | ⬜ | ⬜ |
| Phase 3：性能优化 | ⬜ 未开始 | - | - | ⬜ | ⬜ | ⬜ |

## 已完成文件清单

### 设计文档
- `docs/ApplyAdamWV2_REQUIREMENT_ANALYSIS.md` - 需求分析文档
- `docs/ApplyAdamWV2_DETAILED_DESIGN.md` - 详细设计文档
- `docs/ApplyAdamWV2_TEST_DESIGN.md` - 测试设计文档

### 算子代码（最终版本 - arch32）
- `CMakeLists.txt` - 构建配置（TILING_DIR=arch32）
- `op_host/apply_adam_w_v2_def.cpp` - 算子定义
- `op_host/arch32/apply_adam_w_v2_tiling.cpp` - Tiling实现
- `op_host/arch32/apply_adam_w_v2_tiling.h` - Tiling头文件
- `op_kernel/apply_adam_w_v2.cpp` - Kernel入口（函数名: apply_adam_wv2）
- `op_kernel/arch32/apply_adam_w_v2_dag.h` - Kernel类定义（原生AscendC API）
- `op_kernel/arch32/apply_adam_w_v2_tiling_key.h` - TilingKey定义
- `op_api/aclnn_apply_adam_w_v2.cpp` - ACLNN实现
- `op_api/aclnn_apply_adam_w_v2.h` - ACLNN头文件
- `op_api/apply_adam_w_v2.cpp` - L0接口实现
- `op_api/apply_adam_w_v2.h` - L0接口头文件

### ST测试用例（Phase 1 L0级别）
- `tests/st/aclnnApplyAdamWV2/executor_aclnnApplyAdamWV2.py` - ST测试执行器
- `tests/st/aclnnApplyAdamWV2/all_aclnnApplyAdamWV2.json` - L0测试用例（8个用例）

## TilingKey 规划

| TilingKey | 数据类型 | AMSGrad | 说明 |
|-----------|----------|---------|------|
| 1 | FP16 | 否 | 基础 FP16 模式 |
| 2 | BF16 | 否 | 基础 BF16 模式 |
| 3 | FP32 | 否 | 基础 FP32 模式 |
| 11 | FP16 | 是 | AMSGrad FP16 模式 |
| 12 | BF16 | 是 | AMSGrad BF16 模式 |
| 13 | FP32 | 是 | AMSGrad FP32 模式 |

## 遇到的问题及解决方案

### 1. Kernel 函数名不匹配（已解决）
- **错误**：`kernel entry 'apply_adam_wv2' not implement in 'apply_adam_w_v2.cpp'`
- **原因**：编译系统期望单下划线 `apply_adam_wv2`
- **解决**：修改入口函数名为 `apply_adam_wv2`

### 2. atvoss 库不兼容（已解决）
- **错误**：`no member named 'Ands' in namespace 'AscendC'`
- **原因**：atvoss 高级库依赖的 API 在 CANN 9.0.0 中不存在
- **解决**：放弃 atvoss，使用原生 AscendC API（Add/Mul/Sub/Div/Sqrt/Cast/Muls/Adds）重写

### 3. TilingData 字段访问方式（已解决）
- **错误**：`no member named 'beta1Power' in 'ApplyAdamWV2TilingData'`
- **原因**：TILING_DATA_FIELD_DEF 宏生成的字段需要使用 `set_xxx()` 方法设置，使用 `.` 直接访问字段
- **解决**：
  - Host端：使用 `tilingData_->set_beta1Power(value)` 设置
  - Kernel端：使用 `tiling_data.totalLength` 直接访问（GET_TILING_DATA 宏返回结构体对象）

### 4. Mul/Div API 参数错误（已解决）
- **错误**：`no matching function for call to 'Mul'`
- **原因**：Mul/Div 只支持张量与张量运算
- **解决**：使用 Muls 处理张量与标量乘法

### 5. TilingData 结构体冲突（已解决）
- **错误**：`tiling struct [ApplyAdamWV2TilingData] is conflict`
- **原因**：Host端使用宏定义，Kernel端重复定义
- **解决**：删除 Kernel 端的 tiling_struct.h 文件，统一使用 Host 端宏定义

## 下一步计划

1. **运行 ST 测试** - 验证算子功能正确性
2. **UT 测试用例开发** - 验证 Host 端参数校验逻辑
3. **精度验证** - 与参考实现对比
4. **性能优化**（Phase 3）

---

## 开发记录

### 2026-02-27 17:30 - ST 测试用例开发完成

**当前阶段**：第二阶段-开发 / Phase 1 ST测试用例开发完成

**本次会话完成工作**：
1. ✅ 创建 ST 测试目录结构
   ```
   tests/st/aclnnApplyAdamWV2/
   ├── executor_aclnnApplyAdamWV2.py    # ST测试执行器
   └── all_aclnnApplyAdamWV2.json       # L0测试用例
   ```

2. ✅ 实现 ST 测试执行器
   - `ascend_method_torch_adamw_v2`：PyTorch golden 实现
   - `aclnn_apply_adam_w_v2`：ACLNN 接口适配
   - AdamW 优化器 golden 计算逻辑

3. ✅ 创建 L0 级别测试用例（8个）
   | ID | 数据类型 | Shape | amsgrad | maximize | 测试目的 |
   |----|----------|-------|---------|----------|----------|
   | 0 | FP32 | [1024] | false | false | 基础功能验证 |
   | 1 | FP16 | [1024] | false | false | FP16基础功能 |
   | 2 | BF16 | [1024] | false | false | BF16基础功能 |
   | 3 | FP32 | [1024] | true | false | AMSGrad模式 |
   | 4 | FP32 | [1024] | false | true | maximize模式 |
   | 5 | FP32 | [64, 64] | false | false | 多维Shape |
   | 6 | FP32 | [16, 16, 16] | false | false | 3维Shape |
   | 7 | FP32 | [512] | true | true | 全参数组合 |

**状态**：⏸️ 已暂停，等待运行测试验证

**下次继续**：
1. 运行 ST 测试验证功能
2. 修复可能存在的问题
3. 开发 UT 测试用例

### 2026-02-27 16:40 - Phase 1 编译成功

**当前阶段**：第二阶段-开发 / Phase 1 编译验证通过

**本次会话完成工作**：
1. ✅ 修复 TilingData 字段访问方式
   - Host端：使用 `set_xxx()` 方法设置字段
   - Kernel端：使用 `.` 直接访问字段（GET_TILING_DATA 返回结构体对象）
   
2. ✅ 修复 Kernel 函数名（apply_adam_wv2）

3. ✅ 修复 TilingData 结构体冲突
   - 删除 Kernel 端 `apply_adam_w_v2_tiling_struct.h`
   - 统一使用 Host 端宏定义的 TilingData

4. ✅ 编译成功
   ```
   Build binary success
   ```

**最终文件结构**：
```
apply_adam_w_v2/
├── CMakeLists.txt
├── op_host/
│   ├── apply_adam_w_v2_def.cpp
│   └── arch32/
│       ├── apply_adam_w_v2_tiling.cpp
│       └── apply_adam_w_v2_tiling.h
├── op_kernel/
│   ├── apply_adam_w_v2.cpp
│   └── arch32/
│       ├── apply_adam_w_v2_dag.h
│       └── apply_adam_w_v2_tiling_key.h
├── op_api/
│   ├── aclnn_apply_adam_w_v2.cpp
│   ├── aclnn_apply_adam_w_v2.h
│   ├── apply_adam_w_v2.cpp
│   └── apply_adam_w_v2.h
└── docs/
    ├── ApplyAdamWV2_REQUIREMENT_ANALYSIS.md
    ├── ApplyAdamWV2_DETAILED_DESIGN.md
    └── ApplyAdamWV2_TEST_DESIGN.md
```

**状态**：⏸️ 已暂停，等待下次继续

**下次继续**：
1. 开发 ST 测试用例
2. 验证算子功能正确性
3. 进行精度测试

---

### 2026-02-27 10:30 - 原生 AscendC API 重写（历史记录）

**完成的工作**：
1. 重写 Kernel 入口文件使用原生 AscendC API
2. 重写 Kernel 类实现 CopyIn/Compute/CopyOut
3. 重写 Tiling 实现文件
4. 更新 TilingKey 定义

---

### 2026-02-26 21:55 - 暂停开发（历史记录）

**完成的工作**：
1. 分析 atvoss 库兼容性问题
2. 确认参考算子 ops-nn/apply_adam_w 在 ascend910b 上不支持
3. 决定使用基础 AscendC API 重写 Kernel

---

### 2026-02-26 21:52 - 重大架构调整（历史记录）

**发现的问题**：
1. atvoss 库不兼容
2. 编译系统显示成功但算子未被编译

**解决方案**：
- 放弃 atvoss 高级库
- 使用原生 AscendC API 重写