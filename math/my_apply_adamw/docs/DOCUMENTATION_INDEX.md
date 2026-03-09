# MyApplyAdamw 算子文档索引

## 文档结构

本文档整理了 MyApplyAdamw 算子的完整开发文档，包括需求、设计、开发、测试和问题解决经验。

---

## 一、核心文档

### 1.1 需求与设计文档

| 文档名称 | 文件路径 | 说明 | 状态 |
|---------|---------|------|------|
| **需求分析文档** | [MyApplyAdamw_REQUIREMENT_ANALYSIS.md](./MyApplyAdamw_REQUIREMENT_ANALYSIS.md) | 算子功能需求、数学公式、数据类型支持、精度要求 | ✅ 完成 |
| **详细设计文档** | [MyApplyAdamw_DETAILED_DESIGN.md](./MyApplyAdamw_DETAILED_DESIGN.md) | 架构设计、实现方案、Tiling策略、API映射 | ✅ 完成 |
| **测试设计文档** | [MyApplyAdamw_TEST_DESIGN.md](./MyApplyAdamw_TEST_DESIGN.md) | 测试场景、用例规划、精度标准 | ✅ 完成 |
| **测试设计摘要** | [MyApplyAdamw_TEST_DESIGN_SUMMARY.md](./MyApplyAdamw_TEST_DESIGN_SUMMARY.md) | 测试设计要点总结 | ✅ 完成 |
| **测试设计检查表** | [MyApplyAdamw_TEST_DESIGN_CHECKLIST.md](./MyApplyAdamw_TEST_DESIGN_CHECKLIST.md) | 测试设计完整性检查 | ✅ 完成 |

### 1.2 开发过程文档

| 文档名称 | 文件路径 | 说明 | 状态 |
|---------|---------|------|------|
| **开发日志** | [MyApplyAdamw_DEVELOPMENT_LOG.md](./MyApplyAdamw_DEVELOPMENT_LOG.md) | 完整的开发历程、问题记录、解决方案 | ✅ 完成 |
| **Phase 1 开发总结** | [PHASE1_SUMMARY.md](./PHASE1_SUMMARY.md) | Phase 1 阶段开发总结 | ✅ 完成 |
| **Phase 1 汇合验证报告** | [PHASE1_INTEGRATION_REPORT.md](./PHASE1_INTEGRATION_REPORT.md) | Phase 1 验证报告 | ✅ 完成 |

### 1.3 测试报告

| 文档名称 | 文件路径 | 说明 | 状态 |
|---------|---------|------|------|
| **复验报告** | [RETEST_REPORT_20260305.md](./RETEST_REPORT_20260305.md) | 2026-03-05 全量测试复验报告 | ✅ 完成 |
| **ACLNN 测试报告** | [ACLNN_TEST_REPORT.md](./ACLNN_TEST_REPORT.md) | ST测试精度验证报告 | ✅ 完成 |
| **Ascend950 清理测试报告** | [ASCEND950_CLEANUP_TEST_REPORT.md](./ASCEND950_CLEANUP_TEST_REPORT.md) | Ascend950 平台测试报告 | ✅ 完成 |
| **性能分析报告** | [performance_analysis_report.md](./performance_analysis_report.md) | 小规模性能分析和优化建议 | ✅ 完成 |
| **多规模性能对比报告** | [multiscale_performance_report.md](./multiscale_performance_report.md) | 小/中/大规模性能对比分析 | ✅ 完成 |

### 1.4 快速入门

| 文档名称 | 文件路径 | 说明 | 状态 |
|---------|---------|------|------|
| **测试快速入门** | [TEST_QUICKSTART.md](./TEST_QUICKSTART.md) | 测试执行快速指南 | ✅ 完成 |

---

## 二、问题解决经验记录

本文档记录了 MyApplyAdamw 算子开发过程中遇到的关键问题及解决方案，为后续算子开发提供参考。

### 2.1 编译链接问题

#### 问题 1：TilingKey 位宽不足

**问题描述**：
```
Bit width:1 in ASCENDC_TPL_UINT_DECL schMode is not enough to represent all values: [0, 1, 2]
```

**问题原因**：
- TilingKey 使用 1 bit 位宽，只能表示 2 个值（0, 1）
- 需要支持 3 种数据类型（FP32, FP16, BF16），至少需要 2 bits

**解决方案**：
```cpp
// 修改前（错误）
ASCENDC_TPL_UINT_DECL(TILE_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1)

// 修改后（正确）
ASCENDC_TPL_UINT_DECL(TILE_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2)
```

**经验总结**：
- TilingKey 位宽计算：2^bitWidth >= 值的数量
- 支持N种数据类型，至少需要 ceil(log2(N)) bits

**相关文件**：
- `op_kernel/my_apply_adamw_tiling_key.h`

**解决时间**：2026-03-03 22:28

---

#### 问题 2：BUFFER_NUM 配置不足

**问题描述**：
- 算子执行失败，错误码 507035
- 运行时内存访问异常

**问题原因**：
- AdamW 算子需要大量临时 buffer
- FP32 模式需要 24 个 buffer（4输入×2 + 3输出×2 + 10临时）
- FP16/BF16 模式需要 28 个 buffer（额外 4 个 FP32 buffer）
- 原 Tiling 配置中 BUFFER_NUM 过小（仅 18 个）

**解决方案**：
```cpp
// 修改 my_apply_adamw_tiling.cpp
int64_t bufferCount = (dtype == ge::DT_FLOAT) ? 24 : 28;
int64_t overheadBytes = 32 * 1024;  // 预留 32KB
int64_t availableUbSize = ubSize - overheadBytes;
int64_t tileLength = availableUbSize / (bufferCount * typeSize);
```

**经验总结**：
- 计算 buffer 数量时要考虑：
  - Double Buffer（depth=2）会导致 buffer 数量翻倍
  - 混合精度需要额外的 FP32 buffer
  - 中间计算需要临时 buffer
- UB 空间分配公式：
  ```
  tileLength = (UB_Size - overhead) / (bufferCount * typeSize * fp32Multiplier)
  ```

**相关文件**：
- `op_host/my_apply_adamw_tiling.cpp`

**解决时间**：2026-03-03 22:28

---

### 2.2 架构完整性问题

#### 问题 3：op_api 层缺失（关键）

**问题描述**：
- `op_api/` 目录为空
- UT 测试找不到 `aclnn_my_apply_adamw.h` 头文件
- 算子功能不完整，无法通过标准 ACLNN 接口调用

**问题原因**：
- Phase 1.5 开发时从 add_example 复制代码，未实现 op_api 层
- 仅实现了 op_kernel 和 op_host 层
- examples 测试通过，但可能使用了 TBE 实现而非 AscendC 实现

**解决方案**：

**步骤 1：创建 ACLNN 接口头文件**
```cpp
// op_api/aclnn_my_apply_adamw.h
aclnnStatus aclnnMyApplyAdamwGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* exp_avg,
    const aclTensor* exp_avg_sq,
    const aclScalar* learning_rate,
    const aclScalar* beta1,
    const aclScalar* beta2,
    const aclScalar* epsilon,
    const aclScalar* weight_decay,
    const aclScalar* step,
    aclTensor* var_out,
    aclTensor* exp_avg_out,
    aclTensor* exp_avg_sq_out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnMyApplyAdamw(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

**步骤 2：创建 l0op 内部接口**
```cpp
// op_api/my_apply_adamw_l0op.h
namespace l0op {
aclnnStatus MyApplyAdamw(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* exp_avg,
    const aclTensor* exp_avg_sq,
    float lr, float beta1, float beta2, float eps, float wd, int64_t step,
    aclTensor* var_out,
    aclTensor* exp_avg_out,
    aclTensor* exp_avg_sq_out,
    aclOpExecutor* executor);
}
```

**步骤 3：实现 ACLNN 接口**
```cpp
// op_api/aclnn_my_apply_adamw.cpp
// 1. 参数校验
// 2. Contiguous 处理
// 3. 调用 l0op
// 4. ViewCopy 结果回写
```

**经验总结**：
- **算子开发必须包含完整的三层结构**：
  1. `op_kernel/`：Kernel 计算实现
  2. `op_host/`：Host 侧 Tiling 和 Shape 推导
  3. `op_api/`：ACLNN C 接口（必需）
- **验证完整性检查清单**：
  - [ ] op_kernel 代码是否存在
  - [ ] op_host 代码是否存在
  - [ ] op_api 代码是否存在
  - [ ] op_api UT 测试是否能找到测试用例
  - [ ] examples 测试是否真的调用了 AscendC 实现

**相关文件**：
- `op_api/aclnn_my_apply_adamw.h`
- `op_api/aclnn_my_apply_adamw.cpp`
- `op_api/my_apply_adamw_l0op.h`
- `op_api/my_apply_adamw_l0op.cpp`

**解决时间**：2026-03-04 14:27

**影响等级**：高（算子功能缺失）

---

### 2.3 精度问题

#### 问题 4：精度不达标（偏差修正缺失）

**问题描述**：
- var 输出的最大相对误差为 1.496e-04，超过阈值 1e-05（超出 14.96 倍）
- exp_avg 和 exp_avg_sq 误差为 0（正常）

**问题原因**：
- Kernel 代码中缺少对 `exp_avg` 的偏差修正（bias correction）
- 直接使用 `exp_avg` 而非 `exp_avg_hat = exp_avg / bias_correction1`

**公式对比**：

| 公式组件 | CPU Golden | Kernel（修复前） |
|---------|-----------|-----------------|
| step_size | lr / bias_correction1 | lr |
| exp_avg_hat | exp_avg / bias_correction1 | exp_avg（未修正）|
| exp_avg_sq_hat | exp_avg_sq / bias_correction2 | exp_avg_sq / bias_correction2 |

**解决方案**：

**步骤 1：修改 TilingData 结构**
```cpp
// op_kernel/my_apply_adamw_tiling_data.h
struct MyApplyAdamwTilingData {
    // ... 其他字段 ...
    float stepSize = 0.0f;             // lr / (1 - beta1^step)
    float invBiasCorrection1 = 0.0f;   // 1 / (1 - beta1^step)  <- 新增
    float invBiasCorrection2 = 0.0f;   // 1 / (1 - beta2^step)
};
```

**步骤 2：修改 Tiling 代码**
```cpp
// op_host/my_apply_adamw_tiling.cpp
float biasCorrection1 = 1.0f - std::pow(beta1, step);
float biasCorrection2 = 1.0f - std::pow(beta2, step);
tiling->stepSize = lr / biasCorrection1;
tiling->invBiasCorrection1 = 1.0f / biasCorrection1;  // 新增
tiling->invBiasCorrection2 = 1.0f / biasCorrection2;
```

**步骤 3：修改 Kernel 代码**
```cpp
// op_kernel/my_apply_adamw.h (FP32 模式)
// 修复前
Div(tmp6, expAvgOutLocal, tmp5, currentNum);  // 未修正 exp_avg

// 修复后
Muls(tmp8, expAvgOutLocal, invBiasCorrection1_, currentNum);  // exp_avg_hat
Muls(tmp10, expAvgSqOutLocal, invBiasCorrection2_, currentNum);  // exp_avg_sq_hat
Div(tmp6, tmp8, tmp5, currentNum);  // 使用 exp_avg_hat
```

**验证结果**：

| 输出张量 | 修复前误差 | 修复后误差 | 阈值 | 状态 |
|---------|-----------|-----------|------|------|
| var | 1.496e-04 | 0.0 | 1e-05 | ✅ PASS |
| exp_avg | 0.0 | 0.0 | 1e-05 | ✅ PASS |
| exp_avg_sq | 0.0 | 0.0 | 1e-05 | ✅ PASS |

**经验总结**：
- **精度问题的调试方法**：
  1. 对标 CPU Golden 实现，逐公式对比
  2. 检查所有数学公式是否完整实现
  3. 特别注意偏差修正、边界条件、数值稳定性
- **AdamW 算子的两个偏差修正**：
  - `exp_avg_hat = exp_avg / (1 - beta1^step)`
  - `exp_avg_sq_hat = exp_avg_sq / (1 - beta2^step)`
- **Host 侧预计算优化**：
  - 在 Host 侧计算 `invBiasCorrection1` 和 `invBiasCorrection2`
  - 避免 Device 侧的 pow 函数调用
  - 提高性能和精度

**相关文件**：
- `op_kernel/my_apply_adamw_tiling_data.h`
- `op_host/my_apply_adamw_tiling.cpp`
- `op_kernel/my_apply_adamw.h`

**解决时间**：2026-03-04 17:32

**影响等级**：高（精度不达标）

---

### 2.4 测试环境问题

#### 问题 5：Kernel UT 编译失败（环境问题）

**问题描述**：
```
/usr/bin/ld: cannot find -lpem_davinci
collect2: error: ld returned 1 exit status
```

**问题原因**：
- CANN 9.0.0 安装包未包含 Ascend910B1 的 CPU 仿真器
- Simulator 目录仅支持 KirinX90 和 Kirin9030 架构
- 环境变量 `LD_LIBRARY_PATH` 包含不存在的路径：
  ```
  /home/developer/Ascend/cann-9.0.0/tools/simulator/Ascend910B1/lib
  ```

**影响范围**：
- 无法在 CPU 模式下执行 Kernel UT 测试
- 影响 Ascend910B 架构的所有算子

**临时解决方案**：
- 使用 ST 测试（真实 NPU）替代 Kernel UT 验证
- ST 测试已通过，验证了算子正确性

**长期解决方案**：
- 安装完整 CANN 包（含 Ascend910B1 仿真器）
- 或等待 CANN 更新支持

**经验总结**：
- **环境问题定位方法**：
  1. 检查库文件是否存在：`find $ASCEND_HOME -name "libpem_davinci*"`
  2. 检查环境变量：`echo $LD_LIBRARY_PATH`
  3. 查看 CANN 安装包说明，确认支持的架构
- **替代验证策略**：
  - Kernel UT 不可用 → 使用 ST 测试（真实 NPU）
  - Mock 模式 → CPU 模拟 NPU
  - 真实模式 → NPU 实际执行

**相关文件**：
- 环境配置文档

**发现时间**：2026-03-04 00:03

**影响等级**：中（仅影响 UT 测试，不影响算子功能）

---

### 2.5 参数类型问题

#### 问题 6：ACLNN 接口参数类型错误

**问题描述**：
```cpp
cannot convert 'aclScalar*' to 'double' in argument passing
```

**问题原因**：
- ACLNN C 接口应使用 `aclScalar*` 而非原始类型 `double`
- 标量参数必须通过 `aclScalar` 对象传递

**错误示例**：
```cpp
// 错误
aclnnStatus aclnnMyApplyAdamwGetWorkspaceSize(
    const aclTensor* var,
    ...
    double learning_rate,  // 错误：应该使用 aclScalar*
    ...
);
```

**正确示例**：
```cpp
// 正确
aclnnStatus aclnnMyApplyAdamwGetWorkspaceSize(
    const aclTensor* var,
    ...
    const aclScalar* learning_rate,  // 正确
    ...
);
```

**使用方法**：
```cpp
// 获取标量值
double lr = learning_rate->ToDouble();
int64_t s = step->ToInt64();
```

**经验总结**：
- ACLNN C 接口的标量参数必须使用 `aclScalar*`
- 通过 `ToDouble()`, `ToInt64()`, `ToFloat()` 等方法获取值
- 参考 `asc-devkit/docs/api/context/` 中的 API 文档

**相关文件**：
- `op_api/aclnn_my_apply_adamw.h`
- `op_api/aclnn_my_apply_adamw.cpp`

**解决时间**：2026-03-04 14:18

---

## 三、开发经验总结

### 3.1 问题定位方法论

#### 1. 编译错误
- **定位步骤**：
  1. 查看编译日志末尾的 ERROR 信息
  2. 定位到具体文件和行号
  3. 分析错误原因（语法、类型、链接）
- **常用命令**：
  ```bash
  # 仅编译，不链接
  bash build.sh --ops=my_apply_adamw --noexec
  
  # 查看详细编译日志
  bash build.sh --ops=my_apply_adamw -v
  ```

#### 2. 运行时错误
- **定位步骤**：
  1. 查看错误码（如 507035）
  2. 查看堆栈信息
  3. 检查内存访问、参数有效性
- **调试方法**：
  - 使用 printf 调试
  - 使用 Mock 模式验证逻辑
  - 对比 CPU Golden 实现

#### 3. 精度问题
- **定位步骤**：
  1. 对标 PyTorch 参考实现
  2. 逐公式对比，检查是否有遗漏
  3. 检查数值稳定性（epsilon、溢出保护）
- **验证方法**：
  - 逐元素比较
  - 统计误差（均值、方差、最大值）
  - 边界条件测试

### 3.2 预防措施

#### 1. 开发前检查
- [ ] 查阅官方 API 文档，了解 API 用法
- [ ] 参考类似算子的实现
- [ ] 理解算子数学公式和实现逻辑

#### 2. 开发中检查
- [ ] TilingKey 位宽是否足够
- [ ] BUFFER_NUM 是否合理
- [ ] 是否实现了完整的三层结构（kernel, host, api）
- [ ] 数学公式是否完整实现

#### 3. 测试验证
- [ ] UT 测试：验证基础功能
- [ ] ST 测试：验证精度和性能
- [ ] Examples 测试：验证端到端调用

### 3.3 最佳实践

#### 1. 架构完整性
- 必须实现三层结构：op_kernel, op_host, op_api
- op_api 是算子的对外接口，不可缺少
- 每层都有对应的 UT 测试

#### 2. 内存管理
- 计算 buffer 数量时要考虑 Double Buffer
- 合理分配 UB 空间，预留 overhead
- 混合精度需要额外的 FP32 buffer

#### 3. 性能优化
- Host 侧预计算标量（如偏差修正系数）
- 使用 Double Buffer 流水线并行
- 向量化计算，避免标量循环

#### 4. 精度保证
- FP16/BF16 转 FP32 计算
- 累加操作在 FP32 上进行
- 添加数值稳定性保护（epsilon）

---

## 四、关键文件清单

### 4.1 算子代码

| 文件类型 | 文件路径 | 说明 |
|---------|---------|------|
| Kernel 入口 | `op_kernel/my_apply_adamw.cpp` | Kernel 函数入口 |
| Kernel 实现 | `op_kernel/my_apply_adamw.h` | AdamW 计算逻辑 |
| Tiling 数据 | `op_kernel/my_apply_adamw_tiling_data.h` | Tiling 参数结构体 |
| Tiling Key | `op_kernel/my_apply_adamw_tiling_key.h` | 模板参数定义 |
| Tiling 实现 | `op_host/my_apply_adamw_tiling.cpp` | Tiling 参数计算 |
| InferShape | `op_host/my_apply_adamw_infershape.cpp` | Shape 推导 |
| 算子定义 | `op_host/my_apply_adamw_def.cpp` | 算子原型定义 |
| ACLNN 头文件 | `op_api/aclnn_my_apply_adamw.h` | ACLNN C 接口声明 |
| ACLNN 实现 | `op_api/aclnn_my_apply_adamw.cpp` | ACLNN C 接口实现 |
| l0op 头文件 | `op_api/my_apply_adamw_l0op.h` | l0op 内部接口 |
| l0op 实现 | `op_api/my_apply_adamw_l0op.cpp` | l0op 实现 |

### 4.2 测试代码

| 测试类型 | 文件路径 | 说明 |
|---------|---------|------|
| op_api UT | `tests/ut/op_api/test_aclnn_my_apply_adamw.cpp` | ACLNN 接口测试 |
| op_host UT | `tests/ut/op_host/test_my_apply_adamw_*.cpp` | Host 侧测试 |
| op_kernel UT | `tests/ut/op_kernel/test_my_apply_adamw.cpp` | Kernel 测试 |
| ST 测试 | `tests/st/aclnn/test_aclnn_my_apply_adamw.cpp` | 系统测试 |
| Examples | `examples/test_aclnn_my_apply_adamw.cpp` | 调用示例 |

---

## 五、开发时间线

```
2026-03-03 16:05  开发准备
2026-03-03 16:10  需求分析
2026-03-03 16:35  测试设计
2026-03-03 17:12  初始化算子目录
2026-03-03 20:00  Phase 1: 基础框架（add_example）
2026-03-03 22:00  Phase 1.5: AdamW 实现
2026-03-03 22:28  解决 TilingKey 和 BUFFER_NUM 问题
2026-03-04 00:03  Phase 1 汇合验证
2026-03-04 12:25  发现 op_api 层缺失 ⚠️
2026-03-04 14:27  op_api 层开发完成 ✅
2026-03-04 14:26  op_api UT 测试通过 ✅
2026-03-04 16:45  Phase 2: 发现精度问题 ⚠️
2026-03-04 17:32  精度问题修复完成 ✅
2026-03-05 14:25  全量测试复验通过 ✅
2026-03-06        性能优化和文档整理
```

---

## 六、文档维护

### 6.1 文档更新记录

| 日期 | 更新内容 | 更新人 |
|-----|---------|-------|
| 2026-03-03 | 创建初始文档 | CANNBot |
| 2026-03-04 | 添加 op_api 开发记录 | CANNBot |
| 2026-03-04 | 添加精度问题修复记录 | CANNBot |
| 2026-03-05 | 添加复验报告 | CANNBot |
| 2026-03-06 | 整理文档索引和问题解决经验 | CANNBot |

### 6.2 文档使用建议

1. **新算子开发者**：
   - 先阅读需求分析和详细设计文档
   - 参考问题解决经验，避免踩坑
   - 遵循开发流程和最佳实践

2. **问题调试**：
   - 查看问题解决经验章节，寻找类似问题
   - 参考问题定位方法论
   - 查看开发日志了解详细过程

3. **测试验证**：
   - 参考测试快速入门执行测试
   - 查看测试报告了解预期结果
   - 注意环境问题和替代方案

---

**文档版本**：v1.0  
**创建时间**：2026-03-06  
**最后更新**：2026-03-06  
**维护者**：CANNBot