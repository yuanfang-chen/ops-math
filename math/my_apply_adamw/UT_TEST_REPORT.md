# MyApplyAdamw UT 测试报告

## 测试概述

**算子名称**: my_apply_adamw  
**测试日期**: 2026-03-04  
**测试环境**: ops-math 算子仓  
**目标架构**: Ascend910B (arch32)  
**测试执行者**: CANNBot

---

## 一、测试方法

### 1.1 测试环境配置

- **工作目录**: `/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/`
- **CANN 版本**: 9.0.0
- **编译选项**: `-j8` (8线程编译)
- **目标芯片**: `ascend910b`

### 1.2 测试命令

根据 ops-math 的 build.sh 脚本，UT 测试分为两类：

**Kernel UT 测试**:
```bash
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math
bash build.sh -u --opkernel --ops=my_apply_adamw --soc=ascend910b
```

**Host UT 测试**:
```bash
cd /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math
bash build.sh -u --ophost --ops=my_apply_adamw --soc=ascend910b
```

### 1.3 测试文件路径

**Kernel UT 测试文件**:
- 测试代码: `math/my_apply_adamw/tests/ut/op_kernel/test_my_apply_adamw.cpp`
- Tiling 头文件: `math/my_apply_adamw/tests/ut/op_kernel/my_apply_adamw_tiling.h`
- 测试数据目录: `math/my_apply_adamw/tests/ut/op_kernel/my_apply_adamw_data/`

**Host UT 测试文件**:
- 未开发（无 `tests/ut/op_host/` 目录）

---

## 二、Kernel UT 测试过程和结果

### 2.1 编译过程

**编译阶段成功完成**，主要步骤包括：

1. **CMake 配置阶段**（成功）：
   - 检测 ascend950 组编译配置：通过
   - 设置编译单元为 ascend910b
   - 配置编译选项：`-O0 -g -Wall -Wextra -Wshadow -Wformat=2 -fno-common -fPIC`
   - 查找依赖库：gtest, tilingapi, metadef 等（全部找到）

2. **依赖编译**（成功）：
   ```
   [ 14%] Building CXX object common/CMakeFiles/common_math_obj.dir/src/op_host/tiling_util.cpp.o
   [ 28%] Built target math_op_kernel_ut_common_obj
   [ 71%] Built target opbase_util_objs
   [ 71%] Built target common_math_obj
   [ 71%] Built target opbase_tiling_objs
   ```

3. **Tiling 头文件生成**（成功）：
   ```
   [ 85%] Generating my_apply_adamw_tiling_data.h
   [WARNING] TBE(709273,python3): te.platform.cce_policy.OpImplPolicy is deprecated
   default_tiling_struct: MyApplyAdamwTilingData
   ```

4. **测试用例编译**（成功）：
   ```
   [ 85%] Built target my_apply_adamw_Ascend910B1_cases_obj
   [100%] Built target math_op_kernel_ut_ascend910B1_cases
   ```

### 2.2 链接阶段失败

**关键错误信息**：
```
[100%] Linking CXX executable math_op_kernel_ut_ascend910B1
/usr/bin/ld: cannot find -lpem_davinci
collect2: error: ld returned 1 exit status
make[3]: *** [tests/ut/op_kernel/CMakeFiles/math_op_kernel_ut_ascend910B1.dir/build.make:106: tests/ut/op_kernel/math_op_kernel_ut_ascend910B1] Error 1
```

**错误原因分析**：

1. **缺失库文件**: `libpem_davinci` 库是 Ascend C CPU 仿真器 的核心库，用于在没有 NPU 硬件时进行 Kernel UT 测试

2. **Simulator 目录缺失**: 
   - 期望路径：`/home/developer/Ascend/cann-9.0.0/tools/simulator/Ascend910B1/lib/`
   - 实际情况：simulator 目录仅包含 `KirinX90` 和 `Kirin9030`，缺少 `Ascend910B1`

3. **环境配置**: LD_LIBRARY_PATH 中包含 `/home/developer/Ascend/cann-9.0.0/tools/simulator/Ascend910B1/lib`，但该目录不存在

### 2.3 测试结果

- **总用例数**: 3（已开发但未执行）
  - test_fp32_basic
  - test_fp16_basic
  - test_bf16_basic
- **通过数**: 0
- **失败数**: N/A（编译链接失败，无法执行测试）
- **通过率**: N/A
- **失败原因**: **链接阶段失败 - 缺少 pem_davinci 仿真器库**

---

## 三、Host UT 测试过程和结果

### 3.1 编译过程

**编译完全成功**，主要步骤：

1. **CMake 配置**（成功）：
   - 设置 OP_HOST_UT=TRUE
   - 查找所有依赖库：dlog, securec, opbase, metadef 等

2. **编译阶段**（成功）：
   ```
   [ 11%] Built target common_math_obj
   [ 22%] Built target ophost_math_tiling_obj
   [ 44%] Built target math_op_infershape_ut_common_obj
   [ 44%] Built target math_op_tiling_ut_common_obj
   [ 88%] Built target math_op_tiling_ut_cases
   [100%] Built target math_op_infershape_ut_cases
   [100%] Linking CXX shared library libophost_math_ut.so
   [100%] Built target ophost_math_ut
   [100%] Linking CXX executable math_op_host_ut
   ```

### 3.2 测试执行

**测试运行输出**：
```
[2026-03-04 18:35:37] Run ops op_host utest
[INFO] GE(710822,math_op_host_ut): operator infer shape v2 funcs init
[INFO] GE(710822,math_op_host_ut): operator infer shape range funcs init
[INFO] GE(710822,math_op_host_ut): operator infer data type funcs init
[INFO] GE(710822,math_op_host_ut): operator infer format v2 funcs init
[==========] Running 0 tests from 0 test suites.
[==========] 0 tests from 0 test suites ran. (0 ms total)
[  PASSED  ] 0 tests.
```

### 3.3 测试结果

- **总用例数**: 0
- **通过数**: 0
- **失败数**: 0
- **通过率**: N/A
- **测试状态**: **未开发 Host UT 测试用例**

---

## 四、测试总结

### 4.1 总体结论

**测试状态：部分失败**

| 测试类型 | 编译状态 | 执行状态 | 测试结果 |
|---------|---------|---------|---------|
| Kernel UT | 失败（链接错误） | 未执行 | N/A |
| Host UT | 成功 | 成功执行 | 0 个测试用例 |

### 4.2 问题记录

#### 问题 1: Kernel UT 链接失败 - 缺少仿真器库

**问题描述**: 
- 链接阶段找不到 `libpem_davinci` 库
- Ascend910B1 的 CPU 仿真器库缺失

**影响范围**: 
- 无法在 CPU 模式下执行 Kernel UT 测试
- 影响所有 Ascend910B 架构的算子开发

**根本原因**: 
- CANN 9.0.0 安装包中未包含 Ascend910B1 的 CPU 仿真器
- Simulator 目录仅支持 KirinX90 和 Kirin9030 架构

**临时解决方案**: 
1. 在实际 NPU 硬件上执行 ST 测试（已验证通过）
2. 使用 Ascend950 仿真器（如果支持）
3. 联系华为技术支持获取完整的仿真器库

#### 问题 2: Host UT 测试用例缺失

**问题描述**: 
- my_apply_adamw 算子未开发 Host UT 测试用例
- Host UT 测试框架已就绪，但无测试代码

**影响范围**: 
- 无法验证 Tiling 逻辑和 InferShape 逻辑
- 降低代码覆盖率

**建议**: 
- 开发 Host UT 测试用例，覆盖：
  - Tiling 策略验证
  - InferShape 逻辑验证
  - 参数校验和异常处理

### 4.3 建议

#### 短期建议

1. **Kernel UT 测试**:
   - 由于缺少仿真器库，建议继续依赖 ST 测试验证算子功能
   - ST 测试已通过 NPU 验证，可以保证算子正确性

2. **Host UT 测试**:
   - 开发 Host UT 测试用例，测试 Tiling 和 InferShape 逻辑
   - 参考 `tests/ut/op_host/test_op_host_main.cpp` 框架

#### 长期建议

1. **环境完善**:
   - 安装完整的 CANN 包，包含 Ascend910B1 仿真器
   - 或使用支持 Ascend910B1 的 CANN 版本

2. **测试覆盖**:
   - 补充 Host UT 测试用例
   - 提升 UT 测试覆盖率
   - 定期在 NPU 上执行 ST 测试验证

---

## 五、测试文件路径汇总

| 文件类型 | 路径 |
|---------|------|
| Kernel UT 测试代码 | `math/my_apply_adamw/tests/ut/op_kernel/test_my_apply_adamw.cpp` |
| Kernel UT 数据生成脚本 | `math/my_apply_adamw/tests/ut/op_kernel/my_apply_adamw_data/gen_data.py` |
| Kernel UT 数据比较脚本 | `math/my_apply_adamw/tests/ut/op_kernel/my_apply_adamw_data/compare_data.py` |
| Tiling Data 结构 | `math/my_apply_adamw/op_kernel/my_apply_adamw_tiling_data.h` |
| Host UT 测试框架 | `tests/ut/op_host/test_op_host_main.cpp` |
| Host 代码 | `math/my_apply_adamw/op_host/my_apply_adamw_tiling.cpp` |

---

## 六、附录：编译输出关键日志

### 6.1 Kernel UT 编译关键日志

```
[2026-03-04 18:35:17] [INFO] check ascend950 group compile config
[2026-03-04 18:35:17] [PASS] check ascend950 group compile config success
[2026-03-04 18:35:17] COMPUTE_UNIT: ascend910b
[2026-03-04 18:35:17] CMAKE_ARGS: -DENABLE_TEST=TRUE -DASCEND_OP_NAME=my_apply_adamw -DENABLE_UT_EXEC=TRUE ...

[2026-03-04 18:35:18] -- compile option: -O0 -g -Wall -Wextra -Wshadow -Wformat=2 -fno-common -fPIC ...

[2026-03-04 18:35:23] [ 85%] Generating my_apply_adamw_tiling_data.h
[2026-03-04 18:35:23] default_tiling_struct: MyApplyAdamwTilingData

[2026-03-04 18:35:24] [100%] Linking CXX executable math_op_kernel_ut_ascend910B1
[2026-03-04 18:35:24] /usr/bin/ld: cannot find -lpem_davinci
[2026-03-04 18:35:24] collect2: error: ld returned 1 exit status
```

### 6.2 Host UT 执行关键日志

```
[2026-03-04 18:35:36] [100%] Built target ophost_math_ut
[2026-03-04 18:35:36] [100%] Linking CXX executable math_op_host_ut
[2026-03-04 18:35:37] Run ops op_host utest
[==========] Running 0 tests from 0 test suites.
[==========] 0 tests from 0 test suites ran. (0 ms total)
[  PASSED  ] 0 tests.
```

---

**报告生成时间**: 2026-03-04 19:50:00  
**报告生成者**: CANNBot (Ascend C Operator Developer Agent)