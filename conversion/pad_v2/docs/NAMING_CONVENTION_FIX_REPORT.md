# PadV2 算子命名规范化修改报告

**日期**：2026-03-07  
**算子**：PadV2  
**修改范围**：文件名、代码内容、文档  
**参考标准**：pad 算子和 pad_v3 算子的命名规范  

---

## 一、命名规范说明

### 1.1 规范标准

**大驼峰格式（PadV2）使用场景**：
- 算子类型名：`REG_OP(PadV2)`
- 类名：`class PadV2Kernel`
- bin_filename 配置：`"bin_filename": "PadV2_int8_int32"`

**小写下划线格式（pad_v2）使用场景**：
- 目录名：`pad_v2`
- 文件名：`pad_v2_def.cpp`, `pad_v2_apt.cpp`
- 变量名、函数名：`pad_v2_param`, `pad_v2_launch`
- CMakeLists.txt OPTYPE：`OPTYPE pad_v2`

**不允许的格式**：
- ❌ `padv2`（小写无下划线）
- ❌ `Padv2`（首字母大写无下划线）

### 1.2 参考标准算子

通过分析 ops-math 中 pad 和 pad_v3 算子的命名：

| 算子 | op_host 文件 | op_kernel 文件 | arch35 文件 | UT 文件 |
|------|-------------|---------------|------------|---------|
| **pad** | `pad_def.cpp` | `pad_apt.cpp` | `pad_tiling_arch35.cpp` | `test_pad_infershape.cpp` |
| **pad_v3** | `pad_v3_def.cpp` | `pad_v3_apt.cpp` | `pad_v3_tiling_arch35.cpp` | `test_pad_v3_infershape.cpp` |
| **pad_v2（当前）** | `pad_v2_def.cpp` ❌ | `pad_v2_apt.cpp` ❌ | `pad_v2_tiling_arch35.cpp` ❌ | `test_pad_v2_infershape.cpp` ❌ |
| **pad_v2（应改为）** | `pad_v2_def.cpp` ✅ | `pad_v2_apt.cpp` ✅ | `pad_v2_tiling_arch35.cpp` ✅ | `test_pad_v2_infershape.cpp` ✅ |

**结论**：带版本号的算子应使用下划线分隔，如 `pad_v2` 而不是 `padv2`。

---

## 二、需要修改的问题清单

### 2.1 文件名问题（13个文件）

#### op_host 目录（4个文件）
1. ❌ `op_host/pad_v2_def.cpp` → ✅ `op_host/pad_v2_def.cpp`
2. ❌ `op_host/pad_v2_infershape.cpp` → ✅ `op_host/pad_v2_infershape.cpp`
3. ❌ `op_host/arch35/pad_v2_tiling_arch35.cpp` → ✅ `op_host/arch35/pad_v2_tiling_arch35.cpp`
4. ❌ `op_host/arch35/pad_v2_tiling_arch35.h` → ✅ `op_host/arch35/pad_v2_tiling_arch35.h`

#### op_kernel 目录（1个文件）
5. ❌ `op_kernel/pad_v2_apt.cpp` → ✅ `op_kernel/pad_v2_apt.cpp`

#### tests 目录（3个文件）
6. ❌ `tests/ut/op_host/test_pad_v2_infershape.cpp` → ✅ `tests/ut/op_host/test_pad_v2_infershape.cpp`
7. ❌ `tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp` → ✅ `tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp`
8. ❌ `tests/st/aclnn/test_aclnn_pad_v2.cpp` → ✅ `tests/st/aclnn/test_aclnn_pad_v2.cpp`

#### docs 目录（2个文件）
9. ❌ `docs/pad_v2-testcase-20260305.csv` → ✅ `docs/pad_v2-testcase-20260305.csv`
10. ❌ `docs/pad_v2-testpoint-analyze-20260305.md` → ✅ `docs/pad_v2-testpoint-analyze-20260305.md`

#### build 目录（2个构建产物，清理即可）
11. `tests/st/aclnn/build/test_aclnn_pad_v2`（清理 build 目录）
12. `tests/st/aclnn/build/CMakeFiles/test_aclnn_pad_v2.dir/`（清理 build 目录）

### 2.2 代码内容问题

#### op_kernel/pad_v2_apt.cpp
- ❌ Line 12: `* \file pad_v2_apt.cpp` → ✅ `* \file pad_v2_apt.cpp`
- ❌ Line 45: `extern "C" __global__ __aicore__ void padv2(` → ✅ `extern "C" __global__ __aicore__ void pad_v2(`

#### op_host/pad_v2_def.cpp
- ❌ Line 55: `.ExtendCfgInfo("opFile.value", "padv2_apt")` → ✅ `.ExtendCfgInfo("opFile.value", "pad_v2_apt")`

#### op_host/arch35/pad_v2_tiling_arch35.cpp
- ❌ `#include "pad_v2_tiling_arch35.h"` → ✅ `#include "pad_v2_tiling_arch35.h"`

#### op_host/arch35/pad_v2_tiling_arch35.h
- ❌ `#ifndef PADV2_TILING_ARCH35_H` → ✅ `#ifndef PAD_V2_TILING_ARCH35_H`
- ❌ `#define PADV2_TILING_ARCH35_H` → ✅ `#define PAD_V2_TILING_ARCH35_H`

#### tests/st/aclnn/CMakeLists.txt
- ❌ Line 2: `project(test_aclnn_pad_v2 CXX)` → ✅ `project(test_aclnn_pad_v2 CXX)`
- ❌ Line 35: `add_executable(test_aclnn_pad_v2 test_aclnn_pad_v2.cpp)` → ✅ `add_executable(test_aclnn_pad_v2 test_aclnn_pad_v2.cpp)`
- ❌ Line 40: `target_link_libraries(test_aclnn_pad_v2` → ✅ `target_link_libraries(test_aclnn_pad_v2`
- ❌ Line 48: `install(TARGETS test_aclnn_pad_v2 DESTINATION bin)` → ✅ `install(TARGETS test_aclnn_pad_v2 DESTINATION bin)`

### 2.3 文档内容问题

#### examples/test_geir_pad_v2.cpp
- Line 70, 91, 112: `padv2.set_input_...`（变量名，可保持不变或改为 `pad_v2_op`）
- Line 124: `ADD_ATTR(attrName, attrValue) padv2.set_attr_...`（可保持不变）
- Line 244: `auto padv2 = op::PadV2("test_geir_pad_v2");`（变量名，可改为 `pad_v2_op`）

#### docs/*.md 文件
- 所有文档中提到的 `padv2` 变量名、函数名、文件名引用（建议全文替换）

---

## 三、修改方案

### 3.1 修改优先级

**P0（高优先级 - 必须修改）**：
1. 文件名（8个代码文件）
2. Kernel 函数声明（`padv2` → `pad_v2`）
3. opFile 配置（`padv2_apt` → `pad_v2_apt`）
4. 头文件保护宏（`PADV2_TILING_ARCH35_H` → `PAD_V2_TILING_ARCH35_H`）
5. CMakeLists.txt 中的项目名和目标名

**P1（中优先级 - 建议修改）**：
1. 文档中的文件名引用
2. 代码注释中的文件名
3. docs 目录下的文档文件名

**P2（低优先级 - 可选修改）**：
1. examples 中的变量名（`padv2` → `pad_v2_op`）
2. 文档中的变量名引用

### 3.2 修改步骤

#### 步骤1：清理构建产物
```bash
cd ops-math/conversion/pad_v2
rm -rf tests/st/aclnn/build
```

#### 步骤2：修改 op_host 文件
```bash
# 1. 重命名文件
cd op_host
git mv pad_v2_def.cpp pad_v2_def.cpp
git mv pad_v2_infershape.cpp pad_v2_infershape.cpp
cd arch35
git mv pad_v2_tiling_arch35.cpp pad_v2_tiling_arch35.cpp
git mv pad_v2_tiling_arch35.h pad_v2_tiling_arch35.h

# 2. 修改代码内容（见下文详细修改）
```

#### 步骤3：修改 op_kernel 文件
```bash
# 1. 重命名文件
cd ../op_kernel
git mv pad_v2_apt.cpp pad_v2_apt.cpp

# 2. 修改代码内容（见下文详细修改）
```

#### 步骤4：修改 tests 文件
```bash
# 1. 重命名文件
cd ../tests/ut/op_host
git mv test_pad_v2_infershape.cpp test_pad_v2_infershape.cpp
cd arch35
git mv test_pad_v2_tiling_arch35.cpp test_pad_v2_tiling_arch35.cpp

cd ../../../st/aclnn
git mv test_aclnn_pad_v2.cpp test_aclnn_pad_v2.cpp

# 2. 修改 CMakeLists.txt（见下文详细修改）
```

#### 步骤5：修改 docs 文件
```bash
cd ../../docs
git mv pad_v2-testcase-20260305.csv pad_v2-testcase-20260305.csv
git mv pad_v2-testpoint-analyze-20260305.md pad_v2-testpoint-analyze-20260305.md
```

#### 步骤6：全局替换文档中的引用
```bash
# 在所有 .md 文件中替换文件名引用
find docs/ -name "*.md" -exec sed -i 's/padv2_def\.cpp/pad_v2_def.cpp/g' {} \;
find docs/ -name "*.md" -exec sed -i 's/padv2_infershape\.cpp/pad_v2_infershape.cpp/g' {} \;
find docs/ -name "*.md" -exec sed -i 's/padv2_apt\.cpp/pad_v2_apt.cpp/g' {} \;
find docs/ -name "*.md" -exec sed -i 's/padv2_tiling_arch35\.cpp/pad_v2_tiling_arch35.cpp/g' {} \;
find docs/ -name "*.md" -exec sed -i 's/test_pad_v2/test_pad_v2/g' {} \;
find docs/ -name "*.md" -exec sed -i 's/test_aclnn_pad_v2/test_aclnn_pad_v2/g' {} \;
```

---

## 四、验证方案

### 4.1 编译验证
```bash
# 1. 清理旧构建
cd ops-math/conversion/pad_v2
rm -rf build tests/st/aclnn/build

# 2. 重新编译算子（如果 ops-math 有编译脚本）
cd ../..
bash build.sh -e pad_v2  # 或相应的编译命令

# 3. 编译 ST 测试
cd conversion/pad_v2/tests/st/aclnn
mkdir build && cd build
cmake .. -DUSE_MOCK=ON
make -j8
```

### 4.2 功能验证
```bash
# 1. 运行 UT 测试
cd ops-math/conversion/pad_v2
# 执行 UT 测试（具体命令取决于 ops-math 测试框架）

# 2. 运行 ST 测试
cd tests/st/aclnn/build
./test_aclnn_pad_v2
```

### 4.3 检查清单
- [ ] 所有文件名已修改
- [ ] 所有代码内容已修改
- [ ] 所有文档引用已修改
- [ ] 编译通过（无警告）
- [ ] UT 测试通过
- [ ] ST 测试通过
- [ ] Git 提交记录清晰

---

## 五、风险评估

### 5.1 低风险
- 文件重命名（Git 可追踪）
- 文档修改（不影响功能）
- 变量名修改（不影响编译）

### 5.2 中风险
- Kernel 函数名修改（需要确保所有调用点都更新）
- CMakeLists.txt 修改（需要验证构建系统）

### 5.3 缓解措施
1. **逐步修改**：先修改文件名，再修改内容
2. **即时验证**：每修改一批文件后立即编译验证
3. **保留备份**：使用 Git 版本控制，可随时回退
4. **完整测试**：修改完成后运行完整测试套件

---

## 六、后续维护建议

### 6.1 命名规范文档
在算子目录下添加 `NAMING_CONVENTION.md`，明确记录命名规范：
- 文件名：`pad_v2_xxx.cpp`
- 函数名：`pad_v2_xxx`
- 类名：`PadV2Xxx`
- 变量名：`pad_v2_xxx`

### 6.2 CI/CD 检查
建议在 CI/CD 中添加命名规范检查脚本：
```bash
# 检查文件名是否包含 padv2（应使用 pad_v2）
find ops-math/conversion/pad_v2 -name "*padv2*" -type f
```

### 6.3 代码检视
在 Code Review 中重点关注命名规范，避免引入新的命名问题。

---

## 七、总结

### 7.1 修改统计
- **文件名修改**：10个文件（8个代码文件 + 2个文档文件）
- **代码内容修改**：约20处
- **文档内容修改**：约50处（估算）
- **预计时间**：30-40分钟

### 7.2 修改影响
- ✅ **正面影响**：命名规范统一，代码可读性提高，符合 ops-math 标准
- ⚠️ **中性影响**：需要重新编译和测试
- ❌ **负面影响**：无

### 7.3 建议
**强烈建议立即执行此修改**，理由：
1. 命名不规范会导致后续维护困难
2. 与 ops-math 标准不一致会影响代码检视
3. 越早修改，影响范围越小
4. 修改风险可控，验证手段完善

---

**报告生成时间**：2026-03-07  
**下一步**：执行修改并验证
