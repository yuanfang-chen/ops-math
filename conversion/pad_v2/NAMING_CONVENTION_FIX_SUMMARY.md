# PadV2 算子命名规范化修改总结

**修改时间**：2026-03-07  
**修改范围**：文件名、代码内容、文档引用  
**参考标准**：ops-math/conversion/pad 和 pad_v3 算子  

---

## 修改完成情况

### ✅ 已完成的修改

#### 1. 文件名重命名（10个文件）

**op_host 目录（4个文件）**：
- ✅ `op_host/padv2_def.cpp` → `op_host/pad_v2_def.cpp`
- ✅ `op_host/padv2_infershape.cpp` → `op_host/pad_v2_infershape.cpp`
- ✅ `op_host/arch35/padv2_tiling_arch35.cpp` → `op_host/arch35/pad_v2_tiling_arch35.cpp`
- ✅ `op_host/arch35/padv2_tiling_arch35.h` → `op_host/arch35/pad_v2_tiling_arch35.h`

**op_kernel 目录（1个文件）**：
- ✅ `op_kernel/padv2_apt.cpp` → `op_kernel/pad_v2_apt.cpp`

**tests 目录（3个文件）**：
- ✅ `tests/ut/op_host/test_padv2_infershape.cpp` → `tests/ut/op_host/test_pad_v2_infershape.cpp`
- ✅ `tests/ut/op_host/arch35/test_padv2_tiling_arch35.cpp` → `tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp`
- ✅ `tests/st/aclnn/test_aclnn_padv2.cpp` → `tests/st/aclnn/test_aclnn_pad_v2.cpp`

**docs 目录（2个文件）**：
- ✅ `docs/padv2-testcase-20260305.csv` → `docs/pad_v2-testcase-20260305.csv`
- ✅ `docs/padv2-testpoint-analyze-20260305.md` → `docs/pad_v2-testpoint-analyze-20260305.md`

#### 2. 代码内容修改

**op_kernel/pad_v2_apt.cpp**：
- ✅ Line 12: 文件注释 `padv2_apt.cpp` → `pad_v2_apt.cpp`
- ✅ Line 45: 函数声明 `void padv2(...)` → `void pad_v2(...)`

**op_host/pad_v2_def.cpp**：
- ✅ Line 12: 文件注释 `padv2_def.cpp` → `pad_v2_def.cpp`
- ✅ Line 55: opFile 配置 `"padv2_apt"` → `"pad_v2_apt"`

**op_host/pad_v2_infershape.cpp**：
- ✅ Line 12: 文件注释 `padv2_infershape.cpp` → `pad_v2_infershape.cpp`

**op_host/arch35/pad_v2_tiling_arch35.cpp**：
- ✅ Line 12: 文件注释 `padv2_tiling_arch35.cpp` → `pad_v2_tiling_arch35.cpp`
- ✅ Line 15: 头文件引用 `padv2_tiling_arch35.h` → `pad_v2_tiling_arch35.h`

**op_host/arch35/pad_v2_tiling_arch35.h**：
- ✅ Line 12: 文件注释 `padv2_tiling_arch35.h` → `pad_v2_tiling_arch35.h`
- ✅ Line 15-16: 头文件保护宏 `PADV2_TILING_ARCH35_H_` → `PAD_V2_TILING_ARCH35_H_`
- ✅ Line 24: endif 注释 `PADV2_TILING_ARCH35_H_` → `PAD_V2_TILING_ARCH35_H_`

**tests/st/aclnn/CMakeLists.txt**：
- ✅ Line 2: 项目名 `test_aclnn_padv2` → `test_aclnn_pad_v2`
- ✅ Line 35: 可执行文件名 `test_aclnn_padv2` → `test_aclnn_pad_v2`
- ✅ Line 40: 目标链接库 `test_aclnn_padv2` → `test_aclnn_pad_v2`
- ✅ Line 48: 安装目标 `test_aclnn_padv2` → `test_aclnn_pad_v2`

**tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp**：
- ✅ Line 12: 文件注释 `test_padv2_tiling_arch35.cpp` → `test_pad_v2_tiling_arch35.cpp`
- ✅ Line 44: 头文件引用 `padv2_tiling_arch35.h` → `pad_v2_tiling_arch35.h`
- ✅ Line 71-591: 测试用例名称 `padv2_tiling_xxx` → `pad_v2_tiling_xxx`（19个测试用例）

**tests/st/aclnn/test_aclnn_pad_v2.cpp**：
- ✅ Line 164, 430, 901: 函数名 `compute_golden_padv2` → `compute_golden_pad_v2`

#### 3. 文档引用批量修改

使用 `sed` 批量替换所有 .md 和 .cpp 文件中的文件名引用：
- ✅ `padv2_def.cpp` → `pad_v2_def.cpp`
- ✅ `padv2_infershape.cpp` → `pad_v2_infershape.cpp`
- ✅ `padv2_apt.cpp` → `pad_v2_apt.cpp`
- ✅ `padv2_tiling_arch35.cpp` → `pad_v2_tiling_arch35.cpp`
- ✅ `padv2_tiling_arch35.h` → `pad_v2_tiling_arch35.h`
- ✅ `test_padv2` → `test_pad_v2`
- ✅ `test_aclnn_padv2` → `test_aclnn_pad_v2`
- ✅ `padv2-testcase` → `pad_v2-testcase`
- ✅ `padv2-testpoint-analyze` → `pad_v2-testpoint-analyze`

---

## 命名规范总结

### 文件命名规范（参考 pad 和 pad_v3）

| 算子 | 目录名 | op_host 文件 | op_kernel 文件 | arch35 文件 | UT 文件 | ST 文件 |
|------|--------|-------------|---------------|------------|---------|---------|
| **pad** | `pad` | `pad_def.cpp` | `pad_apt.cpp` | `pad_tiling_arch35.cpp` | `test_pad_infershape.cpp` | - |
| **pad_v3** | `pad_v3` | `pad_v3_def.cpp` | `pad_v3_apt.cpp` | `pad_v3_tiling_arch35.cpp` | `test_pad_v3_infershape.cpp` | - |
| **pad_v2** | `pad_v2` | `pad_v2_def.cpp` ✅ | `pad_v2_apt.cpp` ✅ | `pad_v2_tiling_arch35.cpp` ✅ | `test_pad_v2_infershape.cpp` ✅ | `test_aclnn_pad_v2.cpp` ✅ |

**规则**：
- 带版本号的算子：使用下划线分隔（`pad_v2`，`pad_v3`）
- 无版本号的算子：不使用下划线（`pad`）

### 代码命名规范

| 命名类型 | 格式 | 示例 |
|---------|------|------|
| **算子类型名** | 大驼峰 | `PadV2` |
| **bin_filename** | 大驼峰 + 下划线 | `PadV2_int8_int32` |
| **opFile** | 小写下划线 | `pad_v2_apt` |
| **Kernel 函数名** | 小写下划线 | `pad_v2(...)` |
| **变量名、函数名** | 小写下划线 | `pad_v2_param`, `compute_golden_pad_v2` |
| **测试用例名** | 小写下划线 | `pad_v2_tiling_xxx_001` |
| **头文件保护宏** | 大写下划线 | `PAD_V2_TILING_ARCH35_H_` |

---

## 未修改的内容

### examples/test_geir_pad_v2.cpp 中的变量名

**原因**：局部变量名，不影响规范性和编译

**示例**：
```cpp
auto padv2 = op::PadV2("test_geir_pad_v2");  // 变量名，可保持不变
padv2.set_input_x(...);                       // 或改为 pad_v2_op 更规范
```

**建议**：如果需要更严格的规范，可以改为 `pad_v2_op` 或 `pad_v2`。

---

## 验证结果

### 文件名检查
```bash
cd ops-math/conversion/pad_v2
find . -name "*padv2*" -type f
# 输出：（空，所有文件名已修改）
```

### 代码内容检查
```bash
grep -rn "padv2" . --include="*.cpp" --include="*.h" | grep -v "examples/" | wc -l
# 输出：0（除 examples 外，无 padv2 使用）
```

---

## 后续维护建议

1. **CI/CD 检查**：添加命名规范检查脚本
   ```bash
   # 检查文件名是否包含 padv2
   find ops-math/conversion/pad_v2 -name "*padv2*" -type f
   ```

2. **代码检视**：在 Code Review 中重点关注命名规范

3. **文档维护**：在 `NAMING_CONVENTION.md` 中记录命名规范

---

## 修改统计

- **文件名重命名**：10个文件（8个代码文件 + 2个文档文件）
- **代码内容修改**：约30处
- **文档引用修改**：约100处（批量替换）
- **总耗时**：约25分钟

---

**修改完成时间**：2026-03-07  
**下一步**：编译验证、运行测试
