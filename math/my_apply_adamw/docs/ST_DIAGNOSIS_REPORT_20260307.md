# MyApplyAdamw ST测试诊断报告

**诊断时间**: 2026-03-07
**诊断人**: CANNBot
**算子**: my_apply_adamw

---

## 1. 环境检查结果

### 1.1 NPU 设备状态

```
NPU   Name                | Health        | Power(W)    Temp(C)
5     910B3               | OK            | 97.4        35
```

**结论**: ✅ NPU 设备正常，可用于测试

### 1.2 CANN 环境配置

```
ASCEND_TOOLKIT_HOME=/home/developer/Ascend/cann-9.0.0
ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.0.0
```

**结论**: ✅ CANN 环境变量配置正确

### 1.3 算子编译状态

**结论**: ✅ 算子编译产物存在，可执行测试

---

## 2. 问题诊断

### 2.1 初步问题

**现象**: 批量测试全部失败，错误信息为 "No such file or directory"

**根因分析**:
1. **路径问题**: Python测试脚本的可执行文件路径配置错误
   - 脚本从 `tests/st/` 目录运行
   - 尝试执行 `./build/bin/test_aclnn_my_apply_adamw`
   - 实际编译产物在 `./aclnn/build/bin/test_aclnn_my_apply_adamw`

2. **CSV解析问题**: C++测试程序的CSV解析逻辑有缺陷
   - CSV文件中包含带引号的字段（如 `"[1024, 1024]"`）
   - C++程序使用简单的逗号分割，导致字段错乱
   - 引发 `std::invalid_argument: stoll` 异常

### 2.2 修复措施

#### 修复1: 更正可执行文件路径

**文件**: `tests/st/aclnn_test.py`

**修改前**:
```python
parser.add_argument('--executable', default='./build/bin/test_aclnn_my_apply_adamw',
                    help='Path to test executable')
```

**修改后**:
```python
parser.add_argument('--executable', default='./aclnn/build/bin/test_aclnn_my_apply_adamw',
                    help='Path to test executable')
```

#### 修复2: 实现正确的CSV解析函数

**文件**: `tests/st/aclnn/test_aclnn_my_apply_adamw.cpp`

**新增函数**:
```cpp
// 正确解析CSV行（处理带引号的字段）
std::vector<std::string> ParseCSVLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool inQuotes = false;
    
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        
        if (c == '"') {
            inQuotes = !inQuotes;
        } else if (c == ',' && !inQuotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(field);  // 添加最后一个字段
    
    return fields;
}
```

**替换原有的简单CSV解析逻辑**，正确处理带引号的字段。

---

## 3. 修复验证结果

### 3.1 基础测试

**测试命令**:
```bash
cd tests/st/aclnn && ./run.sh
```

**结果**: ✅ 通过

**输出**:
```
TestCase: DEMO-001 - demo_test
Shape: [32, 128], Total elements: 4096
Dtype: float32

✓ Test Case PASSED: DEMO-001
```

### 3.2 批量测试

**测试命令**:
```bash
cd tests/st && python aclnn_test.py --csv cases/MyApplyAdamw-testcase-20260304.csv --level L0
```

**结果**: 部分通过（9/30 通过）

**统计**:
```
Total:   30
Passed:  9  (30.00%)
Failed:  21 (70.00%)
Errors:  0  (0.00%)
```

### 3.3 典型失败用例分析

#### 用例 OP-MyApplyAdamw-L0-001 (FP32基础功能验证)

**状态**: ❌ FAIL (精度问题)

**错误信息**:
```
var:
  Max Relative Error: 2.833664e-04 (threshold: 1.000000e-05)
  Max Absolute Error: 1.192093e-07
  Status: FAIL ✗
exp_avg:
  Max Relative Error: 0.000000e+00
  Status: PASS ✓
exp_avg_sq:
  Max Relative Error: 0.000000e+00
  Status: PASS ✓
```

**分析**:
- 测试程序正常运行，能正确加载CSV和执行测试
- `exp_avg` 和 `exp_avg_sq` 输出精度达标
- `var` 输出存在精度问题，相对误差超出阈值
- 这是算子精度问题，不属于测试框架问题

#### 用例 OP-MyApplyAdamw-L0-002 (FP16基础功能验证)

**状态**: ❌ FAIL (运行时错误)

**错误信息**:
```
aclrtSynchronizeStream failed. ERROR: 507035
```

**分析**:
- FP16 数据类型算子运行时出错
- 错误码 507035 表示NPU执行异常
- 需要检查算子对FP16的支持

---

## 4. 问题分类汇总

### 4.1 已修复问题 ✅

| 问题类型 | 描述 | 影响范围 | 修复状态 |
|---------|------|---------|---------|
| 路径配置 | 可执行文件路径错误 | 所有批量测试 | ✅ 已修复 |
| CSV解析 | 无法处理带引号字段 | 所有CSV测试用例 | ✅ 已修复 |

### 4.2 新发现问题 ⚠️

| 问题类型 | 描述 | 影响用例数 | 建议 |
|---------|------|-----------|------|
| FP32精度 | var输出相对误差超标 | 21/30 | 需精度调试 |
| FP16运行时 | NPU执行异常 (507035) | 多个FP16用例 | 检查算子实现 |
| BF16运行时 | NPU执行异常 (507035) | 多个BF16用例 | 检查算子实现 |

---

## 5. 结论与建议

### 5.1 测试框架修复结论

✅ **测试框架问题已完全修复**:
1. 批量测试脚本能正常运行
2. CSV文件能正确解析
3. 测试用例能正确执行
4. 测试报告能正确生成

### 5.2 后续工作建议

**优先级 P0 - 精度问题**:
- 针对 FP32 精度问题，建议使用 `ascendc-precision-debug` 技能进行精度调试
- 检查算子实现是否存在数值计算问题
- 考虑调整精度阈值或优化算子实现

**优先级 P0 - 数据类型支持**:
- 检查算子对 FP16/BF16 数据类型的支持
- 修复运行时错误 507035

**优先级 P1 - 测试用例优化**:
- 根据算子实际精度能力，调整测试用例的精度阈值
- 补充更多边界测试用例

---

## 6. 修改文件清单

| 文件 | 修改内容 | 行号 |
|-----|---------|------|
| `tests/st/aclnn_test.py` | 修正可执行文件路径 | 258 |
| `tests/st/aclnn_test.py` | 增强错误信息输出 | 179-182 |
| `tests/st/aclnn/test_aclnn_my_apply_adamw.cpp` | 新增CSV解析函数 ParseCSVLine | 289-310 |
| `tests/st/aclnn/test_aclnn_my_apply_adamw.cpp` | 替换CSV解析逻辑 | 312 |

---

**诊断报告结束**