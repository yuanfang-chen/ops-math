---
name: aclnn-doc-generator
description: 根据aclnn C++代码生成或更新CANN算子文档，或将不规范文档整改为标准排版。触发场景："生成aclnn文档"、"根据代码写文档"、"更新算子文档"、"整改文档排版"、"修复文档格式"、"规范化文档"、"帮我写文档"、"文档格式不对"等。
---

# aclnn-doc-generator

根据aclnn C++代码自动生成符合CANN官方规范的算子文档，或将不规范文档整改为标准排版。

## 功能说明

1. **生成文档**：从C++代码生成完整的aclnn文档
2. **更新文档**：根据代码变更更新已有文档
3. **整改排版**：将不规范文档修复为标准格式

---

## 一、生成/更新文档

### 使用方法

```
请根据 <代码文件路径> 生成/更新文档
```

示例：
```
请根据 op_host/op_api/aclnn_scatter_nd_update_v2.cpp 生成文档
```

### 执行步骤

#### 1. 读取代码文件

提取关键信息：

**数据类型支持列表**：
```cpp
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {...};
```

**参数信息**：
- 从函数签名获取参数名和类型
- 从 `CheckNotNull` 判断是否允许空指针
- 从 `CheckDtypeValid` 获取数据类型要求
- 从 `CheckShape` 获取shape约束

**约束条件**：
- `MAX_SUPPORT_DIMS_NUMS` → 维度限制
- `BroadcastInferShape` → broadcast关系

**错误信息**：
- `OP_LOGE(ACLNN_ERR_xxx, "描述")` → 错误码和描述

#### 2. 检测文档位置

- 代码：`<算子>/op_host/op_api/*.cpp`
- 文档：`<算子>/docs/*.md`

#### 3. 生成/更新文档

**生成新文档**：按标准模板生成

**更新已有文档**：询问用户选择：
- **智能合并**：保留示例代码、产品支持情况
- **完全覆盖**：重新生成

#### 4. 文档结构

1. 产品支持情况 - 固定6行产品列表
2. 功能说明 - 简短描述
3. 函数原型 - 两段式接口
4. aclnnXxxGetWorkspaceSize - 参数表格（8列）+ 返回值
5. aclnnXxx - 参数表格（3列）+ 返回值
6. 约束说明 - 确定性计算 + 其他约束
7. 调用示例 - 完整C++代码

---

## 二、整改文档排版

### 使用方法

```
请整改 <文档路径> 的排版格式
```

示例：
```
请整改 docs/aclnnScatterNdUpdate.md 的排版
```

### 执行步骤

#### 1. 读取文档并检查问题

按照 `references/checklist.md` 的检查清单逐一核对。

#### 2. 识别排版问题

常见问题类型：

| 问题类型 | 错误示例 | 正确格式 |
|---------|---------|---------|
| 数据类型分隔 | `FLOAT, FLOAT16` | `FLOAT、FLOAT16` |
| 表格格式 | Markdown表格 | HTML表格（固定列宽） |
| 链接格式 | `[两段式接口](url)` | `[两段式接口](../../../docs/zh/context/两段式接口.md)` |
| 产品表格缺失 | 无`<term>`标签 | 使用`<term>`标签 |
| 非连续Tensor | `支持` / `不支持` | `√` / `×` |
| 维度描述 | `8维` / `<=8` | `不大于8` |
| 空单元格 | 空白 | `-` |
| 示例代码宏 | 自定义宏 | `CHECK_RET` / `LOG_PRINT` |

#### 3. 修复排版

逐项修复识别出的问题，保持内容不变，只调整格式。

#### 4. 输出修复报告

列出所有修复项：
```
修复报告：
✓ 数据类型分隔符：逗号改为顿号
✓ 参数表格：Markdown格式改为HTML格式
✓ 链接路径：添加相对路径前缀
✓ 非连续Tensor：文字改为符号
✓ 示例代码宏：统一为标准宏
```

---

## 三、格式规范

### 必须遵守

1. **HTML表格格式**：参数表格使用固定列宽的HTML格式
2. **中文标点**：数据类型使用中文顿号（、）分隔
3. **相对路径**：链接使用 `../../../docs/zh/context/` 前缀
4. **示例代码**：使用标准辅助函数（CHECK_RET、LOG_PRINT、GetShapeSize、Init、CreateAclTensor）

### 参数表格（8列）HTML格式

```html
<table style="undefined;table-layout: fixed; width: 1555px"><colgroup>
<col style="width: 217px">
<col style="width: 125px">
<col style="width: 247px">
<col style="width: 317px">
<col style="width: 233px">
<col style="width: 126px">
<col style="width: 144px">
<col style="width: 146px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>使用说明</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度(shape)</th>
    <th>非连续Tensor</th>
  </tr>
</thead>
<tbody>
  ...
</tbody></table>
```

### 错误码表格rowspan

相同错误码的多条描述合并单元格：
```html
<tr>
  <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="3">161002</td>
  <td>描述1</td>
</tr>
<tr>
  <td>描述2</td>
</tr>
<tr>
  <td>描述3</td>
</tr>
```

### 示例代码结构

**固定部分**（不修改）：
```cpp
#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {...}
int Init(int32_t deviceId, aclrtStream* stream) {...}
template <typename T>
int CreateAclTensor(...) {...}
```

**可变部分**（根据算子修改）：
- 步骤2：数据定义和tensor创建
- 步骤3：算子调用
- 步骤5-7：结果处理和资源释放

---

## 四、数据类型转换

| C++ 枚举 | 文档显示 |
|---------|---------|
| DT_FLOAT | FLOAT |
| DT_FLOAT16 | FLOAT16 |
| DT_INT8 | INT8 |
| DT_INT16 | INT16 |
| DT_INT32 | INT32 |
| DT_INT64 | INT64 |
| DT_UINT8 | UINT8 |
| DT_UINT16 | UINT16 |
| DT_UINT32 | UINT32 |
| DT_UINT64 | UINT64 |
| DT_BOOL | BOOL |
| DT_DOUBLE | DOUBLE |
| DT_COMPLEX64 | COMPLEX64 |
| DT_COMPLEX128 | COMPLEX128 |
| DT_BF16 | BFLOAT16 |

---

## 五、输出

- 显示文档路径
- 高亮变更点
- 提示需人工确认的部分（如产品支持情况）

---

**提示**：整改后建议diff对比，确保只修改格式，内容不变。
