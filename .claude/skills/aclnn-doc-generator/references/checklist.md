# aclnn文档排版检查清单

用于检查和整改aclnn文档排版，确保符合CANN官方规范。

---

## 一、文档结构检查

### 1.1 章节完整性

检查文档是否包含以下章节（按顺序）：

- [ ] `# aclnn<OpName>` - 标题
- [ ] `## 产品支持情况` - 产品支持表格
- [ ] `## 功能说明` - 功能描述
- [ ] `## 函数原型` - 两段式接口
- [ ] `## aclnn<OpName>GetWorkspaceSize` - 第一段接口说明
- [ ] `## aclnn<OpName>` - 第二段接口说明
- [ ] `## 约束说明` - 约束条件
- [ ] `## 调用示例` - 示例代码

### 1.2 章节顺序

章节顺序必须严格按照上述顺序排列。

---

## 二、产品支持情况表格

### 2.1 格式要求

**正确格式**：
```markdown
## 产品支持情况
| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>          |      ×   |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √    |
| <term>Atlas 200I/500 A2 推理产品</term>             |    ×    |
| <term>Atlas 推理系列产品</term>                       |     ×    |
| <term>Atlas 训练系列产品</term>                       |     √    |
```

### 2.2 常见问题

| 问题 | 错误示例 | 正确格式 |
|-----|---------|---------|
| 缺少`<term>`标签 | `Ascend 950PR` | `<term>Ascend 950PR</term>` |
| 符号不一致 | `✓` / `✗` / `是` / `否` | `√` / `×` |
| 表格对齐 | 列不对齐 | 使用固定宽度模板 |

---

## 三、函数原型检查

### 3.1 两段式接口说明

**正确格式**：
```markdown
## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnn<OpName>GetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnn<OpName>"接口执行计算。
```

### 3.2 链接检查

| 链接文本 | 正确路径 |
|---------|---------|
| 两段式接口 | `../../../docs/zh/context/两段式接口.md` |
| aclnn返回码 | `../../../docs/zh/context/aclnn返回码.md` |
| 编译与运行样例 | `../../../docs/zh/context/编译与运行样例.md` |
| broadcast关系 | `../../../docs/zh/context/broadcast关系.md` |

### 3.3 函数签名格式

**正确格式**（参数对齐）：
```cpp
aclnnStatus aclnn<OpName>GetWorkspaceSize(
  const aclTensorList* tensors,
  aclTensor*           out,
  uint64_t*            workspaceSize,
  aclOpExecutor**      executor)
```

**常见问题**：
- 参数未对齐
- 缺少空格分隔

---

## 四、参数表格检查

### 4.1 HTML表格格式

**必须使用HTML表格**，固定列宽：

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

### 4.2 列内容规范

| 列名 | 规范要求 | 示例 |
|-----|---------|------|
| 参数名 | `名称（类型）` | `tensors（aclTensorList*）` |
| 输入/输出 | 只能是`输入`或`输出` | `输入` |
| 数据类型 | 中文顿号分隔 | `FLOAT16、FLOAT、INT8` |
| 数据格式 | 通常为`ND` | `ND` |
| 维度 | `不大于N`或`-` | `不大于8` |
| 非连续Tensor | `√`或`×` | `√` |

### 4.3 常见问题

| 问题 | 错误示例 | 正确格式 |
|-----|---------|---------|
| 使用Markdown表格 | `\| 参数名 \| ... \|` | HTML `<table>` |
| 数据类型分隔 | `FLOAT, FLOAT16` | `FLOAT、FLOAT16` |
| 非连续Tensor | `支持` / `是` | `√` |
| 维度描述 | `8维` / `<=8` | `不大于8` |
| 空单元格 | 空白 | `-` |

---

## 五、错误码表格检查

### 5.1 rowspan合并

相同错误码的多条描述使用 `rowspan` 合并：

**正确格式**：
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

### 5.2 错误码规范

| 错误码 | 错误编号 |
|-------|---------|
| ACLNN_ERR_PARAM_NULLPTR | 161001 |
| ACLNN_ERR_PARAM_INVALID | 161002 |

---

## 六、约束说明检查

### 6.1 确定性计算

**必须包含**：
```markdown
## 约束说明

- 确定性计算：
  - aclnn<OpName>默认确定性实现。
```

或：
```markdown
- 确定性计算：
  - aclnn<OpName>非确定性实现。
```

---

## 七、调用示例检查

### 7.1 固定宏定义

**必须使用标准宏**：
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
```

**常见问题**：
- 使用其他宏名（如 `ACL_RETN_CODE_ERR`）
- 宏定义格式不一致

### 7.2 固定辅助函数

**必须包含以下函数**：
- `GetShapeSize` - 计算shape大小
- `Init` - ACL初始化
- `CreateAclTensor` - 创建tensor（模板函数）

### 7.3 main函数结构

**固定步骤**：
1. device/stream初始化（固定写法）
2. 构造输入与输出（根据算子修改）
3. 调用CANN算子库API（根据算子修改）
4. 同步等待任务执行结束（固定写法）
5. 获取输出的值（根据算子修改）
6. 释放aclTensor（根据算子修改）
7. 释放device资源（固定写法）

---

## 八、整体格式检查

### 8.1 标点符号

| 位置 | 规范 |
|-----|------|
| 数据类型列表 | 中文顿号（、） |
| 句末 | 中文句号（。） |
| 错误描述 | 中文句号（。） |

### 8.2 空白处理

- 空单元格使用 `-`
- 不要有多余空行
- 表格前后保持一致空行

### 8.3 代码块

- 使用 ` ```Cpp ` 标记C++代码
- 代码缩进一致（2空格或4空格）

---

## 九、整改流程

1. **读取文档**：读取需要整改的markdown文件
2. **逐项检查**：按照本清单逐一检查
3. **记录问题**：列出所有不符合规范的项
4. **修复格式**：逐项修复，保持内容不变
5. **验证结果**：确认所有问题已修复
6. **输出报告**：列出修复项和修复结果

---

## 十、快速检查命令

### 检查数据类型分隔符
```bash
grep -n "FLOAT, \|INT, \|UINT, " <doc.md>
```

### 检查非标准宏
```bash
grep -n "ACL_RETN_CODE_ERR\|RET_CODE" <doc.md>
```

### 检查Markdown表格（应改为HTML）
```bash
grep -n "^| .*|" <doc.md>
```

### 检查链接格式
```bash
grep -n "\[.*\](http\|\[.*\](\/docs" <doc.md>
```
