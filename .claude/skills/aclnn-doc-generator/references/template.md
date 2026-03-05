# aclnn文档模板参考

本文档定义了CANN aclnn算子文档的标准结构和格式，用于生成符合官方规范的文档。

## 标准文档结构

### 1. 标题
```markdown
# aclnn<OpName>
```

### 2. 产品支持情况

**必须保持此格式**，使用 `<term>` 标签：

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

**注意**：产品支持情况需要人工确认，生成时保留原有内容或标记为待确认。

### 3. 功能说明

简短描述算子功能（1-3句话）：

```markdown
## 功能说明

<描述算子的计算功能，说明输入输出关系>
```

示例：
```markdown
## 功能说明

返回输入tensors列表中每个输入tensor依次做add求和。
```

### 4. 函数原型

**固定格式**，包含两段式接口说明和相对路径链接：

```markdown
## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnn<OpName>GetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnn<OpName>"接口执行计算。

```Cpp
aclnnStatus aclnn<OpName>GetWorkspaceSize(
  <参数1类型> <参数1名称>,
  <参数2类型> <参数2名称>,
  ...
  uint64_t*            workspaceSize,
  aclOpExecutor**      executor)
```

```Cpp
aclnnStatus aclnn<OpName>(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```
```

**参数格式**：对齐使用空格，类型和名称分开

### 5. 第一段接口参数说明

**HTML表格格式**，固定列宽：

```markdown
## aclnn<OpName>GetWorkspaceSize

- **参数说明：**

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
    </tr></thead>
  <tbody>
    <tr>
      <td><参数名>（<类型>）</td>
      <td>输入/输出</td>
      <td><描述></td>
      <td><使用说明></td>
      <td><数据类型列表，用中文顿号分隔></td>
      <td>ND</td>
      <td><维度限制，如"不大于8"或"-"></td>
      <td>√/×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现如下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 300px">
  <col style="width: 134px">
  <col style="width: 716px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的<参数>是空指针时。</td>
    </tr>
    <tr>
      <td rowspan="<行数>">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="<行数>">161002</td>
      <td><错误描述1></td>
    </tr>
    <tr>
      <td><错误描述2></td>
    </tr>
  </tbody></table>
```

**格式要点**：
- 数据类型使用中文顿号（、）分隔
- 非连续Tensor列用 √ 或 ×
- 维度列用"不大于N"或"-"
- 错误码表格中，相同错误码的多条描述使用 rowspan 合并单元格

### 6. 第二段接口参数说明

**固定内容**，只有算子名称变化：

```markdown
## aclnn<OpName>

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1151px"><colgroup>
  <col style="width: 184px">
  <col style="width: 134px">
  <col style="width: 833px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnn<OpName>GetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。
```

### 7. 约束说明

```markdown
## 约束说明

- 确定性计算：
  - aclnn<OpName>默认确定性实现/非确定性实现。

- <其他约束条件>
```

### 8. 调用示例

**重要**：示例代码需要保持固定结构，只修改数据部分！

**固定部分**（保持不变）：
- CHECK_RET 和 LOG_PRINT 宏定义
- GetShapeSize 辅助函数
- Init 初始化函数
- CreateAclTensor 模板函数

**可变部分**（根据算子修改）：
- 输入数据的shape和值
- 调用算子的具体名称和参数

完整示例模板：

```markdown
## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_<op_name>.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资源初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // <这里根据算子修改：定义shape、创建输入输出tensor>

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用第一段接口
  ret = aclnn<OpName>GetWorkspaceSize(<参数>, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnn<OpName>GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用第二段接口
  ret = aclnn<OpName>(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnn<OpName> failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  // <这里根据算子修改：拷贝输出结果>

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  // <这里根据算子修改：释放资源>

  // 7. 释放device资源，需要根据具体API的接口定义修改
  // <这里根据算子修改：释放device内存和stream>
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
```

## 数据类型映射

从C++枚举到文档显示的映射：

| C++ 枚举 | 文档显示 | 说明 |
|---------|---------|------|
| DT_FLOAT | FLOAT | 32位浮点 |
| DT_FLOAT16 | FLOAT16 | 16位浮点 |
| DT_INT8 | INT8 | 8位整数 |
| DT_INT16 | INT16 | 16位整数 |
| DT_INT32 | INT32 | 32位整数 |
| DT_INT64 | INT64 | 64位整数 |
| DT_UINT8 | UINT8 | 无符号8位整数 |
| DT_UINT16 | UINT16 | 无符号16位整数 |
| DT_UINT32 | UINT32 | 无符号32位整数 |
| DT_UINT64 | UINT64 | 无符号64位整数 |
| DT_BOOL | BOOL | 布尔型 |
| DT_DOUBLE | DOUBLE | 64位浮点 |
| DT_COMPLEX64 | COMPLEX64 | 64位复数 |
| DT_COMPLEX128 | COMPLEX128 | 128位复数 |
| DT_BF16 | BFLOAT16 | BFloat16 |

## 参数类型映射

| C++ 类型 | 文档显示 |
|---------|---------|
| const aclTensor* | aclTensor* |
| aclTensor* | aclTensor* |
| const aclTensorList* | aclTensorList* |
| const aclIntArray* | aclIntArray* |
| const aclFloatArray* | aclFloatArray* |
| const aclBoolArray* | aclBoolArray* |
| const aclScalar* | aclScalar* |
| int64_t | int64_t |
| float | float |
| bool | bool |

## 格式要点

1. **表格列宽固定**：不要修改列宽设置
2. **使用中文标点**：顿号（、）分隔列表项
3. **相对路径链接**：`../../../docs/zh/context/` 前缀
4. **示例代码**：保持辅助函数不变，只修改数据部分
5. **空单元格**：使用 `-` 填充
6. **非连续Tensor**：使用 `√` 或 `×` 符号
