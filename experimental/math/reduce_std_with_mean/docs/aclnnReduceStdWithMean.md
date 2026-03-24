# aclnnReduceStdWithMean

## 产品支持情况
| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品</term> |    √     |

## 功能说明

- **接口功能**：
  给定输入数据 `x` 以及对应的均值数据 `mean`，计算在指定维度 `dim` 上的标准差或标准差的倒数。

- **计算公式**：
  设指定维度上参与规约的元素总数为 $N$。
  首先计算方差系数 $cof$：
  如果 `unbiased` 为 true，且 $N > correction$：
  $$cof = \frac{1}{N - correction}$$
  否则：
  $$cof = \frac{1}{N}$$

  计算方差 $Var$：
  $$Var = cof \sum_{i=1}^{N} (x_i - mean_i)^2$$

  根据 `invert` 属性计算最终输出 $y$：
  如果 `invert` 为 false（输出标准差）：
  $$y = \sqrt{Var}$$
  如果 `invert` 为 true（输出防除零的标准差倒数）：
  $$y = \frac{1}{\sqrt{Var + \epsilon}}$$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/两段式接口.md)，必须先调用 `aclnnReduceStdWithMeanGetWorkspaceSize` 接口获取入参并根据流程计算所需 workspace 大小，再调用 `aclnnReduceStdWithMean` 接口执行计算。

```Cpp
aclnnStatus aclnnReduceStdWithMeanGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *mean,
    const aclIntArray *dimOptional,
    bool unbiased,
    bool keepdim,
    bool invert,
    double epsilon,
    int64_t correction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```Cpp
aclnnStatus aclnnReduceStdWithMean(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnReduceStdWithMeanGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 100%"><colgroup>
  <col style="width: 15%">
  <col style="width: 10%">
  <col style="width: 20%">
  <col style="width: 20%">
  <col style="width: 15%">
  <col style="width: 10%">
  <col style="width: 10%">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>待进行标准差计算的入参。</td>
      <td>支持的shape维度为0-8维。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mean（aclTensor*）</td>
      <td>输入</td>
      <td>输入x对应的均值张量。</td>
      <td>shape需要与x保持一致或支持广播。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dimOptional（aclIntArray*）</td>
      <td>输入</td>
      <td>指定需要计算规约的维度列表。</td>
      <td>如果为空，则对所有维度进行规约；支持负数轴。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>unbiased（bool）</td>
      <td>属性</td>
      <td>控制是否使用贝塞尔偏差进行无偏估计。</td>
      <td>默认值为true。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim（bool）</td>
      <td>属性</td>
      <td>输出张量是否保留对应的规约维度。</td>
      <td>默认值为false，保留时被规约维度的长度为1。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>invert（bool）</td>
      <td>属性</td>
      <td>控制输出为标准差还是防除零的标准差倒数。</td>
      <td>为false输出标准差，为true输出倒数。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>属性</td>
      <td>防止在求倒数时发生除0错误的极小值。</td>
      <td>仅在invert为true时生效。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>correction（int64_t）</td>
      <td>属性</td>
      <td>贝塞尔校正的修正值参数。</td>
      <td>通常配置为1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>标准差或标准差倒数的计算结果。</td>
      <td>数据类型需与x保持一致，shape需满足推导规则。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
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
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现如下场景时报错：

  <table style="undefined;table-layout: fixed; width: 100%"><colgroup>
  <col style="width: 25%">
  <col style="width: 15%">
  <col style="width: 60%">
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
      <td>传入的x、mean或out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>x、mean和out的数据类型不在支持的范围之内，或数据类型不一致。</td>
    </tr>
    <tr>
      <td>x和mean的shape无法互相广播或大小不一致。</td>
    </tr>
    <tr>
      <td>dimOptional中的维度值超出了x的合法维度范围（[-dim, dim-1]）。</td>
    </tr>
  </tbody>
  </table>

## aclnnReduceStdWithMean

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 100%"><colgroup>
  <col style="width: 20%">
  <col style="width: 15%">
  <col style="width: 65%">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnReduceStdWithMeanGetWorkspaceSize获取。</td>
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
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - aclnnReduceStdWithMean默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_reduce_std_with_mean.h"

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
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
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
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

template <typename T>
int CreateAclIntArray(const std::vector<T>& hostData, aclIntArray** intArray) {
  auto size = GetShapeSize(hostData) * sizeof(T);
  *intArray = aclCreateIntArray(hostData.data(), hostData.size());
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 1. 构造输入与输出形状
  std::vector<int64_t> xShape = {2, 3};
  std::vector<int64_t> meanShape = {2, 3}; // 与 x 形状相同
  std::vector<int64_t> outShape = {2};

  void* xDeviceAddr = nullptr;
  void* meanDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* mean = nullptr;
  aclIntArray* dim = nullptr;
  aclTensor* out = nullptr;

  // 2. 构造测试数据
  std::vector<float> xHostData = {1.0f, 3.0f, 5.0f, 
                                  2.0f, 4.0f, 12.0f};
  std::vector<float> meanHostData = {3.0f, 3.0f, 3.0f, 
                                     6.0f, 6.0f, 6.0f};
  std::vector<float> outHostData = {0.0f, 0.0f};
  
  // 算子属性
  std::vector<int64_t> dimData = {1};
  bool unbiased = true;
  bool keepdim = false;
  bool invert = false;
  float epsilon = 0.001f;
  int64_t correction = 1;

  // 3. 创建 Tensors
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(meanHostData, meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclIntArray(dimData, &dim);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 4. 调用自定义 CANN 算子库 API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  
  // 第一段接口：注意参数列表与 opDef 中定义的输入和属性一一对应
  ret = aclnnReduceStdWithMeanGetWorkspaceSize(x, mean, dim, unbiased, keepdim, invert, epsilon, correction, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceStdWithMeanGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  
  // 第二段接口
  ret = aclnnReduceStdWithMean(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceStdWithMean failed. ERROR: %d\n", ret); return ret);

  // 5. 同步等待
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 6. 获取输出打印
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                    outDeviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy resultData from device to host failed. ERROR: %d\n", ret); return ret);
  
  // 打印最终结果，期待输出为: 2.0 和 5.291503
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 7. 释放资源
  aclDestroyTensor(x);
  aclDestroyTensor(mean);
  aclDestroyIntArray(dim);
  aclDestroyTensor(out);

  aclrtFree(xDeviceAddr);
  aclrtFree(meanDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
