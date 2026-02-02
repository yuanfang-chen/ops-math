# aclnnRoundTripCast<a name="ZH-CN_TOPIC_0000001979260729"></a>

## 支持的产品型号 <a name="zh-cn_topic_0000001832267082_section14441124184110"></a>
| 产品                                                         | 是否支持 |
| ------------------------------------------------------------ | :------: |
|昇腾910_95 AI处理器| × |
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   | √  |
|<term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>   | √  |
|<term>Atlas 200I/500 A2 推理产品</term>   | × |
|<term>Atlas 推理系列产品</term>   | ×  |
|<term>Atlas 训练系列产品</term>   | ×  |
|<term>Atlas 200/300/500 推理产品</term>   | ×  |


## 功能说明<a name="zh-cn_topic_0000001832267082_section14441124184110"></a>

- 算子功能： 为支持 A2/A3 机器上的 HiF8 数据格式仿真，该算子会对 FLOAT、FLOAT16、BFLOAT16 类型的 tensor 进行一次 cast→recast 精度往返转换（原始类型→HiF8→原始类型），
从而模拟 HiF8 数据表示带来的数值误差效果。
算子本身不参与 scale 计算或量化策略设计，因此可灵活搭配 per-tensor、per-token、per-channel 等多种量化方案，用于模型精度评估与部署前验证。 

## 函数原型<a name="zh-cn_topic_0000001832267082_section14441124184110"></a>

每个算子分为两段式接口，必须先调用“aclnnRoundTripCastGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnRoundTripCast”接口执行计算。

- aclnnStatus aclnnRoundTripCastGetWorkspaceSize(const aclTensor  *x,  aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)

- aclnnStatus aclnnRoundTripCast(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream)


## aclnnRoundTripCastGetWorkspaceSize<a name="zh-cn_topic_0000001832267082_section112637109429"></a>
- 参数说明:
    <table style="table-layout: auto;" border="1">
    <tr>
      <th colspan="2">参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续tensor</th>
    </tr>
    <tr>
      <td colspan="2">x</td>
      <td>输入</td>
      <td>待计算的入参</td>
      <td>无 </td>
      <td>FLOAT、FLOALT16、 BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>  ×  </td>
    </tr>
    <tr>
      <td colspan="2">out</td>
      <td>输出</td>
      <td>经过转换后的输出</td>
      <td>无 </td>
      <td>FLOAT、FLOALT16、 BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>  ×  </td>
    </tr>
    </table>



- 返回值说明

        aclnnStatus：返回状态码，具体参见aclnn返回码。

## aclnnRoundTripCast

- 参数说明
    <table style="table-layout: auto;" border="1">
    <tr>
      <th colspan="2">参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
  
    </tr>
    <tr>
      <td colspan="2">workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td colspan="2">workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnRoundTripCastGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td colspan="2">executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td colspan="2">stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
    </table>

- 返回值说明

        aclnnStatus：返回状态码，具体参见aclnn返回码。


## 约束说明<a name="zh-cn_topic_0000001832267082_section12345537164214"></a>

无

## 调用示例<a name="zh-cn_topic_0000001832267082_section14459801435"></a>

示例代码如下，仅供参考，具体编译和执行过程请参考编译与运行样例

-   <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas 推理系列产品</term>：

```cpp
 #include <iostream>
 #include <vector>
 #include "acl/acl.h"
 #include "aclnnop/aclnn_roundtripcast.h"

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
     // 1.(固定写法)device/stream初始化, 参考acl API手册
     // 根据自己的实际device填写deviceId
     int32_t deviceId = 0;
     aclrtStream stream;
     auto ret = Init(deviceId, &stream);
     // check根据自己的需要处理
     CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
     // 2.构造输入与输出，需要根据API的接口自定义构造
     std::vector<int64_t> xShape = {4, 2};
     std::vector<int64_t> outShape = {4, 2};
     void* xDeviceAddr = nullptr;
     void* outDeviceAddr = nullptr;
     aclTensor* x = nullptr;
     aclTensor* out = nullptr;
     std::vector<float> xHostData = {0, 1, 2, 3, 4, 5, 6, 7};
     std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
     float alphaValue = 1.2f;
     // 创建self aclTensor
     ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
     // 创建out aclTensor
     ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
     CHECK_RET(ret == ACL_SUCCESS, return ret);

     // 3.调用CANN算子库API，需要修改为具体的API名称
     uint64_t workspaceSize = 0;
     aclOpExecutor* executor;
     // 调用aclnnAdd第一段接口
     ret = aclnnRoundTripCastGetWorkspaceSize(x, out, &workspaceSize, &executor);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoundTripCastGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
     // 根据第一段接口计算出的workspaceSize申请device内存
     void* workspaceAddr = nullptr;
     if (workspaceSize > 0) {
         ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
     }
     // 调用aclnnAdd第二段接口
     ret = aclnnRoundTripCast(workspaceAddr, workspaceSize, executor, stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoundTripCast failed. ERROR: %d\n", ret); return ret);
     // 4.(固定写法)同步等待任务执行结束
     ret = aclrtSynchronizeStream(stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
     // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
     auto size = GetShapeSize(outShape);
     std::vector<float> resultData(size, 0);
     ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
     for (int64_t i = 0; i < size; i++) {
         LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
     }

     // 6.释放aclTensor和aclScalar，需要根据具体API的接口定义修改
     aclDestroyTensor(x);
     aclDestroyTensor(out);

     // 7.释放device资源，需要根据具体API的接口定义修改
     aclrtFree(xDeviceAddr);
     if (workspaceSize > 0) {
         aclrtFree(workspaceAddr);
     }
     aclrtDestroyStream(stream);
     aclrtResetDevice(deviceId);
     aclFinalize();
     return 0;
 }
```




# 实现说明 （不对外， 内部接口评审需要）

## 计算图
- 场景：当输入类型在Axpy算子支持的范围之内时，使用RoundTripCast算子完成计算

![示例图片](./description_image.png)


# 附录（不对外， 内部接口评审需要）

## 1. 缓存机制
不涉及。


## 2. 归属领域（1230开始废弃）
## 3. Pytorch AtenIR  （暂无， 本算子现阶段只开放aclnn层面，暂无pytorch接口开源计划）
## 4. AtenIR参数描述 （暂无， 本算子现阶段只开放aclnn层面，暂无pytorch接口开源计划）

## 5. HostAPI接口约束
<table style="table-layout: auto;" border="1">
  <tr>
    <th colspan="2">功能维度</th>
    <th>已支持</th>
    <th>应支持但未支持</th>
</tr>
  <tr>
    <td colspan="2">数据类型</td>
    <td>FLOAT、FLOALT16、 BFLOAT16</td>
    <td>NA</td>
  </tr>
  <tr>
    <td colspan="2">数据格式</td>
    <td>ND</td>
    <td>NA</td>
  </tr>
  <tr>
    <td colspan="2">空Tensor</td>
    <td>支持空进空出</td>
    <td>NA</td>
  </tr>
  <tr>
    <td colspan="2">非连续Tensor</td>
    <td>支持输入非连续， 不支持输出非连续</td>
    <td>NA</td>
  </tr>
</table>

- 边界值说明：
1. 当输入数据为nan时，输出也为nan
2. 当计算结果超过数据类型的数据范围时：浮点类型计算结果为inf

## 6. HostAPI异常处理

以下场景会出现参数校验异常：
1. 传入的x、out是空指针时。
2. x的数据类型和数据格式不在支持的范围之内。
3. 推导出的数据类型无法转换为指定输出out的类型。



## 7. 兼容性说明
1. 功能兼容性：未兼容Pytorch/TensorFlow/MindSpore/Onnx框架定义；
2. 平台兼容性：已支持的芯片版本， 功能无差异；
3. 接口兼容性：新增接口；
4. 行为兼容性：新增接口；
5. 性能兼容性：新增接口；
6. 资源兼容性：新增接口；
7. 错误处理兼容性：新增接口；