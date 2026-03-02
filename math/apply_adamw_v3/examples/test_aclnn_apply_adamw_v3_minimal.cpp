/**
 * ApplyAdamwV3 最小化测试 - 仅必需输入
 * 目标：验证 Tiling 功能和不发生段错误
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_adamw_v3.h"

#include <cstdint.h>
#include <cstdio.h>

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
    strides[i] = shape[i +1] * strides[i +1];
  }
  
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  LOG_PRINT("=== ApplyAdamwV3 Minimal Test Start ===\n");
  
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
  // 篮张量输入 - 使用简单的形状
  std::vector<int64_t> tensorShape = {2, 2};  // 小张量
  std::vector<int64_t> scalarShape = {1};      // 标量 (size=1)
  
  // 输入张量
  void* varDeviceAddr = nullptr;
  void* mDeviceAddr = nullptr;
  void* vDeviceAddr = nullptr;
  void* beta1PowerDeviceAddr = nullptr;
  void* beta2PowerDeviceAddr = nullptr;
  void* lrDeviceAddr = nullptr;
  void* weightDecayDeviceAddr = nullptr;
  void* beta1DeviceAddr = nullptr;
  void* beta2DeviceAddr = nullptr;
  void* epsDeviceAddr = nullptr;
  void* gradDeviceAddr = nullptr;
  
  aclTensor* var = nullptr;
  aclTensor* m = nullptr;
  aclTensor* v = nullptr;
  aclTensor* beta1Power = nullptr;
  aclTensor* beta2Power = nullptr;
  aclTensor* lr = nullptr;
  aclTensor* weightDecay = nullptr;
  aclTensor* beta1 = nullptr;
  aclTensor* beta2 = nullptr;
  aclTensor* eps = nullptr;
  aclTensor* grad = nullptr;
  
  LOG_PRINT("Creating input tensors...\n");
  
  // 准备数据
  std::vector<float> varData = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> mData = {0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> vData = {0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> gradData = {0.1f, 0.2f, 0.3f, 0.4f};
  
  // 标量数据
  std::vector<float> beta1PowerData = {0.9f};
  std::vector<float> beta2PowerData = {0.999f};
  std::vector<float> lrData = {0.01f};
  std::vector<float> weightDecayData = {0.01f};
  std::vector<float> beta1Data = {0.9f};
  std::vector<float> beta2Data = {0.999f};
  std::vector<float> epsData = {1e-8f};
  
  // 创建张量
  ret = CreateAclTensor(varData, tensorShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create var failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(mData, tensorShape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create m failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(vData, tensorShape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create v failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta1PowerData, scalarShape, &beta1PowerDeviceAddr, aclDataType::ACL_FLOAT, &beta1Power);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta1Power failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta2PowerData, scalarShape, &beta2PowerDeviceAddr, aclDataType::ACL_FLOAT, &beta2Power);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta2Power failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(lrData, scalarShape, &lrDeviceAddr, aclDataType::ACL_FLOAT, &lr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create lr failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(weightDecayData, scalarShape, &weightDecayDeviceAddr, aclDataType::ACL_FLOAT, &weightDecay);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create weightDecay failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta1Data, scalarShape, &beta1DeviceAddr, aclDataType::ACL_FLOAT, &beta1);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta1 failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta2Data, scalarShape, &beta2DeviceAddr, aclDataType::ACL_FLOAT, &beta2);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta2 failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(epsData, scalarShape, &epsDeviceAddr, aclDataType::ACL_FLOAT, &eps);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create eps failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(gradData, tensorShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create grad failed. ERROR: %d\n", ret); return ret);
  
  LOG_PRINT("All tensors created successfully!\n");
  LOG_PRINT("Calling aclnnApplyAdamwV3GetWorkspaceSize...\n");
  
  // 调用算子
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  
  // 不使用 maxGradNormOptional (传入 nullptr)
  bool amsgrad = false;
  bool maximize = false;
  
  ret = aclnnApplyAdamwV3GetWorkspaceSize(var, m, v, beta1Power, beta2Power, lr, weightDecay,
                                               beta1, beta2, eps, grad, nullptr, amsgrad, maximize,
                                               &workspaceSize, &executor);
  
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclnnApplyAdamwV3GetWorkspaceSize failed. ERROR: %d\n", ret);
    LOG_PRINT("Error message: %s\n", aclGetRecentErrMsg());
    return ret;
  }
  
  LOG_PRINT("workspaceSize = %lu\n", workspaceSize);
  
  // 分配 workspace
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  
  LOG_PRINT("Executing aclnnApplyAdamwV3...\n");
  
  // 执行算子
  ret = aclnnApplyAdamwV3(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamwV3 failed. ERROR: %d\n", ret); return ret);
  
  LOG_PRINT("Synchronizing stream...\n");
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  
  LOG_PRINT("=== ApplyAdamwV3 Test PASSED! ===\n");
  LOG_PRINT("Var after update:\n");
  std::vector<float> resultData(4, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), varDeviceAddr, 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
  
  for (int64_t i = 0; i < std::min(static_cast<int64_t>(4), size); i++) {
    LOG_PRINT("var[%ld] = %f\n", i, resultData[i]);
  }
  
  // 清理资源
  aclDestroyTensor(var);
  aclDestroyTensor(m);
  aclDestroyTensor(v);
  aclDestroyTensor(beta1Power);
  aclDestroyTensor(beta2Power);
  aclDestroyTensor(lr);
  aclDestroyTensor(weightDecay);
  aclDestroyTensor(beta1);
  aclDestroyTensor(beta2);
  aclDestroyTensor(eps);
  aclDestroyTensor(grad);
  
  aclrtFree(varDeviceAddr);
  aclrtFree(mDeviceAddr);
  aclrtFree(vDeviceAddr);
  aclrtFree(beta1PowerDeviceAddr);
  aclrtFree(beta2PowerDeviceAddr);
  aclrtFree(lrDeviceAddr);
  aclrtFree(weightDecayDeviceAddr);
  aclrtFree(beta1DeviceAddr);
  aclrtFree(beta2DeviceAddr);
  aclrtFree(epsDeviceAddr);
  aclrtFree(gradDeviceAddr);
  
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  
  return 0;
}
