/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_adamw_v3.h"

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
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr, const char* name) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  LOG_PRINT("%s: ", name);
  for (int64_t i = 0; i < std::min(static_cast<int64_t>(4), size); i++) {
    LOG_PRINT("[%ld]=%f ", i, resultData[i]);
  }
  LOG_PRINT("\n");
}

int main() {
  LOG_PRINT("=== ApplyAdamwV3 Simple Test Start ===\n");

  // 1. 初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入 - 使用最小的测试数据
  std::vector<int64_t> dataShape = {8};  // 更大的数据以避免边界问题
  std::vector<int64_t> scalarShape = {1};

  // Device pointers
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

  // Tensor pointers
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

  LOG_PRINT("Creating input data...\n");
  
  // 准备输入数据
  std::vector<float> varHostData = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  std::vector<float> mHostData = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<float> vHostData = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<float> beta1PowerHostData = {0.9};
  std::vector<float> beta2PowerHostData = {0.999};
  std::vector<float> lrHostData = {0.001};
  std::vector<float> weightDecayHostData = {0.01};
  std::vector<float> beta1HostData = {0.9};
  std::vector<float> beta2HostData = {0.999};
  std::vector<float> epsHostData = {1e-8};
  std::vector<float> gradHostData = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};

  LOG_PRINT("Allocating device memory and creating tensors...\n");

  // 创建tensor
  ret = CreateAclTensor(varHostData, dataShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create var tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(mHostData, dataShape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create m tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(vHostData, dataShape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create v tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta1PowerHostData, scalarShape, &beta1PowerDeviceAddr, aclDataType::ACL_FLOAT, &beta1Power);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta1Power tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta2PowerHostData, scalarShape, &beta2PowerDeviceAddr, aclDataType::ACL_FLOAT, &beta2Power);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta2Power tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(lrHostData, scalarShape, &lrDeviceAddr, aclDataType::ACL_FLOAT, &lr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create lr tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(weightDecayHostData, scalarShape, &weightDecayDeviceAddr, aclDataType::ACL_FLOAT, &weightDecay);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create weightDecay tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta1HostData, scalarShape, &beta1DeviceAddr, aclDataType::ACL_FLOAT, &beta1);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta1 tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(beta2HostData, scalarShape, &beta2DeviceAddr, aclDataType::ACL_FLOAT, &beta2);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create beta2 tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(epsHostData, scalarShape, &epsDeviceAddr, aclDataType::ACL_FLOAT, &eps);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create eps tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(gradHostData, dataShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create grad tensor failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("Calling aclnnApplyAdamwV3GetWorkspaceSize...\n");

  // 3. 调用算子 - 不使用 maxGradNormOptional（传入 nullptr）
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  bool amsgrad = false;
  bool maximize = false;
  
  // 注意：maxGradNormOptional 传入 nullptr（不使用该可选参数）
  ret = aclnnApplyAdamwV3GetWorkspaceSize(var, m, v, beta1Power, beta2Power, lr, weightDecay,
                                       beta1, beta2, eps, grad, nullptr, amsgrad, maximize,
                                       &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamwV3GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("Workspace size: %lu\n", workspaceSize);

  // 分配 workspace
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  LOG_PRINT("Calling aclnnApplyAdamwV3...\n");

  // 执行算子
  ret = aclnnApplyAdamwV3(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamwV3 failed. ERROR: %d\n", ret); return ret);

  // 4. 同步
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("ApplyAdamwV3 computation successful!\n");

  // 5. 打印结果
  PrintOutResult(dataShape, &varDeviceAddr, "var");
  PrintOutResult(dataShape, &mDeviceAddr, "m");
  PrintOutResult(dataShape, &vDeviceAddr, "v");

  // 6. 清理资源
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

  LOG_PRINT("=== ApplyAdamwV3 Test End ===\n");
  return 0;
}
