/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRES.S OR IMPLIED,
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

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  LOG_PRINT("ApplyAdamwV3 var updated output: ");
  for (int64_t i = 0; i < std::min(static_cast<int64_t>(8), size); i++) {
    LOG_PRINT("var[%ld] is: %f, ", i, resultData[i]);
  }
  if (size > 8) {
    LOG_PRINT("...\n");
  } else {
    LOG_PRINT("\n");
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，初始化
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
  LOG_PRINT("=== ApplyAdamwV3 Test Start ===\n");

  // 1. （固定写法）device/stream初始化，参考acl API文档
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> varShape = {4};
  std::vector<int64_t> mShape = {4};
  std::vector<int64_t> vShape = {4};
  std::vector<int64_t> scalarShape = {1};  // 标量输入
  std::vector<int64_t> gradShape = {4};
  std::vector<int64_t> maxGradNormShape = {4};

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
  void* maxGradNormOptionalDeviceAddr = nullptr;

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
  aclTensor* maxGradNormOptional = nullptr;

  LOG_PRINT("Creating input data for ApplyAdamwV3...\n");
  // 准备输入数据 - 使用简单的数值来观察变化
  std::vector<float> varHostData = {1.0, 2.0, 3.0, 4.0};            // 初始可训练参数
  std::vector<float> mHostData = {0.0, 0.0, 0.0, 0.0};              // moment1
  std::vector<float> vHostData = {0.0, 0.0, 0.0, 0.0};              // moment2
  std::vector<float> beta1PowerHostData = {0.9};                      // β1^t
  std::vector<float> beta2PowerHostData = {0.999};                    // β2^t
  std::vector<float> lrHostData = {0.01};                             // 学习率
  std::vector<float> weightDecayHostData = {0.01};                    // 权重衰减
  std::vector<float> beta1HostData = {0.9};                           // β1
  std::vector<float> beta2HostData = {0.999};                         // β2
  std::vector<float> epsHostData = {1e-8};                            // epsilon
  std::vector<float> gradHostData = {0.1, 0.2, 0.3, 0.4};           // 梯度

  // 为Optional输入 maxGradNorm 设置一些测试数据
  std::vector<float> maxGradNormHostData = {0.0, 0.0, 0.0, 0.0};

  LOG_PRINT("Allocating device memory and creating tensors...\n");

  // 创建tensor
  ret = CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create var tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(mHostData, mShape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create m tensor failed. ERROR: %d\n", ret); return ret);
  
  ret = CreateAclTensor(vHostData, vShape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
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
  
  ret = CreateAclTensor(gradHostData, gradShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create grad tensor failed. ERROR: %d\n", ret); return ret);
  
  // Optional tensor for maxGradNormOptional
  ret = CreateAclTensor(maxGradNormHostData, maxGradNormShape, &maxGradNormOptionalDeviceAddr, aclDataType::ACL_FLOAT, &maxGradNormOptional);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create maxGradNormOptional tensor failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("Calling aclnnApplyAdamwV3GetWorkspaceSize...\n");

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  // 调用aclnnApplyAdamwV3第一段接口 - 不使用AmsGrad模式
  bool amsgrad = false;
  bool maximize = false;
  ret = aclnnApplyAdamwV3GetWorkspaceSize(var, m, v, beta1Power, beta2Power, lr, weightDecay,
                                       beta1, beta2, eps, grad, maxGradNormOptional, amsgrad, maximize,
                                       &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamwV3GetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg()); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > static_cast<uint64_t>(0)) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg()); return ret);
  }

  LOG_PRINT("Calling aclnnApplyAdamwV3...\n");

  // 调用aclnnApplyAdamwV3第二段接口
  ret = aclnnApplyAdamwV3(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamwV3 failed. ERROR: %d.\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg()); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg()); return ret);

  LOG_PRINT("ApplyAdamwV3 computation successful! Getting result tensors...\n");

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
  LOG_PRINT("Getting and printing output:\n");
  PrintOutResult(varShape, &varDeviceAddr);

  // 6. 释放aclTensor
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
  aclDestroyTensor(maxGradNormOptional);

  // 7. 释放device资源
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
  aclrtFree(maxGradNormOptionalDeviceAddr);
  
  if (workspaceSize > static_cast<uint64_t>(0)) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  LOG_PRINT("=== ApplyAdamwV3 Test End ===\n");
  return 0;
}