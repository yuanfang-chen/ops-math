// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */
#include <iostream>
#include <vector>
#include <random>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_rsqrt_grad.h" //  rsqrt_grad 的 aclnn 头文件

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
  // 保留之前的 32 字节对齐保护，是个好习惯
  auto alignedSize = ((size + 31) / 32) * 32;

  auto ret = aclrtMalloc(deviceAddr, alignedSize, ACL_MEM_MALLOC_HUGE_FIRST);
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

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
  // 核心修改：扩大 Shape 触发双缓冲
  std::vector<int64_t> gradOutputShape = {1024, 1024};
  std::vector<int64_t> rsqrtOutputShape = {1024, 1024};
  std::vector<int64_t> xGradShape = {1024, 1024};
  
  auto size = GetShapeSize(gradOutputShape);
  
  void* gradOutputDeviceAddr = nullptr;
  void* rsqrtOutputDeviceAddr = nullptr;
  void* xGradDeviceAddr = nullptr;
  
  aclTensor* gradOutput = nullptr;
  aclTensor* rsqrtOutput = nullptr;
  aclTensor* xGrad = nullptr;
  
  // 随机数初始化数据
  std::vector<aclFloat16> gradOutputHostData(size);
  std::vector<aclFloat16> rsqrtOutputHostData(size);
  std::vector<aclFloat16> xGradHostData(size, aclFloatToFloat16(0.0f));

  // 简单赋值，避免全 0 或奇葩数字
  for(int64_t i = 0; i < size; ++i) {
      // 这里的逻辑：制造一些有意义的浮点数供计算
      gradOutputHostData[i] = aclFloatToFloat16((float)(i % 10 + 1) * 0.1f); 
      rsqrtOutputHostData[i] = aclFloatToFloat16((float)(i % 5 + 1) * 0.2f);
  }
  
  LOG_PRINT("Allocating and initializing large tensors...\n");
  ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT16, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_FLOAT16, &rsqrtOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_FLOAT16, &xGrad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  
  LOG_PRINT("Calculating workspace...\n");
  ret = aclnnRsqrtGradGetWorkspaceSize(rsqrtOutput, gradOutput, xGrad, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  
  LOG_PRINT("Executing RsqrtGrad Kernel with Double Buffer...\n");
  ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
  
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("Copying results back to Host...\n");
  std::vector<aclFloat16> resultData(size, aclFloatToFloat16(0.0f));
  ret = aclrtMemcpy(resultData.data(), size * sizeof(resultData[0]), xGradDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
  // 只打印前 10 个结果，避免一百万行刷屏
  LOG_PRINT("Execution successful! Showing first 10 results:\n");
  for (int64_t i = 0; i < 10; i++) {
    LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
  }
  
  // 释放资源
  aclDestroyTensor(gradOutput);
  aclDestroyTensor(rsqrtOutput);
  aclDestroyTensor(xGrad);
  aclrtFree(gradOutputDeviceAddr);
  aclrtFree(rsqrtOutputDeviceAddr);
  aclrtFree(xGradDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  LOG_PRINT("Test finished.\n");
  return 0;
}