
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_rsqrt_grad.h" // 自定义 rsqrt_grad 的 aclnn 头文件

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

// 辅助函数：将 float32 转换为 bfloat16 (截断后16位)
inline uint16_t FloatToBFloat16(float val) {
  uint32_t res;
  std::memcpy(&res, &val, sizeof(float));
  return static_cast<uint16_t>(res >> 16);
}

// 辅助函数：将 bfloat16 转换为 float32 (尾数补齐0)
inline float BFloat16ToFloat(uint16_t val) {
  uint32_t res = static_cast<uint32_t>(val) << 16;
  float float_val;
  std::memcpy(&float_val, &res, sizeof(float));
  return float_val;
}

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

int main() {
  // 1. （固定写法）device/stream初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
  // 2. 构造输入与输出
  std::vector<int64_t> gradOutputShape = {2, 2};
  std::vector<int64_t> rsqrtOutputShape = {2, 2};
  std::vector<int64_t> xGradShape = {2, 2};
  
  void* gradOutputDeviceAddr = nullptr;
  void* rsqrtOutputDeviceAddr = nullptr;
  void* xGradDeviceAddr = nullptr;
  
  aclTensor* gradOutput = nullptr;
  aclTensor* rsqrtOutput = nullptr;
  aclTensor* xGrad = nullptr;
  
  // 修改 1：使用 uint16_t 作为 bfloat16 的底层存储，并进行数值转换
  std::vector<uint16_t> gradOutputHostData = {
      FloatToBFloat16(1.0f), FloatToBFloat16(2.0f), 
      FloatToBFloat16(3.0f), FloatToBFloat16(4.0f)
  };
  std::vector<uint16_t> rsqrtOutputHostData = {
      FloatToBFloat16(0.5f), FloatToBFloat16(0.5f), 
      FloatToBFloat16(0.5f), FloatToBFloat16(0.5f)
  };
  std::vector<uint16_t> xGradHostData = {
      FloatToBFloat16(0.0f), FloatToBFloat16(0.0f), 
      FloatToBFloat16(0.0f), FloatToBFloat16(0.0f)
  };
  
  // 修改 2：ACL 对应枚举改为 ACL_BF16
  ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_BF16, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_BF16, &rsqrtOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_BF16, &xGrad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  // 3. 调用 rsqrt_grad (aclnnRsqrtGrad) 算子API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  
  ret = aclnnRsqrtGradGetWorkspaceSize(rsqrtOutput, gradOutput, xGrad, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  
  ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
  
  // 4. 同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值并打印
  auto size = GetShapeSize(xGradShape);
  // 修改 3：结果接收容器改为 uint16_t
  std::vector<uint16_t> resultData(size, FloatToBFloat16(0.0f));
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xGradDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
  // 打印结果
  for (int64_t i = 0; i < size; i++) {
    // 修改 4：将 uint16_t (bf16) 转换回 float32 再进行打印
    LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %f\n", i, BFloat16ToFloat(resultData[i]));
  }
  
  // 6. 释放资源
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
  return 0;
}