/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
// 实际编译时，如果提示找不到头文件，请在CMakeLists或Makefile中包含CANN的include路径
// 例如: -I/usr/local/Ascend/ascend-toolkit/latest/include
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
  // 注意：如果您的环境已有默认的acl.json配置文件，可将nullptr替换为实际路径，如 "acl.json"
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
  
  // 修复 1 & 3：使用 aclFloat16 并正确进行 float 到 fp16 的数值转换
  std::vector<aclFloat16> gradOutputHostData = {
    aclFloatToFloat16(1.0f), aclFloatToFloat16(2.0f), 
    aclFloatToFloat16(3.0f), aclFloatToFloat16(4.0f)
};
std::vector<aclFloat16> rsqrtOutputHostData = {
    aclFloatToFloat16(0.6f), aclFloatToFloat16(0.6f), 
    aclFloatToFloat16(0.6f), aclFloatToFloat16(0.6f)
};
std::vector<aclFloat16> xGradHostData = {
    aclFloatToFloat16(0.0f), aclFloatToFloat16(0.0f), 
    aclFloatToFloat16(0.0f), aclFloatToFloat16(0.0f)
};
  // 修复 2：使用全大写的 ACL_FLOAT16
  ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT16, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_FLOAT16, &rsqrtOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_FLOAT16, &xGrad);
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
  // 修复 1：定义 resultData 为 aclFloat16
  std::vector<aclFloat16> resultData(size, aclFloatToFloat16(0.0f));
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xGradDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
  // 打印结果
  for (int64_t i = 0; i < size; i++) {
    // 修复 3：打印时将 aclFloat16 转回 float 才能正常显示
    LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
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





// #include <iostream>
// #include <vector>
// #include "acl/acl.h"
// #include "aclnn_rsqrt_grad.h" // 自定义 rsqrt_grad 的 aclnn 头文件

// #define CHECK_RET(cond, return_expr) \
//   do {                               \
//     if (!(cond)) {                   \
//       return_expr;                   \
//     }                                \
//   } while (0)
// #define LOG_PRINT(message, ...)     \
//   do {                              \
//     printf(message, ##__VA_ARGS__); \
//   } while (0)

// int64_t GetShapeSize(const std::vector<int64_t>& shape) {
//   int64_t shapeSize = 1;
//   for (auto i : shape) {
//     shapeSize *= i;
//   }
//   return shapeSize;
// }

// int Init(int32_t deviceId, aclrtStream* stream) {
//   auto ret = aclInit(nullptr);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtSetDevice(deviceId);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtCreateStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
//   return 0;
// }

// template <typename T>
// int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
//                     aclDataType dataType, aclTensor** tensor) {
//   auto size = GetShapeSize(shape) * sizeof(T);
//   auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  
//   ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  
//   std::vector<int64_t> strides(shape.size(), 1);
//   for (int64_t i = shape.size() - 2; i >= 0; i--) {
//     strides[i] = shape[i + 1] * strides[i + 1];
//   }
  
//   *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
//                             shape.data(), shape.size(), *deviceAddr);
//   return 0;
// }

// int main() {
//   // 1. （固定写法）device/stream初始化
//   int32_t deviceId = 0;
//   aclrtStream stream;
//   auto ret = Init(deviceId, &stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
//   // 2. 构造输入与输出
//   std::vector<int64_t> gradOutputShape = {2, 2};
//   std::vector<int64_t> rsqrtOutputShape = {2, 2};
//   std::vector<int64_t> xGradShape = {2, 2};
  
//   void* gradOutputDeviceAddr = nullptr;
//   void* rsqrtOutputDeviceAddr = nullptr;
//   void* xGradDeviceAddr = nullptr;
  
//   aclTensor* gradOutput = nullptr;
//   aclTensor* rsqrtOutput = nullptr;
//   aclTensor* xGrad = nullptr;
  
//   // 修改 1：使用标准 float 类型，并赋予浮点数值
//   std::vector<float> gradOutputHostData = {1.0f, 2.0f, 3.0f, 4.0f};
//   std::vector<float> rsqrtOutputHostData = {0.5f, 0.5f, 0.5f, 0.5f};
//   std::vector<float> xGradHostData = {0.0f, 0.0f, 0.0f, 0.0f};
  
//   // 修改 2：ACL 对应枚举改为 ACL_FLOAT (代表 float32)
//   ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);

//   ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_FLOAT, &rsqrtOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_FLOAT, &xGrad);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   // 3. 调用 rsqrt_grad (aclnnRsqrtGrad) 算子API
//   uint64_t workspaceSize = 0;
//   aclOpExecutor* executor;
  
//   ret = aclnnRsqrtGradGetWorkspaceSize(rsqrtOutput, gradOutput, xGrad, &workspaceSize, &executor);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
//   void* workspaceAddr = nullptr;
//   if (workspaceSize > 0) {
//     ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
//     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
//   }
  
//   ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
  
//   // 4. 同步等待任务执行结束
//   ret = aclrtSynchronizeStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

//   // 5. 获取输出的值并打印
//   auto size = GetShapeSize(xGradShape);
//   // 修改 3：结果接收容器改为 float
//   std::vector<float> resultData(size, 0.0f);
//   ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xGradDeviceAddr,
//                     size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
//   // 打印结果
//   for (int64_t i = 0; i < size; i++) {
//     // 修改 4：恢复浮点数的打印格式 %f
//     LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %f\n", i, resultData[i]);
//   }
  
//   // 6. 释放资源
//   aclDestroyTensor(gradOutput);
//   aclDestroyTensor(rsqrtOutput);
//   aclDestroyTensor(xGrad);
//   aclrtFree(gradOutputDeviceAddr);
//   aclrtFree(rsqrtOutputDeviceAddr);
//   aclrtFree(xGradDeviceAddr);
//   if (workspaceSize > 0) {
//     aclrtFree(workspaceAddr);
//   }
//   aclrtDestroyStream(stream);
//   aclrtResetDevice(deviceId);
//   aclFinalize();
//   return 0;
// }


// #include <iostream>
// #include <vector>
// #include <cstring>
// #include "acl/acl.h"
// #include "aclnn_rsqrt_grad.h" // 自定义 rsqrt_grad 的 aclnn 头文件

// #define CHECK_RET(cond, return_expr) \
//   do {                               \
//     if (!(cond)) {                   \
//       return_expr;                   \
//     }                                \
//   } while (0)
// #define LOG_PRINT(message, ...)     \
//   do {                              \
//     printf(message, ##__VA_ARGS__); \
//   } while (0)

// // 辅助函数：将 float32 转换为 bfloat16 (截断后16位)
// inline uint16_t FloatToBFloat16(float val) {
//   uint32_t res;
//   std::memcpy(&res, &val, sizeof(float));
//   return static_cast<uint16_t>(res >> 16);
// }

// // 辅助函数：将 bfloat16 转换为 float32 (尾数补齐0)
// inline float BFloat16ToFloat(uint16_t val) {
//   uint32_t res = static_cast<uint32_t>(val) << 16;
//   float float_val;
//   std::memcpy(&float_val, &res, sizeof(float));
//   return float_val;
// }

// int64_t GetShapeSize(const std::vector<int64_t>& shape) {
//   int64_t shapeSize = 1;
//   for (auto i : shape) {
//     shapeSize *= i;
//   }
//   return shapeSize;
// }

// int Init(int32_t deviceId, aclrtStream* stream) {
//   auto ret = aclInit(nullptr);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtSetDevice(deviceId);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtCreateStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
//   return 0;
// }

// template <typename T>
// int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
//                     aclDataType dataType, aclTensor** tensor) {
//   auto size = GetShapeSize(shape) * sizeof(T);
//   auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  
//   ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  
//   std::vector<int64_t> strides(shape.size(), 1);
//   for (int64_t i = shape.size() - 2; i >= 0; i--) {
//     strides[i] = shape[i + 1] * strides[i + 1];
//   }
  
//   *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
//                             shape.data(), shape.size(), *deviceAddr);
//   return 0;
// }

// int main() {
//   // 1. （固定写法）device/stream初始化
//   int32_t deviceId = 0;
//   aclrtStream stream;
//   auto ret = Init(deviceId, &stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
//   // 2. 构造输入与输出
//   std::vector<int64_t> gradOutputShape = {2, 2};
//   std::vector<int64_t> rsqrtOutputShape = {2, 2};
//   std::vector<int64_t> xGradShape = {2, 2};
  
//   void* gradOutputDeviceAddr = nullptr;
//   void* rsqrtOutputDeviceAddr = nullptr;
//   void* xGradDeviceAddr = nullptr;
  
//   aclTensor* gradOutput = nullptr;
//   aclTensor* rsqrtOutput = nullptr;
//   aclTensor* xGrad = nullptr;
  
//   // 修改 1：使用 uint16_t 作为 bfloat16 的底层存储，并进行数值转换
//   std::vector<uint16_t> gradOutputHostData = {
//       FloatToBFloat16(1.0f), FloatToBFloat16(2.0f), 
//       FloatToBFloat16(3.0f), FloatToBFloat16(4.0f)
//   };
//   std::vector<uint16_t> rsqrtOutputHostData = {
//       FloatToBFloat16(0.5f), FloatToBFloat16(0.5f), 
//       FloatToBFloat16(0.5f), FloatToBFloat16(0.5f)
//   };
//   std::vector<uint16_t> xGradHostData = {
//       FloatToBFloat16(0.0f), FloatToBFloat16(0.0f), 
//       FloatToBFloat16(0.0f), FloatToBFloat16(0.0f)
//   };
  
//   // 修改 2：ACL 对应枚举改为 ACL_BF16
//   ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_BF16, &gradOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);

//   ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_BF16, &rsqrtOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_BF16, &xGrad);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   // 3. 调用 rsqrt_grad (aclnnRsqrtGrad) 算子API
//   uint64_t workspaceSize = 0;
//   aclOpExecutor* executor;
  
//   ret = aclnnRsqrtGradGetWorkspaceSize(rsqrtOutput, gradOutput, xGrad, &workspaceSize, &executor);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
//   void* workspaceAddr = nullptr;
//   if (workspaceSize > 0) {
//     ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
//     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
//   }
  
//   ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
  
//   // 4. 同步等待任务执行结束
//   ret = aclrtSynchronizeStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

//   // 5. 获取输出的值并打印
//   auto size = GetShapeSize(xGradShape);
//   // 修改 3：结果接收容器改为 uint16_t
//   std::vector<uint16_t> resultData(size, FloatToBFloat16(0.0f));
//   ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xGradDeviceAddr,
//                     size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
//   // 打印结果
//   for (int64_t i = 0; i < size; i++) {
//     // 修改 4：将 uint16_t (bf16) 转换回 float32 再进行打印
//     LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %f\n", i, BFloat16ToFloat(resultData[i]));
//   }
  
//   // 6. 释放资源
//   aclDestroyTensor(gradOutput);
//   aclDestroyTensor(rsqrtOutput);
//   aclDestroyTensor(xGrad);
//   aclrtFree(gradOutputDeviceAddr);
//   aclrtFree(rsqrtOutputDeviceAddr);
//   aclrtFree(xGradDeviceAddr);
//   if (workspaceSize > 0) {
//     aclrtFree(workspaceAddr);
//   }
//   aclrtDestroyStream(stream);
//   aclrtResetDevice(deviceId);
//   aclFinalize();
//   return 0;
// }






// #include <iostream>
// #include <vector>
// #include <cstring>
// #include "acl/acl.h"
// #include "aclnn_rsqrt_grad.h" // 自定义 rsqrt_grad 的 aclnn 头文件

// #define CHECK_RET(cond, return_expr) \
//   do {                               \
//     if (!(cond)) {                   \
//       return_expr;                   \
//     }                                \
//   } while (0)
// #define LOG_PRINT(message, ...)     \
//   do {                              \
//     printf(message, ##__VA_ARGS__); \
//   } while (0)

// int64_t GetShapeSize(const std::vector<int64_t>& shape) {
//   int64_t shapeSize = 1;
//   for (auto i : shape) {
//     shapeSize *= i;
//   }
//   return shapeSize;
// }

// int Init(int32_t deviceId, aclrtStream* stream) {
//   auto ret = aclInit(nullptr);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtSetDevice(deviceId);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
//   ret = aclrtCreateStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
//   return 0;
// }

// template <typename T>
// int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
//                     aclDataType dataType, aclTensor** tensor) {
//   auto size = GetShapeSize(shape) * sizeof(T);
//   auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  
//   ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  
//   std::vector<int64_t> strides(shape.size(), 1);
//   for (int64_t i = shape.size() - 2; i >= 0; i--) {
//     strides[i] = shape[i + 1] * strides[i + 1];
//   }
  
//   *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
//                             shape.data(), shape.size(), *deviceAddr);
//   return 0;
// }

// int main() {
//   // 1. device/stream初始化
//   int32_t deviceId = 0;
//   aclrtStream stream;
//   auto ret = Init(deviceId, &stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
//   // 2. 构造输入与输出
//   std::vector<int64_t> gradOutputShape = {2, 2};
//   std::vector<int64_t> rsqrtOutputShape = {2, 2};
//   std::vector<int64_t> xGradShape = {2, 2};
  
//   void* gradOutputDeviceAddr = nullptr;
//   void* rsqrtOutputDeviceAddr = nullptr;
//   void* xGradDeviceAddr = nullptr;
  
//   aclTensor* gradOutput = nullptr;
//   aclTensor* rsqrtOutput = nullptr;
//   aclTensor* xGrad = nullptr;
  
//   // 修改点 1：使用 int8_t 原生类型。
//   // 设计数值避免超出 [-128, 127] 范围。
//   // 理论公式：res = -0.5 * y^3 * dy
//   // 预期结果：
//   // idx 0: -0.5 * (2^3) * 4 = -16
//   // idx 1: -0.5 * (2^3) * 2 = -8
//   // idx 2: -0.5 * (3^3) * 2 = -27
//   // idx 3: -0.5 * (4^3) * 1 = -32
//   std::vector<int8_t> gradOutputHostData = {4, 2, 2, 1}; // dy
//   std::vector<int8_t> rsqrtOutputHostData = {2, 2, 3, 4}; // y
//   std::vector<int8_t> xGradHostData = {0, 0, 0, 0};
  
//   // 修改点 2：传入 aclDataType::ACL_INT8
//   ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_INT8, &gradOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);

//   ret = CreateAclTensor(rsqrtOutputHostData, rsqrtOutputShape, &rsqrtOutputDeviceAddr, aclDataType::ACL_INT8, &rsqrtOutput);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, aclDataType::ACL_INT8, &xGrad);
//   CHECK_RET(ret == ACL_SUCCESS, return ret);
  
//   // 3. 调用 rsqrt_grad 算子 API
//   uint64_t workspaceSize = 0;
//   aclOpExecutor* executor;
  
//   ret = aclnnRsqrtGradGetWorkspaceSize(rsqrtOutput, gradOutput, xGrad, &workspaceSize, &executor);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
//   void* workspaceAddr = nullptr;
//   if (workspaceSize > 0) {
//     ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
//     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
//   }
  
//   ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
  
//   // 4. 同步等待任务执行结束
//   ret = aclrtSynchronizeStream(stream);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

//   // 5. 获取输出的值并打印
//   auto size = GetShapeSize(xGradShape);
//   // 修改点 3：接收结果的容器使用 int8_t
//   std::vector<int8_t> resultData(size, 0);
//   ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xGradDeviceAddr,
//                     size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
//   CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
//   // 打印结果
//   for (int64_t i = 0; i < size; i++) {
//     // 修改点 4：将 int8_t 转为 int32_t 打印（防止被解释为 ASCII 字符）
//     LOG_PRINT("aclnnRsqrtGrad result[%ld] is: %d\n", i, static_cast<int32_t>(resultData[i]));
//   }
  
//   // 6. 释放资源
//   aclDestroyTensor(gradOutput);
//   aclDestroyTensor(rsqrtOutput);
//   aclDestroyTensor(xGrad);
//   aclrtFree(gradOutputDeviceAddr);
//   aclrtFree(rsqrtOutputDeviceAddr);
//   aclrtFree(xGradDeviceAddr);
//   if (workspaceSize > 0) {
//     aclrtFree(workspaceAddr);
//   }
//   aclrtDestroyStream(stream);
//   aclrtResetDevice(deviceId);
//   aclFinalize();
//   return 0;
// }