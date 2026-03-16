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
 #include "aclnn_ops_math_custom.h"
 
 // 1. 使用 CANN 官方的半精度类型
 using DataType = aclFloat16;
 
 #define CHECK_RET(cond, return_expr) \
     do {                             \
         if (!(cond)) {               \
             return_expr;             \
         }                            \
     } while (0)
 
 #define LOG_PRINT(message, ...)         \
     do {                                \
         printf(message, ##__VA_ARGS__); \
     } while (0)
 
 int64_t GetShapeSize(const std::vector<int64_t>& shape)
 {
     int64_t shapeSize = 1;
     for (auto i : shape) {
         shapeSize *= i;
     }
     return shapeSize;
 }
 
 void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
 {
     auto size = GetShapeSize(shape);
     // 修复点: 初始化时也使用 aclFloatToFloat16 避免类型转换报错
     std::vector<DataType> resultData(size, aclFloatToFloat16(0.0f));
     auto ret = aclrtMemcpy(
         resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
         ACL_MEMCPY_DEVICE_TO_HOST);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
     for (int64_t i = 0; i < size; i++) {
          // 修复点: 打印时转回 float 格式
          LOG_PRINT("gradIn result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));       
     }
 }
 
 int Init(int32_t deviceId, aclrtStream* stream)
 {
     auto ret = aclInit(nullptr);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
     ret = aclrtSetDevice(deviceId);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
     ret = aclrtCreateStream(stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
     return 0;
 }
 
 template <typename T>
 int CreateAclTensor(
     const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
     aclTensor** tensor)
 {
     auto size = GetShapeSize(shape) * sizeof(T);
     auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
     
     ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
 
     std::vector<int64_t> strides(shape.size(), 1);
     for (int64_t i = shape.size() - 2; i >= 0; i--) {
         strides[i] = shape[i + 1] * strides[i + 1];
     }
 
     *tensor = aclCreateTensor(
         shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
         *deviceAddr);
     return 0;
 }
 
 int main()
 {
     // 1. 调用acl进行device/stream初始化
     int32_t deviceId = 0;
     aclrtStream stream;
     auto ret = Init(deviceId, &stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
 
     // 2. 构造输入与输出
     // 输入1: gradOut (反向传播传过来的梯度)
     aclTensor* gradOut = nullptr;
     void* gradOutDeviceAddr = nullptr;
     std::vector<int64_t> gradOutShape = {1, 1, 3, 4};
     // 修复点: 转换为 FP16 数值
     std::vector<DataType> gradOutHostData(12, aclFloatToFloat16(3.0f)); 
     // 修复点: 使用 ACL_FLOAT16 枚举
     ret = CreateAclTensor(gradOutHostData, gradOutShape, &gradOutDeviceAddr, aclDataType::ACL_FLOAT16, &gradOut);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
 
     LOG_PRINT("--- 验证 gradOut 输入数据 --- \n");
     PrintOutResult(gradOutShape, &gradOutDeviceAddr);
 
     // 输入2: out (正向 rsqrt 的输出结果)
     aclTensor* out = nullptr;
     void* outDeviceAddr = nullptr;
     std::vector<int64_t> outShape = {1, 1, 3, 4};
     // 修复点: 转换为 FP16 数值
     std::vector<DataType> outHostData(12, aclFloatToFloat16(2.0f)); 
     // 修复点: 使用 ACL_FLOAT16 枚举
     ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
 
     // 输出: gradIn (计算得到当前层的梯度)
     aclTensor* gradIn = nullptr;
     void* gradInDeviceAddr = nullptr;
     std::vector<int64_t> gradInShape = {1, 1, 3, 4};
     // 修复点: 转换为 FP16 数值
     std::vector<DataType> gradInHostData(12, aclFloatToFloat16(0.0f)); 
     // 修复点: 使用 ACL_FLOAT16 枚举
     ret = CreateAclTensor(gradInHostData, gradInShape, &gradInDeviceAddr, aclDataType::ACL_FLOAT16, &gradIn);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
 
     // 3. 调用CANN算子库API
     uint64_t workspaceSize = 0;
     aclOpExecutor* executor;
 
     LOG_PRINT("Before GetWorkspaceSize: gradOut=%p, out=%p, gradIn=%p\n", (void*)gradOut, (void*)out, (void*)gradIn);
     
     // 4. 调用 aclnnRsqrtGrad 第一段接口 (注意: 顺序是 out, gradOut, gradIn)
     ret = aclnnRsqrtGradGetWorkspaceSize(out, gradOut, gradIn, &workspaceSize, &executor);
     LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize returned %d, workspaceSize=%llu, executor=%p\n",
           ret, (unsigned long long)workspaceSize, (void*)executor);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
 
     // 根据第一段接口计算出的workspaceSize申请device内存
     void* workspaceAddr = nullptr;
     if (workspaceSize > static_cast<uint64_t>(0)) {
         ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
         CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
     }
 
     // 5. 调用 aclnnRsqrtGrad 第二段接口
     ret = aclnnRsqrtGrad(workspaceAddr, workspaceSize, executor, stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRsqrtGrad failed. ERROR: %d\n", ret); return ret);
 
     // 6. 同步等待任务执行结束
     ret = aclrtSynchronizeStream(stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
 
     // 7. 获取输出的值，将device侧内存上的结果拷贝至host侧
     LOG_PRINT("--- 最终输出 gradIn 数据 --- \n");
     PrintOutResult(gradInShape, &gradInDeviceAddr);
 
     // 8. 释放aclTensor
     aclDestroyTensor(gradOut);
     aclDestroyTensor(out);
     aclDestroyTensor(gradIn);
 
     // 9. 释放device资源
     aclrtFree(gradOutDeviceAddr);
     aclrtFree(outDeviceAddr);
     aclrtFree(gradInDeviceAddr);
     if (workspaceSize > static_cast<uint64_t>(0)) {
         aclrtFree(workspaceAddr);
     }
     aclrtDestroyStream(stream);
     aclrtResetDevice(deviceId);
 
     // 10. acl去初始化
     aclFinalize();
 
     return 0;
 }