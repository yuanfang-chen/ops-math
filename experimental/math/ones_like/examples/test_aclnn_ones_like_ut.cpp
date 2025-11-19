/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_ones.h"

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
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    LOG_PRINT("size:%d\n", size);
    for (int64_t i = 0; i < size; i++) {
        if(resultData[i] != 1.f) {
            LOG_PRINT("error result[%ld] is: %f\n", i, resultData[i]);
            break;
        }
    }
}

#define MEMCOPY_DEVICE_TO_HOST     auto ret = aclrtMemcpy(\
        resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),\
        ACL_MEMCPY_DEVICE_TO_HOST);\
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);

void CheckOutResult(std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType)
{
    auto size = GetShapeSize(shape);
    
    switch(dataType){
        case aclDataType::ACL_FLOAT:{
            std::vector<float> resultData(size, 0);
            MEMCOPY_DEVICE_TO_HOST;
            for (int64_t i = 0; i < size; i++) {
                if(resultData[i] != 1.f) {
                    LOG_PRINT("fp32 error result[%ld] is: %f\n", i, resultData[i]);
                    break;
                }
            }
            LOG_PRINT("float check finish!\n");
        }break;
        case aclDataType::ACL_INT32:{
            std::vector<int32_t> resultData(size, 0);
            MEMCOPY_DEVICE_TO_HOST;
            for (int64_t i = 0; i < size; i++) {
                if(resultData[i] != 1) {
                    LOG_PRINT("int32 error result[%ld] is: %d\n", i, resultData[i]);
                    break;
                }
            }
            LOG_PRINT("int32 check finish!\n");
        }break;
        case aclDataType::ACL_FLOAT16:{
            std::vector<uint16_t> resultData(size, 0);
            MEMCOPY_DEVICE_TO_HOST;
            for (int64_t i = 0; i < size; i++) {
                if(resultData[i] != 0x3C00) {
                    LOG_PRINT("fp16 error result[%ld] is: 0x%x\n", i, resultData[i]);
                    break;
                }
            }
            LOG_PRINT("fp16 check finish!\n");
        }break;
        case aclDataType::ACL_BF16:{
            std::vector<uint16_t> resultData(size, 0);
            MEMCOPY_DEVICE_TO_HOST;
            for (int64_t i = 0; i < size; i++) {
                if(resultData[i] != 0x3F80) {
                    LOG_PRINT("bf16 error result[%ld] is: 0x%x\n", i, resultData[i]);
                    break;
                }
            }
            LOG_PRINT("bf16 check finish!\n");
        }break;
        case aclDataType::ACL_INT8:
        case aclDataType::ACL_UINT8:
        case aclDataType::ACL_BOOL:{
            std::vector<uint8_t> resultData(size, 0);
            MEMCOPY_DEVICE_TO_HOST;
            for (int64_t i = 0; i < size; i++) {
                if(resultData[i] != 1) {
                    LOG_PRINT("int8 error result[%ld] is: %d\n", i, resultData[i]);
                    break;
                }
            }
            LOG_PRINT("int8/uint8/bool check finish!\n");
        }break;
        default:
            LOG_PRINT("not support type\n");
        break;
    }

    

}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

int GetEleSize(aclDataType dataType){
    int size = 0;
    switch(dataType){
        case aclDataType::ACL_FLOAT:
        case aclDataType::ACL_INT32:
            size = 4;
        break;
        case aclDataType::ACL_FLOAT16:
        case aclDataType::ACL_BF16:
            size = 2;
        break;
        case aclDataType::ACL_INT8:
        case aclDataType::ACL_UINT8:
        case aclDataType::ACL_BOOL:
            size = 1;
        break;
        default:
            size = 1;
        break;
    }
    return size;
}
int CreateAclTensor(
    const std::vector<uint8_t>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * GetEleSize(dataType);    //TODO:
    // 2. 申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 3. 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int32_t deviceId = 0;
aclrtStream stream;
static int init(){
    // 1. 调用acl进行device/stream初始化
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    return 0;
}

static int release(){
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    // 9. acl去初始化
    aclFinalize();
    return 0;
}

int run_ones_like(aclDataType dtype, std::vector<int64_t> shape)
{
    int32_t total_size = 1;
    for(int i = 0;i<shape.size();i++){
        total_size*=shape[i];
    }


    // 2. 构造输入与输出，需要根据API的接口自定义构造
    aclTensor* selfX = nullptr;
    void* selfXDeviceAddr = nullptr;
    std::vector<int64_t> selfXShape = shape;
    std::vector<uint8_t> selfXHostData(total_size*4, 2);
    auto ret = CreateAclTensor(selfXHostData, selfXShape, &selfXDeviceAddr, dtype, &selfX);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = shape;
    std::vector<uint8_t> outHostData(total_size*4, 2);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, dtype, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 4. 调用aclnnOnesLike第一段接口
    ret = aclnnInplaceOneGetWorkspaceSize(out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceOneGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 5. 调用aclnnOnesLike第二段接口
    ret = aclnnInplaceOne(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceOne failed. ERROR: %d\n", ret); return ret);

    // 6. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 
    // printf("out addr:0x%llx\n", (uint64_t)outDeviceAddr);
    CheckOutResult(outShape, &outDeviceAddr, dtype);

    // 7. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(selfX);
    aclDestroyTensor(out);

    // 8. 释放device资源
    aclrtFree(selfXDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }


    return 0;
}

int main(){
    init();
    aclDataType type_list[] = {aclDataType::ACL_FLOAT, aclDataType::ACL_INT32, aclDataType::ACL_FLOAT16, aclDataType::ACL_BF16, aclDataType::ACL_INT8, aclDataType::ACL_UINT8, aclDataType::ACL_BOOL};
    uint32_t shape_list[][4] = {
        {32,4,4,4},
        {1,1,32,4},
        {1,1,23,177},
        {1,23,177,7},
        {1,1,17,3333},
        {1,1,7,1033},
        {1,1,1024,1024}
    };

    for(int i =0;i<7;i++){
        aclDataType dtype = type_list[i];
        for(int j =0;j<7;j++){
            std::vector<int64_t> shape = {shape_list[j][0],shape_list[j][1],shape_list[j][2],shape_list[j][3]};
            run_ones_like(dtype, shape);
        }
    }
    release();
}