/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_reduce_all.h"

int main()
{
    // 1. 初始化
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 2. 准备输入数据 shape=[4, 8], 沿 dim=1 规约, 输出 shape=[4]
    std::vector<int64_t> inputShape = {4, 8};
    std::vector<int64_t> outputShape = {4};
    std::vector<int64_t> reduceDims = {1};
    
    int64_t inputSize = 4 * 8;
    int64_t outputSize = 4;
    
    std::vector<int8_t> inputData(inputSize, 1);  // 全为 true
    inputData[0] = 0;  // 设置一个 false
    std::vector<int8_t> outputData(outputSize, 0);

    // 3. 分配设备内存并拷贝数据
    void* inputDevAddr = nullptr;
    void* outputDevAddr = nullptr;
    aclrtMalloc(&inputDevAddr, inputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&outputDevAddr, outputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(inputDevAddr, inputSize, inputData.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. 创建 Tensor
    std::vector<int64_t> inputStrides = {8, 1};
    std::vector<int64_t> outputStrides = {1};
    
    aclTensor* inputTensor = aclCreateTensor(
        inputShape.data(), inputShape.size(), ACL_INT8,
        inputStrides.data(), 0, ACL_FORMAT_ND,
        inputShape.data(), inputShape.size(), inputDevAddr);
    
    aclTensor* outputTensor = aclCreateTensor(
        outputShape.data(), outputShape.size(), ACL_INT8,
        outputStrides.data(), 0, ACL_FORMAT_ND,
        outputShape.data(), outputShape.size(), outputDevAddr);
    
    aclIntArray* dims = aclCreateIntArray(reduceDims.data(), reduceDims.size());

    // 5. 执行 ReduceAll
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    
    aclnnReduceAllGetWorkspaceSize(inputTensor, dims, false, outputTensor, &workspaceSize, &executor);
    
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // 6. 拷回结果并打印
    aclrtMemcpy(outputData.data(), outputSize, outputDevAddr, outputSize, ACL_MEMCPY_DEVICE_TO_HOST);
    
    std::cout << "ReduceAll 结果: [";
    for (int i = 0; i < outputSize; i++) {
        std::cout << (int)outputData[i];
        if (i < outputSize - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    // 预期输出: [0, 1, 1, 1] (第一行有0，其他行全1)

    // 7. 清理资源
    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outputTensor);
    aclDestroyIntArray(dims);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtFree(inputDevAddr);
    aclrtFree(outputDevAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}