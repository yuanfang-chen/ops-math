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
#include "aclnn/aclnn_base.h"
#include "aclnn_rms_norm.h"

#define CHECK_ACL(expr) \
    do { \
        aclnnStatus ret = (expr); \
        if (ret != ACLNN_SUCCESS) { \
            std::cerr << "ACLNN error: " << ret << " at line " << __LINE__ << std::endl; \
            return ret; \
        } \
    } while (0)

int main()
{
    const int64_t batchSize = 2;
    const int64_t hiddenSize = 1024;
    const double epsilon = 1e-6;
    
    aclrtContext context;
    aclrtStream stream;
    
    aclError aclRet = aclInit(nullptr);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << aclRet << std::endl;
        return -1;
    }
    
    aclRet = aclrtSetDevice(0);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << aclRet << std::endl;
        aclFinalize();
        return -1;
    }
    
    aclRet = aclrtCreateStream(&stream);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << aclRet << std::endl;
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }
    
    std::vector<int64_t> xShape = {batchSize, hiddenSize};
    std::vector<int64_t> weightShape = {hiddenSize};
    std::vector<int64_t> yShape = {batchSize, hiddenSize};
    
    aclTensor* xTensor = nullptr;
    aclTensor* weightTensor = nullptr;
    aclTensor* yTensor = nullptr;
    
    std::cout << "RmsNorm test setup complete" << std::endl;
    std::cout << "Batch size: " << batchSize << std::endl;
    std::cout << "Hidden size: " << hiddenSize << std::endl;
    std::cout << "Epsilon: " << epsilon << std::endl;
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    CHECK_ACL(aclnnRmsNormGetWorkspaceSize(xTensor, weightTensor, epsilon, yTensor, 
                                           &workspaceSize, &executor));
    
    std::cout << "Workspace size: " << workspaceSize << std::endl;
    
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclRet = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (aclRet != ACL_SUCCESS) {
            std::cerr << "aclrtMalloc workspace failed: " << aclRet << std::endl;
            aclrtDestroyStream(stream);
            aclrtResetDevice(0);
            aclFinalize();
            return -1;
        }
    }
    
    CHECK_ACL(aclnnRmsNorm(workspace, workspaceSize, executor, stream));
    
    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << aclRet << std::endl;
    } else {
        std::cout << "RmsNorm executed successfully!" << std::endl;
    }
    
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    std::cout << "Test completed!" << std::endl;
    return 0;
}
