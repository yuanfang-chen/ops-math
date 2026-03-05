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
#include "aclnn/aclnn.h"

int main()
{
    // Test 1: complex64 to float
    std::cout << "Test 1: complex64 -> float" << std::endl;

    std::vector<int64_t> shape = {2, 3};
    int64_t num_elements = 1;
    for (auto& dim : shape) {
        num_elements *= dim;
    }

    std::vector<std::complex<float>> input_data(num_elements);
    std::vector<float> output_data(num_elements);

    // Fill with test data
    for (int64_t i = 0; i < num_elements; i++) {
        input_data[i] = std::complex<float>(float(i) + 0.5f, float(i) * 1.0f);
    }

    // Print input data
    std::cout << "Input (complex64):" << std::endl;
    for (int64_t i = 0; i < std::min(num_elements, int64_t(10LL); i++) {
        std::cout << input_data[i] << " ";
    }
    std::cout << std::endl;
    
    // Initialize ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << ret << std::endl;
        return 1;
    }
    
    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << ret << std::endl;
        return 1;
    }
    
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << ret << std::endl;
        return 1;
    }
    
    // Allocate device memory
    void* input_device = nullptr;
    void* output_device = nullptr;
    void* workspace_device = nullptr;
    
    size_t input_size = num_elements * sizeof(std::complex<float>);
    size_t output_size = num_elements * sizeof(float);
    size_t workspace_size = 0;
    
    ret = aclrtMalloc(&input_device, input_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc for input failed" << ret << std::endl;
        return 1;
    }
    
    ret = aclrtMalloc(&output_device, output_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc for output failed" << ret << std::endl;
        return 1;
    }
    
    // Copy input data to device
    ret = aclrtMemcpy(input_device, input_data.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy for input failed" << ret << std::endl;
        return 1;
    }
    
    // Call the real operator
    aclnnTensor input_tensor;
    aclnnTensor output_tensor;
    aclnnTensor workspace_tensor = nullptr;
    
    ret = aclnnCreateTensor(&input_tensor, shape.data(), shape.size(), aclComplex64, ACL_FORMAT_NCHW);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnCreateTensor for input failed: " << ret << std::endl;
        return 1;
    }
    
    ret = aclnnCreateTensor(&output_tensor, shape.data(), shape.size(), aclFloat, ACL_FORMAT_NCHW);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnCreateTensor for output failed: " << ret << std::endl;
        return 1;
    }
    
    // Execute the operator
    uint64_t ws_size = 0;
    ret = aclnnRealGetWorkspaceSize(shape.size(), aclFloat, &ws_size);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnRealGetWorkspaceSize failed: " << ret << std::endl;
        return 1;
    }
    
    std::vector<uint8_t> workspace(ws_size, 0);
    
    ret = aclnnReal(workspace_tensor, &ws_size);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnRealGetWorkspaceSize for workspace failed" << ret << std::endl;
        return 1;
    }
    
    ret = aclnnRealGetWorkspaceSize(workspace_tensor.GetData(), &ws_size);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnRealGetWorkspaceSize failed: " << ret << std::endl;
        return 1;
    }
    
    // Set input/output tensors
    ret = aclnnSetTensorString(&input_tensor, input_device);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnSetTensorString for input failed: " << ret << std::endl;
        return 1;
    }
    
    ret = aclnnSetTensorString(&output_tensor, output_device);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnSetTensorString for output failed: " << ret << std::endl;
        return 1;
    }
    
    // Launch kernel
    ret = aclnnReal(input_tensor, output_tensor, workspace_tensor, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnReal failed: " << ret << std::endl;
        return 1;
    }
    
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << ret << std::endl;
        return 1;
    }
    
    // Get output data from device
    ret = aclnnGetTensorString(&output_tensor, output_device);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnGetTensorString for output failed: " << ret << std::endl;
        return 1;
    }
    
    ret = aclrtMemcpy(output_data.data(), output_device, output_size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy for output failed: " << ret << std::endl;
        return 1;
    }
    
    // Verify results
    std::cout << "\nOutput (float):" << std::endl;
    for (int64_t i = 0; i < std::min(num_elements, int64_t(10LL); i++) {
        float expected_real = std::real(input_data[i]);
        float actual_real = output_data[i];
        std::cout << output_data[i] << " (expected: " << expected_real << ", actual: " << actual_real << ")";
        if (std::abs(expected_real - actual_real) > 1e-5) {
            std::cerr << "Mismatch at index " << i << std::endl;
            return 1;
        }
    }
    std::cout << "Test 1 passed!" << std::endl;
    
    // Clean up
    aclnnDestroyTensor(&input_tensor);
    aclnnDestroyTensor(&output_tensor);
    aclrtFree(input_device);
    aclrtFree(output_device);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    return 0;
