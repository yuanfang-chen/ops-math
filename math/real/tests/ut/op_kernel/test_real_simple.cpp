/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, * WITHOUT WARRANTIES or conditions of any kind, either express or
 * implied. See the License for the specific language governing permissions and limitations under the License.
 */

#include <iostream>
#include <vector>
#include <complex>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn/aclnn.h"

struct TestContext {
    aclrtStream stream;
    void* input_device;
    void* output_device;
    aclnnTensor input_tensor;
    aclnnTensor output_tensor;
    int32_t device_id;
};

aclError InitAcl(int32_t device_id, aclrtStream* stream)
{
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << ret << std::endl;
        return ret;
    }

    ret = aclrtSetDevice(device_id);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << ret << std::endl;
        return ret;
    }

    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError AllocateDeviceMemory(void** input_device, void** output_device, size_t input_size, size_t output_size)
{
    aclError ret = aclrtMalloc(input_device, input_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc for input failed: " << ret << std::endl;
        return ret;
    }

    ret = aclrtMalloc(output_device, output_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc for output failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError CreateTensors(aclnnTensor* input_tensor, aclnnTensor* output_tensor, const std::vector<int64_t>& shape)
{
    aclError ret = aclnnCreateTensor(input_tensor, shape.data(), shape.size(), aclComplex64, ACL_FORMAT_NCHW);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnCreateTensor for input failed: " << ret << std::endl;
        return ret;
    }

    ret = aclnnCreateTensor(output_tensor, shape.data(), shape.size(), aclFloat, ACL_FORMAT_NCHW);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnCreateTensor for output failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError CopyInputToDevice(void* input_device, const std::vector<std::complex<float>>& input_data, size_t input_size)
{
    aclError ret = aclrtMemcpy(input_device, input_data.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy for input failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError SetTensorData(aclnnTensor input_tensor, aclnnTensor output_tensor, void* input_device, void* output_device)
{
    aclError ret = aclnnSetTensorString(&input_tensor, input_device);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnSetTensorString for input failed: " << ret << std::endl;
        return ret;
    }

    ret = aclnnSetTensorString(&output_tensor, output_device);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnSetTensorString for output failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError ExecuteRealOperator(
    aclnnTensor input_tensor, aclnnTensor output_tensor, aclrtStream stream, size_t num_elements)
{
    // Get workspace size
    uint64_t workspace_size = 0;
    aclError ret = aclnnRealGetWorkspaceSize(input_tensor, output_tensor, &workspace_size);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnRealGetWorkspaceSize failed: " << ret << std::endl;
        return ret;
    }

    // Allocate workspace
    void* workspace_device = nullptr;
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace_device, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclrtMalloc for workspace failed: " << ret << std::endl;
            return ret;
        }
    }

    // Execute operator
    ret = aclnnReal(input_tensor, output_tensor, workspace_device, workspace_size, stream);
    if (workspace_device != nullptr) {
        aclrtFree(workspace_device);
    }

    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnReal failed: " << ret << std::endl;
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError CopyOutputToHost(void* output_device, std::vector<float>& output_data, size_t output_size)
{
    aclError ret = aclrtMemcpy(output_data.data(), output_device, output_size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy for output failed: " << ret << std::endl;
        return ret;
    }

    return ACL_SUCCESS;
}

bool VerifyResults(const std::vector<std::complex<float>>& input_data, const std::vector<float>& output_data)
{
    std::cout << "\nOutput (float):" << std::endl;
    int64_t num_elements = static_cast<int64_t>(input_data.size());
    int64_t display_count = std::min(num_elements, static_cast<int64_t>(10));

    for (int64_t i = 0; i < display_count; i++) {
        float expected_real = std::real(input_data[i]);
        float actual_real = output_data[i];
        std::cout << output_data[i] << " (expected: " << expected_real << ")";

        if (std::abs(expected_real - actual_real) > 1e-5) {
            std::cerr << "Mismatch at index " << i << std::endl;
            return false;
        }
    }

    return true;
}

void Cleanup(TestContext* ctx)
{
    aclnnDestroyTensor(&ctx->input_tensor);
    aclnnDestroyTensor(&ctx->output_tensor);
    aclrtFree(ctx->input_device);
    aclrtFree(ctx->output_device);
    aclrtDestroyStream(ctx->stream);
    aclrtResetDevice(ctx->device_id);
    aclFinalize();
}

int main()
{
    // Test configuration
    std::vector<int64_t> shape = {2, 3};
    int64_t num_elements = 1;
    for (auto& dim : shape) {
        num_elements *= dim;
    }

    // Prepare test data
    std::vector<std::complex<float>> input_data(num_elements);
    for (int64_t i = 0; i < num_elements; i++) {
        input_data[i] = std::complex<float>(float(i) + 0.5f, float(i) * 1.0f);
    }

    std::cout << "Test 1: complex64 -> float" << std::endl;
    std::cout << "Input (complex64):" << std::endl;
    int64_t display_count = std::min(num_elements, static_cast<int64_t>(10));
    for (int64_t i = 0; i < display_count; i++) {
        std::cout << input_data[i] << " ";
    }
    std::cout << std::endl;

    // Initialize
    TestContext ctx;
    ctx.device_id = 0;
    ctx.input_device = nullptr;
    ctx.output_device = nullptr;
    ctx.stream = nullptr;

    aclError ret = InitAcl(ctx.device_id, &ctx.stream);
    if (ret != ACL_SUCCESS) {
        return 1;
    }

    // Allocate memory
    size_t input_size = num_elements * sizeof(std::complex<float>);
    size_t output_size = num_elements * sizeof(float);

    ret = AllocateDeviceMemory(&ctx.input_device, &ctx.output_device, input_size, output_size);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Create tensors
    ret = CreateTensors(&ctx.input_tensor, &ctx.output_tensor, shape);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Copy input data
    ret = CopyInputToDevice(ctx.input_device, input_data, input_size);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Set tensor data
    ret = SetTensorData(ctx.input_tensor, ctx.output_tensor, ctx.input_device, ctx.output_device);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Execute operator
    std::vector<float> output_data(num_elements);
    ret = ExecuteRealOperator(ctx.input_tensor, ctx.output_tensor, ctx.stream, num_elements);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Copy output data
    ret = CopyOutputToHost(ctx.output_device, output_data, output_size);
    if (ret != ACL_SUCCESS) {
        Cleanup(ctx);
        return 1;
    }

    // Verify results
    if (!VerifyResults(input_data, output_data)) {
        Cleanup(ctx);
        return 1;
    }

    std::cout << "Test 1 passed!" << std::endl;

    // Cleanup
    Cleanup(ctx);
    return 0;
}
