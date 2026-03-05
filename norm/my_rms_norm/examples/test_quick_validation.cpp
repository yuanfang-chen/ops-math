/**
 * MyRmsNorm Quick Validation Test - FP16/FP32
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_my_rms_norm.h"

int main()
{
    // Initialize ACL
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << ret << std::endl;
        return 1;
    }
    
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << ret << std::endl;
        aclFinalize();
        return 1;
    }
    
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << ret << std::endl;
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    
    // Test 1: FP32 (2, 1024)
    {
        std::cout << "\n=== Test 1: FP32 (2, 1024) ===" << std::endl;
        int64_t batchSize = 2;
        int64_t hiddenSize = 1024;
        double epsilon = 1e-6;
        
        std::vector<int64_t> shape = {batchSize, hiddenSize};
        std::vector<float> xHost(batchSize * hiddenSize);
        std::vector<float> wHost(hiddenSize);
        std::vector<float> yHost(batchSize * hiddenSize, 0);
        
        for (int i = 0; i < batchSize * hiddenSize; i++) {
            xHost[i] = (i % 100 - 50) / 100.0f;
        }
        for (int i = 0; i < hiddenSize; i++) {
            wHost[i] = (i % 10 + 1) / 10.0f;
        }
        
        // Compute golden
        std::vector<float> golden(batchSize * hiddenSize);
        for (int b = 0; b < batchSize; b++) {
            double var = 0.0;
            for (int h = 0; h < hiddenSize; h++) {
                double val = xHost[b * hiddenSize + h];
                var += val * val;
            }
            var /= hiddenSize;
            double invRms = 1.0 / std::sqrt(var + epsilon);
            for (int h = 0; h < hiddenSize; h++) {
                int idx = b * hiddenSize + h;
                golden[idx] = xHost[idx] * invRms * wHost[h];
            }
        }
        
        // Create tensors
        void *xDev, *wDev, *yDev;
        aclrtMalloc(&xDev, xHost.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&wDev, wHost.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&yDev, yHost.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        
        aclrtMemcpy(xDev, xHost.size() * sizeof(float), xHost.data(), xHost.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(wDev, wHost.size() * sizeof(float), wHost.data(), wHost.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        
        std::vector<int64_t> strides = {hiddenSize, 1};
        aclTensor *xTensor = aclCreateTensor(shape.data(), 2, ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(), 2, xDev);
        aclTensor *wTensor = aclCreateTensor(&hiddenSize, 1, ACL_FLOAT, &strides[1], 0, ACL_FORMAT_ND, &hiddenSize, 1, wDev);
        aclTensor *yTensor = aclCreateTensor(shape.data(), 2, ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(), 2, yDev);
        
        // Execute
        uint64_t wsSize = 0;
        aclOpExecutor *executor = nullptr;
        ret = aclnnMyRmsNormGetWorkspaceSize(xTensor, wTensor, epsilon, yTensor, &wsSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::cerr << "GetWorkspaceSize failed: " << ret << std::endl;
            return 1;
        }
        
        void *workspace = nullptr;
        if (wsSize > 0) {
            aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        
        ret = aclnnMyRmsNorm(workspace, wsSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclnnMyRmsNorm failed: " << ret << std::endl;
            return 1;
        }
        
        aclrtSynchronizeStream(stream);
        
        // Get result
        aclrtMemcpy(yHost.data(), yHost.size() * sizeof(float), yDev, yHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        
        // Compare
        double maxDiff = 0.0;
        for (size_t i = 0; i < golden.size(); i++) {
            double diff = std::abs(yHost[i] - golden[i]);
            if (diff > maxDiff) maxDiff = diff;
        }
        
        std::cout << "Max Diff: " << maxDiff << std::endl;
        std::cout << "Result: " << (maxDiff < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;
        
        // Cleanup
        aclDestroyTensor(xTensor);
        aclDestroyTensor(wTensor);
        aclDestroyTensor(yTensor);
        aclrtFree(xDev);
        aclrtFree(wDev);
        aclrtFree(yDev);
        if (workspace) aclrtFree(workspace);
    }
    
    // Test 2: FP16 (2, 1024)
    {
        std::cout << "\n=== Test 2: FP16 (2, 1024) ===" << std::endl;
        int64_t batchSize = 2;
        int64_t hiddenSize = 1024;
        double epsilon = 1e-6;
        
        std::vector<int64_t> shape = {batchSize, hiddenSize};
        std::vector<aclFloat16> xHost(batchSize * hiddenSize);
        std::vector<aclFloat16> wHost(hiddenSize);
        std::vector<aclFloat16> yHost(batchSize * hiddenSize, aclFloatToFloat16(0.0f));
        
        for (int i = 0; i < batchSize * hiddenSize; i++) {
            xHost[i] = aclFloatToFloat16((i % 100 - 50) / 100.0f);
        }
        for (int i = 0; i < hiddenSize; i++) {
            wHost[i] = aclFloatToFloat16((i % 10 + 1) / 10.0f);
        }
        
        // Compute golden in FP32
        std::vector<float> golden(batchSize * hiddenSize);
        for (int b = 0; b < batchSize; b++) {
            double var = 0.0;
            for (int h = 0; h < hiddenSize; h++) {
                double val = aclFloat16ToFloat(xHost[b * hiddenSize + h]);
                var += val * val;
            }
            var /= hiddenSize;
            double invRms = 1.0 / std::sqrt(var + epsilon);
            for (int h = 0; h < hiddenSize; h++) {
                int idx = b * hiddenSize + h;
                float x = aclFloat16ToFloat(xHost[idx]);
                float w = aclFloat16ToFloat(wHost[h]);
                golden[idx] = x * invRms * w;
            }
        }
        
        // Create tensors
        void *xDev, *wDev, *yDev;
        aclrtMalloc(&xDev, xHost.size() * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&wDev, wHost.size() * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&yDev, yHost.size() * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
        
        aclrtMemcpy(xDev, xHost.size() * sizeof(aclFloat16), xHost.data(), xHost.size() * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(wDev, wHost.size() * sizeof(aclFloat16), wHost.data(), wHost.size() * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);
        
        std::vector<int64_t> strides = {hiddenSize, 1};
        aclTensor *xTensor = aclCreateTensor(shape.data(), 2, ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND, shape.data(), 2, xDev);
        aclTensor *wTensor = aclCreateTensor(&hiddenSize, 1, ACL_FLOAT16, &strides[1], 0, ACL_FORMAT_ND, &hiddenSize, 1, wDev);
        aclTensor *yTensor = aclCreateTensor(shape.data(), 2, ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND, shape.data(), 2, yDev);
        
        // Execute
        uint64_t wsSize = 0;
        aclOpExecutor *executor = nullptr;
        ret = aclnnMyRmsNormGetWorkspaceSize(xTensor, wTensor, epsilon, yTensor, &wsSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::cerr << "GetWorkspaceSize failed: " << ret << std::endl;
            return 1;
        }
        
        void *workspace = nullptr;
        if (wsSize > 0) {
            aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        
        ret = aclnnMyRmsNorm(workspace, wsSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclnnMyRmsNorm failed: " << ret << std::endl;
            return 1;
        }
        
        aclrtSynchronizeStream(stream);
        
        // Get result
        aclrtMemcpy(yHost.data(), yHost.size() * sizeof(aclFloat16), yDev, yHost.size() * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
        
        // Compare
        double maxDiff = 0.0;
        for (size_t i = 0; i < golden.size(); i++) {
            float result = aclFloat16ToFloat(yHost[i]);
            double diff = std::abs(result - golden[i]);
            if (diff > maxDiff) maxDiff = diff;
        }
        
        std::cout << "Max Diff: " << maxDiff << std::endl;
        std::cout << "Result: " << (maxDiff < 1e-2 ? "✅ PASS" : "❌ FAIL") << std::endl;
        
        // Cleanup
        aclDestroyTensor(xTensor);
        aclDestroyTensor(wTensor);
        aclDestroyTensor(yTensor);
        aclrtFree(xDev);
        aclrtFree(wDev);
        aclrtFree(yDev);
        if (workspace) aclrtFree(workspace);
    }
    
    std::cout << "\n=== All tests completed ===" << std::endl;
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    return 0;
}
