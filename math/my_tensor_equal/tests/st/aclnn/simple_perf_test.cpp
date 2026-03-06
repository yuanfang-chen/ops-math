/**
 * Simple performance test for my_tensor_equal operator
 * Test a single scenario with large tensor to get performance metrics
 */

#include <iostream>
#include <vector>
#include <chrono>
#include "acl/acl.h"
#include "aclnn_my_tensor_equal.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    int64_t shapeSize = GetShapeSize(shape);
    int64_t size = shapeSize * sizeof(T);
    
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, 
              std::cerr << "aclrtMalloc failed: " << ret << std::endl; 
              return ret);

    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, 
                  std::cerr << "aclrtMemcpy failed: " << ret << std::endl; 
                  return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    
    return ACL_SUCCESS;
}

int main() {
    std::cout << "=== Simple Performance Test for my_tensor_equal ===" << std::endl;
    
    // Initialize ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed: " << ret << std::endl;
        return 1;
    }
    std::cout << "[OK] ACL initialized" << std::endl;
    
    // Set device
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed: " << ret << std::endl;
        aclFinalize();
        return 1;
    }
    std::cout << "[OK] Device set to 0" << std::endl;
    
    // Create stream
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed: " << ret << std::endl;
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    std::cout << "[OK] Stream created" << std::endl;
    
    // Test configuration: FP32, 4096x4096 (large tensor for perf test)
    std::vector<int64_t> shape = {4096, 4096};
    int64_t shapeSize = GetShapeSize(shape);
    aclDataType dtype = ACL_FLOAT;
    
    std::cout << "\n[INFO] Test configuration:" << std::endl;
    std::cout << "  Shape: (4096, 4096)" << std::endl;
    std::cout << "  DType: FP32" << std::endl;
    std::cout << "  Size: " << shapeSize << " elements (" 
              << (shapeSize * sizeof(float) / 1024.0 / 1024.0) << " MB)" << std::endl;
    
    // Create host data
    std::vector<float> hostX(shapeSize, 1.0f);
    std::vector<float> hostY(shapeSize, 1.0f);
    // Use uint8_t for BOOL since vector<bool> doesn't support .data()
    std::vector<uint8_t> hostOut(1, 0);
    
    // Create device tensors
    void* deviceX = nullptr;
    void* deviceY = nullptr;
    void* deviceOut = nullptr;
    aclTensor* tensorX = nullptr;
    aclTensor* tensorY = nullptr;
    aclTensor* tensorOut = nullptr;
    
    // Workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspace = nullptr;
    
    std::cout << "\n[INFO] Creating tensors..." << std::endl;
    
    ret = CreateAclTensor(hostX, shape, &deviceX, dtype, &tensorX);
    if (ret != ACL_SUCCESS) {
        std::cerr << "Failed to create tensor X" << std::endl;
        goto CLEANUP;
    }
    std::cout << "[OK] Tensor X created" << std::endl;
    
    ret = CreateAclTensor(hostY, shape, &deviceY, dtype, &tensorY);
    if (ret != ACL_SUCCESS) {
        std::cerr << "Failed to create tensor Y" << std::endl;
        goto CLEANUP;
    }
    std::cout << "[OK] Tensor Y created" << std::endl;
    
    // Create output tensor (BOOL, shape [1])
    ret = CreateAclTensor(hostOut, {1}, &deviceOut, ACL_BOOL, &tensorOut);
    if (ret != ACL_SUCCESS) {
        std::cerr << "Failed to create output tensor" << std::endl;
        goto CLEANUP;
    }
    std::cout << "[OK] Output tensor created" << std::endl;
    
    // Get workspace size
    std::cout << "\n[INFO] Getting workspace size..." << std::endl;
    ret = aclnnMyTensorEqualGetWorkspaceSize(tensorX, tensorY, tensorOut, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnMyTensorEqualGetWorkspaceSize failed: " << ret << std::endl;
        goto CLEANUP;
    }
    std::cout << "[OK] Workspace size: " << workspaceSize << " bytes" << std::endl;
    
    // Allocate workspace
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclrtMalloc workspace failed: " << ret << std::endl;
            goto CLEANUP;
        }
        std::cout << "[OK] Workspace allocated" << std::endl;
    }
    
    // Warmup runs (to ensure cache warm-up)
    std::cout << "\n[INFO] Running warmup (10 iterations)..." << std::endl;
    for (int i = 0; i < 10; i++) {
        ret = aclnnMyTensorEqual(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "Warmup iteration " << i << " failed: " << ret << std::endl;
            goto CLEANUP;
        }
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed after warmup: " << ret << std::endl;
        goto CLEANUP;
    }
    std::cout << "[OK] Warmup completed" << std::endl;
    
    // Performance measurement (100 iterations)
    std::cout << "\n[INFO] Running performance test (100 iterations)..." << std::endl;
    {
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < 100; i++) {
            ret = aclnnMyTensorEqual(workspace, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                std::cerr << "Performance iteration " << i << " failed: " << ret << std::endl;
                goto CLEANUP;
            }
        }
        
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclrtSynchronizeStream failed: " << ret << std::endl;
            goto CLEANUP;
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        double avgTimeMs = duration.count() / 100.0 / 1000.0;  // Convert to ms per iteration
        
        std::cout << "[OK] Performance test completed" << std::endl;
        std::cout << "\n=== Performance Results ===" << std::endl;
        std::cout << "Total time (100 iterations): " << duration.count() / 1000.0 << " ms" << std::endl;
        std::cout << "Average time per iteration: " << avgTimeMs << " ms" << std::endl;
        std::cout << "Throughput: " << (shapeSize * sizeof(float) * 2 / 1024.0 / 1024.0 / 1024.0) / (avgTimeMs / 1000.0) 
                  << " GB/s" << std::endl;
        
        std::cout << "\n=== Test Passed ===" << std::endl;
    }
    
CLEANUP:
    if (workspace) {
        aclrtFree(workspace);
    }
    if (tensorX) {
        aclDestroyTensor(tensorX);
    }
    if (tensorY) {
        aclDestroyTensor(tensorY);
    }
    if (tensorOut) {
        aclDestroyTensor(tensorOut);
    }
    if (deviceX) {
        aclrtFree(deviceX);
    }
    if (deviceY) {
        aclrtFree(deviceY);
    }
    if (deviceOut) {
        aclrtFree(deviceOut);
    }
    if (stream) {
        aclrtDestroyStream(stream);
    }
    
    aclrtResetDevice(0);
    aclFinalize();
    
    return (ret == ACL_SUCCESS) ? 0 : 1;
}
