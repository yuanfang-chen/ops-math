#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include "acl/acl.h"
#include "aclnn_log_add_exp.h"

int main() {
    // Test shapes: 256K, 1M, 4M elements
    std::vector<std::pair<std::string, std::vector<int64_t>>> testCases = {
        {"256K_elements", {256, 1024}},
        {"1M_elements", {1024, 1024}},
        {"4M_elements", {2048, 2048}}
    };

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::cout << "========================================\n";
    std::cout << "LogAddExp Large Shape Bandwidth Test\n";
    std::cout << "Ascend 910B HBM bandwidth: 900 GB/s\n";
    std::cout << "========================================\n\n";

    for (const auto& [name, shape] : testCases) {
        int64_t elemCount = shape[0] * shape[1];
        size_t dataSize = elemCount * sizeof(float);
        
        std::cout << "Test: " << name << " [" << shape[0] << ", " << shape[1] << "]\n";
        std::cout << "  Elements: " << elemCount << "\n";
        std::cout << "  Data size: " << (dataSize / 1024.0 / 1024.0) << " MB per tensor\n";
        std::cout << "  Total memory: " << (dataSize * 3 / 1024.0 / 1024.0) << " MB (2 read + 1 write)\n";

        // Allocate memory
        void *xDev, *yDev, *outDev;
        aclrtMalloc(&xDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&yDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&outDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);

        // Create tensors
        aclTensor* xTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                             aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), xDev);
        aclTensor* yTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                             aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), yDev);
        aclTensor* outTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                               aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), outDev);

        // Get workspace
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        aclnnLogAddExpGetWorkspaceSize(xTensor, yTensor, outTensor, &workspaceSize, &executor);
        
        void* workspace = nullptr;
        if (workspaceSize > 0) {
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        // Warmup
        for (int i = 0; i < 3; i++) {
            aclnnLogAddExp(workspace, workspaceSize, executor, stream);
            aclrtSynchronizeStream(stream);
        }

        // Performance test
        const int iterations = 10;
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < iterations; i++) {
            aclnnLogAddExp(workspace, workspaceSize, executor, stream);
        }
        aclrtSynchronizeStream(stream);
        
        auto end = std::chrono::high_resolution_clock::now();
        double totalTime = std::chrono::duration<double, std::milli>(end - start).count();
        double avgTime = totalTime / iterations;

        // Calculate metrics
        double totalMemoryMB = dataSize * 3 / 1024.0 / 1024.0;
        double bandwidthMBps = totalMemoryMB / (avgTime / 1000.0);
        double bandwidthGBps = bandwidthMBps / 1024.0;
        double throughput = elemCount / (avgTime / 1000.0);
        double utilization = (bandwidthGBps / 900.0) * 100.0;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Average latency: " << avgTime << " ms\n";
        std::cout << "  Throughput: " << std::scientific << std::setprecision(2) << throughput << " elements/s\n";
        std::cout << "  Memory bandwidth: " << std::fixed << std::setprecision(2) << bandwidthGBps << " GB/s\n";
        std::cout << "  Bandwidth utilization: " << utilization << "%\n\n";

        // Cleanup
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(xTensor);
        aclDestroyTensor(yTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(xDev);
        aclrtFree(yDev);
        aclrtFree(outDev);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    return 0;
}
