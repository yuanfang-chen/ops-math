/**
 * LogAddExp Large Shape Bandwidth Test
 *
 * Test large shapes to measure actual bandwidth utilization:
 * - 256K elements: [256, 1024]
 * - 1M elements: [1024, 1024]
 * - 4M elements: [2048, 2048]
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include "acl/acl.h"
#include "aclnn_log_add_exp.h"

class PerfTimer {
public:
    void Start() {
        start_ = std::chrono::high_resolution_clock::now();
    }

    double Stop() {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end - start_;
        return duration.count();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_;
};

struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
};

int64_t GetElementCount(const std::vector<int64_t>& shape) {
    int64_t count = 1;
    for (auto dim : shape) count *= dim;
    return count;
}

size_t GetDtypeSize(aclDataType dtype) {
    return (dtype == ACL_FLOAT) ? 4 : 2;
}

const char* GetDtypeName(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT: return "fp32";
        case ACL_FLOAT16: return "fp16";
        case ACL_BF16: return "bf16";
        default: return "unknown";
    }
}

bool RunBandwidthTest(const TestCase& tc, aclrtStream stream) {
    std::cout << "\n========================================\n";
    std::cout << "Test: " << tc.name << "\n";
    std::cout << "========================================\n";

    int64_t elemCount = GetElementCount(tc.shape);
    size_t dtypeSize = GetDtypeSize(tc.dtype);
    size_t dataSize = elemCount * dtypeSize;

    std::cout << "Shape: [";
    for (size_t i = 0; i < tc.shape.size(); ++i) {
        std::cout << tc.shape[i];
        if (i < tc.shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]\n";
    std::cout << "Dtype: " << GetDtypeName(tc.dtype) << "\n";
    std::cout << "Elements: " << elemCount << "\n";
    std::cout << "Data size per tensor: " << (dataSize / 1024.0 / 1024.0) << " MB\n";
    std::cout << "Total memory access: " << (dataSize * 3 / 1024.0 / 1024.0) << " MB (2 read + 1 write)\n";

    // Allocate host memory
    std::vector<float> xHost(elemCount);
    std::vector<float> yHost(elemCount);
    std::vector<float> outHost(elemCount);

    // Initialize data
    for (int64_t i = 0; i < elemCount; ++i) {
        xHost[i] = (rand() % 200 - 100) / 10.0f;
        yHost[i] = (rand() % 200 - 100) / 10.0f;
    }

    // Allocate device memory
    void* xDev = nullptr;
    void* yDev = nullptr;
    void* outDev = nullptr;

    if (aclrtMalloc(&xDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "Failed to allocate x device memory\n";
        return false;
    }
    if (aclrtMalloc(&yDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "Failed to allocate y device memory\n";
        aclrtFree(xDev);
        return false;
    }
    if (aclrtMalloc(&outDev, dataSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "Failed to allocate out device memory\n";
        aclrtFree(xDev);
        aclrtFree(yDev);
        return false;
    }

    // Copy data to device
    if (tc.dtype == ACL_FLOAT) {
        aclrtMemcpy(xDev, dataSize, xHost.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(yDev, dataSize, yHost.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // For fp16/bf16, need conversion (simplified: just copy as fp32 for now)
        aclrtMemcpy(xDev, dataSize, xHost.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(yDev, dataSize, yHost.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // Create tensors
    aclTensor* xTensor = aclCreateTensor(tc.shape.data(), tc.shape.size(), tc.dtype, nullptr, 0,
                                         aclFormat::ACL_FORMAT_ND, tc.shape.data(), tc.shape.size(), xDev);
    aclTensor* yTensor = aclCreateTensor(tc.shape.data(), tc.shape.size(), tc.dtype, nullptr, 0,
                                         aclFormat::ACL_FORMAT_ND, tc.shape.data(), tc.shape.size(), yDev);
    aclTensor* outTensor = aclCreateTensor(tc.shape.data(), tc.shape.size(), tc.dtype, nullptr, 0,
                                           aclFormat::ACL_FORMAT_ND, tc.shape.data(), tc.shape.size(), outDev);

    // Get workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnLogAddExpGetWorkspaceSize(xTensor, yTensor, outTensor, &workspaceSize, &executor) != ACL_SUCCESS) {
        std::cerr << "Failed to get workspace size\n";
        aclDestroyTensor(xTensor);
        aclDestroyTensor(yTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(xDev);
        aclrtFree(yDev);
        aclrtFree(outDev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // Warmup
    for (int i = 0; i < 3; ++i) {
        aclnnLogAddExp(workspace, workspaceSize, executor, stream);
        aclrtSynchronizeStream(stream);
    }

    // Performance test
    const int iterations = 10;
    PerfTimer timer;
    timer.Start();

    for (int i = 0; i < iterations; ++i) {
        aclnnLogAddExp(workspace, workspaceSize, executor, stream);
    }
    aclrtSynchronizeStream(stream);

    double totalTime = timer.Stop();
    double avgTime = totalTime / iterations;

    // Calculate bandwidth
    double totalMemoryMB = dataSize * 3 / 1024.0 / 1024.0;  // 2 read + 1 write
    double bandwidthMBps = totalMemoryMB / (avgTime / 1000.0);
    double bandwidthGBps = bandwidthMBps / 1024.0;
    double throughput = elemCount / (avgTime / 1000.0);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nPerformance Results:\n";
    std::cout << "  Iterations: " << iterations << "\n";
    std::cout << "  Total time: " << totalTime << " ms\n";
    std::cout << "  Average latency: " << avgTime << " ms\n";
    std::cout << "  Throughput: " << std::scientific << throughput << " elements/s\n";
    std::cout << "  Memory bandwidth: " << std::fixed << bandwidthMBps << " MB/s (" << bandwidthGBps << " GB/s)\n";
    std::cout << "  Bandwidth utilization: " << (bandwidthGBps / 900.0 * 100.0) << "% (vs 900 GB/s peak)\n";

    // Cleanup
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(outDev);

    return true;
}

int main() {
    std::cout << "========================================\n";
    std::cout << "LogAddExp Large Shape Bandwidth Test\n";
    std::cout << "========================================\n";

    // Initialize ACL
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "Failed to initialize ACL\n";
        return -1;
    }

    int32_t deviceId = 0;
    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        std::cerr << "Failed to set device\n";
        aclFinalize();
        return -1;
    }

    aclrtStream stream;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::cerr << "Failed to create stream\n";
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }

    std::cout << "Device: " << deviceId << "\n";
    std::cout << "Ascend 910B HBM bandwidth: 900 GB/s (theoretical peak)\n";

    // Test cases
    std::vector<TestCase> testCases = {
        {"Large_256K_fp32", {256, 1024}, ACL_FLOAT},
        {"Large_1M_fp32", {1024, 1024}, ACL_FLOAT},
        {"Large_4M_fp32", {2048, 2048}, ACL_FLOAT},
        {"Large_1M_fp16", {1024, 1024}, ACL_FLOAT16},
    };

    int passed = 0;
    for (const auto& tc : testCases) {
        if (RunBandwidthTest(tc, stream)) {
            passed++;
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "Test Summary\n";
    std::cout << "========================================\n";
    std::cout << "Total: " << testCases.size() << "\n";
    std::cout << "Passed: " << passed << "\n";
    std::cout << "Failed: " << (testCases.size() - passed) << "\n";

    // Cleanup
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (passed == testCases.size()) ? 0 : -1;
}
