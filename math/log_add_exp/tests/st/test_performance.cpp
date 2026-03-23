/**
 * LogAddExp Performance Test
 *
 * Test different scenarios:
 * - Small shape: [128], [8, 16]
 * - Medium shape: [1024], [32, 32]
 * - Large shape: [8192], [64, 128], [8, 16, 64]
 * - Broadcast: [1] -> [8192], [1, 128] -> [64, 128]
 * - Data types: fp32, fp16, bf16
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include "acl/acl.h"
#include "aclnn_log_add_exp.h"

// Performance measurement helper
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

// Test case structure
struct PerfTestCase {
    std::string name;
    std::vector<int64_t> xShape;
    std::vector<int64_t> yShape;
    aclDataType dtype;
    int iterations;
};

// Helper: Get element count
int64_t GetElementCount(const std::vector<int64_t>& shape) {
    int64_t count = 1;
    for (auto dim : shape) {
        count *= dim;
    }
    return count;
}

// Helper: Get dtype size
size_t GetDtypeSize(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT: return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16: return 2;
        default: return 0;
    }
}

// Helper: Get dtype name
const char* GetDtypeName(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT: return "fp32";
        case ACL_FLOAT16: return "fp16";
        case ACL_BF16: return "bf16";
        default: return "unknown";
    }
}

// Helper: Initialize random data
template<typename T>
void InitRandomData(T* data, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        float val = (rand() % 200 - 100) / 10.0f;  // Range: [-10, 10]
        data[i] = static_cast<T>(val);
    }
}

// Run single performance test
bool RunPerfTest(const PerfTestCase& testCase, aclrtStream stream) {
    std::cout << "\n========================================\n";
    std::cout << "Test: " << testCase.name << "\n";
    std::cout << "========================================\n";

    // Calculate shapes
    int64_t xCount = GetElementCount(testCase.xShape);
    int64_t yCount = GetElementCount(testCase.yShape);

    // Broadcast output shape
    std::vector<int64_t> outShape;
    int64_t maxDim = std::max(testCase.xShape.size(), testCase.yShape.size());
    for (int64_t i = 0; i < maxDim; ++i) {
        int64_t xDim = (i < testCase.xShape.size()) ? testCase.xShape[testCase.xShape.size() - 1 - i] : 1;
        int64_t yDim = (i < testCase.yShape.size()) ? testCase.yShape[testCase.yShape.size() - 1 - i] : 1;
        outShape.insert(outShape.begin(), std::max(xDim, yDim));
    }
    int64_t outCount = GetElementCount(outShape);

    size_t dtypeSize = GetDtypeSize(testCase.dtype);

    std::cout << "X shape: [";
    for (size_t i = 0; i < testCase.xShape.size(); ++i) {
        std::cout << testCase.xShape[i];
        if (i < testCase.xShape.size() - 1) std::cout << ", ";
    }
    std::cout << "] (" << xCount << " elements)\n";

    std::cout << "Y shape: [";
    for (size_t i = 0; i < testCase.yShape.size(); ++i) {
        std::cout << testCase.yShape[i];
        if (i < testCase.yShape.size() - 1) std::cout << ", ";
    }
    std::cout << "] (" << yCount << " elements)\n";

    std::cout << "Out shape: [";
    for (size_t i = 0; i < outShape.size(); ++i) {
        std::cout << outShape[i];
        if (i < outShape.size() - 1) std::cout << ", ";
    }
    std::cout << "] (" << outCount << " elements)\n";

    std::cout << "Dtype: " << GetDtypeName(testCase.dtype) << "\n";
    std::cout << "Iterations: " << testCase.iterations << "\n";

    // Allocate host memory
    std::vector<uint8_t> hostX(xCount * dtypeSize);
    std::vector<uint8_t> hostY(yCount * dtypeSize);
    std::vector<uint8_t> hostOut(outCount * dtypeSize);

    // Initialize random data
    if (testCase.dtype == ACL_FLOAT) {
        InitRandomData(reinterpret_cast<float*>(hostX.data()), xCount);
        InitRandomData(reinterpret_cast<float*>(hostY.data()), yCount);
    } else {
        // For fp16/bf16, use float init then convert
        std::vector<float> tempX(xCount);
        std::vector<float> tempY(yCount);
        InitRandomData(tempX.data(), xCount);
        InitRandomData(tempY.data(), yCount);

        for (int64_t i = 0; i < xCount; ++i) {
            if (testCase.dtype == ACL_FLOAT16) {
                reinterpret_cast<uint16_t*>(hostX.data())[i] =
                    *reinterpret_cast<uint16_t*>(&tempX[i]);  // Simplified conversion
            } else {
                reinterpret_cast<uint16_t*>(hostX.data())[i] =
                    *reinterpret_cast<uint16_t*>(&tempX[i]);
            }
        }
        for (int64_t i = 0; i < yCount; ++i) {
            if (testCase.dtype == ACL_FLOAT16) {
                reinterpret_cast<uint16_t*>(hostY.data())[i] =
                    *reinterpret_cast<uint16_t*>(&tempY[i]);
            } else {
                reinterpret_cast<uint16_t*>(hostY.data())[i] =
                    *reinterpret_cast<uint16_t*>(&tempY[i]);
            }
        }
    }

    // Allocate device memory
    void* devX = nullptr;
    void* devY = nullptr;
    void* devOut = nullptr;

    aclrtMalloc(&devX, xCount * dtypeSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devY, yCount * dtypeSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOut, outCount * dtypeSize, ACL_MEM_MALLOC_HUGE_FIRST);

    // Copy data to device
    aclrtMemcpy(devX, xCount * dtypeSize, hostX.data(), xCount * dtypeSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devY, yCount * dtypeSize, hostY.data(), yCount * dtypeSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // Create ACL tensors
    aclTensor* xTensor = aclCreateTensor(
        testCase.xShape.data(), testCase.xShape.size(), testCase.dtype,
        nullptr, 0, aclFormat::ACL_FORMAT_ND, nullptr, 0, devX);

    aclTensor* yTensor = aclCreateTensor(
        testCase.yShape.data(), testCase.yShape.size(), testCase.dtype,
        nullptr, 0, aclFormat::ACL_FORMAT_ND, nullptr, 0, devY);

    aclTensor* outTensor = aclCreateTensor(
        outShape.data(), outShape.size(), testCase.dtype,
        nullptr, 0, aclFormat::ACL_FORMAT_ND, nullptr, 0, devOut);

    // Get workspace size
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnLogAddExpGetWorkspaceSize(
        xTensor, yTensor, outTensor, &workspaceSize, &executor);

    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnLogAddExpGetWorkspaceSize failed: " << ret << "\n";
        aclDestroyTensor(xTensor);
        aclDestroyTensor(yTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(devX);
        aclrtFree(devY);
        aclrtFree(devOut);
        return false;
    }

    // Allocate workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // Warm-up run
    aclnnLogAddExp(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // Performance measurement
    PerfTimer timer;
    std::vector<double> latencies;

    for (int i = 0; i < testCase.iterations; ++i) {
        timer.Start();
        aclnnLogAddExp(workspace, workspaceSize, executor, stream);
        aclrtSynchronizeStream(stream);
        double latency = timer.Stop();
        latencies.push_back(latency);
    }

    // Calculate statistics
    double totalLatency = 0.0;
    double minLatency = latencies[0];
    double maxLatency = latencies[0];

    for (double lat : latencies) {
        totalLatency += lat;
        minLatency = std::min(minLatency, lat);
        maxLatency = std::max(maxLatency, lat);
    }

    double avgLatency = totalLatency / testCase.iterations;
    double throughput = (outCount / avgLatency) * 1000.0;  // elements/sec

    // Print results
    std::cout << "\n--- Performance Results ---\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Average Latency: " << avgLatency << " ms\n";
    std::cout << "Min Latency: " << minLatency << " ms\n";
    std::cout << "Max Latency: " << maxLatency << " ms\n";
    std::cout << std::scientific << std::setprecision(2);
    std::cout << "Throughput: " << throughput << " elements/sec\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Workspace Size: " << workspaceSize << " bytes\n";

    // Cleanup
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(devX);
    aclrtFree(devY);
    aclrtFree(devOut);

    return true;
}

int main(int argc, char* argv[]) {
    // Initialize ACL
    aclInit(nullptr);

    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);

    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::cout << "========================================\n";
    std::cout << "LogAddExp Performance Test\n";
    std::cout << "========================================\n";
    std::cout << "Device: NPU " << deviceId << "\n";

    // Define test cases
    std::vector<PerfTestCase> testCases = {
        // Small shapes
        {"Small_1D_128_fp32", {128}, {128}, ACL_FLOAT, 100},
        {"Small_2D_8x16_fp32", {8, 16}, {8, 16}, ACL_FLOAT, 100},
        {"Small_1D_128_fp16", {128}, {128}, ACL_FLOAT16, 100},
        {"Small_1D_128_bf16", {128}, {128}, ACL_BF16, 100},

        // Medium shapes
        {"Medium_1D_1024_fp32", {1024}, {1024}, ACL_FLOAT, 100},
        {"Medium_2D_32x32_fp32", {32, 32}, {32, 32}, ACL_FLOAT, 100},
        {"Medium_1D_1024_fp16", {1024}, {1024}, ACL_FLOAT16, 100},
        {"Medium_1D_1024_bf16", {1024}, {1024}, ACL_BF16, 100},

        // Large shapes
        {"Large_1D_8192_fp32", {8192}, {8192}, ACL_FLOAT, 50},
        {"Large_2D_64x128_fp32", {64, 128}, {64, 128}, ACL_FLOAT, 50},
        {"Large_3D_8x16x64_fp32", {8, 16, 64}, {8, 16, 64}, ACL_FLOAT, 50},
        {"Large_1D_8192_fp16", {8192}, {8192}, ACL_FLOAT16, 50},
        {"Large_1D_8192_bf16", {8192}, {8192}, ACL_BF16, 50},

        // Broadcast scenarios
        {"Broadcast_scalar_1D_fp32", {1}, {8192}, ACL_FLOAT, 50},
        {"Broadcast_1D_2D_fp32", {1, 128}, {64, 128}, ACL_FLOAT, 50},
        {"Broadcast_scalar_1D_fp16", {1}, {8192}, ACL_FLOAT16, 50},
        {"Broadcast_1D_2D_fp16", {1, 128}, {64, 128}, ACL_FLOAT16, 50},
    };

    // Run all test cases
    int passCount = 0;
    int failCount = 0;

    for (const auto& testCase : testCases) {
        if (RunPerfTest(testCase, stream)) {
            passCount++;
        } else {
            failCount++;
        }
    }

    // Summary
    std::cout << "\n========================================\n";
    std::cout << "Performance Test Summary\n";
    std::cout << "========================================\n";
    std::cout << "Total: " << testCases.size() << "\n";
    std::cout << "Passed: " << passCount << "\n";
    std::cout << "Failed: " << failCount << "\n";
    std::cout << "========================================\n";

    // Cleanup
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (failCount == 0) ? 0 : 1;
}
