#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include "acl/acl.h"
#include "tile_tiling.h"

extern "C" uint32_t aclrtlaunch_tile_kernel_float32(uint32_t blockDim, void* stream,
    void* tilingGm, void* inputGm, void* outputGm);

static void mergeDims(std::vector<int32_t>& shape, std::vector<int32_t>& multiples) {
    // Rule A: when mult[i]==1, merge dim i into dim i-1 (shape[i-1] *= shape[i])
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = (static_cast<int32_t>(shape.size()))-1; i >= 1; i--) {
            if (multiples[i] == 1) {
                shape[i-1] *= shape[i];
                shape.erase(shape.begin() + i);
                multiples.erase(multiples.begin() + i);
                changed = true;
                break;
            }
        }
    }
    // Remove trivial dims: shape==1 && mult==1
    std::vector<int32_t> ns, nm;
    for (size_t i = 0; i < shape.size(); i++) {
        if (shape[i] == 1 && multiples[i] == 1) continue;
        ns.push_back(shape[i]);
        nm.push_back(multiples[i]);
    }
    if (ns.empty()) { ns.push_back(1); nm.push_back(1); }
    shape = ns;
    multiples = nm;
}

static void computeTiling(TileTilingData& td,
                   const std::vector<int32_t>& origShape,
                   const std::vector<int32_t>& origMult,
                   int32_t elemBytes, int32_t blockDim) {
    std::vector<int32_t> shape = origShape;
    std::vector<int32_t> multiples = origMult;
    mergeDims(shape, multiples);

    if (blockDim <= 0) {
        blockDim = 1;
    }

    int32_t ndim = static_cast<int32_t>(shape.size());
    td.numDims = ndim;
    td.elemBytes = elemBytes;
    td.blockDim = blockDim;
    td.totalInputElems = 1;
    td.totalOutputElems = 1;
    for (int i = 0; i < ndim; i++) {
        td.inputShape[i] = shape[i];
        td.multiples[i] = multiples[i];
        td.outputShape[i] = shape[i] * multiples[i];
        td.totalInputElems *= shape[i];
        td.totalOutputElems *= td.outputShape[i];
    }
    td.inputStrides[ndim - 1] = 1;
    td.outputStrides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) {
        td.inputStrides[i] = td.inputStrides[i + 1] * td.inputShape[i + 1];
        td.outputStrides[i] = td.outputStrides[i + 1] * td.outputShape[i + 1];
    }
    td.ubSize = 32 * 1024;
}

static void cpuTile(const float* input, float* output,
             const std::vector<int32_t>& shape,
             const std::vector<int32_t>& multiples) {
    int32_t ndim = static_cast<int32_t>(shape.size());
    std::vector<int32_t> outShape(ndim), inStrides(ndim);
    int32_t totalOut = 1;
    for (int i = 0; i < ndim; i++) {
        outShape[i] = shape[i] * multiples[i];
        totalOut *= outShape[i];
    }
    inStrides[ndim-1] = 1;
    for (int i = ndim-2; i >= 0; i--)
        inStrides[i] = inStrides[i+1] * shape[i+1];
    for (int32_t i = 0; i < totalOut; i++) {
        int32_t srcIdx = 0, temp = i;
        for (int d = ndim - 1; d >= 0; d--) {
            int32_t coord = temp % outShape[d];
            temp /= outShape[d];
            srcIdx += (coord % shape[d]) * inStrides[d];
        }
        output[i] = input[srcIdx];
    }
}

struct TestCase {
    std::vector<int32_t> shape;
    std::vector<int32_t> multiples;
    std::string name;
};

static int runTest(const TestCase& tc, int32_t blockDim, bool benchMode = false) {
    int32_t elemBytes = static_cast<int32_t>(sizeof(float));
    TileTilingData td;
    memset(&td, 0, sizeof(td));
    computeTiling(td, tc.shape, tc.multiples, elemBytes, blockDim);

    int32_t totalInput = 1, totalOutput = 1;
    for (size_t i = 0; i < tc.shape.size(); i++) {
        totalInput *= tc.shape[i];
        totalOutput *= tc.shape[i] * tc.multiples[i];
    }

    size_t inputBytes = static_cast<size_t>(totalInput) * elemBytes;
    size_t outputBytes = static_cast<size_t>(totalOutput) * elemBytes;
    size_t inputAlloc = ((inputBytes + 31) / 32) * 32 + 32;
    size_t outputAlloc = ((outputBytes + 31) / 32) * 32 + 32;
    if (inputAlloc < 64) inputAlloc = 64;
    if (outputAlloc < 64) outputAlloc = 64;

    std::vector<float> hostInput(totalInput);
    for (int i = 0; i < totalInput; i++)
        hostInput[i] = static_cast<float>(i % 1000) * 0.01f;
    std::vector<float> hostOutputRef(totalOutput);
    cpuTile(hostInput.data(), hostOutputRef.data(), tc.shape, tc.multiples);

    void *devInput = nullptr, *devOutput = nullptr, *devTiling = nullptr;
    aclrtStream stream = nullptr;
    int result = 1;

    do {
        if (aclrtMalloc(&devInput, inputAlloc, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) break;
        if (aclrtMalloc(&devOutput, outputAlloc, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) break;
        if (aclrtMalloc(&devTiling, sizeof(TileTilingData), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) break;
        if (aclrtCreateStream(&stream) != ACL_SUCCESS) break;
        if (aclrtMemcpy(devInput, inputAlloc, hostInput.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) break;
        if (aclrtMemcpy(devTiling, sizeof(TileTilingData), &td, sizeof(TileTilingData), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) break;

        aclrtlaunch_tile_kernel_float32(blockDim, stream, devTiling, devInput, devOutput);
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            std::cout << "  [KERR] " << tc.name << " kernel error" << std::endl;
            break;
        }

        if (benchMode) {
            int warmup = 50, repeat = 200;
            for (int i = 0; i < warmup; i++)
                aclrtlaunch_tile_kernel_float32(blockDim, stream, devTiling, devInput, devOutput);
            aclrtSynchronizeStream(stream);
            auto start = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < repeat; i++)
                aclrtlaunch_tile_kernel_float32(blockDim, stream, devTiling, devInput, devOutput);
            aclrtSynchronizeStream(stream);
            auto end = std::chrono::high_resolution_clock::now();
            double us = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1000.0 / repeat;
            std::cout << "  [PERF] " << tc.name << ": " << us << " us" << std::endl;
        }

        std::vector<float> hostOutput(totalOutput);
        if (aclrtMemcpy(hostOutput.data(), outputBytes, devOutput, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) break;

        float maxDiff = 0;
        int failCount = 0;
        for (int i = 0; i < totalOutput; i++) {
            float diff = std::abs(hostOutput[i] - hostOutputRef[i]);
            if (diff > maxDiff) maxDiff = diff;
            if (diff > 1e-4f) failCount++;
        }
        bool passed = (maxDiff < 1e-4f);
        if (!benchMode)
            std::cout << "  [" << (passed ? "PASS" : "FAIL") << "] " << tc.name
                      << " out=" << totalOutput << " max_diff=" << maxDiff
                      << (passed ? "" : " fails=" + std::to_string(failCount)) << std::endl;
        result = passed ? 0 : 1;
    } while (false);

    if (stream) { aclrtSynchronizeStream(stream); aclrtDestroyStream(stream); }
    if (devInput) aclrtFree(devInput);
    if (devOutput) aclrtFree(devOutput);
    if (devTiling) aclrtFree(devTiling);
    return result;
}

int main(int argc, char** argv) {
    aclInit(nullptr);
    aclrtSetDevice(0);

    int32_t blockDim = 24;
    bool benchMode = false;
    if (argc > 1 && std::string(argv[1]) == "--bench") benchMode = true;
    if (argc > 2) blockDim = std::atoi(argv[2]);

    std::vector<TestCase> tests = {
        {{4}, {3}, "1D_basic"},
        {{1}, {100}, "1D_scalar_tile"},
        {{128}, {1}, "1D_noop"},
        {{2, 3}, {3, 2}, "2D_basic"},
        {{1, 256}, {64, 1}, "2D_row_broadcast"},
        {{128, 1}, {1, 256}, "2D_col_broadcast"},
        {{2, 3, 4}, {1, 2, 3}, "3D_basic"},
        {{1, 1, 1, 8}, {2, 3, 4, 1}, "4D_broadcast"},
        {{7}, {5}, "1D_nonalign"},
        {{3, 5}, {2, 7}, "2D_nonalign"},
        {{1, 1, 1}, {2, 3, 4}, "all_ones_input"},
        {{1}, {1}, "single_elem_noop"},
        {{1024, 1024}, {2, 2}, "large_2D"},
        {{256, 256, 4}, {2, 2, 2}, "large_3D"},
        {{1, 1024}, {1024, 1}, "large_broadcast"},
        {{128}, {8192}, "large_1D_repeat"},
    };

    std::cout << "=========================================" << std::endl;
    std::cout << "Tile AscendC Tests (blockDim=" << blockDim << ")" << std::endl;
    std::cout << "=========================================" << std::endl;

    int failures = 0;
    for (auto& tc : tests)
        if (runTest(tc, blockDim) != 0) failures++;

    if (benchMode) {
        std::cout << "\n=========================================" << std::endl;
        std::cout << "Performance Benchmarks" << std::endl;
        std::cout << "=========================================" << std::endl;
        for (auto& tc : tests)
            runTest(tc, blockDim, true);
    }

    std::cout << "\n" << (failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << std::endl;
    aclrtResetDevice(0);
    aclFinalize();
    return failures;
}
