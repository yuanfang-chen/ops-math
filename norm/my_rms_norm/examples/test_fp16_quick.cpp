/**
 * Quick FP16 test for MyRmsNorm
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_my_rms_norm.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    auto size = shapeSize * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

template <typename T>
void MyRmsNormGolden(
    const std::vector<T>& x, const std::vector<T>& weight, std::vector<T>& y, int64_t batchSize, int64_t hiddenSize,
    double epsilon)
{
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = static_cast<double>(x[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;

        double invRms = 1.0 / std::sqrt(variance + epsilon);

        for (int64_t h = 0; h < hiddenSize; h++) {
            int64_t idx = b * hiddenSize + h;
            y[idx] = static_cast<T>(static_cast<double>(x[idx]) * invRms * static_cast<double>(weight[h]));
        }
    }
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    std::cout << "Testing FP16 MyRmsNorm..." << std::endl;
    std::cout << std::endl;

    // Test case 1: FP16 small
    {
        std::vector<int64_t> xShape = {2, 1024};
        int64_t hiddenSize = 1024;
        int64_t batchSize = 2;
        int64_t totalElements = batchSize * hiddenSize;

        std::vector<aclFloat16> xHostData(totalElements);
        std::vector<aclFloat16> weightHostData(hiddenSize);
        std::vector<aclFloat16> yHostData(totalElements, 0);

        for (int64_t i = 0; i < totalElements; i++) {
            xHostData[i] = static_cast<aclFloat16>((i % 100) - 50) / 100.0f;
        }
        for (int64_t i = 0; i < hiddenSize; i++) {
            weightHostData[i] = static_cast<aclFloat16>((i % 10) + 1) / 10.0f;
        }

        std::vector<aclFloat16> goldenData(totalElements);
        MyRmsNormGolden(xHostData, weightHostData, goldenData, batchSize, hiddenSize, 1e-6);

        aclTensor* xTensor = nullptr;
        void* xDeviceAddr = nullptr;
        ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);

        std::vector<int64_t> weightShape = {hiddenSize};
        aclTensor* weightTensor = nullptr;
        void* weightDeviceAddr = nullptr;
        ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, ACL_FLOAT16, &weightTensor);
        CHECK_RET(ret == ACL_SUCCESS, aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr); return ret);

        std::vector<int64_t> yShape = xShape;
        aclTensor* yTensor = nullptr;
        void* yDeviceAddr = nullptr;
        ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, ACL_FLOAT16, &yTensor);
        CHECK_RET(ret == ACL_SUCCESS, aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
                  aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr); return ret);

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        ret = aclnnMyRmsNormGetWorkspaceSize(xTensor, weightTensor, 1e-6, yTensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            printf("  aclnnMyRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret);
            aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
            aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
            aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
            return ret;
        }

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                printf("  aclrtMalloc workspace failed. ERROR: %d\n", ret);
                aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
                aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
                aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
                return ret;
            }
        }

        ret = aclnnMyRmsNorm(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            printf("  aclnnMyRmsNorm failed. ERROR: %d\n", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
            aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
            aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
            return ret;
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            printf("  aclrtSynchronizeStream failed. ERROR: %d\n", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
            aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
            aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
            return ret;
        }

        std::vector<aclFloat16> resultData(totalElements, 0);
        ret = aclrtMemcpy(
            resultData.data(), resultData.size() * sizeof(aclFloat16), yDeviceAddr, totalElements * sizeof(aclFloat16),
            ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            printf("  Copy result failed. ERROR: %d\n", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
            aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
            aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
            return ret;
        }

        double maxDiff = 0.0;
        for (int64_t i = 0; i < totalElements; i++) {
            double diff = std::abs(static_cast<double>(resultData[i]) - static_cast<double>(goldenData[i]));
            maxDiff = std::max(maxDiff, diff);
        }

        double threshold = 1e-2;
        bool passed = (maxDiff < threshold);

        std::cout << "  Shape: (2, 1024), Dtype: FP16" << std::endl;
        std::cout << "  Max Diff: " << std::scientific << std::setprecision(6) << maxDiff << std::endl;
        std::cout << "  Threshold: " << threshold << std::endl;
        std::cout << "  Result: " << (passed ? "✅ PASS" : "❌ FAIL") << std::endl;
        std::cout << std::endl;

        aclDestroyTensor(xTensor);
        aclDestroyTensor(weightTensor);
        aclDestroyTensor(yTensor);
        aclrtFree(xDeviceAddr);
        aclrtFree(weightDeviceAddr);
        aclrtFree(yDeviceAddr);
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    std::cout << "✅ FP16 test completed!" << std::endl;
    return 0;
}
