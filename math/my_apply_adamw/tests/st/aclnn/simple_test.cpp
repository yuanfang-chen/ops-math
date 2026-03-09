/**
 * 简化的AdamW测试程序 - 用于诊断参数传递问题
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_my_apply_adamw.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            std::cerr << "Check failed: " #cond << std::endl; \
            return_expr;             \
        }                            \
    } while (0)

int main()
{
    std::cout << "=== Simple AdamW Test ===" << std::endl;
    
    // 初始化ACL
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclInit failed: " << ret << std::endl; return -1);
    
    int32_t deviceId = 5;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclrtSetDevice failed: " << ret << std::endl; aclFinalize(); return -1);
    
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclrtCreateStream failed: " << ret << std::endl; aclrtResetDevice(deviceId); aclFinalize(); return -1);
    
    std::cout << "✓ ACL initialized successfully" << std::endl;
    
    // 准备测试数据
    std::vector<int64_t> shape = {32, 128};
    int64_t totalSize = 32 * 128;
    
    std::vector<float> varData(totalSize, 1.0f);
    std::vector<float> gradData(totalSize, 0.1f);
    std::vector<float> expAvgData(totalSize, 0.0f);
    std::vector<float> expAvgSqData(totalSize, 0.0f);
    
    // 创建设备内存
    void* varDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* expAvgDeviceAddr = nullptr;
    void* expAvgSqDeviceAddr = nullptr;
    
    size_t dataSize = totalSize * sizeof(float);
    
    ret = aclrtMalloc(&varDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc var failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&gradDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc grad failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&expAvgDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc expAvg failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&expAvgSqDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc expAvgSq failed" << std::endl; return -1);
    
    // 拷贝数据到设备
    ret = aclrtMemcpy(varDeviceAddr, dataSize, varData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy var failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(gradDeviceAddr, dataSize, gradData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy grad failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(expAvgDeviceAddr, dataSize, expAvgData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy expAvg failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(expAvgSqDeviceAddr, dataSize, expAvgSqData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy expAvgSq failed" << std::endl; return -1);
    
    std::cout << "✓ Data prepared and copied to device" << std::endl;
    
    // 创建aclTensor
    std::vector<int64_t> strides = {128, 1};
    
    aclTensor* var = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), varDeviceAddr);
    
    aclTensor* grad = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), gradDeviceAddr);
    
    aclTensor* expAvg = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), expAvgDeviceAddr);
    
    aclTensor* expAvgSq = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), expAvgSqDeviceAddr);
    
    std::cout << "✓ Tensors created" << std::endl;
    
    // 打印参数值
    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;
    
    std::cout << "\n=== Parameters ===" << std::endl;
    std::cout << "learning_rate: " << learningRate << std::endl;
    std::cout << "beta1: " << beta1 << std::endl;
    std::cout << "beta2: " << beta2 << std::endl;
    std::cout << "epsilon: " << epsilon << std::endl;
    std::cout << "weight_decay: " << weightDecay << std::endl;
    std::cout << "step: " << step << std::endl;
    
    // 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    std::cout << "\n=== Calling aclnnMyApplyAdamwGetWorkspaceSize ===" << std::endl;
    
    ret = aclnnMyApplyAdamwGetWorkspaceSize(
        var, grad, expAvg, expAvgSq,
        learningRate, beta1, beta2, epsilon, weightDecay, step,
        var, expAvg, expAvgSq,
        &workspaceSize, &executor);
    
    std::cout << "Return value: " << ret << std::endl;
    
    if (ret != ACL_SUCCESS) {
        std::cerr << "✗ aclnnMyApplyAdamwGetWorkspaceSize failed with error: " << ret << std::endl;
        
        // 清理
        aclDestroyTensor(var);
        aclDestroyTensor(grad);
        aclDestroyTensor(expAvg);
        aclDestroyTensor(expAvgSq);
        aclrtFree(varDeviceAddr);
        aclrtFree(gradDeviceAddr);
        aclrtFree(expAvgDeviceAddr);
        aclrtFree(expAvgSqDeviceAddr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        
        return -1;
    }
    
    std::cout << "✓ GetWorkspaceSize succeeded, workspace size: " << workspaceSize << std::endl;
    
    // 分配workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc workspace failed" << std::endl; return -1);
    }
    
    // 执行算子
    std::cout << "\n=== Calling aclnnMyApplyAdamw ===" << std::endl;
    ret = aclnnMyApplyAdamw(workspaceAddr, workspaceSize, executor, stream);
    
    if (ret != ACL_SUCCESS) {
        std::cerr << "✗ aclnnMyApplyAdamw failed with error: " << ret << std::endl;
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        aclDestroyTensor(var);
        aclDestroyTensor(grad);
        aclDestroyTensor(expAvg);
        aclDestroyTensor(expAvgSq);
        aclrtFree(varDeviceAddr);
        aclrtFree(gradDeviceAddr);
        aclrtFree(expAvgDeviceAddr);
        aclrtFree(expAvgSqDeviceAddr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }
    
    std::cout << "✓ aclnnMyApplyAdamw succeeded" << std::endl;
    
    // 同步流
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "SynchronizeStream failed" << std::endl; return -1);
    
    std::cout << "✓ Execution completed successfully!" << std::endl;
    
    // 清理
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclDestroyTensor(var);
    aclDestroyTensor(grad);
    aclDestroyTensor(expAvg);
    aclDestroyTensor(expAvgSq);
    aclrtFree(varDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(expAvgDeviceAddr);
    aclrtFree(expAvgSqDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    std::cout << "\n=== Test PASSED ===" << std::endl;
    return 0;
}