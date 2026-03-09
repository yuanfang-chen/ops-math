#include <iostream>
#include "acl/acl.h"
#include "aclnn_my_apply_adamw.h"

int main() {
    // 初始化
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed: " << ret << std::endl;
        return -1;
    }
    
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed: " << ret << std::endl;
        return -1;
    }
    
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed: " << ret << std::endl;
        return -1;
    }
    
    // 测试FP16张量创建
    std::cout << "Testing FP16 tensor creation..." << std::endl;
    
    std::vector<uint16_t> data(1024, 0x3C00); // FP16 1.0
    void* deviceAddr = nullptr;
    ret = aclrtMalloc(&deviceAddr, 1024 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMalloc failed: " << ret << std::endl;
        return -1;
    }
    
    ret = aclrtMemcpy(deviceAddr, 1024 * sizeof(uint16_t), data.data(), 
                      1024 * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMemcpy failed: " << ret << std::endl;
        return -1;
    }
    
    std::vector<int64_t> shape = {1024};
    std::vector<int64_t> strides = {1};
    
    aclTensor* tensor = aclCreateTensor(
        shape.data(), 1, ACL_FLOAT16, strides.data(), 0, 
        ACL_FORMAT_ND, shape.data(), 1, deviceAddr);
    
    if (tensor == nullptr) {
        std::cout << "aclCreateTensor failed for FP16" << std::endl;
        return -1;
    }
    
    std::cout << "✓ FP16 tensor created successfully" << std::endl;
    
    // 测试算子调用
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    ret = aclnnMyApplyAdamwGetWorkspaceSize(
        tensor, tensor, tensor, tensor,
        0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, 100,
        tensor, tensor, tensor,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnMyApplyAdamwGetWorkspaceSize failed: " << ret << std::endl;
        const char* err_msg = aclGetRecentErrMsg();
        if (err_msg) std::cout << "Error: " << err_msg << std::endl;
        return -1;
    }
    
    std::cout << "✓ GetWorkspaceSize succeeded, workspace: " << workspaceSize << std::endl;
    
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            std::cout << "Malloc workspace failed: " << ret << std::endl;
            return -1;
        }
    }
    
    ret = aclnnMyApplyAdamw(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnMyApplyAdamw failed: " << ret << std::endl;
        const char* err_msg = aclGetRecentErrMsg();
        if (err_msg) std::cout << "Error: " << err_msg << std::endl;
        return -1;
    }
    
    std::cout << "✓ aclnnMyApplyAdamw launched" << std::endl;
    
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSynchronizeStream failed: " << ret << std::endl;
        const char* err_msg = aclGetRecentErrMsg();
        if (err_msg) std::cout << "Error: " << err_msg << std::endl;
        return -1;
    }
    
    std::cout << "✓ Kernel executed successfully!" << std::endl;
    
    aclrtFree(deviceAddr);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclFinalize();
    
    return 0;
}
