#include <iostream>
#include "acl/acl.h"

int main() {
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed: " << ret << std::endl;
        return ret;
    }
    
    std::cout << "aclInit success" << std::endl;
    
    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed: " << ret << std::endl;
        return ret;
    }
    
    std::cout << "aclrtSetDevice success" << std::endl;
    
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed: " << ret << std::endl;
        return ret;
    }
    
    std::cout << "aclrtCreateStream success" << std::endl;
    
    // 测试内存分配
    void* ptr = nullptr;
    ret = aclrtMalloc(&ptr, 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMalloc failed: " << ret << std::endl;
        return ret;
    }
    
    std::cout << "aclrtMalloc success" << std::endl;
    
    // 清理
    aclrtFree(ptr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    std::cout << "All ACL operations passed" << std::endl;
    return 0;
}
