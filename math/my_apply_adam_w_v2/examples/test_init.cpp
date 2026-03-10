#include <iostream>
#include "acl/acl.h"

int main() {
    std::cout << "Starting..." << std::endl;
    
    auto ret = aclInit(nullptr);
    std::cout << "aclInit result: " << ret << std::endl;
    
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed!" << std::endl;
        return ret;
    }
    
    ret = aclrtSetDevice(0);
    std::cout << "aclrtSetDevice result: " << ret << std::endl;
    
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed!" << std::endl;
        return ret;
    }
    
    std::cout << "Init complete!" << std::endl;
    
    aclFinalize();
    return 0;
}
