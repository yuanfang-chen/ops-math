#include <cstdio>
#include "aclnn_my_apply_adam_w_v2.h"
#include "acl/acl.h"

int main() {
    printf("Starting simple test\n");
    aclInit(nullptr);
    printf("aclInit done\n");
    
    aclrtSetDevice(0);
    printf("SetDevice done\n");
    
    // Just test if function can be called
    uint64_t ws = 0;
    aclOpExecutor* exec = nullptr;
    
    // Call with nullptr to see what happens
    printf("Calling GetWorkspaceSize with nullptrs...\n");
    auto ret = aclnnMyApplyAdamWV2GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0, 0, 0, 0, 0, false, false,
        &ws, &exec);
    
    printf("Return: %d\n", ret);
    return 0;
}
