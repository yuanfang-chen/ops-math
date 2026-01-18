#include <iostream>
#include <vector>
#include <chrono> // 用于计时
#include "acl/acl.h"
#include "aclnn_lp_loss.h" // 自动生成的接口头文件

// ... (CreateAclTensor 等辅助函数同 sqrt 样例) ...

int main() {
    // 1. 初始化 (Init, SetDevice, CreateStream) ...
    
    // 2. 构造数据
    // Shape 大一点，更能体现性能，例如 [1024, 1024]
    std::vector<int64_t> shape = {1024, 1024};
    // ... 构造 predict, label, y 的 Tensor ...

    // 3. 获取 Workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 注意：需根据实际 reduction 设置 y 的 shape
    // p=1, reduction="mean"
    auto ret = aclnnLpLossGetWorkspaceSize(predict, label, 1, "mean", y, &workspaceSize, &executor);
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 4. 性能测试循环
    int loop_count = 100;
    
    // 预热 (Warmup)
    aclnnLpLoss(workspaceAddr, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < loop_count; ++i) {
        ret = aclnnLpLoss(workspaceAddr, workspaceSize, executor, stream);
    }
    aclrtSynchronizeStream(stream); // 等待流执行完毕
    auto end = std::chrono::high_resolution_clock::now();

    // 5. 计算平均耗时
    std::chrono::duration<double, std::milli> duration = end - start;
    printf("Average Execution Time: %f ms\n", duration.count() / loop_count);

    // 6. 释放资源 ...
    return 0;
}