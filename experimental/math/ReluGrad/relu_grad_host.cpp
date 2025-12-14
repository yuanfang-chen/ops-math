// host.cpp
#include "acl/acl.h"
#include "kernel.h"   // Device 侧核函数声明

aclError relu_grad_host(
    void *h_grad, void *h_feat, void *h_back,
    int64_t *dims, int elem_cnt, aclDataType dtype)
{
    // 1. 资源初始化
    aclrtStream stream;
    aclrtMalloc(&d_grad, byte_cnt, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_feat, byte_cnt, ...);
    aclrtMalloc(&d_back, byte_cnt, ...);
    aclrtCreateStream(&stream);

    // 2. H2D + 预处理（类型转换 / 广播已在外部完成）
    aclrtMemcpy(d_grad, h_grad, byte_cnt, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_feat, h_feat, byte_cnt, ACL_MEMCPY_HOST_TO_DEVICE);

    // 3. 核函数参数块
    ReluGradKernelArgs args{
        .grad  = (uint8_t*)d_grad,
        .feat  = (uint8_t*)d_feat,
        .back  = (uint8_t*)d_back,
        .elem  = elem_cnt,
        .dtype = dtype
    };

    // 4. 计算线程布局（以 256 元素 / Block 为例）
    int32_t blockSize = 256;
    int32_t gridSize  = (elem_cnt + blockSize - 1) / blockSize;
    aclLaunchKernel((void*)ReluGradKernel,
                    gridSize, blockSize, &args, sizeof(args), stream);

    // 5. D2H + 类型还原
    aclrtMemcpy(h_back, d_back, byte_cnt, ACL_MEMCPY_DEVICE_TO_HOST);

    // 6. 释放
    aclrtFree(d_grad); aclrtFree(d_feat); aclrtFree(d_back);
    aclrtDestroyStream(stream);
    return ACL_SUCCESS;
}