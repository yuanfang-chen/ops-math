// kernel.h
#pragma once
#include "ascendc.h"
using namespace ascendc;

struct ReluGradKernelArgs {
    uint8_t *grad, *feat, *back;
    int64_t elem;
    aclDataType dtype;
};

extern "C" __global__ __aicore__ void ReluGradKernel(ReluGradKernelArgs args)
{
    // 1. 初始化 GlobalTensor
    GlobalTensor<uint8_t> gradGm, featGm, backGm;
    gradGm.SetGlobalBuffer((__gm__ uint8_t*)args.grad, args.elem * GetSize(args.dtype));
    featGm.SetGlobalBuffer((__gm__ uint8_t*)args.feat, args.elem * GetSize(args.dtype));
    backGm.SetGlobalBuffer((__gm__ uint8_t*)args.back, args.elem * GetSize(args.dtype));

    // 2. 矢量管道资源
    TPipe pipe;
    TQue<QuePosition::VECIN, 1>  inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;

    // 3. 按 tile 循环
    constexpr int32_t tileLength = 256;
    int32_t loop = args.elem / tileLength;
    for (int i = 0; i < loop; ++i) {
        // 3-1 加载
        LocalTensor<float> gradLocal = inQueue.AllocTensor<float>();
        LocalTensor<float> featLocal = inQueue.AllocTensor<float>();
        DataCopy(gradLocal, gradGm[i * tileLength], tileLength);
        DataCopy(featLocal, featGm[i * tileLength], tileLength);

        // 3-2 计算
        LocalTensor<float> backLocal = outQueue.AllocTensor<float>();
        if (args.dtype == ACL_FLOAT16 || args.dtype == ACL_FLOAT) {
            // 优化路径：vcmp + vsel
            auto mask = VecMaskGen(featLocal, tileLength, "le", 0.0f);
            VecSel(backLocal, mask, 0.0f, gradLocal, tileLength);
        } else if (args.dtype == ACL_INT64) {
            auto mask = VecMaskGen(featLocal, tileLength, "le", int64_t(0));
            VecSel(backLocal, mask, int64_t(0), gradLocal, tileLength);
        } else {
            // 通用路径：掩码生成 + vmul
            LocalTensor<float> maskLocal = inQueue.AllocTensor<float>();
            VecMin(maskLocal, featLocal, 1.0f, tileLength);      // help_min=1
            VecMax(maskLocal, maskLocal, 0.0f, tileLength);      // 截断负值
            VecMul(backLocal, gradLocal, maskLocal, tileLength); // 0/1 掩码乘
        }

        // 3-3 写回
        DataCopy(backGm[i * tileLength], backLocal, tileLength);
        inQueue.FreeTensor(gradLocal);
        inQueue.FreeTensor(featLocal);
        outQueue.FreeTensor(backLocal);
    }
}