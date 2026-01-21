#include "smooth_l1_loss_grad_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void smooth_l1_loss_grad_v2_impl(
    GM_ADDR predict, GM_ADDR label, GM_ADDR dout, 
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SmoothL1LossGradV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(SmoothL1LossGradV2TilingData, tilingData, tiling);
    
    if (tilingData.dataType == 0) {
        MySmoothL1LossGradV2::KernelSmoothL1LossGradV2<half> op;
        op.Init(predict, label, dout, output, &tilingData);
        op.Process();
    } else if (tilingData.dataType == 1) {
        MySmoothL1LossGradV2::KernelSmoothL1LossGradV2<float> op;
        op.Init(predict, label, dout, output, &tilingData);
        op.Process();
    } else if (tilingData.dataType == 2) {
        MySmoothL1LossGradV2::KernelSmoothL1LossGradV2<bfloat16_t> op;
        op.Init(predict, label, dout, output, &tilingData);
        op.Process();
    }
}

#ifndef __CCE_KT_TEST__
extern "C" __global__ __aicore__ void SmoothL1LossGradV2(
    GM_ADDR predict, GM_ADDR label, GM_ADDR dout, 
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    smooth_l1_loss_grad_v2_impl<0>(predict, label, dout, output, workspace, tiling);
}
#endif