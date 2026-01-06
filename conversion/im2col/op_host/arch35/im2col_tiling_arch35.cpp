/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <csdint>
#include "register/op_impl_registry.h"
#include "conversion/im2col/op_kernel/im2col_tilingdata.h"

struct Im2ColCompileInfo {};

class Im2ColTiling {
private:
    /* data */
    uint64_t ubSize_;
    uint64_t ubBlockSize_;
    uint64_t coreNum_;
    uint64_t sectorCacheLine_;
    int32_t sectorCacheElements_;
    int32_t ubBlockElements_;
    int32_t dSize_;

    Im2ColInputInfo input_;
    int64_t convKernelNumInWidth_{1};
    int64_t convKernelNumInHeight_{1};
    int64_t convKernelNum_{1};
    int64_t convKernelSize_{1};
    int64_t ratioInput_{1};
    int64_t ratioOutput_{1};

public:
    Im2ColTiling(/* args */);
    ~Im2ColTiling();

    ge::graphStatus DoTiling();

private:
    ge::graphStatus ParamCheck();

    void InferOut();

    ge::graphStatus GetSocInfo();

    ge::graphStatus Tiling4Format();

    ge::graphStatus Tiling4NCHW();

    ge::graphStatus Tiling4NHWC();
};

Im2ColTiling::Im2ColTiling(/* args */)
{}

Im2ColTiling::~Im2ColTiling()
{}

ge::graphStatus Im2ColTiling::DoTiling()
{
    // 校验属性， padding < 0, stride kernel_size, dilation <= 0, padding维度校验, dilation * kernelsize与输入shape+padding关系
    ParamCheck();

    // 输出宽高推导
    InferOut();

    // soc信息获取
    GetSocInfo();

    Tiling4Format();
}

ge::graphStatus Im2ColTiling::Tiling4NCHW()
{
    // 先假设以Sector  Cache的大小去切输出卷积核个数, 与输入的一行W能够提供的卷积核个数对比
    int64_t ubOutW = convKernelNumInWidth_ < sectorCacheElements_ ? convKernelNumInWidth_ : sectorCacheElements_;
    // 计算这部分卷积核个数需要的输入W长度
    int64_t ubOutH = input_.wKernelSize < sectorCacheElements_ ? input_.wKernelSize : sectorCacheElements_;
    int64_t effectW = (ubOutH - 1) * input_.wDilation + 1;
    int64_t wForOut = (ubOutW - 1) * input_.wStride + effectW;
    wForOut = wForOut > input_.W ? input_.W : wForOut; // 可能有pad，需要
    if (wForOut >= ubOutW * ubOutH) {
        ratioInput_ = ops::Base::CeilDiv(wForOut, ubOutW * ubOutH); // n : 1
    } else {
        ratioOutput_ = ops::Base::CeilDiv(ubOutW * ubOutH, wForOut); // 1 : n
    }
    // 总UB大小减去1KB(作为gather的索引缓存), 除以2(double buffer)之后, 按照比例划分
    // 如果分配的输出大小不足1K，使用SIMT


    // UB切分需要考虑ubFactorW小于和大于convKernelNumInWidth_的场景
    // 如果小于，那么需要考虑convKernelNumInWidth_上的尾块，即假设ubFactorW = 16， convKernelNumInWidth_=17时，ubFactorW上的第二次处理只能是1，如果还是16，则产生跨行搬运
    // 对于计算整个totalRectAngles有影响，totalRectAngles的宽方向应等于CeilDiv(convKernelNumInWidth_, ubFactorW) * convKernelNumInHeight_

    // 如果大于, ubFactorW需对齐到convKernelNumInWidth_，否则同样产生跨行搬运
}

ge::graphStatus Im2ColTiling::Tiling4NHWC()
{}

ge::graphStatus Im2ColTiling::Tiling4Format()
{
    dSize_ = ge::GetSizeByDataType();
    sectorCacheElements_ = sectorCacheLine_ / dSize_;
    ubBlockElements_ = ubBlockSize_ / dSize_;
    // 按照输入输出比例划分UB空间, (UB - 索引) / 2
    if (NCHW) {
        // 稀疏率较大，回退给SIMT
        Tiling4NCHW();
    } else if (NHWC) {
        // C == 1回退给NCHW
        Tiling4NHWC();
    }
}

void Im2ColTiling::InferOut()
{
    // 相对于KernelSize，受影响的宽、高
    int64_t effectW = (input_.wKernelSize - 1) * input_.wDilation + 1;
    convKernelNumInWidth_ = (input_.W + input_.wPaddingTop + input_.wPaddingBottom - effectW) / input_.wStride + 1;
    int64_t effectH = (input_.hKernelSize - 1) * input_.hDilation + 1;
    convKernelNumInHeight_ = (input_.H + input_.hPaddingTop + input_.hPaddingBottom - effectH) / input_.hStride + 1;
    convKernelNum_ = convKernelNumInWidth_ * convKernelNumInHeight_; // 输出W
    convKernelSize_ = input_.wKernelSize * input_.hKernelSize;       // 输出H
}

static ge::graphStatus Tiling4Im2Col(gert::TilingContext* context)
{
    // DoTiling
    Im2ColTiling tiling;
    tiling.DoTiling();
}


void CalcInputIndex()
{

}

static ge::graphStatus TilingPrepareForIm2Col([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Im2Col).Tiling(Tiling4Im2Col).TilingParse<Im2ColCompileInfo>(TilingPrepareForIm2Col);