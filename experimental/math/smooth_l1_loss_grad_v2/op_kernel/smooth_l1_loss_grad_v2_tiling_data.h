#ifndef SMOOTH_L1_LOSS_GRAD_V2_TILING_DATA_H_
#define SMOOTH_L1_LOSS_GRAD_V2_TILING_DATA_H_

#include <stdint.h>

struct SmoothL1LossGradV2TilingData {
    // 数据分布参数
    uint32_t smallCoreDataNum;
    uint32_t bigCoreDataNum;
    uint32_t finalBigTileNum;
    uint32_t finalSmallTileNum;
    uint32_t tileDataNum;
    uint32_t smallTailDataNum;
    uint32_t bigTailDataNum;
    uint32_t tailBlockNum;
    
    // 算子参数
    float sigma;
    float cof;
    uint32_t totalElements;   // 广播后的总元素数
    int32_t reduction;        // 0=none, 1=mean, 2=sum
    int32_t dataType;         // 0=float16, 1=float32, 2=bfloat16
    
    // 广播参数
    uint32_t predictCoef;
    uint32_t labelCoef;
    uint32_t doutCoef;
    int32_t predictAxis;      // 广播维度: 0或1
    int32_t labelAxis;        // 广播维度: 0或1
    int32_t doutAxis;         // 广播维度: 0或1
    
    // 2维形状信息（用于Broadcast API）
    uint32_t broadcastShape2D[2];   // 广播后的2维形状
    uint32_t predictShape2D[2];     // predict的2维形状
    uint32_t labelShape2D[2];       // label的2维形状
    uint32_t doutShape2D[2];        // dout的2维形状
    
    // 原始形状信息（用于调试）
    uint32_t originalPredictShape[4];
    uint32_t originalLabelShape[4];
    uint32_t originalDoutShape[4];
    uint32_t ndim;                  // 原始维度数
};

#endif