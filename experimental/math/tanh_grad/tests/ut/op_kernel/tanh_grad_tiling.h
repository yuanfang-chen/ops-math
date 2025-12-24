/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file tanh_grad_tiling.h
 * \brief TanhGrad Tiling头文件
 */

#ifndef TANH_GRAD_TILING_H_
#define TANH_GRAD_TILING_H_

#include <cstdint>
#include <cstring>

#include "../../../op_kernel/tanh_grad_tiling_data.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace MyTanhGrad;

#define __aicore__
#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t *tiling, TanhGradTilingData *constData)
{
    const __gm__ uint32_t *src = (const __gm__ uint32_t *)tiling;
    uint32_t *dst = (uint32_t *)constData;
    for (size_t i = 0; i < sizeof(TanhGradTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(const uint8_t *tiling, TanhGradTilingData *constData)
{
    memcpy(constData, tiling, sizeof(TanhGradTilingData));
}
#endif // __NPU_TILING__

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    __ubuf__ tilingStruct *tilingDataPointer =                              \
        reinterpret_cast<__ubuf__ tilingStruct *>((__ubuf__ uint8_t *)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    TanhGradTilingData tilingData;             \
    InitTilingData(tilingArg, &tilingData)

// 注册Tiling数据结构的宏
#define REGISTER_TILING_DEFAULT(tilingStruct) \
    __ubuf__ tilingStruct* tilingData = reinterpret_cast<__ubuf__ tilingStruct*>(tiling);

#define REGISTER_TILING_DATA(tilingStruct, tilingData, tilingArg) \
    __ubuf__ tilingStruct *tilingData = reinterpret_cast<__ubuf__ tilingStruct *>((__ubuf__ uint8_t *)(tilingArg));

// Tiling编译信息结构体
namespace optiling {
struct TanhGradCompileInfo {
    int32_t totalCoreNum = 0;     // 总核心数
    int64_t ubSize = 0;           // UB内存大小
    bool isRegbase = false;       // 是否使用寄存器基础
    bool useDoubleBuffer = true;  // 是否使用双缓冲
    int32_t dataTypeSize = 0;     // 数据类型大小
    bool enablePrecisionReduce = true; // 是否启用精度降低
};
} // namespace optiling

// Tiling计算辅助函数
namespace TanhGradTilingUtils {
    
/**
 * @brief 计算UB分块数据数量
 * @param dataType 数据类型
 * @param ubSize UB大小
 * @return UB可以容纳的数据数量
 */
inline uint32_t CalculateUbDataNum(ge::DataType dataType, uint64_t ubSize)
{
    uint32_t typeSize = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeSize);
    
    if (typeSize == 0) {
        return 0;
    }
    
    // UB分块策略：float类型使用较小的分块，其他类型使用较大的分块
    uint32_t ubDataNum;
    if (dataType == ge::DT_FLOAT) {
        ubDataNum = 10U;  // 对应float32
    } else {
        ubDataNum = 16U;  // 对应float16/bfloat16
    }
    
    // 确保不超过UB容量
    uint32_t maxElements = ubSize / typeSize;
    return std::min(ubDataNum, maxElements);
}

/**
 * @brief 计算Tile数据数量
 * @param ubSize UB大小
 * @param typeSize 数据类型大小
 * @param bufferNum 缓冲区数量
 * @return 每个Tile的数据数量
 */
inline uint64_t CalculateTileDataNum(uint64_t ubSize, uint32_t typeSize, uint32_t bufferNum = 2)
{
    if (typeSize == 0 || bufferNum == 0) {
        return 0;
    }
    
    // 每个Tile可用的UB大小（考虑双缓冲）
    uint64_t tileUbSize = ubSize / bufferNum;
    
    // 根据数据类型调整Tile大小
    float factor = 1.0f;
    if (typeSize == 4) {  // float32
        factor = 0.8f;     // float32占用更多空间，使用较小的Tile
    }
    
    uint64_t tileDataNum = static_cast<uint64_t>(tileUbSize * factor / typeSize);
    
    // 对齐到32字节边界
    const uint32_t alignment = 32;
    uint64_t alignedDataNum = (tileDataNum * typeSize + alignment - 1) / alignment * alignment / typeSize;
    
    return alignedDataNum;
}

/**
 * @brief 验证Tiling参数有效性
 * @param tilingData Tiling数据
 * @param totalElements 总元素数量
 * @return 是否有效
 */
inline bool ValidateTilingData(const TanhGradTilingData& tilingData, uint64_t totalElements)
{
    // 检查基础参数
    if (tilingData.tileDataNum == 0) {
        return false;
    }
    
    // 检查核心数
    uint64_t totalCoreNum = tilingData.tailBlockNum;
    
    // 计算总处理的数据量
    uint64_t totalProcessedData = 
        tilingData.tailBlockNum * tilingData.bigCoreDataNum +
        (totalCoreNum - tilingData.tailBlockNum) * tilingData.smallCoreDataNum;
    
    // 总处理数据量应该等于或略大于总元素数量（因为有对齐）
    if (totalProcessedData < totalElements) {
        return false;
    }
    
    // 检查Tail数据
    if (tilingData.bigTailDataNum > tilingData.tileDataNum || 
        tilingData.smallTailDataNum > tilingData.tileDataNum) {
        return false;
    }
    
    // 检查Tile数量
    if (tilingData.finalBigTileNum == 0 || tilingData.finalSmallTileNum == 0) {
        return false;
    }
    
    return true;
}

} // namespace TanhGradTilingUtils

#endif // TANH_GRAD_TILING_H_