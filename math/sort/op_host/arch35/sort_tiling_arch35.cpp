/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sort_tiling_arch35.cpp
 * \brief sort ac tiling impl
 */
#include "sort_tiling_arch35.h"

#include <iostream>
#include <limits>

#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/sort_tiling_data.h"
#include "../../op_kernel/arch35/sort_tiling_key.h"

namespace optiling {
constexpr size_t WORK_SPACE_SIZE = 16 * 1024 * 1024;
const uint32_t BIN_NUM = 256;                   // 直方图一次处理256B
const uint32_t SMALL_TILE_DATA_NUM = 1024;      // 测试数据得出一次至少处理1024，sort性能比较好
const uint32_t SIMT_UB = 32768;                 // 预留了32k给simt使用
const uint32_t TILE_DATA_NUM = 4096;            // merge_sort一次ub处理的数据量
const uint32_t UB_CONST_INT32 = 4096;           // 输出idx为int32时kernel侧需要的固定ub大小
const uint32_t UB_CONST_INT64 = 7168;           // 输出idx为int64时kernel侧需要的固定ub大小
const uint32_t SMALL_SORT_MAX_DATA_SIZE_FP32 = 4096; // fp32 走merge sort条件
const uint32_t SMALL_SORT_MAX_DATA_SIZE_FP16 = 1024; // fp16 或者 bf16 走merge sort条件
const uint32_t CONST_10 = 10;
const uint32_t CONST_14 = 14;
const uint64_t SCH_ID_2 = 2;
const uint64_t SCH_ID_3 = 3;
const uint64_t SCH_ID_4 = 4;
const uint64_t SCH_ID_5 = 5;
const uint32_t CONST_2 = 2;
const uint32_t SMALL_AXIS_THRESHOLD = 16;
const uint32_t SMALL_AXIS_RADIX_BITS = 8;
const uint32_t SMALL_AXIS_LOCAL_INDEX_BYTES = 2;
const uint32_t SMALL_AXIS_BUCKET_COUNTER_BYTES = 2;
const uint32_t SMALL_AXIS_BATCH_ALIGN = 8;
const uint32_t SMALL_AXIS_BATCH_MIN = 8;
const uint32_t MULTI_CORE_MERGE_SORT_MAX_SIZE = 32768;
const uint32_t MERGE_SORT_DEALING_LIST_NUM = 4;
const uint32_t MERGE_SORT_DATASIZE = 8;
const int64_t MERGE_SORT_WORKSPACE_PARAM = 5;
const int64_t ONE_CORE_DATA_SIZE = 1024;
const uint32_t SORT_STRUCT_SIZE_FP32 = 8;          // fp32 sort struct size (index + value)
const uint32_t MERGE_BIG_BATCH_SORT_ALIGN = 32;    // Sort/Extract API alignment requirement (elements)
const uint32_t MERGE_BIG_BATCH_MAX_BLOCKS = 256;   // Beyond 4 merge rounds (>256 blocks), radix sort has little performance disadvantage

struct SortTileInfo {
    uint32_t coreNumNeed = 0;
    uint32_t lastDimTileNum = 0;
    uint32_t unsortedDimParallel = 1;
    uint32_t ubSize = 0;
    uint32_t blockUbSize = 0;
    uint32_t dtypeSize = 0;
    uint32_t y2DtypeSize = 0;
    uint32_t maxCoreNum = 0;
    uint32_t numTileDataSize = 0;
    uint32_t sortLoopTimes = 0;
    uint32_t lastDimNeedCore = 0;
    uint32_t keyParams0 = 0;
    uint32_t keyParams1 = 0;
    uint32_t keyParams2 = 0;
    uint32_t keyParams3 = 0;
    uint32_t keyParams4 = 0;
    uint32_t keyParams5 = 0;
    uint32_t tmpUbSize = 0;
    bool isDescend = false;
    ge::DataType dataType = ge::DT_UINT8;
    uint32_t isInt32 = 0;
    int32_t xDimNum = 0;
    int64_t sortAxisNum = 1;
    int64_t unSortDimNum = 1;
};
static const std::map<ge::DataType, uint32_t> tilingDataTypeBitMap = {
    { ge::DT_INT64, 8 },  { ge::DT_INT32, 4 },   { ge::DT_INT16, 2 },  { ge::DT_INT8, 1 },
    { ge::DT_UINT64, 8 }, { ge::DT_UINT32, 4 },  { ge::DT_UINT16, 2 }, { ge::DT_UINT8, 1 },
    { ge::DT_FLOAT, 4 },  { ge::DT_FLOAT16, 2 }, { ge::DT_BF16, 2 }
};
static const std::map<ge::DataType, uint32_t> mergeType = { { ge::DT_FLOAT, 4 },
    { ge::DT_FLOAT16, 2 },
    { ge::DT_BF16, 2 } };

uint32_t CeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return static_cast<uint32_t>(a);
    }
    return static_cast<uint32_t>((a + b - 1) / b);
}

template <typename T>
auto CeilDivMul(int64_t a, int64_t b) ->T const
{
    if (b == 0) {
        return static_cast<T>(a);
    }
    return static_cast<T>(((a + b - 1) / b) * b);
}

ge::graphStatus CheckInputAndOutput(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo); 
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= static_cast<uint64_t>(SIMT_UB),
        OP_LOGE(context->GetNodeName(), "allUb must greater than simtUb, but is %lu", ubSize),
        return ge::GRAPH_FAILED);
    const uint32_t BLOCK_UB = Ops::Base::GetUbBlockSize(context);
    sortTileInfo.blockUbSize = BLOCK_UB;
    OP_LOGI(context->GetNodeName(), "ubSize is %ld, blockUbSize %u", ubSize, sortTileInfo.blockUbSize);
    sortTileInfo.ubSize = ubSize;
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape &inputShape = Ops::Base::EnsureNotScalar(inputShapePtr->GetStorageShape());
    auto yStorage = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yStorage);
    const gert::Shape &outShape = Ops::Base::EnsureNotScalar(yStorage->GetStorageShape());
    auto yStorage1 = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yStorage1);
    const gert::Shape &outShape1 = Ops::Base::EnsureNotScalar(yStorage1->GetStorageShape());
    OP_CHECK_IF(inputShape.GetShapeSize() == 0 || outShape.GetShapeSize() == 0,
        OP_LOGE(context->GetNodeName(), "not support empty input or output"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(outShape != outShape1 || outShape != inputShape,
        OP_LOGE(context->GetNodeName(), "input and outputs shape must be same"),
        return ge::GRAPH_FAILED);
    int32_t xDimNum = inputShape.GetDimNum();
    sortTileInfo.xDimNum = xDimNum;
    int64_t sortAxisNum = inputShape.GetDim(xDimNum - 1);
    sortTileInfo.sortAxisNum = sortAxisNum;
    int64_t unSortDimNum = static_cast<int64_t>(1);
    for (uint32_t i = 0; i < static_cast<uint32_t>((xDimNum - 1)); i++) {
        int64_t dimSize = static_cast<int64_t>(inputShape.GetDim(i));
        unSortDimNum *= dimSize;
    }
    sortTileInfo.unSortDimNum = unSortDimNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SortCheckParams(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    OP_CHECK_IF(CheckInputAndOutput(context, sortTileInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "CheckInputAndOutput failed"), return ge::GRAPH_FAILED);
    auto inputDescPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescPtr);
    ge::DataType dataType = inputDescPtr->GetDataType();
    OP_CHECK_IF(tilingDataTypeBitMap.count(dataType) == 0,
        OP_LOGE(context->GetNodeName(), "Not support data type"), return ge::GRAPH_FAILED);
    sortTileInfo.dataType = dataType;
    sortTileInfo.dtypeSize = tilingDataTypeBitMap.find(dataType)->second;
    auto outDescPtr = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDescPtr);
    auto y2DType = outDescPtr->GetDataType();
    auto outDescPtr0 = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDescPtr0);
    auto y1DType = outDescPtr0->GetDataType();
    OP_CHECK_IF((y2DType != ge::DT_INT64) && (y2DType != ge::DT_INT32),
        OP_LOGE(context->GetNodeName(), "Not support y2 type"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(y1DType != dataType,
        OP_LOGE(context->GetNodeName(), "input0 dtype must be same as output0 dtype"),
        return ge::GRAPH_FAILED);
    sortTileInfo.y2DtypeSize = tilingDataTypeBitMap.find(y2DType)->second;
    auto const attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool *isDescending = attrs->GetAttrPointer<bool>(1);
    const int64_t *sortAxisPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, isDescending);
    OP_CHECK_NULL_WITH_CONTEXT(context, sortAxisPtr);
    int32_t sortAxis = static_cast<int32_t>(*sortAxisPtr);
    sortAxis = sortAxis < 0 ? (sortAxis + sortTileInfo.xDimNum) : sortAxis;
    OP_CHECK_IF(sortAxis != (sortTileInfo.xDimNum - 1),
        OP_LOGE(context->GetNodeName(), "only support last dim sort, but axis is %d", sortAxis),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void SetSortTmpSize(ge::DataType dataType, uint32_t tileData, bool isDescend, SortTileInfo &sortTileInfo)
{
    int64_t realLen = std::min(sortTileInfo.sortAxisNum, static_cast<int64_t>(tileData));
    std::vector<int64_t> shapeVec = { realLen };
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0, minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGI("RadixSortTiling", "api of sort shape is %ld, maxUb is %u", realLen, maxValue);
    sortTileInfo.tmpUbSize = maxValue;
    return;
}

bool IsMergeSort(SortTileInfo &sortTileInfo)
{
    // fp16 和 bf16 进入条件和 fp32 进入条件不一样，由于基数排序对 fp16 和 bf16 只需要排序两轮，而对 fp32 需要排序四轮
    // 当前设置 SMALL_SORT_MAX_DATA_SIZE_FP32 是 SMALL_SORT_MAX_DATA_SIZE_FP16 的两倍
    bool supportForFp16 = (sortTileInfo.sortAxisNum <= SMALL_SORT_MAX_DATA_SIZE_FP16) &&
                          (sortTileInfo.dataType == ge::DT_FLOAT16 || sortTileInfo.dataType == ge::DT_BF16);
    bool supportForFp32 =
        (sortTileInfo.sortAxisNum <= SMALL_SORT_MAX_DATA_SIZE_FP32) && (sortTileInfo.dataType == ge::DT_FLOAT);
    return supportForFp16 || supportForFp32;
}

bool IsMergeSortMultiCore(SortTileInfo &sortTileInfo)
{
    bool isMuiltiCoreMergeSort =
        ((sortTileInfo.unSortDimNum == 1) && (sortTileInfo.sortAxisNum <= MULTI_CORE_MERGE_SORT_MAX_SIZE) &&
         (sortTileInfo.sortAxisNum > SMALL_SORT_MAX_DATA_SIZE_FP32) && (sortTileInfo.dataType == ge::DT_FLOAT));
    return isMuiltiCoreMergeSort;
}

uint32_t ComputeMergeBigBatchBlockSortSize(const SortTileInfo &sortTileInfo)
{
    // Phase 2 bottleneck: mergeIn(4 blocks) + mergeOut(4 blocks) of sort-struct data
    //   = MERGE_LIST_MAX_NUM * 2(in+out) * SORT_STRUCT_SIZE_FP32 * blockSortSize
    constexpr uint32_t MERGE_LIST_MAX_NUM = 4;
    constexpr uint32_t PHASE2_BYTES_PER_ELEM = MERGE_LIST_MAX_NUM * 2 * SORT_STRUCT_SIZE_FP32;  // = 64

    uint32_t blockSortSize = sortTileInfo.ubSize / PHASE2_BYTES_PER_ELEM;
    return (blockSortSize / MERGE_BIG_BATCH_SORT_ALIGN) * MERGE_BIG_BATCH_SORT_ALIGN;
}

uint32_t ComputeMergeBigBatchExtractChunkSize(const SortTileInfo &sortTileInfo)
{
    // Phase 3: extractIn(x2) + outValue(x2) + outIdx(x2) + outIdxInt64(x2, int64 only)
    //   int32: (SORT_STRUCT_SIZE_FP32 + sizeof(float) + sizeof(int32_t)) * DOUBLE_BUFFER = 32
    //   int64: + sizeof(int64_t) * DOUBLE_BUFFER = 48
    constexpr uint32_t PHASE3_BYTES_PER_ELEM = (SORT_STRUCT_SIZE_FP32 + sizeof(float) +
        sizeof(int32_t) + sizeof(int64_t)) * 2;  // = 48, use int64 for safety

    uint32_t extractChunkSize = sortTileInfo.ubSize / PHASE3_BYTES_PER_ELEM;
    return (extractChunkSize / MERGE_BIG_BATCH_SORT_ALIGN) * MERGE_BIG_BATCH_SORT_ALIGN;
}

bool IsMergeBigBatchAxisInRange(const SortTileInfo &sortTileInfo, uint32_t blockSortSize)
{
    if (blockSortSize == 0) {
        return false;
    }
    int64_t maxSortAxisNum = static_cast<int64_t>(blockSortSize) * MERGE_BIG_BATCH_MAX_BLOCKS;
    return sortTileInfo.sortAxisNum <= maxSortAxisNum;
}

/**
 * @brief Check if we should use SORT_MERGE for big batch scenario
 * @details Conditions: fp32 + B >= maxCoreNum + N > 4096 + blocksPerRow <= 256
 */
bool IsMergeBigBatch(SortTileInfo &sortTileInfo)
{
    if (sortTileInfo.dataType != ge::DT_FLOAT) {
        return false;
    }
    if (sortTileInfo.unSortDimNum < sortTileInfo.maxCoreNum) {
        return false;
    }
    if (sortTileInfo.sortAxisNum <= SMALL_SORT_MAX_DATA_SIZE_FP32) {
        return false;
    }

    uint32_t blockSortSize = ComputeMergeBigBatchBlockSortSize(sortTileInfo);
    if (!IsMergeBigBatchAxisInRange(sortTileInfo, blockSortSize)) {
        return false;
    }

    if (ComputeMergeBigBatchExtractChunkSize(sortTileInfo) == 0) {
        return false;
    }

    return true;
}

bool IsRadixSortOneCore(SortTileInfo &sortTileInfo)
{
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        return false;
    }
    uint32_t xUbSize = sortTileInfo.sortAxisNum * sortTileInfo.dtypeSize;
    xUbSize = CeilDivMul<uint32_t>(int64_t(xUbSize), int64_t(sortTileInfo.blockUbSize));
    uint32_t y2UbSize = sortTileInfo.sortAxisNum * static_cast<uint32_t>(sizeof(int32_t));
    y2UbSize = CeilDivMul<uint32_t>(int64_t(y2UbSize), int64_t(sortTileInfo.blockUbSize));
    uint32_t halfNum = y2UbSize / static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.y2DtypeSize == static_cast<uint32_t>(sizeof(int64_t))) {
        y2UbSize = y2UbSize * CONST_2;
    }
    int64_t remainUb = static_cast<int64_t>(sortTileInfo.ubSize) - static_cast<int64_t>(xUbSize * CONST_2 + y2UbSize);
    if (remainUb <= static_cast<int64_t>(0)) {
        return false;
    }
    sortTileInfo.keyParams0 = xUbSize;
    sortTileInfo.keyParams1 = y2UbSize;
    sortTileInfo.keyParams2 = halfNum;
    remainUb = (remainUb / int64_t(sortTileInfo.blockUbSize)) * int64_t(sortTileInfo.blockUbSize);
    SetSortTmpSize(sortTileInfo.dataType, sortTileInfo.sortAxisNum, sortTileInfo.isDescend, sortTileInfo);
    int64_t tmpUb = static_cast<int64_t>(sortTileInfo.tmpUbSize);
    OP_LOGI("RadixSortTiling", "remainUb is %ld, tmpUb is %ld", remainUb, tmpUb);
    return tmpUb <= remainUb;
}

uint32_t AlignDownSmallAxis(uint32_t value, uint32_t align)
{
    if (align == 0) {
        return value;
    }
    return (value / align) * align;
}

uint32_t AlignUpSmallAxis(uint32_t value, uint32_t align)
{
    if (align == 0) {
        return value;
    }
    return CeilDivMul<uint32_t>(static_cast<int64_t>(value), static_cast<int64_t>(align));
}

bool IsSmallAxisDataTypeSupported(const SortTileInfo &sortTileInfo)
{
    if (sortTileInfo.y2DtypeSize != sizeof(int32_t)) {
        return false;
    }
    switch (sortTileInfo.dataType) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_INT16:
        case ge::DT_UINT16:
        case ge::DT_INT32:
        case ge::DT_UINT32:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return true;
        default:
            return false;
    }
}

uint32_t GetSmallAxisKeyBytes(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return sizeof(uint8_t);
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return sizeof(uint16_t);
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return sizeof(uint32_t);
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return sizeof(uint64_t);
        default:
            return 0;
    }
}

uint32_t GetSmallAxisPassCount(uint32_t keyBytes, uint32_t radixBits)
{
    return CeilDiv(static_cast<int64_t>(keyBytes * 8), static_cast<int64_t>(radixBits));
}

uint32_t ComputeSmallAxisRowBytes(uint32_t elemCount, uint32_t elemBytes, uint32_t blockUbSize)
{
    if (blockUbSize == 0) {
        return 0;
    }
    uint64_t rawBytes = static_cast<uint64_t>(elemCount) * static_cast<uint64_t>(elemBytes);
    if (rawBytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0;
    }
    return AlignUpSmallAxis(static_cast<uint32_t>(rawBytes), blockUbSize);
}

uint32_t ComputeSmallAxisBytesPerSeg(const SortTileInfo &sortTileInfo, uint32_t keyBytes, uint32_t bucketNum)
{
    if (sortTileInfo.blockUbSize == 0) {
        return 0;
    }
    const uint32_t BLOCK_UB = sortTileInfo.blockUbSize;
    // Small-axis path UB budget uses BLOCK_UB = Ops::Base::GetUbBlockSize() as the
    // unified alignment granularity for every row stride and per-segment buffer size.
    uint32_t segmentLen = static_cast<uint32_t>(sortTileInfo.sortAxisNum);
    uint32_t valueRowBytes = ComputeSmallAxisRowBytes(segmentLen, sortTileInfo.dtypeSize, BLOCK_UB);
    uint32_t keyRowBytes = ComputeSmallAxisRowBytes(segmentLen, keyBytes, BLOCK_UB);
    uint32_t idxRowBytes = ComputeSmallAxisRowBytes(segmentLen, SMALL_AXIS_LOCAL_INDEX_BYTES, BLOCK_UB);
    uint32_t idxOutRowBytes = ComputeSmallAxisRowBytes(segmentLen, sortTileInfo.y2DtypeSize, BLOCK_UB);
    uint32_t bucketRowBytes = ComputeSmallAxisRowBytes(bucketNum, SMALL_AXIS_BUCKET_COUNTER_BYTES, BLOCK_UB);
    if (valueRowBytes == 0 || keyRowBytes == 0 || idxRowBytes == 0 || idxOutRowBytes == 0 || bucketRowBytes == 0) {
        return 0;
    }

    uint64_t bytesPerSeg = static_cast<uint64_t>(CONST_2) *
                           (static_cast<uint64_t>(valueRowBytes) + static_cast<uint64_t>(keyRowBytes) +
                               static_cast<uint64_t>(idxRowBytes)) +
                           static_cast<uint64_t>(idxOutRowBytes) +
                           static_cast<uint64_t>(bucketRowBytes);
    if (bytesPerSeg > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0;
    }
    return static_cast<uint32_t>(bytesPerSeg);
}

bool EstimateSmallAxisBatching(const SortTileInfo &sortTileInfo, uint32_t &batchSize, uint32_t &batchNum,
    uint32_t &blockDim, uint32_t &bucketNum, uint32_t &passCount, uint32_t &keyBytes)
{
    if (!IsSmallAxisDataTypeSupported(sortTileInfo)) {
        return false;
    }
    if (sortTileInfo.sortAxisNum <= 0 || sortTileInfo.sortAxisNum > SMALL_AXIS_THRESHOLD) {
        return false;
    }
    if (sortTileInfo.unSortDimNum <= 1) {
        return false;
    }
    if (sortTileInfo.blockUbSize == 0) {
        return false;
    }
    keyBytes = GetSmallAxisKeyBytes(sortTileInfo.dataType);
    if (keyBytes == 0) {
        return false;
    }
    bucketNum = static_cast<uint32_t>(1U << SMALL_AXIS_RADIX_BITS);
    passCount = GetSmallAxisPassCount(keyBytes, SMALL_AXIS_RADIX_BITS);
    uint32_t reserveUb = UB_CONST_INT32;
    if (sortTileInfo.ubSize <= SIMT_UB + reserveUb) {
        return false;
    }
    uint32_t usableUb = sortTileInfo.ubSize - SIMT_UB - reserveUb;
    uint32_t bytesPerSeg = ComputeSmallAxisBytesPerSeg(sortTileInfo, keyBytes, bucketNum);
    if (bytesPerSeg == 0 || usableUb < bytesPerSeg) {
        return false;
    }
    uint32_t sUbMax = usableUb / bytesPerSeg;
    if (sUbMax == 0) {
        return false;
    }
    uint32_t sParallelMax = static_cast<uint32_t>(std::max<int64_t>(1,
        sortTileInfo.unSortDimNum / std::max<int64_t>(1, static_cast<int64_t>(sortTileInfo.maxCoreNum))));
    uint32_t sCandidate = std::min(sUbMax, sParallelMax);
    sCandidate = std::max(sCandidate, SMALL_AXIS_BATCH_MIN);
    sCandidate = std::min(sCandidate, sUbMax);
    batchSize = AlignDownSmallAxis(sCandidate, SMALL_AXIS_BATCH_ALIGN);
    if (batchSize == 0) {
        batchSize = 1;
    }
    batchNum = CeilDiv(sortTileInfo.unSortDimNum, static_cast<int64_t>(batchSize));
    blockDim = std::min(sortTileInfo.maxCoreNum, batchNum);
    if (batchNum == 0 || blockDim == 0) {
        return false;
    }
    return true;
}

bool IsSmallAxisBatchedRadix(SortTileInfo &sortTileInfo)
{
    uint32_t batchSize = 0;
    uint32_t batchNum = 0;
    uint32_t blockDim = 0;
    uint32_t bucketNum = 0;
    uint32_t passCount = 0;
    uint32_t keyBytes = 0;
    return EstimateSmallAxisBatching(sortTileInfo, batchSize, batchNum, blockDim, bucketNum, passCount, keyBytes);
}

void GetSmallAxisBatchedRadix(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    uint32_t batchSize = 0;
    uint32_t batchNum = 0;
    uint32_t blockDim = 0;
    uint32_t bucketNum = 0;
    uint32_t passCount = 0;
    uint32_t keyBytes = 0;
    bool ok = EstimateSmallAxisBatching(sortTileInfo, batchSize, batchNum, blockDim, bucketNum, passCount, keyBytes);
    if (!ok) {
        return;
    }
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.sortAxisNum);
    sortTileInfo.keyParams0 = batchSize;
    sortTileInfo.keyParams1 = batchNum;
    sortTileInfo.keyParams2 = bucketNum;
    sortTileInfo.keyParams3 = passCount;
    sortTileInfo.keyParams4 = SMALL_AXIS_RADIX_BITS;
    sortTileInfo.keyParams5 = keyBytes;
    sortTileInfo.coreNumNeed = blockDim;
    sortTileInfo.lastDimNeedCore = blockDim;
    sortTileInfo.lastDimTileNum = 1;
    sortTileInfo.unsortedDimParallel = blockDim;
    sortTileInfo.sortLoopTimes = batchNum;
    sortTileInfo.tmpUbSize = 0;
    size_t *userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = 0;
    context->SetScheduleMode(1);
}

uint32_t ComputeRemainUb(SortTileInfo &sortTileInfo, uint32_t tileData, uint32_t ubExtra, uint32_t tileFactor)
{
    uint32_t tmpUb = sortTileInfo.ubSize - (ubExtra + tileFactor * tileData);
    return tmpUb;
}

void AdjTmpUb(SortTileInfo &sortTileInfo, uint32_t tileData, uint32_t ubExtra, uint32_t tileFactor)
{
    uint32_t remainUbNew = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor) - sortTileInfo.tmpUbSize;
    remainUbNew = remainUbNew > sortTileInfo.blockUbSize ? (remainUbNew - sortTileInfo.blockUbSize) : uint32_t(0);
    uint32_t alignUbSize = (remainUbNew / sortTileInfo.blockUbSize) * sortTileInfo.blockUbSize;
    OP_LOGI("RadixSortTiling", "alignUbSize %u", alignUbSize);
    sortTileInfo.tmpUbSize = sortTileInfo.tmpUbSize + alignUbSize; // 剩余的ub都给tmpUbsize
}

void ComputeTileDataOne(SortTileInfo &sortTileInfo, uint32_t lastDimTileNum,  uint32_t ubExtra, uint32_t &tileData,
                        uint32_t tileFactor)
{
    uint32_t allCore = CeilDivMul<uint32_t>(int64_t(lastDimTileNum), int64_t(sortTileInfo.maxCoreNum));
    uint32_t newTileData = CeilDiv(sortTileInfo.sortAxisNum, int64_t(allCore));
    tileData = CeilDivMul<uint32_t>(int64_t(newTileData), int64_t(BIN_NUM));
    tileData = std::max(tileData, SMALL_TILE_DATA_NUM);
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
    return;
}

bool NeedAdjTileData(SortTileInfo &sortTileInfo, uint32_t &tileData, uint32_t lastDimTileNum, uint32_t ubExtra,
                     uint32_t tileFactor)
{
    if (sortTileInfo.unSortDimNum == int64_t(1) && lastDimTileNum == uint32_t(1)) {
        OP_LOGI("RadixSortTiling", "unSortDimNum and lastDimTileNum is 1");
        uint32_t newTileData = CeilDiv(sortTileInfo.sortAxisNum, int64_t(sortTileInfo.maxCoreNum));
        newTileData = CeilDivMul<uint32_t>(int64_t(newTileData), int64_t(BIN_NUM));
        tileData = std::max(newTileData, SMALL_TILE_DATA_NUM);
        SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
        AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum == int64_t(1) || (lastDimTileNum >= sortTileInfo.maxCoreNum)) {
        // b为1时，尽量均匀分核，同时保证处理的最小的tile_data为1024
        OP_LOGI("RadixSortTiling", "unSortDimNum is 1 and lastDimTileNum greater than allCore");
        ComputeTileDataOne(sortTileInfo, lastDimTileNum, ubExtra, tileData, tileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum > int64_t(1) && sortTileInfo.unSortDimNum < int64_t(sortTileInfo.maxCoreNum) &&
        lastDimTileNum == uint32_t(1)) {
        OP_LOGI("RadixSortTiling", "unSortDimNum greater than 1,and unSortDimNum small and lastDimTileNum is one");
        uint32_t hCore = sortTileInfo.maxCoreNum / static_cast<uint32_t>(sortTileInfo.unSortDimNum);
        uint32_t hTileData = static_cast<uint32_t>(sortTileInfo.sortAxisNum) / hCore;
        tileData = CeilDivMul<uint32_t>(int64_t(hTileData), int64_t(BIN_NUM));
        SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
        AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
        return tileData;
    }
    if (sortTileInfo.unSortDimNum > int64_t(1) && lastDimTileNum > uint32_t(1)) {
        // b大于1且h轴循环次数小于总核数，也就是b轴核数大于1
        OP_LOGI("RadixSortTiling", "unSortDimNum is one, lastDimTileNum greater than one");
        int64_t newTileData = sortTileInfo.sortAxisNum / int64_t(lastDimTileNum);
        tileData = CeilDivMul<uint32_t>(newTileData, int64_t(BIN_NUM));
        lastDimTileNum = CeilDiv(sortTileInfo.sortAxisNum, int64_t(tileData));
        uint32_t bCore = lastDimTileNum == 0 ? sortTileInfo.maxCoreNum : sortTileInfo.maxCoreNum / lastDimTileNum;
        if (lastDimTileNum < sortTileInfo.maxCoreNum && sortTileInfo.unSortDimNum < int64_t(sortTileInfo.maxCoreNum)) {
            if (sortTileInfo.unSortDimNum < int64_t(bCore)) {
                bCore = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
                uint32_t hCore = sortTileInfo.maxCoreNum / bCore;
                uint32_t tileDataNew = CeilDiv(int64_t(sortTileInfo.sortAxisNum), int64_t(hCore));
                tileData = CeilDivMul<uint32_t>(int64_t(tileDataNew), int64_t(BIN_NUM));
            }
        }
        if (bCore == static_cast<uint32_t>(1) && lastDimTileNum < sortTileInfo.maxCoreNum) {
            ComputeTileDataOne(sortTileInfo, lastDimTileNum, ubExtra, tileData, tileFactor);
        }
        SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
        AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
        return true;
    }
    return false;
}

uint32_t ComputeTileData(SortTileInfo &sortTileInfo)
{
    uint32_t ubExtra;
    uint32_t tileFactor;
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        ubExtra = UB_CONST_INT64;
        tileFactor = CONST_14 + sortTileInfo.dtypeSize;
    } else {
        ubExtra = UB_CONST_INT32;
        tileFactor = CONST_10 + sortTileInfo.dtypeSize;
    }

    uint32_t tileData = (sortTileInfo.ubSize - ubExtra) / tileFactor;
    tileData = (tileData / BIN_NUM) * BIN_NUM;

    uint32_t remainUb = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor);
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);

    uint32_t tmpUbSize = sortTileInfo.tmpUbSize;
    while (tmpUbSize > remainUb) {
        tileData = tileData - BIN_NUM;
        remainUb = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor);
        SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
        tmpUbSize = sortTileInfo.tmpUbSize;
    }
    uint32_t lastDimTileNum = CeilDiv(sortTileInfo.sortAxisNum, int64_t(tileData));
    OP_LOGI("RadixSortTiling", "tileData %u, lastDimTileNum %u, tmpUbSize %u", tileData, lastDimTileNum, tmpUbSize);
    bool smallTile =
        (sortTileInfo.sortAxisNum <= static_cast<int64_t>(SMALL_TILE_DATA_NUM)) && lastDimTileNum == uint32_t(1);
    if ((lastDimTileNum % sortTileInfo.maxCoreNum == static_cast<uint32_t>(0)) || smallTile) {
        OP_LOGI("RadixSortTiling", "lastDimTileNum align or smallTile");
        AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
        return tileData;
    }
    if (NeedAdjTileData(sortTileInfo, tileData, lastDimTileNum, ubExtra, tileFactor)) {
        return tileData;
    }
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
    return tileData;
}

void GetMergeSortMultiCore(gert::TilingContext *context, SortTileInfo &sortTileInfo) {
    uint32_t coreNumNeed = static_cast<uint32_t>((sortTileInfo.sortAxisNum + ONE_CORE_DATA_SIZE - 1) / ONE_CORE_DATA_SIZE);
    uint32_t tileNum = static_cast<uint32_t>(sortTileInfo.sortAxisNum) / coreNumNeed;
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(sortTileInfo.sortAxisNum);
    sortTileInfo.lastDimNeedCore = coreNumNeed;
    sortTileInfo.numTileDataSize = tileNum;
    sortTileInfo.coreNumNeed = coreNumNeed;

    uint32_t byteNum = MERGE_SORT_DEALING_LIST_NUM * MERGE_SORT_DATASIZE * 2;//4list 8byte 2input/output
    byteNum += MERGE_SORT_DEALING_LIST_NUM * static_cast<uint32_t>(sizeof(uint32_t));//extract index
    if (sortTileInfo.y2DtypeSize == sizeof(int64_t)) {
        byteNum += MERGE_SORT_DEALING_LIST_NUM * static_cast<uint32_t>(sizeof(int64_t));
    }
    if (sortTileInfo.dataType == ge::DT_BF16) {
        byteNum += MERGE_SORT_DEALING_LIST_NUM * mergeType.find(ge::DT_BF16)->second;
        byteNum += MERGE_SORT_DEALING_LIST_NUM * static_cast<uint32_t>(sizeof(float));//extract value
    } else {
        byteNum += MERGE_SORT_DEALING_LIST_NUM * tilingDataTypeBitMap.find(sortTileInfo.dataType)->second;//extract value
    }
    sortTileInfo.keyParams0 = sortTileInfo.ubSize / byteNum;

    OP_LOGI("[mergeSort]", "maxDealingNum: %u", sortTileInfo.keyParams0);
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    size_t usrSize = static_cast<size_t>(
        MERGE_SORT_WORKSPACE_PARAM * sortTileInfo.sortAxisNum * static_cast<uint32_t>(sizeof(int32_t)));
    userWorkSpaceSize[0] = usrSize + WORK_SPACE_SIZE;
    context->SetScheduleMode(1);
    return;
}

void GetRadixSortOneCore(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    sortTileInfo.lastDimNeedCore = static_cast<uint32_t>(1);
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.sortAxisNum);
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(1);
    sortTileInfo.sortLoopTimes = CeilDiv(sortTileInfo.unSortDimNum, int64_t(sortTileInfo.maxCoreNum));
    if (sortTileInfo.sortLoopTimes > static_cast<uint32_t>(1)) {
        sortTileInfo.coreNumNeed = sortTileInfo.maxCoreNum;
    } else {
        uint32_t core = static_cast<uint32_t>(sortTileInfo.unSortDimNum) % sortTileInfo.maxCoreNum;
        sortTileInfo.coreNumNeed = core == uint32_t(0) ? sortTileInfo.maxCoreNum : core;
    }
    sortTileInfo.unsortedDimParallel = sortTileInfo.coreNumNeed;
    size_t *userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
    return;
}

void ComputeWorkSpace(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    uint32_t dtypeSizeWk = static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        dtypeSizeWk = static_cast<uint32_t>(sizeof(int64_t));
    }
    size_t excusiveBinsGmWkSize = static_cast<size_t>(sortTileInfo.keyParams1) * sortTileInfo.keyParams4 * dtypeSizeWk;
    excusiveBinsGmWkSize = CeilDivMul<size_t>(int64_t(excusiveBinsGmWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t globalHistGmWkSize =
        static_cast<size_t>(sortTileInfo.keyParams3) * sortTileInfo.keyParams2 * sortTileInfo.keyParams0 * dtypeSizeWk;
    globalHistGmWkSize = CeilDivMul<size_t>(int64_t(globalHistGmWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t outIdxDbWK = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel * dtypeSizeWk;
    outIdxDbWK = CeilDivMul<size_t>(int64_t(outIdxDbWK), int64_t(sortTileInfo.blockUbSize));

    size_t histTileGmWk = static_cast<size_t>(sortTileInfo.lastDimTileNum) * BIN_NUM * sortTileInfo.unsortedDimParallel *
        sizeof(int16_t) * CONST_2;

    size_t xB8GmWkSize = static_cast<size_t>(sortTileInfo.lastDimTileNum) * sortTileInfo.numTileDataSize *
        sortTileInfo.unsortedDimParallel;
    xB8GmWkSize = CeilDivMul<size_t>(int64_t(xB8GmWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t outValueDbWKSize =
        static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel * sortTileInfo.dtypeSize;
    outValueDbWKSize = CeilDivMul<size_t>(int64_t(outValueDbWKSize), int64_t(sortTileInfo.blockUbSize));

    OP_LOGI("RadixSortTiling",
        "excusiveBinsGmWkSize %lu, globalHistGmWkSize %lu, outIdxDbWK %lu, histTileGmWk %lu,"
        " xB8GmWkSize %lu, outValueDbWKSize %lu ",
        excusiveBinsGmWkSize, globalHistGmWkSize, outIdxDbWK, histTileGmWk, xB8GmWkSize, outValueDbWKSize);
    size_t *userWorkSpaceSize = context->GetWorkspaceSizes(1);
    size_t usrSize =
        excusiveBinsGmWkSize + globalHistGmWkSize + outIdxDbWK + histTileGmWk + xB8GmWkSize + outValueDbWKSize;
    userWorkSpaceSize[0] = usrSize + WORK_SPACE_SIZE;
    return;
}

void GetRadixSortMoreCore(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    sortTileInfo.ubSize = sortTileInfo.ubSize - SIMT_UB;
    uint32_t tileData = ComputeTileData(sortTileInfo);
    uint32_t lastDimTileNum = CeilDiv(int64_t(sortTileInfo.sortAxisNum), int64_t(tileData));
    if (sortTileInfo.maxCoreNum <= lastDimTileNum) {
        sortTileInfo.unsortedDimParallel = static_cast<uint32_t>(1);
    } else {
        sortTileInfo.unsortedDimParallel = lastDimTileNum == 0 ? sortTileInfo.maxCoreNum : sortTileInfo.maxCoreNum / lastDimTileNum;
        if (sortTileInfo.unSortDimNum < static_cast<int64_t>(sortTileInfo.unsortedDimParallel)) {
            sortTileInfo.unsortedDimParallel = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
        }
    }
    sortTileInfo.numTileDataSize = tileData;
    sortTileInfo.sortLoopTimes = CeilDiv(int64_t(sortTileInfo.unSortDimNum), int64_t(sortTileInfo.unsortedDimParallel));
    sortTileInfo.lastDimNeedCore = std::min(sortTileInfo.maxCoreNum, lastDimTileNum);
    sortTileInfo.coreNumNeed = sortTileInfo.unsortedDimParallel * sortTileInfo.lastDimNeedCore;
    sortTileInfo.lastDimTileNum = lastDimTileNum;

    uint32_t ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(uint32_t));
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(int64_t));
    }
    uint32_t allNumGloblHist = BIN_NUM * lastDimTileNum * sortTileInfo.dtypeSize * sortTileInfo.unsortedDimParallel;
    uint32_t allNumExcusiveBin = BIN_NUM * sortTileInfo.dtypeSize * sortTileInfo.unsortedDimParallel;
    uint32_t oneCoreSize = CeilDiv(int64_t(allNumGloblHist), int64_t(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams5 =
        std::max(static_cast<int64_t>(oneCoreSize), static_cast<int64_t>(sortTileInfo.blockUbSize));
    sortTileInfo.keyParams0 = CeilDiv(int64_t(allNumGloblHist), int64_t(sortTileInfo.keyParams5));
    sortTileInfo.keyParams3 = CeilDiv(int64_t(sortTileInfo.keyParams5), int64_t(ubSizeNum));
    sortTileInfo.keyParams2 = sortTileInfo.keyParams5 > ubSizeNum ? ubSizeNum : sortTileInfo.keyParams5;

    uint32_t oneCoreSize1 = CeilDiv(int64_t(allNumExcusiveBin), int64_t(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams4 =
        std::max(static_cast<int64_t>(oneCoreSize1), static_cast<int64_t>(sortTileInfo.blockUbSize));

    sortTileInfo.keyParams1 = CeilDiv(int64_t(allNumExcusiveBin), int64_t(sortTileInfo.keyParams4));
    ComputeWorkSpace(context, sortTileInfo);
    context->SetScheduleMode(1);
    return;
}

void FillTilingDataSort(SortTileInfo &sortTileInfo, SortRegBaseTilingData *sortTilingData)
{
    sortTilingData->numTileDataSize = sortTileInfo.numTileDataSize;
    sortTilingData->unsortedDimParallel = sortTileInfo.unsortedDimParallel;
    sortTilingData->lastDimTileNum = sortTileInfo.lastDimTileNum;
    sortTilingData->sortLoopTimes = sortTileInfo.sortLoopTimes;
    sortTilingData->lastDimNeedCore = sortTileInfo.lastDimNeedCore;
    sortTilingData->keyParams0 = sortTileInfo.keyParams0;
    sortTilingData->keyParams1 = sortTileInfo.keyParams1;
    sortTilingData->keyParams2 = sortTileInfo.keyParams2;
    sortTilingData->keyParams3 = sortTileInfo.keyParams3;
    sortTilingData->keyParams4 = sortTileInfo.keyParams4;
    sortTilingData->keyParams5 = sortTileInfo.keyParams5;
    sortTilingData->tmpUbSize = sortTileInfo.tmpUbSize;
    sortTilingData->lastAxisNum = sortTileInfo.sortAxisNum;
    sortTilingData->unsortedDimNum = sortTileInfo.unSortDimNum;
    return;
}

void PrintTilindDataSort(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    OP_LOGI(context->GetNodeName(),
        "realCoreNum %u, numTileDataSize %u, unsortedDimParallel %u, "
        "lastDimTileNum %u, sortLoopTimes %u, lastDimNeedCore %u, keyParams0 %u, keyParams1 %u "
        "keyParams2 %u, keyParams3 %u, keyParams4 %u, keyParams5 %u, tmpUbSize %u, "
        "lastAxisNum %ld, unsortedDimNum %ld ",
        sortTileInfo.coreNumNeed, sortTileInfo.numTileDataSize, sortTileInfo.unsortedDimParallel,
        sortTileInfo.lastDimTileNum, sortTileInfo.sortLoopTimes, sortTileInfo.lastDimNeedCore, sortTileInfo.keyParams0,
        sortTileInfo.keyParams1, sortTileInfo.keyParams2, sortTileInfo.keyParams3, sortTileInfo.keyParams4,
        sortTileInfo.keyParams5, sortTileInfo.tmpUbSize, sortTileInfo.sortAxisNum, sortTileInfo.unSortDimNum);
    return;
}

void GetMergeSort(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    // 1. 计算对齐后的排序轴元素数量
    uint32_t alignNum = CeilDivMul<uint32_t>(int64_t(sortTileInfo.sortAxisNum), int64_t(sortTileInfo.blockUbSize));
    if (alignNum == 0) {
        OP_LOGE(context->GetNodeName(), "alignNum is 0");
        return;
    }

    // 2. 计算单个核心一次处理的行数
    uint32_t tileData = TILE_DATA_NUM;
    uint32_t oneCoreRowNum = (tileData / CONST_2) / alignNum;
    oneCoreRowNum = (oneCoreRowNum == uint32_t(0) ? uint32_t(1) : oneCoreRowNum);

    // 3. 计算虚拟的未排序维度分块数
    uint32_t virUnsortedDimNum = CeilDiv(sortTileInfo.unSortDimNum, int64_t(oneCoreRowNum));

    // 4. 计算需要的核心数
    uint32_t coreNumNeed = 0;
    uint32_t sortLoopTimes = CeilDiv(int64_t(virUnsortedDimNum), int64_t(sortTileInfo.maxCoreNum));
    if (sortLoopTimes == static_cast<uint32_t>(1)) {
        uint32_t realCoreNum = virUnsortedDimNum % sortTileInfo.maxCoreNum;
        if (realCoreNum == static_cast<uint32_t>(0)) {
            realCoreNum = sortTileInfo.maxCoreNum;
        }
        coreNumNeed = realCoreNum;
    } else {
        coreNumNeed = sortTileInfo.maxCoreNum;
    }

    // 5. 计算tmpUbSize
    uint32_t maxTypeSize =
        (sortTileInfo.dataType == ge::DT_BF16) ? mergeType.find(ge::DT_FLOAT)->second : sortTileInfo.dtypeSize;
    auto platform_info = context->GetPlatformInfo();
    auto plat = platform_ascendc::PlatformAscendC(platform_info);
    uint32_t dataSizeNeed = AscendC::GetConcatTmpSize(plat, alignNum, maxTypeSize);
    dataSizeNeed = std::max(dataSizeNeed, sortTileInfo.blockUbSize);
    sortTileInfo.tmpUbSize = dataSizeNeed;

    // 6. 填充 SortTileInfo 结构体
    sortTileInfo.sortLoopTimes = sortLoopTimes;
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(1);
    sortTileInfo.unsortedDimParallel = coreNumNeed;
    sortTileInfo.lastDimNeedCore = static_cast<uint32_t>(1);
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.sortAxisNum);
    sortTileInfo.coreNumNeed = coreNumNeed;
    sortTileInfo.keyParams0 = oneCoreRowNum;
    sortTileInfo.keyParams1 = alignNum * oneCoreRowNum * sortTileInfo.dtypeSize;
    sortTileInfo.keyParams2 = alignNum * oneCoreRowNum * sortTileInfo.y2DtypeSize;
    sortTileInfo.keyParams3 = alignNum;
    sortTileInfo.keyParams4 = sortTileInfo.sortAxisNum > 2048 ? 1 : 2; // 输入输出队列数量，超过2048无法开启double buffer
    size_t *userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
}

/**
 * @brief Compute workspace size for MergeBigBatch scenario
 * @details Workspace layout:
 *          [0]: TMP_CACHE - per-core cache for sorted blocks
 *          Cache stores sort struct format (8 bytes/element: value + index interleaved)
 *          Cache layout per core: 1 batch's ping-pong buffer (reused across batches)
 *          Each batch: GetSortLen(alignNum) * SORT_STRUCT_SIZE_FP32 bytes
 */
void ComputeMergeBigBatchWorkSpace(gert::TilingContext *context, SortTileInfo &sortTileInfo,
    uint32_t batchPerCore, uint32_t alignNum)
{
    // Calculate cache size per batch using GetSortLen (32-element aligned)
    // Cache stores sort struct format (8 bytes/element: value + index interleaved)
    // Each batch needs alignNum * SORT_STRUCT_SIZE_FP32 * 2 (ping-pong)
    size_t cachePerBatch = static_cast<size_t>(alignNum) * SORT_STRUCT_SIZE_FP32 * 2;  // 8 bytes per element
    cachePerBatch = CeilDivMul<size_t>(cachePerBatch, sortTileInfo.blockUbSize);

    // Per core cache = 1 batch's cache (reused across batches within the same core)
    size_t cachePerCore = cachePerBatch;

    // Total workspace = per-core cache * actual core used
    uint32_t actualCoreNum = CeilDiv(sortTileInfo.unSortDimNum, batchPerCore);
    size_t totalCacheSize = cachePerCore * actualCoreNum;

    size_t *userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = totalCacheSize + WORK_SPACE_SIZE;

    OP_LOGI("MergeBigBatchTiling", "cachePerBatch %lu, cachePerCore %lu, actualCoreNum %u, totalCacheSize %lu",
        cachePerBatch, cachePerCore, actualCoreNum, totalCacheSize);
}

/**
 * @brief Get tiling parameters for MergeBigBatch scenario
 * @details Uses block-axis parallelism (batch dimension)
 *          Each core processes multiple batches serially
 */
void GetMergeBigBatch(gert::TilingContext *context, SortTileInfo &sortTileInfo)
{
    // 1. Batch per core
    uint32_t batchPerCore = CeilDiv(sortTileInfo.unSortDimNum, sortTileInfo.maxCoreNum);
    sortTileInfo.keyParams0 = batchPerCore;
    
    // 2. Actual core number needed
    uint32_t actualCoreNum = CeilDiv(sortTileInfo.unSortDimNum, batchPerCore);
    sortTileInfo.coreNumNeed = actualCoreNum;
    sortTileInfo.unsortedDimParallel = actualCoreNum;
    
    // 3. Block sort size (elements per UB sort block)
    uint32_t blockSortSize = ComputeMergeBigBatchBlockSortSize(sortTileInfo);

    // 4. Extract chunk size (elements per Phase 3 extract iteration)
    uint32_t extractChunkSize = ComputeMergeBigBatchExtractChunkSize(sortTileInfo);
    
    sortTileInfo.numTileDataSize = blockSortSize;
    sortTileInfo.keyParams4 = extractChunkSize;
    
    // Calculate max merge iterations to prevent infinite loops: INT32_MAX / blockSortSize
    sortTileInfo.keyParams5 = (blockSortSize > 0) ? 
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max() / blockSortSize) : 
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    
    // 5. Blocks per row (upper-bounded by 256 in IsMergeBigBatch)
    uint32_t blocksPerRow = CeilDiv(sortTileInfo.sortAxisNum, blockSortSize);
    sortTileInfo.lastDimTileNum = blocksPerRow;
    
    // 6. Aligned N for cache allocation
    uint32_t alignNum = blocksPerRow * blockSortSize;
    sortTileInfo.keyParams3 = alignNum;
    
    // 7. Actual core num used
    sortTileInfo.lastDimNeedCore = actualCoreNum;
    
    // 8. Compute workspace
    ComputeMergeBigBatchWorkSpace(context, sortTileInfo, batchPerCore, alignNum);
    
    OP_LOGI("MergeBigBatchTiling", 
        "B %ld, N %ld, batchPerCore %u, actualCoreNum %u, blockSortSize %u, extractChunkSize %u, "
        "blocksPerRow %u, alignNum %u, ubSize %u",
        sortTileInfo.unSortDimNum, sortTileInfo.sortAxisNum, batchPerCore, actualCoreNum, 
        blockSortSize, extractChunkSize, blocksPerRow, alignNum, sortTileInfo.ubSize);
}

ge::graphStatus RadixSortTiling(gert::TilingContext *context, int32_t maxCoreNum)
{
    SortRegBaseTilingData *sortTilingData{ nullptr };
    sortTilingData = context->GetTilingData<SortRegBaseTilingData>();
    OP_CHECK_IF(sortTilingData == nullptr,
        OP_LOGE(context->GetNodeName(), "get tilingdata ptr failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF((memset_s(sortTilingData, sizeof(SortRegBaseTilingData), 0, sizeof(SortRegBaseTilingData)) != EOK),
        OP_LOGE(context->GetNodeName(), "memset tilingdata failed"), return ge::GRAPH_FAILED);
    SortTileInfo sortTileInfo;
    OP_CHECK_IF(SortCheckParams(context, sortTileInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "check params failed"), return ge::GRAPH_FAILED);
    sortTileInfo.maxCoreNum = static_cast<uint32_t>(maxCoreNum);
    int64_t int32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    uint64_t isInt32 = static_cast<uint64_t>((sortTileInfo.sortAxisNum <= int32Max));
    const bool *isDescending = context->GetAttrs()->GetAttrPointer<bool>(1);
    uint64_t isDescend = *isDescending;
    sortTileInfo.isDescend = static_cast<bool>(isDescend);
    sortTileInfo.isInt32 = static_cast<uint32_t>(isInt32);
    OP_LOGI(context->GetNodeName(), "isInt32 is %lu, isDescend is %lu", isInt32, isDescend);
    uint64_t schId = static_cast<uint64_t>(0);
    if (IsSmallAxisBatchedRadix(sortTileInfo)) {
        schId = SCH_ID_5;
        GetSmallAxisBatchedRadix(context, sortTileInfo);
    } else if (IsMergeSort(sortTileInfo)) {
        schId = static_cast<uint64_t>(0);
        GetMergeSort(context, sortTileInfo);
    } else if (IsMergeSortMultiCore(sortTileInfo)) {
        schId = SCH_ID_3;
        GetMergeSortMultiCore(context, sortTileInfo);
    } else if (IsRadixSortOneCore(sortTileInfo)) {
        schId = static_cast<uint64_t>(1);
        GetRadixSortOneCore(context, sortTileInfo);
    } else if (IsMergeBigBatch(sortTileInfo)) {
        schId = SCH_ID_4;
        GetMergeBigBatch(context, sortTileInfo);
    } else {
        schId = SCH_ID_2;
        GetRadixSortMoreCore(context, sortTileInfo);
    }
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schId, isInt32, isDescend);
    OP_LOGI(context->GetNodeName(), "tilingKey is %lu, maxCoreNum %d, schId %lu", tilingKey, maxCoreNum, schId);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(sortTileInfo.coreNumNeed);
    context->SetLocalMemorySize(sortTileInfo.ubSize);
    FillTilingDataSort(sortTileInfo, sortTilingData);
    PrintTilindDataSort(context, sortTileInfo);
    OP_LOGI(context->GetNodeName(), "end RadixSortTIling ");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SortTilingSimt(gert::TilingContext *context, int32_t maxCoreNum)
{
    return RadixSortTiling(context, maxCoreNum);
}
}
