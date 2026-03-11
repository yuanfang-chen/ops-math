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
 * \file matmul_v2_compress_dequant_tiling.cpp
 * \brief Tiling implementation for matmul_v2_compress_dequant
 *        Core algorithm ported from pp_matmul_i8_nz_tiling.cpp
 */
#include "matmul_v2_compress_dequant_tiling.h"
#include "op_host/tiling_util.h"
#include "log/log.h"
#include <algorithm>
#include <cmath>

namespace optiling {

// ============================================================
// Constants (aligned with pp_matmul common_tiling.h)
// ============================================================
constexpr uint32_t BLOCK_SIZE_16 = 16;
constexpr uint32_t BLOCK_SIZE_INT8_K = 32;
constexpr uint32_t BASE_BLOCK_STEP = 2;
constexpr uint32_t FP16_BYTE_SIZE = 2;
constexpr uint32_t FP32_BYTE_SIZE = 4;
constexpr float INT8_DTYPE_SIZE = 1.0f;
constexpr uint32_t AXES_ALIGN_SIZE = 512;
constexpr uint32_t AXES_ALIGN_SIZE_INT8 = 256;
constexpr uint32_t L0AB_PP_BUF_LEN_FP16 = 131072;       // 128 KB
constexpr uint32_t L1AB_PP_BUF_LEN_INT8_SPARSE = 163840; // 160 KB
constexpr uint32_t ALIGNMENT_16 = 16;
constexpr uint32_t CONST_3 = 3;
constexpr uint32_t CONST_4 = 4;
constexpr uint32_t CONST_256 = 256;
constexpr uint32_t TRANS_B_MASK = 0b001000;
constexpr float L2_BW_RATIO = 5.0f;
constexpr uint64_t DEFAULT_L2_SIZE = 48UL * 1024 * 1024;   // 48 MB
constexpr uint64_t DEFAULT_L0C_SIZE = 256UL * 1024;        // 256 KB

constexpr size_t TRANSPOSE_X1_ATTR_IDX = 0;
constexpr size_t TRANSPOSE_X2_ATTR_IDX = 1;
constexpr size_t COMPRESS_INFO_ATTR_IDX = 2;

constexpr size_t CI_IDX_TILING_K = 0;
constexpr size_t CI_IDX_TILING_N = 1;
constexpr size_t CI_IDX_K = 2;
constexpr size_t CI_IDX_N = 3;
constexpr size_t COMPRESS_INFO_MIN_ELEMS = 4;

constexpr size_t INPUT_IDX_X1 = 0;
constexpr size_t INPUT_IDX_BIAS = 4;

// ============================================================
// Utility functions
// ============================================================
static inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

static inline uint32_t RoundUpU32(uint32_t num, uint32_t rnd)
{
    if (rnd == 0 || num + rnd - 1 < num) {
        return num;
    }
    return (num + rnd - 1) / rnd * rnd;
}

// ============================================================
// Cost function – evaluates data-movement cost for a given (m0, n0) tile
// Ported from CostFunc in common_tiling.h
// ============================================================
static float ComputeTileCost(uint32_t coreNum, uint64_t l2Size,
                             uint32_t batchSize, uint32_t m, uint32_t k, uint32_t n,
                             uint32_t m0, uint32_t n0)
{
    uint32_t mLoop = CeilDivU32(m, m0);
    uint32_t nLoop = CeilDivU32(n, n0);
    if (mLoop == 0 || nLoop == 0) {
        return 1.0f;
    }

    uint32_t coreNeed = batchSize * mLoop * nLoop;
    uint32_t blockDim = std::min(coreNeed, coreNum);
    uint32_t mOnce = (blockDim < nLoop) ? m0 : (blockDim / nLoop * m0);
    uint32_t nOnce = (blockDim < nLoop) ? (coreNum * n0) : n;

    float aCoef = 1.0f;
    float bCoef = 1.0f;
    if (static_cast<uint64_t>(mOnce) * k * FP16_BYTE_SIZE > l2Size) {
        aCoef = L2_BW_RATIO;
    }
    if (static_cast<uint64_t>(nOnce) * k * FP16_BYTE_SIZE > l2Size) {
        bCoef = L2_BW_RATIO;
    }
    return 1.0f / (aCoef * static_cast<float>(n0)) +
           1.0f / (bCoef * static_cast<float>(m0));
}

// ============================================================
// FindOptimalBaseShape – search m0/n0 that minimises the cost function
// Ported from TilingFunc<PRI_FLAG> in common_tiling.h
// ============================================================
static void FindOptimalBaseShape(uint32_t coreNum, uint64_t l0cSize, uint64_t l2Size,
                                 uint32_t batchSize, uint32_t m, uint32_t k, uint32_t n,
                                 bool isCompress, uint32_t tilingNVal,
                                 uint32_t &bestM0, uint32_t &bestN0)
{
    float costMin = 1.0f;
    float axes0Max = static_cast<float>(AXES_ALIGN_SIZE) / INT8_DTYPE_SIZE / 2.0f;

    bool priFlag = (m >= n);
    uint32_t priAxes = priFlag ? m : n;
    uint32_t secAxes = priFlag ? n : m;
    priAxes = RoundUpU32(priAxes, BLOCK_SIZE_16);

    uint32_t secCeil = CeilDivU32(secAxes, BLOCK_SIZE_16);
    uint32_t roundBase = (secCeil == 0) ? BLOCK_SIZE_16 :
        static_cast<uint32_t>(pow(2.0, ceil(log(static_cast<double>(secCeil))))) * BLOCK_SIZE_16;
    if (roundBase == 0) {
        roundBase = BLOCK_SIZE_16;
    }
    secAxes = RoundUpU32(secAxes, roundBase);

    uint32_t n0TilingInit;
    uint32_t n0TilingLimit;
    uint32_t targetN = priFlag ? n : m;
    if (isCompress) {
        n0TilingInit = (tilingNVal * BLOCK_SIZE_16 > targetN)
                           ? RoundUpU32(targetN, BLOCK_SIZE_16)
                           : tilingNVal * BLOCK_SIZE_16;
        n0TilingLimit = std::min(tilingNVal * BLOCK_SIZE_16, AXES_ALIGN_SIZE_INT8);
    } else {
        n0TilingInit = BLOCK_SIZE_16;
        n0TilingLimit = AXES_ALIGN_SIZE_INT8;
    }

    uint32_t priAxes0Init = priFlag ? BLOCK_SIZE_16 : n0TilingInit;
    uint32_t secAxes0Init = priFlag ? n0TilingInit : BLOCK_SIZE_16;

    bestM0 = BLOCK_SIZE_16;
    bestN0 = BLOCK_SIZE_16;

    for (uint32_t p0 = priAxes0Init; p0 <= priAxes && p0 <= static_cast<uint32_t>(axes0Max);
         p0 *= BASE_BLOCK_STEP) {
        for (uint32_t s0 = secAxes0Init; s0 <= secAxes && s0 <= static_cast<uint32_t>(axes0Max);
             s0 *= BASE_BLOCK_STEP) {
            uint32_t basicBlockSize = p0 * s0 * FP32_BYTE_SIZE;
            if (basicBlockSize > l0cSize) {
                continue;
            }
            bool exceedLimit = (priFlag && s0 > n0TilingLimit) ||
                               (!priFlag && p0 > n0TilingLimit);
            if (exceedLimit) {
                continue;
            }

            uint32_t curM0 = priFlag ? p0 : s0;
            uint32_t curN0 = priFlag ? s0 : p0;
            float cost = ComputeTileCost(coreNum, l2Size, batchSize, m, k, n, curM0, curN0);
            if (cost < costMin) {
                costMin = cost;
                bestM0 = curM0;
                bestN0 = curN0;
            }
        }
    }
}

// ============================================================
// Swizzle parameter computation
// Ported from GetSwizzlParam in pp_matmul_i8_nz_tiling.cpp
// ============================================================
static void ComputeSwizzlParam(uint32_t blockDim, uint32_t m, uint32_t k, uint32_t n,
                                uint32_t m0, uint32_t n0,
                                uint32_t &swizzlDirect, uint32_t &swizzlCount)
{
    swizzlDirect = 0;
    swizzlCount = 1;
    float mincost = static_cast<float>(m) * static_cast<float>(k) +
                    static_cast<float>(k) * static_cast<float>(n);
    float fm0 = static_cast<float>(m0);
    float fn0 = static_cast<float>(n0);
    float fm = static_cast<float>(m);
    float fn = static_cast<float>(n);

    for (uint32_t i = 1; i <= blockDim; ++i) {
        uint32_t c = (blockDim + i - 1) / i;
        float cost;
        if (static_cast<float>(i) * fn0 + fm < fm0 * static_cast<float>(c) + fn) {
            swizzlDirect = 1;
            cost = fn0 * static_cast<float>(i) + fm0 * static_cast<float>(c);
            if (cost <= mincost) {
                mincost = cost;
                swizzlCount = i;
            }
        } else {
            swizzlDirect = 0;
            cost = fm0 * static_cast<float>(i) + fn0 * static_cast<float>(c);
            if (cost < mincost) {
                mincost = cost;
                swizzlCount = i;
            }
        }
    }
}

// ============================================================
// TilingKey encoding
// Bit layout: [swizzlDirect | transA | transB | isInt8 | biasFlag | splitK]
// ============================================================
static uint32_t ComputeTilingKey(uint32_t swizzlDirect, bool transA, bool transB,
                                 bool isInt8, bool biasFlag, uint32_t splitK)
{
    uint32_t key = swizzlDirect;
    key = (key << 1) + static_cast<uint32_t>(transA);
    key = (key << 1) + static_cast<uint32_t>(transB);
    key = (key << 1) + static_cast<uint32_t>(isInt8);
    key = (key << 1) + static_cast<uint32_t>(biasFlag);
    key = (key << 1) + splitK;
    return key;
}

// ============================================================
// Compute k0 and compressOverlapN
// Ported from PpTilingData310P::End
// ============================================================
static uint32_t ComputeK0(uint32_t m0, uint32_t n0, uint32_t n,
                           bool isCompress, uint32_t tilingKVal, uint32_t tilingNVal,
                           uint32_t &compressOverlapN)
{
    uint32_t l1AbPpBuffLen = L0AB_PP_BUF_LEN_FP16;
    compressOverlapN = 0;

    if (isCompress) {
        l1AbPpBuffLen = L1AB_PP_BUF_LEN_INT8_SPARSE;
        uint32_t nTail = n % n0;
        uint32_t compressNTile = (tilingNVal > 0) ? (CeilDivU32(nTail, ALIGNMENT_16) % tilingNVal) : 0;
        compressOverlapN = (compressNTile == 0) ? 0 : tilingNVal - compressNTile;
    }

    uint32_t shapeCount = m0 + n0;
    uint32_t k0Max = (shapeCount == 0) ? l1AbPpBuffLen : (l1AbPpBuffLen / shapeCount);
    uint32_t k0Init = isCompress ? (tilingKVal * BLOCK_SIZE_INT8_K) : CONST_256;
    uint32_t k0;
    if (k0Init == 0) {
        k0 = k0Max / ALIGNMENT_16 * ALIGNMENT_16;
    } else if (k0Max < k0Init) {
        k0 = k0Max / ALIGNMENT_16 * ALIGNMENT_16;
    } else {
        k0 = k0Max / k0Init * k0Init;
    }

    if (k0 == 0) {
        k0 = ALIGNMENT_16;
    }
    return k0;
}

// ============================================================
// Extract M, K, N, batchSize from TilingContext
// Handles both ND shapes (2D: [M, K]) and NZ shapes (4D)
// ============================================================
static ge::graphStatus ExtractMatmulDims(const gert::TilingContext *context, bool transA,
                                         uint32_t &batchSize, uint32_t &m, uint32_t &k, uint32_t &n,
                                         const int64_t *compressInfoData, size_t compressInfoCount)
{
    const auto *x1ShapePtr = context->GetInputShape(INPUT_IDX_X1);
    if (x1ShapePtr == nullptr) {
        OP_LOGE("MatmulV2CompressDequant", "x1 shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const auto &x1Shape = x1ShapePtr->GetStorageShape();

    size_t x1Ndim = x1Shape.GetDimNum();

    if (x1Ndim == 2) {
        if (!transA) {
            m = static_cast<uint32_t>(x1Shape.GetDim(0));
            k = static_cast<uint32_t>(x1Shape.GetDim(1));
        } else {
            k = static_cast<uint32_t>(x1Shape.GetDim(0));
            m = static_cast<uint32_t>(x1Shape.GetDim(1));
        }
        batchSize = 1;
    } else if (x1Ndim >= 4) {
        int64_t dLast  = x1Shape.GetDim(x1Ndim - 1);
        int64_t dPrev  = x1Shape.GetDim(x1Ndim - 2);
        int64_t dBlk1  = x1Shape.GetDim(x1Ndim - 3);
        int64_t dBlk0  = x1Shape.GetDim(x1Ndim - 4);

        if (!transA) {
            m = static_cast<uint32_t>(dBlk1 * dPrev);
            k = static_cast<uint32_t>(dBlk0 * dLast);
        } else {
            m = static_cast<uint32_t>(dBlk0 * dLast);
            k = static_cast<uint32_t>(dBlk1 * dPrev);
        }
        batchSize = 1;
        for (size_t i = 0; i + 4 < x1Ndim; ++i) {
            batchSize *= static_cast<uint32_t>(x1Shape.GetDim(i));
        }
    } else if (x1Ndim == 3) {
        batchSize = static_cast<uint32_t>(x1Shape.GetDim(0));
        if (!transA) {
            m = static_cast<uint32_t>(x1Shape.GetDim(1));
            k = static_cast<uint32_t>(x1Shape.GetDim(2));
        } else {
            k = static_cast<uint32_t>(x1Shape.GetDim(1));
            m = static_cast<uint32_t>(x1Shape.GetDim(2));
        }
    } else {
        OP_LOGE("MatmulV2CompressDequant", "Unsupported x1 ndim=%zu.", x1Ndim);
        return ge::GRAPH_FAILED;
    }

    n = 0;
    if (compressInfoCount > CI_IDX_N && compressInfoData != nullptr) {
        n = static_cast<uint32_t>(compressInfoData[CI_IDX_N]);
    }
    if (n == 0) {
        const auto *outShapePtr = context->GetOutputShape(0);
        if (outShapePtr != nullptr) {
            const auto &outShape = outShapePtr->GetStorageShape();
            size_t outNdim = outShape.GetDimNum();
            if (outNdim >= 4) {
                n = static_cast<uint32_t>(outShape.GetDim(outNdim - 4) *
                                          outShape.GetDim(outNdim - 1));
            } else if (outNdim >= 2) {
                n = static_cast<uint32_t>(outShape.GetDim(outNdim - 1));
            }
        }
    }

    if (m == 0 || k == 0 || n == 0) {
        OP_LOGE("MatmulV2CompressDequant", "Invalid dims: m=%u, k=%u, n=%u.", m, k, n);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// Main tiling function
// ============================================================
ge::graphStatus TilingForMatmulV2CompressDequant(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "TilingForMatmulV2CompressDequant start.");
    if (context == nullptr) {
        OP_LOGE("MatmulV2CompressDequant", "Tiling context is nullptr.");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const MatmulV2CompressDequantCompileInfo *>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    // ---- Fetch attributes ----
    auto *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const bool *transposeX1Ptr = attrs->GetAttrPointer<bool>(TRANSPOSE_X1_ATTR_IDX);
    const bool *transposeX2Ptr = attrs->GetAttrPointer<bool>(TRANSPOSE_X2_ATTR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, transposeX1Ptr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transposeX2Ptr);
    bool transA = *transposeX1Ptr;
    bool transB = *transposeX2Ptr;

    // compress_info = [tilingK, tilingN, K, N, reserved]
    const int64_t *compressInfoData = nullptr;
    size_t compressInfoCount = 0;
    const auto *compressInfoVec = attrs->GetAttrPointer<gert::ContinuousVector>(COMPRESS_INFO_ATTR_IDX);
    if (compressInfoVec != nullptr) {
        compressInfoCount = compressInfoVec->GetSize() / sizeof(int64_t);
        compressInfoData = reinterpret_cast<const int64_t *>(compressInfoVec->GetData());
        OP_LOGI(context->GetNodeName(),
                "compress_info: vec=%p, size=%zu, count=%zu, data=%p",
                compressInfoVec, compressInfoVec->GetSize(), compressInfoCount, compressInfoData);
        for (size_t i = 0; i < compressInfoCount && i < 8; ++i) {
            OP_LOGI(context->GetNodeName(), "  compress_info[%zu] = %ld", i, compressInfoData[i]);
        }
    } else {
        OP_LOGI(context->GetNodeName(), "compress_info: compressInfoVec is nullptr!");
    }

    uint32_t tilingKVal = 0;
    uint32_t tilingNVal = 0;
    if (compressInfoData != nullptr && compressInfoCount >= 2) {
        tilingKVal = static_cast<uint32_t>(compressInfoData[CI_IDX_TILING_K]);
        tilingNVal = static_cast<uint32_t>(compressInfoData[CI_IDX_TILING_N]);
    }
    bool isCompress = (tilingKVal > 0 && tilingNVal > 0);
    OP_LOGI(context->GetNodeName(),
            "compress parse: tilingKVal=%u, tilingNVal=%u, isCompress=%d",
            tilingKVal, tilingNVal, (int)isCompress);

    // ---- Check bias existence ----
    const auto *biasShapePtr = context->GetInputShape(INPUT_IDX_BIAS);
    bool biasFlag = false;
    if (biasShapePtr != nullptr) {
        const auto &biasShape = biasShapePtr->GetStorageShape();
        biasFlag = (biasShape.GetDimNum() > 0 && biasShape.GetDim(0) > 0);
    }

    // ---- Extract M, K, N ----
    uint32_t batchSize = 1;
    uint32_t m = 0, k = 0, n = 0;
    auto ret = ExtractMatmulDims(context, transA, batchSize, m, k, n,
                                 compressInfoData, compressInfoCount);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "ExtractMatmulDims failed.");
        return ret;
    }
    OP_LOGD(context->GetNodeName(),
            "batchSize=%u, m=%u, k=%u, n=%u, transA=%d, transB=%d, isCompress=%d",
            batchSize, m, k, n, transA, transB, isCompress);

    uint32_t coreNum = static_cast<uint32_t>(compileInfo->aivNum);
    uint64_t l0cSize = compileInfo->l0cSize > 0 ? compileInfo->l0cSize : DEFAULT_L0C_SIZE;
    uint64_t l2Size  = compileInfo->l2Size > 0 ? compileInfo->l2Size : DEFAULT_L2_SIZE;

    // ---- Find optimal base shape (m0, n0) ----
    uint32_t m0 = BLOCK_SIZE_16;
    uint32_t n0 = BLOCK_SIZE_16;
    FindOptimalBaseShape(coreNum, l0cSize, l2Size,
                         batchSize, m, k, n,
                         isCompress, tilingNVal,
                         m0, n0);

    // ---- Compute loop counts and blockDim (SetBaseOp logic) ----
    uint32_t mLoop = CeilDivU32(m, m0);
    uint32_t nLoop = CeilDivU32(n, n0);
    uint32_t coreLoop = batchSize * mLoop * nLoop;

    // n0 readjustment for better core utilisation (single-mLoop case)
    if (mLoop == 1 && tilingKVal == 0 && transB &&
        coreNum > 0 && (coreLoop % coreNum < coreNum / CONST_4 * CONST_3)) {
        uint32_t x = CeilDivU32(n, coreNum);
        uint32_t y = CeilDivU32(x, CONST_256);
        if (y > 0) {
            uint32_t newN0 = RoundUpU32(CeilDivU32(x, y), ALIGNMENT_16);
            if (m0 * newN0 * FP32_BYTE_SIZE < l0cSize) {
                n0 = newN0;
                nLoop = CeilDivU32(n, n0);
                coreLoop = batchSize * nLoop;
            }
        }
    }
    uint32_t blockDim = std::min(coreLoop, coreNum);

    // ---- Swizzle parameters ----
    uint32_t swizzlDirect = 0;
    uint32_t swizzlCount = 1;
    ComputeSwizzlParam(blockDim, m, k, n, m0, n0, swizzlDirect, swizzlCount);

    uint32_t splitK = 0;

    // ---- Compute k0 and compressOverlapN (End logic) ----
    uint32_t compressOverlapN = 0;
    uint32_t k0 = ComputeK0(m0, n0, n, isCompress, tilingKVal, tilingNVal, compressOverlapN);
    uint32_t kLoop = CeilDivU32(k, k0);

    // ---- TilingKey (set after swizzl/splitK are finalised) ----
    constexpr bool IS_INT8 = true;
    uint32_t tilingKey = ComputeTilingKey(swizzlDirect, transA, transB, IS_INT8, biasFlag, splitK);

    // ---- Validate ----
    if (m0 == 0 || k0 == 0 || n0 == 0 || mLoop == 0 || kLoop == 0 || nLoop == 0 || blockDim == 0) {
        OP_LOGE(context->GetNodeName(),
                "Invalid tiling result: m0=%u k0=%u n0=%u mLoop=%u kLoop=%u nLoop=%u blockDim=%u",
                m0, k0, n0, mLoop, kLoop, nLoop, blockDim);
        return ge::GRAPH_FAILED;
    }

    // ---- Write results to context ----
    context->SetBlockDim(blockDim);

    MatmulV2CompressDequantTilingData tiling;
    tiling.set_batchSize(batchSize);
    tiling.set_m(m);
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_m0(m0);
    tiling.set_k0(k0);
    tiling.set_n0(n0);
    tiling.set_mLoop(mLoop);
    tiling.set_kLoop(kLoop);
    tiling.set_nLoop(nLoop);
    tiling.set_coreLoop(coreLoop);
    tiling.set_swizzlCount(swizzlCount);
    tiling.set_swizzlDirect(swizzlDirect);
    tiling.set_tilingK(tilingKVal);
    tiling.set_tilingN(tilingNVal);
    tiling.set_compressOverlapN(compressOverlapN);
    tiling.set_tilingKey(tilingKey);
    tiling.set_blockDimVal(blockDim);
    tiling.set_splitK(splitK);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // ---- Workspace ----
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = compileInfo->workSpaceSize;

    OP_LOGI(context->GetNodeName(),
            "Tiling done: blockDim=%u, (b,m,k,n)=(%u,%u,%u,%u), (m0,k0,n0)=(%u,%u,%u), "
            "(mLoop,kLoop,nLoop)=(%u,%u,%u), coreLoop=%u, tilingKey=%u, "
            "swizzl(%u,%u), compress(%u,%u,%u), splitK=%u",
            blockDim, batchSize, m, k, n, m0, k0, n0,
            mLoop, kLoop, nLoop, coreLoop, tilingKey,
            swizzlDirect, swizzlCount, tilingKVal, tilingNVal, compressOverlapN, splitK);

    OP_LOGD(context->GetNodeName(), "TilingForMatmulV2CompressDequant end.");
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// TilingPrepare – collect compile-time hardware info
// ============================================================
static ge::graphStatus TilingPrepareForMatmulV2CompressDequant(gert::TilingParseContext *context)
{
    if (context == nullptr) {
        OP_LOGE("MatmulV2CompressDequant", "TilingParse context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "TilingPrepareForMatmulV2CompressDequant start.");

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    auto compileInfo = context->GetCompiledInfo<MatmulV2CompressDequantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    compileInfo->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->workSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);

    uint64_t l1Temp = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Temp);
    compileInfo->l1Size = l1Temp;

    uint64_t l0cTemp = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cTemp);
    compileInfo->l0cSize = (l0cTemp > 0) ? l0cTemp : DEFAULT_L0C_SIZE;

    compileInfo->l2Size = DEFAULT_L2_SIZE;

    if (compileInfo->aivNum == 0 || compileInfo->workSpaceSize == 0 || compileInfo->ubSize == 0) {
        OP_LOGE(context, "Get compile info failed: aivNum=%lu, workSpaceSize=%lu, ubSize=%lu",
                compileInfo->aivNum, compileInfo->workSpaceSize, compileInfo->ubSize);
        return ge::GRAPH_FAILED;
    }

    compileInfo->isRegbase = Ops::Math::OpTiling::IsRegbaseSocVersion(context);

    OP_LOGD(context, "TilingPrepare end: aivNum=%lu ubSize=%lu l0cSize=%lu l2Size=%lu",
            compileInfo->aivNum, compileInfo->ubSize, compileInfo->l0cSize, compileInfo->l2Size);
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// Registration
// ============================================================
IMPL_OP_OPTILING(MatmulV2CompressDequantV2)
    .Tiling(TilingForMatmulV2CompressDequant)
    .TilingParse<MatmulV2CompressDequantCompileInfo>(TilingPrepareForMatmulV2CompressDequant);

}  // namespace optiling
