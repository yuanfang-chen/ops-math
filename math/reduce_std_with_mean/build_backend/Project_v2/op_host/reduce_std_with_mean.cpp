#include "reduce_std_with_mean_tiling.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace detail {
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t CACHE_LINE_BYTES = 64;
constexpr uint32_t MAX_VECTOR_TILE_ELEMS = 4096;
constexpr uint64_t MIDDLE_SMALL_WORKSPACE_MAX_OUTPUT = 1024;
constexpr uint32_t GENERIC_TAIL_FINE_GRAIN_MIN_REDUCE_ELEMS = 64;
constexpr uint32_t GENERIC_TAIL_FINE_GRAIN_MIN_CHUNK_ELEMS = 5;
constexpr uint32_t PREFIX_STREAM_FINE_GRAIN_MIN_REDUCE_ELEMS = 128;
constexpr uint32_t PREFIX_STREAM_FINE_GRAIN_MIN_CHUNK_ELEMS = 4;
constexpr uint32_t TILING_KEY_CONTIGUOUS_SMALL = 1;
constexpr uint32_t TILING_KEY_CONTIGUOUS_STREAM = 2;
constexpr uint32_t TILING_KEY_GENERIC_TAIL = 3;
constexpr uint32_t TILING_KEY_GENERIC_SCALAR = 4;
constexpr uint32_t TILING_KEY_PREFIX_STREAM = 5;
constexpr uint32_t TILING_KEY_MIDDLE_STREAM = 6;
constexpr const char *FORCE_MAX_CORE_ENV = "REDUCE_STD_WITH_MEAN_FORCE_MAX_CORE";

bool NormalizeDims(const gert::RuntimeAttrs *attrs, int64_t rank, std::vector<int64_t> &dims)
{
    dims.clear();
    const auto *dimAttr = attrs->GetListInt(0);
    if (dimAttr == nullptr || dimAttr->GetSize() == 0) {
        for (int64_t i = 0; i < rank; ++i) {
            dims.push_back(i);
        }
        return true;
    }

    if (rank == 0) {
        return false;
    }

    dims.reserve(dimAttr->GetSize());
    for (size_t i = 0; i < dimAttr->GetSize(); ++i) {
        int64_t dim = *(dimAttr->GetData() + i);
        if (dim < 0) {
            dim += rank;
        }
        if (dim < 0 || dim >= rank) {
            return false;
        }
        dims.push_back(dim);
    }

    std::sort(dims.begin(), dims.end());
    dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
    return true;
}

bool IsReduceSuffix(const std::vector<int64_t> &dims, int64_t rank)
{
    if (dims.empty()) {
        return true;
    }
    const int64_t start = rank - static_cast<int64_t>(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] != start + static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

bool IsReducePrefix(const std::vector<int64_t> &dims)
{
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] != static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

bool IsReduceContiguousInterval(const std::vector<int64_t> &dims)
{
    if (dims.empty()) {
        return true;
    }
    for (size_t i = 1; i < dims.size(); ++i) {
        if (dims[i] != dims[i - 1] + 1) {
            return false;
        }
    }
    return true;
}

bool IsEnvEnabled(const char *name)
{
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

uint32_t GetDtypeKey(ge::DataType dt, uint32_t &dtypeBytes)
{
    switch (dt) {
        case ge::DT_FLOAT:
            dtypeBytes = 4;
            return 0;
        case ge::DT_FLOAT16:
            dtypeBytes = 2;
            return 1;
        case ge::DT_BF16:
            dtypeBytes = 2;
            return 2;
        default:
            dtypeBytes = 0;
            return 0xffffffffU;
    }
}

void SetOutputShape(const gert::Shape &inputShape,
                    const std::vector<int64_t> &dims,
                    bool keepdim,
                    gert::Shape *outputShape)
{
    const int64_t rank = inputShape.GetDimNum();
    std::vector<uint8_t> reduceMask(static_cast<size_t>(rank), 0);
    for (auto dim : dims) {
        reduceMask[static_cast<size_t>(dim)] = 1;
    }

    if (keepdim) {
        outputShape->SetDimNum(rank);
        for (int64_t i = 0; i < rank; ++i) {
            outputShape->SetDim(i, reduceMask[static_cast<size_t>(i)] ? 1 : inputShape.GetDim(i));
        }
        return;
    }

    int64_t outRank = 0;
    for (int64_t i = 0; i < rank; ++i) {
        if (!reduceMask[static_cast<size_t>(i)]) {
            ++outRank;
        }
    }

    outputShape->SetDimNum(outRank);
    int64_t outIdx = 0;
    for (int64_t i = 0; i < rank; ++i) {
        if (!reduceMask[static_cast<size_t>(i)]) {
            outputShape->SetDim(outIdx++, inputShape.GetDim(i));
        }
    }
}
}  // namespace detail

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const auto *xStorageShape = context->GetInputShape(0);
    const auto *meanStorageShape = context->GetInputShape(1);
    if (xStorageShape == nullptr || meanStorageShape == nullptr) {
        return ge::GRAPH_PARAM_INVALID;
    }

    const gert::Shape &xShape = xStorageShape->GetStorageShape();
    const gert::Shape &meanShape = meanStorageShape->GetStorageShape();
    const int64_t rank = xShape.GetDimNum();
    if (rank > static_cast<int64_t>(REDUCE_STD_WITH_MEAN_MAX_DIMS) || rank != meanShape.GetDimNum()) {
        return ge::GRAPH_PARAM_INVALID;
    }

    for (int64_t i = 0; i < rank; ++i) {
        if (xShape.GetDim(i) != meanShape.GetDim(i) || xShape.GetDim(i) <= 0) {
            return ge::GRAPH_PARAM_INVALID;
        }
    }

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_PARAM_INVALID;
    }

    std::vector<int64_t> dims;
    if (!detail::NormalizeDims(attrs, rank, dims)) {
        return ge::GRAPH_PARAM_INVALID;
    }

    const bool unbiased = attrs->GetAttrPointer<bool>(1) == nullptr ? true : *(attrs->GetAttrPointer<bool>(1));
    const bool keepdim = attrs->GetAttrPointer<bool>(2) == nullptr ? false : *(attrs->GetAttrPointer<bool>(2));
    const bool invert = attrs->GetAttrPointer<bool>(3) == nullptr ? false : *(attrs->GetAttrPointer<bool>(3));
    const float epsilon = attrs->GetAttrPointer<float>(4) == nullptr ? 0.001f : *(attrs->GetAttrPointer<float>(4));
    const int64_t correction = attrs->GetAttrPointer<int64_t>(5) == nullptr ? 1 : *(attrs->GetAttrPointer<int64_t>(5));

    uint32_t dtypeBytes = 0;
    const auto inputDtype = context->GetInputTensor(0)->GetDataType();
    const uint32_t dtypeKey = detail::GetDtypeKey(inputDtype, dtypeBytes);
    if (dtypeKey == 0xffffffffU) {
        return ge::GRAPH_PARAM_INVALID;
    }

    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> shape {};
    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> stride {};
    uint64_t totalElems = 1;
    for (int64_t i = 0; i < rank; ++i) {
        shape[static_cast<size_t>(i)] = static_cast<uint64_t>(xShape.GetDim(i));
        totalElems *= shape[static_cast<size_t>(i)];
    }
    uint64_t runningStride = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        stride[static_cast<size_t>(i)] = runningStride;
        runningStride *= shape[static_cast<size_t>(i)];
    }

    std::array<uint8_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> reduceMask {};
    for (auto dim : dims) {
        reduceMask[static_cast<size_t>(dim)] = 1;
    }

    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> keepShape {};
    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> keepStride {};
    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> reduceShape {};
    std::array<uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS> reduceStride {};

    uint32_t keepCount = 0;
    uint32_t reduceCount = 0;
    uint64_t outputElems = 1;
    uint64_t reduceElems = 1;
    for (int64_t i = 0; i < rank; ++i) {
        if (reduceMask[static_cast<size_t>(i)] != 0) {
            reduceShape[reduceCount] = shape[static_cast<size_t>(i)];
            reduceStride[reduceCount] = stride[static_cast<size_t>(i)];
            reduceElems *= shape[static_cast<size_t>(i)];
            ++reduceCount;
        } else {
            keepShape[keepCount] = shape[static_cast<size_t>(i)];
            keepStride[keepCount] = stride[static_cast<size_t>(i)];
            outputElems *= shape[static_cast<size_t>(i)];
            ++keepCount;
        }
    }
    if (rank == 0) {
        outputElems = 1;
        reduceElems = 1;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint32_t coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNum());
    const uint32_t aicCoreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic());
    const uint32_t aivCoreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAiv());

    const uint32_t alignElems = detail::BLOCK_BYTES / dtypeBytes;
    const uint64_t workBytesPerElem = static_cast<uint64_t>(dtypeBytes) * 2 + sizeof(float) * 2;
    const uint64_t availableUb = ubSize > 32768 ? (ubSize - 32768) : ubSize / 2;
    uint64_t tileElems64 = availableUb / workBytesPerElem;
    tileElems64 = std::min<uint64_t>(tileElems64, detail::MAX_VECTOR_TILE_ELEMS);
    tileElems64 = std::max<uint64_t>(tileElems64, alignElems);
    tileElems64 = (tileElems64 / alignElems) * alignElems;
    if (tileElems64 == 0) {
        tileElems64 = alignElems;
    }
    const uint32_t tileElems = static_cast<uint32_t>(tileElems64);
    const uint32_t tailElems = reduceElems == 0 ? 0 : static_cast<uint32_t>(reduceElems % tileElems);
    const bool isContiguous = detail::IsReduceSuffix(dims, rank);
    const bool isReducePrefix = detail::IsReducePrefix(dims);
    const bool isReduceInterval = detail::IsReduceContiguousInterval(dims);
    const bool isReduceMiddleContiguous = isReduceInterval && !isContiguous && !isReducePrefix;
    const bool isFastContiguous = isContiguous && reduceElems >= alignElems;
    uint64_t outerElems = 1U;
    uint64_t innerElems = 1U;
    if (isReduceMiddleContiguous) {
        const int64_t start = dims.front();
        const int64_t end = dims.back();
        outerElems = 1U;
        innerElems = 1U;
        for (int64_t i = 0; i < start; ++i) {
            outerElems *= shape[static_cast<size_t>(i)];
        }
        for (int64_t i = end + 1; i < rank; ++i) {
            innerElems *= shape[static_cast<size_t>(i)];
        }
    }

    uint32_t tilingKey = detail::TILING_KEY_GENERIC_SCALAR;
    if (isFastContiguous) {
        tilingKey = reduceElems <= tileElems ? detail::TILING_KEY_CONTIGUOUS_SMALL
                                             : detail::TILING_KEY_CONTIGUOUS_STREAM;
    } else if (isReducePrefix) {
        tilingKey = detail::TILING_KEY_PREFIX_STREAM;
    } else if (isReduceMiddleContiguous) {
        tilingKey = detail::TILING_KEY_MIDDLE_STREAM;
    } else if (reduceCount <= 1 || reduceElems <= tileElems) {
        tilingKey = detail::TILING_KEY_GENERIC_TAIL;
    }

    int64_t denomInt = static_cast<int64_t>(reduceElems);
    if (unbiased) {
        denomInt = static_cast<int64_t>(reduceElems) > correction ? static_cast<int64_t>(reduceElems) - correction : 1;
    }
    if (denomInt <= 0) {
        denomInt = 1;
    }
    const float invDenom = 1.0f / static_cast<float>(denomInt);

    uint32_t maxCoreNum = (isFastContiguous || isReducePrefix || isReduceMiddleContiguous) ? aivCoreNum : aicCoreNum;
    if (maxCoreNum == 0U) {
        maxCoreNum = coreNum;
    }
    if (maxCoreNum == 0U) {
        maxCoreNum = isFastContiguous ? aicCoreNum : aivCoreNum;
    }
    if (maxCoreNum == 0U) {
        maxCoreNum = 1U;
    }

    const uint32_t cacheLineElems = detail::CACHE_LINE_BYTES / dtypeBytes;
    const bool useMiddleSmallParallel = isReduceMiddleContiguous && innerElems <= 16U && outputElems > 1U;
    const bool useMiddleSmallWorkspace =
        useMiddleSmallParallel && outputElems <= detail::MIDDLE_SMALL_WORKSPACE_MAX_OUTPUT;
    const bool useGenericTailFineGrainedParallel =
        tilingKey == detail::TILING_KEY_GENERIC_TAIL &&
        reduceElems >= detail::GENERIC_TAIL_FINE_GRAIN_MIN_REDUCE_ELEMS &&
        outputElems >= static_cast<uint64_t>(cacheLineElems) * 2ULL;
    const bool usePrefixFineGrainedParallel =
        tilingKey == detail::TILING_KEY_PREFIX_STREAM &&
        reduceElems >= detail::PREFIX_STREAM_FINE_GRAIN_MIN_REDUCE_ELEMS &&
        outputElems >= static_cast<uint64_t>(cacheLineElems) * 2ULL;

    const uint64_t coreWorkElems = outputElems;
    uint32_t usedCoreNum =
        coreWorkElems == 0 ? 1 : static_cast<uint32_t>(std::min<uint64_t>(coreWorkElems, maxCoreNum));
    if (coreWorkElems <= 1U) {
        usedCoreNum = 1U;
    }
    if (!useMiddleSmallWorkspace) {
        while (usedCoreNum > 1U) {
            const uint64_t chunkElems = (coreWorkElems + usedCoreNum - 1U) / usedCoreNum;
            const bool chunkAligned = (chunkElems % cacheLineElems) == 0U;
            const bool enoughOutput = chunkElems >= cacheLineElems;
            const bool enoughReduce = !isFastContiguous || reduceElems >= alignElems;
            // 连续后缀规约每个输出元素完全独立，允许分块不按 cache line 对齐，
            // 只要每核仍有至少一个对齐块规模的输出工作量即可充分摊平启动开销。
            if (isFastContiguous) {
                if (chunkElems >= alignElems) {
                    break;
                }
            } else if (useGenericTailFineGrainedParallel) {
                // generic-tail 标量路径每个输出的规约深度较大时，计算量远高于写回量，
                // 允许把每核输出块进一步压到 5 个元素，避免被 cache line 对齐约束错误压成单核。
                if (chunkElems >= detail::GENERIC_TAIL_FINE_GRAIN_MIN_CHUNK_ELEMS) {
                    break;
                }
            } else if (usePrefixFineGrainedParallel) {
                // 前缀规约的每个输出同样彼此独立，且深规约时单输出计算量明显高于写回量，
                // 允许使用更细粒度的输出切分，避免被 cache line 对齐门槛压成单核。
                if (chunkElems >= detail::PREFIX_STREAM_FINE_GRAIN_MIN_CHUNK_ELEMS) {
                    break;
                }
            } else if (chunkAligned && enoughOutput && enoughReduce) {
                break;
            }
            --usedCoreNum;
        }
    }
    if (usedCoreNum == 0U) {
        usedCoreNum = 1U;
    }
    if (useMiddleSmallWorkspace && reduceElems <= alignElems) {
        usedCoreNum = 1U;
    } else if (useMiddleSmallWorkspace && outputElems <= 8U && usedCoreNum > 2U) {
        if (reduceElems <= 1024U) {
            usedCoreNum = 2U;
        } else if (reduceElems <= 4096U && usedCoreNum > 4U) {
            usedCoreNum = 4U;
        } else if (usedCoreNum > outputElems) {
            usedCoreNum = static_cast<uint32_t>(outputElems);
        }
    }
    const bool forceMaxCore = detail::IsEnvEnabled(detail::FORCE_MAX_CORE_ENV);
    // 仅在无核间同步且输出切分足够覆盖全部核时强制全核，避免验证开关改变默认正确性边界。
    const bool forceMaxCoreApplied = forceMaxCore && !useMiddleSmallWorkspace && outputElems >= maxCoreNum;
    if (forceMaxCoreApplied) {
        usedCoreNum = maxCoreNum;
    }
    const uint64_t middleSmallChunkElems =
        useMiddleSmallWorkspace ? ((coreWorkElems + usedCoreNum - 1U) / usedCoreNum) : 0ULL;
    const uint64_t workspaceStrideElems =
        useMiddleSmallWorkspace
            ? ((middleSmallChunkElems + static_cast<uint64_t>(cacheLineElems) - 1ULL) /
               static_cast<uint64_t>(cacheLineElems)) *
                  static_cast<uint64_t>(cacheLineElems)
            : 0ULL;
    const uint64_t middleSmallWorkspaceElems =
        useMiddleSmallWorkspace ? workspaceStrideElems * static_cast<uint64_t>(usedCoreNum) : 0ULL;
    if (std::getenv("REDUCE_STD_WITH_MEAN_TILING_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[ReduceStdWithMean][Tiling] maxCoreNum=%u usedCoreNum=%u "
                     "coreNum=%u aicCoreNum=%u aivCoreNum=%u "
                     "forceMaxCore=%u forceMaxCoreApplied=%u "
                     "outputElems=%llu reduceElems=%llu tileElems=%u "
                     "outerElems=%llu innerElems=%llu "
                     "isContiguous=%u isReducePrefix=%u isReduceMiddleContiguous=%u isFastContiguous=%u tilingKey=%u\n",
                     maxCoreNum,
                     usedCoreNum,
                     coreNum,
                     aicCoreNum,
                     aivCoreNum,
                     forceMaxCore ? 1U : 0U,
                     forceMaxCoreApplied ? 1U : 0U,
                     static_cast<unsigned long long>(outputElems),
                     static_cast<unsigned long long>(reduceElems),
                     tileElems,
                     static_cast<unsigned long long>(outerElems),
                     static_cast<unsigned long long>(innerElems),
                     isContiguous ? 1U : 0U,
                     isReducePrefix ? 1U : 0U,
                     isReduceMiddleContiguous ? 1U : 0U,
                     isFastContiguous ? 1U : 0U,
                     tilingKey);
        std::fflush(stderr);
    }

    ReduceStdWithMeanTilingData tiling;
    tiling.set_blockDim(usedCoreNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_dtypeKey(dtypeKey);
    tiling.set_dtypeBytes(dtypeBytes);
    tiling.set_alignElems(alignElems);
    tiling.set_tileElems(tileElems);
    tiling.set_tailElems(tailElems);
    tiling.set_dimCount(static_cast<uint32_t>(rank));
    tiling.set_keepCount(keepCount);
    tiling.set_reduceCount(reduceCount);
    tiling.set_isContiguous(isContiguous ? 1U : 0U);
    tiling.set_isReducePrefix(isReducePrefix ? 1U : 0U);
    tiling.set_isReduceMiddleContiguous(isReduceMiddleContiguous ? 1U : 0U);
    tiling.set_unbiased(unbiased ? 1U : 0U);
    tiling.set_keepdim(keepdim ? 1U : 0U);
    tiling.set_invert(invert ? 1U : 0U);
    tiling.set_correction(correction);
    tiling.set_totalElems(totalElems);
    tiling.set_outputElems(outputElems);
    tiling.set_reduceElems(reduceElems);
    tiling.set_outerElems(outerElems);
    tiling.set_innerElems(innerElems);
    tiling.set_middleSmallWorkspace(useMiddleSmallWorkspace ? 1U : 0U);
    tiling.set_workspaceStrideElems(workspaceStrideElems);
    tiling.set_workspaceTotalElems(middleSmallWorkspaceElems);
    tiling.set_invDenom(invDenom);
    tiling.set_epsilon(epsilon);
    tiling.set_keepShape(keepShape.data());
    tiling.set_keepStride(keepStride.data());
    tiling.set_reduceShape(reduceShape.data());
    tiling.set_reduceStride(reduceStride.data());

    context->SetBlockDim(usedCoreNum);
    // 当前 kernel 仅编译出单一入口，执行路径由 tiling 数据字段在 kernel 内自行分流。
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspaceSize = context->GetWorkspaceSizes(1);
    // 当前小输出安全写回已完全依赖核间同步，不再占用 GM workspace。
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_PARAM_INVALID;
    }

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return GRAPH_PARAM_INVALID;
    }

    const int64_t rank = xShape->GetDimNum();
    std::vector<int64_t> dims;
    if (!optiling::detail::NormalizeDims(attrs, rank, dims)) {
        return GRAPH_PARAM_INVALID;
    }

    const bool keepdim = attrs->GetAttrPointer<bool>(2) == nullptr ? false : *(attrs->GetAttrPointer<bool>(2));
    optiling::detail::SetOutputShape(*xShape, dims, keepdim, yShape);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class ReduceStdWithMeanCustom : public OpDef {
public:
    explicit ReduceStdWithMeanCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND});
        this->Input("mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_ND});
        this->Attr("dim").AttrType(OPTIONAL).ListInt({});
        this->Attr("unbiased").AttrType(OPTIONAL).Bool(true);
        this->Attr("keepdim").AttrType(OPTIONAL).Bool(false);
        this->Attr("invert").AttrType(OPTIONAL).Bool(false);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(0.001);
        this->Attr("correction").AttrType(OPTIONAL).Int(1);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(ReduceStdWithMeanCustom);
}  // namespace ops
