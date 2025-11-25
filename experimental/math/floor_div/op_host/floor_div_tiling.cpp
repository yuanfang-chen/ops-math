/**
 * FloorDiv AscendC tiling (add_example style)
 */
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"

#include "../op_kernel/floor_div_tiling_data.h"
#include "../op_kernel/floor_div_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

const uint32_t BLOCK_DIM = 8;
const int64_t  TILE_NUM  = 8;
const uint32_t WS_SYS_SIZE = 0U;  // FloorDiv AscendC kernel 不需要 GM workspace

struct FloorDivCompileInfo {
};

// 平台信息（UB / coreNum）
static ge::graphStatus GetPlatformInfo(gert::TilingContext *context,
                                       uint64_t &ubSize,
                                       int64_t &coreNum)
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0,
                OP_LOGE(context, "FloorDiv: coreNum is 0"),
                return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
                OP_LOGE(context, "FloorDiv: UB size is 0"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// shape + dtype
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext *context,
                                         int64_t &totalLength,
                                         ge::DataType &dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);

    // 标量视为 shape{1}
    auto xStorageShape = EnsureNotScalar(inputX->GetStorageShape());
    auto dimNum = xStorageShape.GetDimNum();
    OP_CHECK_IF(dimNum == 0,
                OP_LOGE(context, "FloorDiv: dim num is 0"),
                return ge::GRAPH_FAILED);

    totalLength = 1;
    for (uint32_t i = 0; i < dimNum; ++i) {
        auto d = xStorageShape.GetDim(i);
        OP_CHECK_IF(d <= 0,
                    OP_LOGE(context, "FloorDiv: invalid dim[%u]=%ld", i, d),
                    return ge::GRAPH_FAILED);
        totalLength *= d;
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {
        ge::DT_FLOAT16,
        ge::DT_FLOAT,
        ge::DT_BF16,
        ge::DT_INT32
    };
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
                OP_LOGE(context, "FloorDiv: unsupported dtype %d",
                       static_cast<int32_t>(dataType)),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// 主 tiling 函数
static ge::graphStatus FloorDivTilingFunc(gert::TilingContext *context)
{
    // 1. 平台信息：UB / coreNum
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "FloorDiv: GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. shape / dtype 信息
    int64_t totalIdx = 0;          // ⭐ 一定要有这句
    ge::DataType dataType;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "FloorDiv: GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "FloorDiv: GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. 设置 tiling data
    FloorDivTilingData *tiling = context->GetTilingData<FloorDivTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FloorDivTilingData), 0, sizeof(FloorDivTilingData)) != EOK,
        OP_LOGE(context, "FloorDiv: memset_s tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->totalLength = totalIdx;   // ⭐ 用 totalIdx 填 totalLength
    tiling->alignNum    = TILE_NUM;   // ⭐ 保持和 add_example 一致的 tileNum 语义

    // 5. blockDim & tilingKey
    context->SetBlockDim(BLOCK_DIM);

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FLOORDIV_TPL_SCH_MODE_FP16);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FLOORDIV_TPL_SCH_MODE_FP32);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FLOORDIV_TPL_SCH_MODE_BF16);
    } else if (dataType == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(FLOORDIV_TPL_SCH_MODE_INT32);
    } else {
        OP_LOGE(context, "FloorDiv: invalid dtype when set tilingKey");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFloorDiv([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FloorDiv)
    .Tiling(FloorDivTilingFunc)
    .TilingParse<FloorDivCompileInfo>(TilingParseForFloorDiv);

} // namespace optiling
