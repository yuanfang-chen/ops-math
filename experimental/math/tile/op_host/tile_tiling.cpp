#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/tile_tiling_data.h"
#include "../op_kernel/tile_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

const uint32_t BLOCK_DIM = 8;
const int64_t  TILE_NUM  = 8;

struct TileCompileInfo {};

static ge::graphStatus TilingParseForTile(gert::TilingParseContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    TileTilingData *tileData = context->GetTilingData<TileTilingData>();
    OP_CHECK_IF(tileData == nullptr, OP_LOGE(context, "GetTilingData nullptr"), return ge::GRAPH_FAILED);

    const auto inOrigin  = context->GetInputShape(0)->GetOriginShape();
    const auto outOrigin = context->GetOutputShape(0)->GetOriginShape();
    const uint32_t dimNum = static_cast<uint32_t>(inOrigin.GetDimNum());

    const int64_t totalIn  = static_cast<int64_t>(inOrigin.GetShapeSize());
    const int64_t totalOut = static_cast<int64_t>(outOrigin.GetShapeSize());

    tileData->totalIn  = totalIn;
    tileData->totalOut = totalOut;
    tileData->tileNum  = TILE_NUM;

    if (dimNum == 4U) {
        const int64_t n = static_cast<int64_t>(inOrigin.GetDim(0));
        const int64_t c = static_cast<int64_t>(inOrigin.GetDim(1));
        const int64_t h = static_cast<int64_t>(inOrigin.GetDim(2));
        const int64_t w = static_cast<int64_t>(inOrigin.GetDim(3));

        const int64_t outN = static_cast<int64_t>(outOrigin.GetDim(0));
        const int64_t outC = static_cast<int64_t>(outOrigin.GetDim(1));
        const int64_t outH = static_cast<int64_t>(outOrigin.GetDim(2));
        const int64_t outW = static_cast<int64_t>(outOrigin.GetDim(3));

        const int64_t mN = (n == 0) ? 1 : (outN / n);
        const int64_t mC = (c == 0) ? 1 : (outC / c);
        const int64_t mH = (h == 0) ? 1 : (outH / h);
        const int64_t mW = (w == 0) ? 1 : (outW / w);

        tileData->n  = n;
        tileData->c  = c;
        tileData->h  = h;
        tileData->w  = w;
        tileData->mN = mN;
        tileData->mC = mC;
        tileData->mH = mH;
        tileData->mW = mW;
    } else {
        tileData->n = 1;
        tileData->c = 1;
        tileData->h = 1;
        tileData->w = totalIn;

        const int64_t mul = (totalIn == 0) ? 1 : (totalOut / totalIn);
        tileData->mN = 1;
        tileData->mC = 1;
        tileData->mH = 1;
        tileData->mW = mul;
    }

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0;
    }

    context->SetBlockDim(BLOCK_DIM);
    uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Tile).Tiling(TilingFunc).TilingParse<TileCompileInfo>(TilingParseForTile);

} // namespace optiling