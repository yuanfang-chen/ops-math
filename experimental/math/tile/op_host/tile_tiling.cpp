#include "tile_custom_tiling.h"
#include "register/op_def_registry.h"
#include "../op_kernel/tile_tiling_data.h"
#include "../op_kernel/tile_tiling_key.h"

namespace optiling
{
    const uint32_t BLOCK_DIM = 8;
    const uint32_t TILE_NUM  = 8;

    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {

        gert::TilingData tiling;
        auto *tileData = tiling.GetTilingData<TileTilingData>();

        auto inOrigin  = context->GetInputShape(0)->GetOriginShape();
        auto outOrigin = context->GetOutputShape(0)->GetOriginShape();

        uint32_t dimNum = static_cast<uint32_t>(inOrigin.GetDimNum());

        if (dimNum == 4) {
            uint32_t n_ = static_cast<uint32_t>(inOrigin.GetDim(0));
            uint32_t c_ = static_cast<uint32_t>(inOrigin.GetDim(1));
            uint32_t h_ = static_cast<uint32_t>(inOrigin.GetDim(2));
            uint32_t w_ = static_cast<uint32_t>(inOrigin.GetDim(3));

            uint32_t outN_ = static_cast<uint32_t>(outOrigin.GetDim(0));
            uint32_t outC_ = static_cast<uint32_t>(outOrigin.GetDim(1));
            uint32_t outH_ = static_cast<uint32_t>(outOrigin.GetDim(2));
            uint32_t outW_ = static_cast<uint32_t>(outOrigin.GetDim(3));

            uint32_t totalIn_  = inOrigin.GetShapeSize();
            uint32_t totalOut_ = outOrigin.GetShapeSize();

            uint32_t mN_ = (n == 0) ? 1 : (outN / n);
            uint32_t mC_ = (c == 0) ? 1 : (outC / c);
            uint32_t mH_ = (h == 0) ? 1 : (outH / h);
            uint32_t mW_ = (w == 0) ? 1 : (outW / w);

            context->SetBlockDim(BLOCK_DIM);

            tileData->totalIn = totalIn_;
            tileData->totalOut = totalOut_;
            tileData->tileNum = TILE_NUM;

            tileData->n = n_;
            tileData->c = c_;
            tileData->h = h_;
            tileData->w = w_;

            tileData->mN = mN_;
            tileData->mC = mC_;
            tileData->mH = mH_;
            tileData->mW = mW_;

            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                                context->GetRawTilingData()->GetCapacity());
            context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

            size_t *workspaceSizes = context->GetWorkspaceSizes(1);
            workspaceSizes[0] = 0;

            return ge::GRAPH_SUCCESS;
        }

        uint32_t totalIn_  = inOrigin.GetShapeSize();
        uint32_t totalOut_ = outOrigin.GetShapeSize();

        context->SetBlockDim(BLOCK_DIM);

        tileData->totalIn = totalIn_;
        tileData->totalOut = totalOut_;
        tileData->tileNum = TILE_NUM;

        tileData.set_n(1);
        tileData.set_c(1);
        tileData.set_h(1);
        tileData.set_w(totalIn_);

        tileData->n = 1;
        tileData->c = 1;
        tileData->h = 1;
        tileData->w = totalIn_;

        uint32_t mul = (totalIn_ == 0) ? 1 : (totalOut_ / totalIn_);
        tileData->mN = 1;
        tileData->mC = 1;
        tileData->mH = 1;
        tileData->mW = mul;

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

        size_t *workspaceSizes = context->GetWorkspaceSizes(1);
        workspaceSizes[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
} // namespace optiling

namespace ge
{
    static graphStatus InferShape(gert::InferShapeContext *context)
    {
        const gert::Shape *inShape  = context->GetInputShape(0);
        gert::Shape *outShape       = context->GetOutputShape(0);

        *outShape = *context->GetOutputShape(0);
        (void)inShape;

        return GRAPH_SUCCESS;
    }

    static graphStatus InferDataType(gert::InferDataTypeContext *context)
    {
        auto inputDataType = context->GetInputDataType(0);
        context->SetOutputDataType(0, inputDataType);
        return GRAPH_SUCCESS;
    }
} // namespace ge


