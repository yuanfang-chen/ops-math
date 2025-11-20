#include "tile_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling
{
    const uint32_t BLOCK_DIM = 8;
    const uint32_t TILE_NUM  = 8;

    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {
        TileCustomTilingData tiling;

        auto inOrigin  = context->GetInputShape(0)->GetOriginShape();
        auto outOrigin = context->GetOutputShape(0)->GetOriginShape();

        uint32_t dimNum = static_cast<uint32_t>(inOrigin.GetDimNum());

        if (dimNum == 4) {
            uint32_t n = static_cast<uint32_t>(inOrigin.GetDim(0));
            uint32_t c = static_cast<uint32_t>(inOrigin.GetDim(1));
            uint32_t h = static_cast<uint32_t>(inOrigin.GetDim(2));
            uint32_t w = static_cast<uint32_t>(inOrigin.GetDim(3));

            uint32_t outN = static_cast<uint32_t>(outOrigin.GetDim(0));
            uint32_t outC = static_cast<uint32_t>(outOrigin.GetDim(1));
            uint32_t outH = static_cast<uint32_t>(outOrigin.GetDim(2));
            uint32_t outW = static_cast<uint32_t>(outOrigin.GetDim(3));

            uint32_t totalIn  = inOrigin.GetShapeSize();
            uint32_t totalOut = outOrigin.GetShapeSize();

            uint32_t mN = (n == 0) ? 1 : (outN / n);
            uint32_t mC = (c == 0) ? 1 : (outC / c);
            uint32_t mH = (h == 0) ? 1 : (outH / h);
            uint32_t mW = (w == 0) ? 1 : (outW / w);

            context->SetBlockDim(BLOCK_DIM);

            tiling.set_totalIn(totalIn);
            tiling.set_totalOut(totalOut);
            tiling.set_tileNum(TILE_NUM);

            tiling.set_n(n);
            tiling.set_c(c);
            tiling.set_h(h);
            tiling.set_w(w);

            tiling.set_mN(mN);
            tiling.set_mC(mC);
            tiling.set_mH(mH);
            tiling.set_mW(mW);

            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                                context->GetRawTilingData()->GetCapacity());
            context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

            size_t *workspaceSizes = context->GetWorkspaceSizes(1);
            workspaceSizes[0] = 0;

            return ge::GRAPH_SUCCESS;
        }

        uint32_t totalIn  = inOrigin.GetShapeSize();
        uint32_t totalOut = outOrigin.GetShapeSize();

        context->SetBlockDim(BLOCK_DIM);

        tiling.set_totalIn(totalIn);
        tiling.set_totalOut(totalOut);
        tiling.set_tileNum(TILE_NUM);

        tiling.set_n(1);
        tiling.set_c(1);
        tiling.set_h(1);
        tiling.set_w(totalIn);

        uint32_t mul = (totalIn == 0) ? 1 : (totalOut / totalIn);
        tiling.set_mN(1);
        tiling.set_mC(1);
        tiling.set_mH(1);
        tiling.set_mW(mul);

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

namespace ops
{
    class TileCustom : public OpDef
    {
    public:
        explicit TileCustom(const char *name) : OpDef(name)
        {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});

            this->Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});

            this->SetInferShape(ge::InferShape)
                .SetInferDataType(ge::InferDataType);

            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b")
                .AddConfig("ascend310b");
        }
    };

    OP_ADD(TileCustom);
} // namespace ops
