#include "tile_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t BLOCK_DIM = 8;

static ge::graphStatus TileTilingFunc(gert::TilingContext *context)
{
    // input/output
    auto *inShapePtr  = context->GetInputShape(0);
    auto *outShapePtr = context->GetOutputShape(0);
    if (inShapePtr == nullptr || outShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto inShape  = inShapePtr->GetOriginShape();
    auto outShape = outShapePtr->GetOriginShape();

    if (inShape.GetDimNum() != 4 || outShape.GetDimNum() != 4) {
        // NCHW
        return ge::GRAPH_FAILED;
    }

    uint32_t in_n  = static_cast<uint32_t>(inShape.GetDim(0));
    uint32_t in_c  = static_cast<uint32_t>(inShape.GetDim(1));
    uint32_t in_h  = static_cast<uint32_t>(inShape.GetDim(2));
    uint32_t in_w  = static_cast<uint32_t>(inShape.GetDim(3));

    uint32_t out_n = static_cast<uint32_t>(outShape.GetDim(0));
    uint32_t out_c = static_cast<uint32_t>(outShape.GetDim(1));
    uint32_t out_h = static_cast<uint32_t>(outShape.GetDim(2));
    uint32_t out_w = static_cast<uint32_t>(outShape.GetDim(3));

    auto safe_div = [](uint32_t od, uint32_t id) -> uint32_t {
        if (id == 0U) {
            return 1U;
        }
        uint32_t m = od / id;
        return (m == 0U) ? 1U : m;
    };

    uint32_t mul_n = safe_div(out_n, in_n);
    uint32_t mul_c = safe_div(out_c, in_c);
    uint32_t mul_h = safe_div(out_h, in_h);
    uint32_t mul_w = safe_div(out_w, in_w);

    uint64_t totalLength =
        static_cast<uint64_t>(outShape.GetShapeSize());

    TileTilingData tiling;

    tiling.set_in_n(in_n);
    tiling.set_in_c(in_c);
    tiling.set_in_h(in_h);
    tiling.set_in_w(in_w);

    tiling.set_out_n(out_n);
    tiling.set_out_c(out_c);
    tiling.set_out_h(out_h);
    tiling.set_out_w(out_w);

    tiling.set_mul_n(mul_n);
    tiling.set_mul_c(mul_c);
    tiling.set_mul_h(mul_h);
    tiling.set_mul_w(mul_w);

    tiling.set_totalLength(totalLength);

    context->SetBlockDim(BLOCK_DIM);

    auto *rawTilingData = context->GetRawTilingData();
    tiling.SaveToBuffer(rawTilingData->GetData(),
                        rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling


namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

}  // namespace ge


namespace ops {

class TileCustom : public OpDef {
public:
    explicit TileCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TileTilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b")
            .AddConfig("ascend910b");
    }
};

OP_ADD(TileCustom);

}  // namespace ops
