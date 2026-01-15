#include "register/op_impl_registry.h"
#include <string>

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    
    // 获取 reduction 属性
    const char* reduction = nullptr;
    context->GetAttrs()->GetStr("reduction", &reduction);
    std::string reductionStr = (reduction == nullptr) ? "mean" : reduction;

    if (reductionStr == "none") {
        *yShape = *xShape;
    } else {
        // mean 或 sum，输出为标量 (Rank 0)
        yShape->SetDimNum(0);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    ge::DataType inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LpLoss).InferShape(InferShape).InferDataType(InferDataType);
}