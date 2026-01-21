#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/smooth_l1_loss_grad_v2_tiling_data.h"
#include "../op_kernel/smooth_l1_loss_grad_v2_tiling_key.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

#define BLOCK_SIZE 32U
#define UB_DATA_NUM_FLOAT 4U
#define UB_DATA_NUM_FLOAT16 6U
#define UB_DATA_NUM_BFLOAT16 6U
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t WS_SYS_SIZE = 0;

struct SmoothL1LossGradV2CompileInfo {};

static ge::graphStatus TilingParseForSmoothL1LossGradV2([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetDataTypeInfo(gert::TilingContext* context, uint32_t& typeLength, int32_t& dataType) {
    ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    
    if (dtype == ge::DT_FLOAT16) {
        dataType = 0;
        typeLength = 2;
    } else if (dtype == ge::DT_FLOAT) {
        dataType = 1;
        typeLength = 4;
    } else if (dtype == ge::DT_BF16) {
        dataType = 2;
        typeLength = 2;
    } else {
        OP_LOGE(context, "Unsupported data type");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

static void ConvertTo2DShape(const gert::Shape& shape, uint32_t shape2D[2], int32_t axis) {
    uint32_t dim0 = 1, dim1 = 1;
    int32_t dimNum = shape.GetDimNum();
    
    if (dimNum == 1) {
        if (axis == 0) {
            dim0 = shape.GetDim(0);
            dim1 = 1;
        } else {
            dim0 = 1;
            dim1 = shape.GetDim(0);
        }
    } else if (dimNum == 2) {
        dim0 = shape.GetDim(0);
        dim1 = shape.GetDim(1);
    } else if (dimNum > 2) {
        for (int32_t i = 0; i < axis; ++i) {
            dim0 *= shape.GetDim(i);
        }
        for (int32_t i = axis; i < dimNum; ++i) {
            dim1 *= shape.GetDim(i);
        }
    }
    
    shape2D[0] = dim0;
    shape2D[1] = dim1;
}

static ge::graphStatus CalculateBroadcastInfo(gert::TilingContext* context, SmoothL1LossGradV2TilingData* tiling) {
    auto predictShape = context->GetInputShape(0)->GetStorageShape();
    auto labelShape = context->GetInputShape(1)->GetStorageShape();
    auto doutShape = context->GetInputShape(2)->GetStorageShape();
    
    tiling->ndim = std::max({predictShape.GetDimNum(), labelShape.GetDimNum(), doutShape.GetDimNum()});
    tiling->ndim = std::min(tiling->ndim, 4u);
    
    for (uint32_t i = 0; i < 4; ++i) {
        tiling->originalPredictShape[i] = (i < predictShape.GetDimNum()) ? predictShape.GetDim(i) : 1;
        tiling->originalLabelShape[i] = (i < labelShape.GetDimNum()) ? labelShape.GetDim(i) : 1;
        tiling->originalDoutShape[i] = (i < doutShape.GetDimNum()) ? doutShape.GetDim(i) : 1;
    }
    
    uint32_t broadcastShape[4] = {1, 1, 1, 1};
    for (uint32_t i = 0; i < tiling->ndim; ++i) {
        uint32_t maxDim = std::max({
            (i < predictShape.GetDimNum()) ? predictShape.GetDim(i) : 1,
            (i < labelShape.GetDimNum()) ? labelShape.GetDim(i) : 1,
            (i < doutShape.GetDimNum()) ? doutShape.GetDim(i) : 1
        });
        broadcastShape[i] = maxDim;
    }
    
    tiling->predictAxis = -1;
    tiling->predictCoef = 1;
    for (uint32_t i = 0; i < tiling->ndim; ++i) {
        uint32_t predictDim = (i < predictShape.GetDimNum()) ? predictShape.GetDim(i) : 1;
        if (predictDim == 1 && broadcastShape[i] > 1) {
            tiling->predictAxis = i;
            tiling->predictCoef = broadcastShape[i];
            break;
        }
    }
    if (tiling->predictAxis == -1) tiling->predictAxis = 0;
    
    tiling->labelAxis = -1;
    tiling->labelCoef = 1;
    for (uint32_t i = 0; i < tiling->ndim; ++i) {
        uint32_t labelDim = (i < labelShape.GetDimNum()) ? labelShape.GetDim(i) : 1;
        if (labelDim == 1 && broadcastShape[i] > 1) {
            tiling->labelAxis = i;
            tiling->labelCoef = broadcastShape[i];
            break;
        }
    }
    if (tiling->labelAxis == -1) tiling->labelAxis = 0;
    
    tiling->doutAxis = -1;
    tiling->doutCoef = 1;
    for (uint32_t i = 0; i < tiling->ndim; ++i) {
        uint32_t doutDim = (i < doutShape.GetDimNum()) ? doutShape.GetDim(i) : 1;
        if (doutDim == 1 && broadcastShape[i] > 1) {
            tiling->doutAxis = i;
            tiling->doutCoef = broadcastShape[i];
            break;
        }
    }
    if (tiling->doutAxis == -1) tiling->doutAxis = 0;
    
    ConvertTo2DShape(gert::Shape(broadcastShape, tiling->ndim), tiling->broadcastShape2D, 0);
    ConvertTo2DShape(predictShape, tiling->predictShape2D, tiling->predictAxis);
    ConvertTo2DShape(labelShape, tiling->labelShape2D, tiling->labelAxis);
    ConvertTo2DShape(doutShape, tiling->doutShape2D, tiling->doutAxis);
    
    tiling->totalElements = 1;
    for (uint32_t i = 0; i < tiling->ndim; ++i) {
        tiling->totalElements *= broadcastShape[i];
    }
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context) {
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SmoothL1LossGradV2TilingFunc(gert::TilingContext* context) {
    SmoothL1LossGradV2TilingData* tiling = context->GetTilingData<SmoothL1LossGradV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    memset_s(tiling, sizeof(SmoothL1LossGradV2TilingData), 0, sizeof(SmoothL1LossGradV2TilingData));
    
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, return ge::GRAPH_FAILED);
    
    uint32_t typeLength;
    int32_t dataType;
    ret = GetDataTypeInfo(context, typeLength, dataType);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, return ge::GRAPH_FAILED);
    tiling->dataType = dataType;
    
    ret = CalculateBroadcastInfo(context, tiling);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, return ge::GRAPH_FAILED);
    
    float sigma = 1.0f;
    std::string reduction = "mean";
    auto sigmaAttr = context->GetAttr("sigma");
    if (sigmaAttr != nullptr) sigma = sigmaAttr->GetFloat();
    
    auto reductionAttr = context->GetAttr("reduction");
    if (reductionAttr != nullptr) reduction = reductionAttr->GetString();
    
    if (reduction == "none") {
        tiling->reduction = 0;
        tiling->cof = 1.0f;
    } else if (reduction == "mean") {
        tiling->reduction = 1;
        tiling->cof = (tiling->totalElements > 0) ? (1.0f / tiling->totalElements) : 1.0f;
    } else if (reduction == "sum") {
        tiling->reduction = 2;
        tiling->cof = 1.0f;
    }
    
    tiling->sigma = sigma;
    
    uint64_t totalElements = tiling->totalElements;
    uint64_t totalLength = totalElements * typeLength;
    uint64_t inputLengthAlgin32 = ((totalLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    
    uint64_t ubDataNumber = (dataType == 1) ? UB_DATA_NUM_FLOAT : UB_DATA_NUM_FLOAT16;
    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
    uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;
    
    if (tileDataNum >= totalElements) {
        coreNum = 1;
    } else {
        coreNum = std::min(static_cast<int64_t>(coreNum), static_cast<int64_t>(inputLengthAlgin32 / BLOCK_SIZE));
    }
    
    uint64_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    uint64_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;
    
    uint64_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / typeLength;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum == 0) ? smallTileNum : smallTileNum + 1;
    uint64_t smallTailDataNum = smallCoreDataNum - tileDataNum * smallTileNum;
    smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : smallTailDataNum;
    
    everyCoreInputBlockNum += 1;
    uint64_t bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / typeLength;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum == 0) ? bigTileNum : bigTileNum + 1;
    uint64_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = (bigTailDataNum == 0) ? tileDataNum : bigTailDataNum;
    
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint32_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<uint32_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<uint32_t>(tailBlockNum);
    
    ge::Format format = context->GetInputDesc(0)->GetFormat();
    int32_t formatIndex = 0;
    if (format == ge::FORMAT_NCHW) formatIndex = 0;
    else if (format == ge::FORMAT_NC1HWC0) formatIndex = 1;
    else if (format == ge::FORMAT_NHWC) formatIndex = 2;
    else if (format == ge::FORMAT_ND) formatIndex = 3;
    
    uint64_t tilingKey = static_cast<uint64_t>(dataType * 4 + formatIndex);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);
    
    return GetWorkspaceSize(context);
}

IMPL_OP_OPTILING(SmoothL1LossGradV2)
    .Tiling(SmoothL1LossGradV2TilingFunc)
    .TilingParse<SmoothL1LossGradV2CompileInfo>(TilingParseForSmoothL1LossGradV2);
} // namespace optiling