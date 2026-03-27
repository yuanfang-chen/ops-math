#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "log.h"
#include "sign_bits_unpack_tiling.h"

namespace optiling {

const char* OP_NAME = "SignBitsUnpack";

constexpr int32_t UB_USAGE_RATIO = 80;
constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr int32_t VECTORIZE_LEN = 64;
constexpr int32_t MIN_TILE_SIZE = VECTORIZE_LEN;

static ge::graphStatus TilingSignBitsUnpack(gert::TilingContext* context)
{
    OP_LOGI(OP_NAME, "Enter TilingSignBitsUnpack.");
    
    auto tensors = context->GetInputTensor(0);
    if (tensors == nullptr) {
        OP_LOGE(OP_NAME, "Input tensor is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    const gert::Shape* shape = tensors->GetShape();
    if (shape == nullptr) {
        OP_LOGE(OP_NAME, "Input shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    int64_t inputSize = 1;
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        inputSize *= shape->GetDim(i);
    }
    
    OP_LOGI(OP_NAME, "Input size: %lld.", inputSize);
    
    if (inputSize == 0) {
        OP_LOGI(OP_NAME, "Empty input, return success.");
        SignBitsUnpackTilingData* tilingData = context->GetWorkspaceAs<SignBitsUnpackTilingData>();
        if (tilingData != nullptr) {
            tilingData->totalLength = 0;
            tilingData->tileBlockNum = 0;
            tilingData->tileDataNum = 0;
            tilingData->finalSmallTileNum = 0;
            tilingData->finalBigTileNum = 0;
            tilingData->coreNum = 1;
            tilingData->tilingKey = 0;
            tilingData->hasTail = false;
            tilingData->tailDataNum = 0;
        }
        return ge::GRAPH_SUCCESS;
    }
    
    int64_t coreNum = 1;
    int64_t ubSize = 0;
    
    if (!GetCoreNumAndUbSize(context, coreNum, ubSize)) {
        OP_LOGE(OP_NAME, "Get core num and ub size failed.");
        return ge::GRAPH_FAILED;
    }
    
    OP_LOGI(OP_NAME, "Core num: %lld, UB size: %lld.", coreNum, ubSize);
    
    auto dtypeAttr = context->GetAttrs()->GetInt("dtype");
    int64_t tilingKey = 0;
    int64_t elementSizeOut = sizeof(float);
    
    if (dtypeAttr != nullptr) {
        int64_t dtype = *dtypeAttr;
        tilingKey = (dtype == 0) ? static_cast<int64_t>(DtypeTilingKey::kFloat16) 
                                 : static_cast<int64_t>(DtypeTilingKey::kFloat32);
        elementSizeOut = (dtype == 0) ? sizeof(uint16_t) : sizeof(float);
    }
    
    int64_t availableUbSize = (ubSize * UB_USAGE_RATIO) / 100;
    
    int64_t elementSizeIn = sizeof(uint8_t);
    int64_t inputUbSizePerTile = MIN_TILE_SIZE * elementSizeIn * DOUBLE_BUFFER_NUM;
    int64_t outputUbSizePerTile = MIN_TILE_SIZE * 8 * elementSizeOut * DOUBLE_BUFFER_NUM;
    int64_t tempUbSizePerTile = MIN_TILE_SIZE * 8 * sizeof(int32_t);
    int64_t baseUbNeed = inputUbSizePerTile + outputUbSizePerTile + tempUbSizePerTile;
    
    if (baseUbNeed > availableUbSize) {
        OP_LOGE(OP_NAME, "UB size too small, need %lld, available %lld.", baseUbNeed, availableUbSize);
        return ge::GRAPH_FAILED;
    }
    
    int64_t scaleFactor = availableUbSize / baseUbNeed;
    int64_t tileDataNum = MIN_TILE_SIZE * scaleFactor;
    
    tileDataNum = (tileDataNum / VECTORIZE_LEN) * VECTORIZE_LEN;
    tileDataNum = std::max(tileDataNum, static_cast<int64_t>(MIN_TILE_SIZE));
    
    OP_LOGI(OP_NAME, "Tile data num: %lld.", tileDataNum);
    
    int64_t tileBlockNum = (inputSize + tileDataNum - 1) / tileDataNum;
    bool hasTail = (inputSize % tileDataNum) != 0;
    int64_t tailDataNum = inputSize % tileDataNum;
    
    int64_t finalSmallTileNum = tileBlockNum / coreNum;
    int64_t finalBigTileNum = finalSmallTileNum;
    int64_t remainder = tileBlockNum % coreNum;
    
    if (remainder != 0) {
        finalBigTileNum += 1;
    }
    
    OP_LOGI(OP_NAME, "Tile block num: %lld, final small tile num: %lld, final big tile num: %lld, has tail: %d, tail data num: %lld.",
            tileBlockNum, finalSmallTileNum, finalBigTileNum, hasTail ? 1 : 0, tailDataNum);
    
    SignBitsUnpackTilingData* tilingData = context->GetWorkspaceAs<SignBitsUnpackTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(OP_NAME, "Tiling data is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    tilingData->totalLength = inputSize;
    tilingData->tileBlockNum = tileBlockNum;
    tilingData->tileDataNum = tileDataNum;
    tilingData->finalSmallTileNum = finalSmallTileNum;
    tilingData->finalBigTileNum = finalBigTileNum;
    tilingData->coreNum = coreNum;
    tilingData->tilingKey = tilingKey;
    tilingData->hasTail = hasTail;
    tilingData->tailDataNum = tailDataNum;
    
    OP_LOGI(OP_NAME, "Tiling success.");
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSizeSignBitsUnpack(gert::TilingContext* context)
{
    OP_LOGI(OP_NAME, "Enter GetWorkspaceSizeSignBitsUnpack.");
    
    context->SetWorkspaceSize(sizeof(SignBitsUnpackTilingData));
    
    OP_LOGI(OP_NAME, "Get workspace size success, size: %zu.", sizeof(SignBitsUnpackTilingData));
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_TILING(SignBitsUnpack)
    .Tiling(TilingSignBitsUnpack)
    .GetWorkspaceSize(GetWorkspaceSizeSignBitsUnpack);

}
