
#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "log.h"
#include "sign_bits_unpack_tiling.h"

namespace optiling {

const char* OP_NAME = "SignBitsUnpack";

static ge::graphStatus TilingSignBitsUnpack(gert::TilingContext* context)
{
    OP_LOGI(OP_NAME, "Enter TilingSignBitsUnpack.");
    
    auto tensors = context-&gt;GetInputTensor(0);
    if (tensors == nullptr) {
        OP_LOGE(OP_NAME, "Input tensor is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    const gert::Shape* shape = tensors-&gt;GetShape();
    if (shape == nullptr) {
        OP_LOGE(OP_NAME, "Input shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    int64_t inputSize = 1;
    for (size_t i = 0; i &lt; shape-&gt;GetDimNum(); ++i) {
        inputSize *= shape-&gt;GetDim(i);
    }
    
    OP_LOGI(OP_NAME, "Input size: %lld.", inputSize);
    
    int64_t coreNum = 1;
    int64_t ubSize = 0;
    
    if (!GetCoreNumAndUbSize(context, coreNum, ubSize)) {
        OP_LOGE(OP_NAME, "Get core num and ub size failed.");
        return ge::GRAPH_FAILED;
    }
    
    OP_LOGI(OP_NAME, "Core num: %lld, UB size: %lld.", coreNum, ubSize);
    
    const int64_t blockSize = 256;
    const int64_t bufferNum = 2;
    
    int64_t elementSizeIn = sizeof(uint8_t);
    int64_t elementSizeOut = sizeof(float);
    
    auto dtypeAttr = context-&gt;GetAttrs()-&gt;GetInt("dtype");
    if (dtypeAttr != nullptr) {
        int64_t dtype = *dtypeAttr;
        if (dtype == 0) {
            elementSizeOut = sizeof(float16);
        }
    }
    
    int64_t tileDataNum = (ubSize / bufferNum - 1024) / (elementSizeIn + elementSizeOut * 8);
    tileDataNum = (tileDataNum / blockSize) * blockSize;
    if (tileDataNum &lt;= 0) {
        tileDataNum = blockSize;
    }
    
    OP_LOGI(OP_NAME, "Tile data num: %lld.", tileDataNum);
    
    int64_t tileBlockNum = (inputSize + tileDataNum - 1) / tileDataNum;
    int64_t finalSmallTileNum = tileBlockNum / coreNum;
    int64_t finalBigTileNum = finalSmallTileNum;
    int64_t remainder = tileBlockNum % coreNum;
    
    if (remainder != 0) {
        finalBigTileNum += 1;
    }
    
    OP_LOGI(OP_NAME, "Tile block num: %lld, final small tile num: %lld, final big tile num: %lld.",
            tileBlockNum, finalSmallTileNum, finalBigTileNum);
    
    int64_t tilingKey = 0;
    if (dtypeAttr != nullptr) {
        int64_t dtype = *dtypeAttr;
        tilingKey = (dtype == 0) ? 0 : 1;
    }
    
    SignBitsUnpackTilingData* tilingData = context-&gt;GetWorkspaceAs&lt;SignBitsUnpackTilingData&gt;();
    if (tilingData == nullptr) {
        OP_LOGE(OP_NAME, "Tiling data is nullptr.");
        return ge::GRAPH_FAILED;
    }
    
    tilingData-&gt;totalLength = inputSize;
    tilingData-&gt;tileBlockNum = tileBlockNum;
    tilingData-&gt;tileDataNum = tileDataNum;
    tilingData-&gt;finalSmallTileNum = finalSmallTileNum;
    tilingData-&gt;finalBigTileNum = finalBigTileNum;
    tilingData-&gt;coreNum = coreNum;
    tilingData-&gt;tilingKey = tilingKey;
    
    OP_LOGI(OP_NAME, "Tiling success.");
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSizeSignBitsUnpack(gert::TilingContext* context)
{
    OP_LOGI(OP_NAME, "Enter GetWorkspaceSizeSignBitsUnpack.");
    
    context-&gt;SetWorkspaceSize(sizeof(SignBitsUnpackTilingData));
    
    OP_LOGI(OP_NAME, "Get workspace size success, size: %zu.", sizeof(SignBitsUnpackTilingData));
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_TILING(SignBitsUnpack)
    .Tiling(TilingSignBitsUnpack)
    .GetWorkspaceSize(GetWorkspaceSizeSignBitsUnpack);

}

