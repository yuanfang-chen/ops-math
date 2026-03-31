# SignBitsUnpack 算子代码参考

本文档包含设计文档中引用的完整代码实现，供开发参考使用。

## Host侧代码 (sign_bits_unpack_tiling.cpp)

### 1. GetShapeAttrsInfo函数

```cpp
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    bool shapeMatch = true;
    if (outShapeY.GetDimNum() != inputShapeX.GetDimNum()) {
        shapeMatch = false;
    } else {
        size_t dimNum = inputShapeX.GetDimNum();
        for (size_t i = 0; i < dimNum - 1; i++) {
            if (inputShapeX.GetDim(i) != outShapeY.GetDim(i)) {
                shapeMatch = false;
                break;
            }
        }
        if (dimNum > 0 && outShapeY.GetDim(dimNum - 1) != inputShapeX.GetDim(dimNum - 1) * 8) {
            shapeMatch = false;
        }
    }

    OP_CHECK_IF(
        !shapeMatch,
        OP_LOGE(context, "SignBitsUnpack: input and output shape not match!"),
        return ge::GRAPH_FAILED);

    totalIdx = inputX->GetOriginShape().GetShapeSize();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto outputDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    dataType = outputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
```

### 2. GetPlatformInfo函数

```cpp
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
```

### 3. GetWorkspaceSize函数

```cpp
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}
```

### 4. Tiling计算核心逻辑

```cpp
static ge::graphStatus SignBitsUnpackTilingFunc(gert::TilingContext* context)
{
    // 获取平台信息
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 获取Shape和属性
    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 空tensor处理
    if (totalIdx <= 0) {
        SignBitsUnpackTilingData* tiling = context->GetTilingData<SignBitsUnpackTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(SignBitsUnpackTilingData), 0, sizeof(SignBitsUnpackTilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // Workspace设置
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // Tiling计算
    SignBitsUnpackTilingData* tiling = context->GetTilingData<SignBitsUnpackTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SignBitsUnpackTilingData), 0, sizeof(SignBitsUnpackTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 常量定义
    const uint32_t BLOCK_SIZE = 32;
    const uint32_t BUFFER_NUM = 2;
    const uint32_t ubDataNumber = 5U;

    uint64_t inputBytes = 1ULL;
    uint64_t inputLengthBytes = static_cast<uint64_t>(totalIdx) * inputBytes;

    // 计算tile块大小
    uint64_t tmp = (ubSize / BLOCK_SIZE / BUFFER_NUM);
    uint32_t tileBlockNum = 1U;
    if (tmp > 0) {
        uint64_t tb = tmp / ubDataNumber;
        tileBlockNum = (tb == 0) ? 1U : static_cast<uint32_t>(tb);
    }

    uint32_t tileDataNum = static_cast<uint32_t>((static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    if (tileDataNum == 0U) tileDataNum = 1U;

    // 计算总块数和数据分配
    uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    if (coreNum64 > blocksTotal) coreNum64 = blocksTotal;
    if (coreNum64 == 0ULL) coreNum64 = 1ULL;
    uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64;
    uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64);

    // 小核数据计算
    uint64_t smallCoreDataNum_u = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum_u);
    uint32_t smallTileNum = static_cast<uint32_t>(everyCoreInputBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalSmallTileNum = ((everyCoreInputBlockNum % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    int64_t smallTailDataNum_i = static_cast<int64_t>(smallCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    uint32_t smallTailDataNum = (smallTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(smallTailDataNum_i);

    // 大核数据计算
    uint64_t bigEveryCoreBlockNum = everyCoreInputBlockNum + 1ULL;
    uint64_t bigCoreDataNum_u = bigEveryCoreBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum_u);
    uint32_t bigTileNum = static_cast<uint32_t>(bigEveryCoreBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalBigTileNum = ((bigEveryCoreBlockNum % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    int64_t bigTailDataNum_i = static_cast<int64_t>(bigCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    uint32_t bigTailDataNum = (bigTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(bigTailDataNum_i);

    // 设置Tiling数据
    tiling->smallCoreDataNum = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);

    context->SetBlockDim(finalCoreNum);

    // 设置TilingKey
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
```

## Kernel侧代码 (sign_bits_unpack.h)

### 1. 查找表定义

```cpp
__constant__ float lookupTable[256][8] = {
    // 0-7
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    // ... 完整256个条目见源文件
};
```

### 2. SignBitsUnpack类定义

```cpp
template <typename T>
class SignBitsUnpack {
public:
    __aicore__ inline SignBitsUnpack(){};
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const SignBitsUnpackTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    GlobalTensor<uint8_t> inputGM;
    GlobalTensor<T> outputGM;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};
```

### 3. Init函数实现

```cpp
template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Init(GM_ADDR input, GM_ADDR output, const SignBitsUnpackTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    
    uint32_t coreNum = AscendC::GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;
    
    if (coreNum < tilingData->tailBlockNum) { 
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else { 
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) 
                           * (AscendC::GetBlockIdx() - tilingData->tailBlockNum);
    }
    
    inputGM.SetGlobalBuffer((__gm__ uint8_t*)input + globalBufferIndex, this->coreDataNum);
    outputGM.SetGlobalBuffer((__gm__ T*)output + globalBufferIndex * 8, this->coreDataNum * 8);
    
    pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileDataNum * sizeof(uint8_t));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, this->tileDataNum * 8 * sizeof(T));
}
```

### 4. Process函数实现

```cpp
template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount; i++) {
        if (i == this->tileNum - 1) {
            this->processDataNum = this->tailDataNum;
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}
```

### 5. CopyIn函数实现

```cpp
template <typename T>
__aicore__ inline void SignBitsUnpack<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<uint8_t> inLocal = inputQueue.AllocTensor<uint8_t>();
    AscendC::DataCopy(inLocal, inputGM[progress * this->tileDataNum], this->processDataNum);
    inputQueue.EnQue(inLocal);
}
```

### 6. Compute函数实现

```cpp
template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<uint8_t> inLocal = inputQueue.DeQue<uint8_t>();
    AscendC::LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
    
    for (uint32_t i = 0; i < this->processDataNum; i++) {
        uint8_t byte = inLocal[i];
        for (uint32_t bit = 0; bit < 8; bit++) {
            float val = lookupTable[byte][bit];
            outLocal[i * 8 + bit] = static_cast<T>(val);
        }
    }
    
    outputQueue.EnQue<T>(outLocal);
    inputQueue.FreeTensor(inLocal);
}
```

### 7. CopyOut函数实现

```cpp
template <typename T>
__aicore__ inline void SignBitsUnpack<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> outLocal = outputQueue.DeQue<T>();
    AscendC::DataCopy(outputGM[progress * this->tileDataNum * 8], outLocal, this->processDataNum * 8);
    outputQueue.FreeTensor(outLocal);
}
```

## Kernel入口函数 (sign_bits_unpack.cpp)

```cpp
extern "C" __global__ __aicore__ void sign_bits_unpack(GM_ADDR input, GM_ADDR output, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(ELEMENTWISE_TPL_SCH_MODE_0)) {
        NsSignBitsUnpack::SignBitsUnpack<half> op;
        op.Init(input, output, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(ELEMENTWISE_TPL_SCH_MODE_1)) {
        NsSignBitsUnpack::SignBitsUnpack<float> op;
        op.Init(input, output, &tilingData);
        op.Process();
    }
}
```

## Tiling数据结构 (sign_bits_unpack_tiling_data.h)

```cpp
struct SignBitsUnpackTilingData {
    int64_t smallCoreDataNum;
    int64_t bigCoreDataNum;
    int64_t tileDataNum;
    int64_t smallTailDataNum;
    int64_t bigTailDataNum;
    int64_t finalSmallTileNum;
    int64_t finalBigTileNum;
    int64_t tailBlockNum;
};
```
