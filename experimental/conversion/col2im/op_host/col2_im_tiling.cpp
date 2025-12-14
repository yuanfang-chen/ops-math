/*!
 * \file col2im_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/col2_im_tiling_data.h"
#include "../op_kernel/col2_im_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

const uint32_t BLOCK_SIZE = 32;
const int32_t MAX_CORE_NUM = 32;
const uint32_t MIN_TILE_SIZE = 16;
const uint32_t BUFFER_NUM = 2;
const uint32_t VEC_LEN = 8;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr int32_t ATTRPOS0 = 0;
constexpr int32_t ATTRPOS1 = 1;
constexpr int32_t ATTRPOS2 = 2;
constexpr int32_t ATTRPOS3 = 3;
constexpr int32_t ATTRPOS4 = 4;
constexpr int32_t ATTRPOS5 = 5;
constexpr int32_t ATTRPOS6 = 6;
constexpr uint32_t INDEXZERO = 0;
constexpr uint32_t INDEXONE = 1;
constexpr uint32_t INDEXTWO = 2;
constexpr uint32_t INDEXTHREE = 3;

struct Col2ImCompileInfo {};

static uint32_t AlignUp(uint32_t a, uint32_t b) 
{
    if (b == 0)
        return a;
    return (a + b - 1) / b * b;
}

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();

    // 限制核数不超过最大值
    if (coreNum > MAX_CORE_NUM) {
        coreNum = MAX_CORE_NUM;
    }

    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取形状和数据类型信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, 
                                       int32_t& N, int32_t& inputChannels, int32_t& L,
                                       ge::DataType& dataType, uint32_t& typeSize)
{
    // 获取输入shape信息: [N, C*kH*kW, L]
    auto inputX = context->GetInputShape(INDEXZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto dimNum = inputShapeX.GetDimNum();
    OP_CHECK_IF(dimNum != 3, 
                OP_LOGE(context, "Col2Im: input must be 3D [N, C*kH*kW, L], got %zu dims", dimNum), 
                return ge::GRAPH_FAILED);

    N = inputShapeX.GetDim(INDEXZERO);
    inputChannels = inputShapeX.GetDim(INDEXONE); // C*kH*kW
    L = inputShapeX.GetDim(INDEXTWO); // out_H * out_W

    OP_CHECK_IF(N <= 0 || inputChannels <= 0 || L <= 0, 
                OP_LOGE(context, "Col2Im: invalid input shape N=%d, inputChannels=%d, L=%d", N, inputChannels, L),
                return ge::GRAPH_FAILED);

    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(INDEXZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "Col2Im: invalid dtype");
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型大小
    switch (dataType) {
        case ge::DT_FLOAT:
            typeSize = 4;
            break;
        case ge::DT_FLOAT16:
            typeSize = 2;
            break;
        default:
            OP_LOGE(context, "Col2Im: unsupported data type");
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 获取算子属性参数
static ge::graphStatus GetConvAttrs(gert::TilingContext* context,
                                   int32_t& H, int32_t& W,
                                   int32_t& kernelH, int32_t& kernelW,
                                   int32_t& strideVal, int32_t& paddingVal, int32_t& dilationVal)
{
    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);

    // 获取输出尺寸 H, W
    if (attrPtr->GetInt(ATTRPOS0)) {
        H = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS0)));
    } else {
        OP_LOGE(context, "Col2Im: missing attribute H");
        return ge::GRAPH_FAILED;
    }

    if (attrPtr->GetInt(ATTRPOS1)) {
        W = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS1)));
    } else {
        OP_LOGE(context, "Col2Im: missing attribute W");
        return ge::GRAPH_FAILED;
    }

    // 获取卷积核参数
    if (attrPtr->GetInt(ATTRPOS2)) {
        kernelH = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS2)));
    } else {
        kernelH = 2; // 默认值
    }

    if (attrPtr->GetInt(ATTRPOS3)) {
        kernelW = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS3)));
    } else {
        kernelW = 2; // 默认值
    }

    if (attrPtr->GetInt(ATTRPOS4)) {
        strideVal = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS4)));
    } else {
        strideVal = 1; // 默认值
    }

    if (attrPtr->GetInt(ATTRPOS5)) {
        paddingVal = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS5)));
    } else {
        paddingVal = 0; // 默认值
    }

    if (attrPtr->GetInt(ATTRPOS6)) {
        dilationVal = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS6)));
    } else {
        dilationVal = 1; // 默认值
    }

    OP_CHECK_IF(H <= 0 || W <= 0, 
                OP_LOGE(context, "Col2Im: invalid output size H=%d, W=%d", H, W),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kernelH <= 0 || kernelW <= 0,
                OP_LOGE(context, "Col2Im: invalid kernel size kernelH=%d, kernelW=%d", kernelH, kernelW),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(strideVal <= 0 || dilationVal <= 0,
                OP_LOGE(context, "Col2Im: invalid stride=%d or dilation=%d", strideVal, dilationVal),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 验证和计算派生参数
static ge::graphStatus ValidateAndCalculate(gert::TilingContext* context,
                                           int32_t inputChannels, int32_t L,
                                           int32_t H, int32_t W,
                                           int32_t kernelH, int32_t kernelW,
                                           int32_t strideVal, int32_t paddingVal, int32_t dilationVal,
                                           int32_t& C, int32_t& outH, int32_t& outW)
{
    // 计算C和验证参数
    int32_t kernelSize = kernelH * kernelW;
    OP_CHECK_IF(inputChannels % kernelSize != 0,
                OP_LOGE(context, "Col2Im: inputChannels=%d not divisible by kernelSize=%d", 
                        inputChannels, kernelSize),
                return ge::GRAPH_FAILED);
    
    C = inputChannels / kernelSize;

    // 计算期望的输出特征图尺寸
    outH = (H + 2 * paddingVal - dilationVal * (kernelH - 1) - 1) / strideVal + 1;
    outW = (W + 2 * paddingVal - dilationVal * (kernelW - 1) - 1) / strideVal + 1;
    int32_t expectedL = outH * outW;

    OP_CHECK_IF(L != expectedL,
                OP_LOGE(context, "Col2Im: L mismatch! Expected=%d, Got=%d", expectedL, L),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// UB内存需求估算
static uint32_t EstimateUBUsage(int32_t pixelNum, uint32_t typeSize)
{
    // 输出缓冲区（双缓冲）+ 累加缓冲区
    uint32_t outputBytes = AlignUp(pixelNum * typeSize, BLOCK_SIZE);
    uint32_t total = BUFFER_NUM * outputBytes + outputBytes; // 额外的累加缓冲
    return total;
}

// 计算核间划分 - 按输出像素分配
static ge::graphStatus CalculateCoreDistribution(int64_t totalOutputPixels, int64_t coreNum,
                                               Col2ImTilingData& tilingData)
{
    // 大核小核分配
    int32_t basePixelsPerCore = totalOutputPixels / coreNum;
    int32_t bigCoreNum = totalOutputPixels % coreNum; // 大核个数
    int32_t bigCorePixels = basePixelsPerCore + 1; // 大核处理的像素数
    int32_t smallCorePixels = basePixelsPerCore; // 小核处理的像素数

    // 计算每个核的像素分配
    int32_t currentPixel = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (coreId < bigCoreNum) {
            tilingData.core_pixel_count[coreId] = bigCorePixels;
        } else {
            tilingData.core_pixel_count[coreId] = smallCorePixels;
        }
        tilingData.core_pixel_start[coreId] = currentPixel;
        
        if (tilingData.core_pixel_count[coreId] > 0) {
            currentPixel += tilingData.core_pixel_count[coreId];
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_CORE_NUM; coreId++) {
        tilingData.core_pixel_start[coreId] = 0;
        tilingData.core_pixel_count[coreId] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

// 计算核内划分参数
static ge::graphStatus CalculateIntraCorePartition(int64_t coreNum, 
                                                 const Col2ImTilingData& tilingData,
                                                 uint64_t ubSize, uint32_t typeSize,
                                                 int32_t& tilePixelNum)
{
    // 计算最大每个核处理的像素数
    int32_t maxPixelsPerCore = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_pixel_count[coreId] > maxPixelsPerCore) {
            maxPixelsPerCore = tilingData.core_pixel_count[coreId];
        }
    }

    // 动态调整tile大小以充分利用UB内存
    tilePixelNum = 1;
    while (tilePixelNum * 2 <= maxPixelsPerCore && 
           EstimateUBUsage(tilePixelNum * 2, typeSize) <= ubSize * 85 / 100) { // 85%阈值
        tilePixelNum *= 2;
    }

    // 确保最小tile大小
    if ((uint32_t)tilePixelNum < MIN_TILE_SIZE) {
        tilePixelNum = std::min(MIN_TILE_SIZE, static_cast<uint32_t>(maxPixelsPerCore));
    }

    return ge::GRAPH_SUCCESS;
}

// 计算每个核的循环参数
static void CalculateCoreLoopParams(int64_t coreNum, int32_t tilePixelNum, Col2ImTilingData& tilingData)
{
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_pixel_count[coreId] > 0) {
            tilingData.core_loop_times[coreId] = 
                (tilingData.core_pixel_count[coreId] + tilePixelNum - 1) / tilePixelNum;
            tilingData.core_tail_pixels[coreId] = 
                tilingData.core_pixel_count[coreId] % tilePixelNum;
            if (tilingData.core_tail_pixels[coreId] == 0) {
                tilingData.core_tail_pixels[coreId] = tilePixelNum;
            }
        } else {
            tilingData.core_loop_times[coreId] = 0;
            tilingData.core_tail_pixels[coreId] = 0;
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_CORE_NUM; coreId++) {
        tilingData.core_loop_times[coreId] = 0;
        tilingData.core_tail_pixels[coreId] = 0;
    }
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0; // Col2Im操作通常不需要workspace
    return ge::GRAPH_SUCCESS;
}

// Tiling分发入口
static ge::graphStatus Col2ImTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"), 
        return ge::GRAPH_FAILED);

    // 2. 获取shape、数据类型信息
    int32_t N, inputChannels, L;
    ge::DataType dataType;
    uint32_t typeSize;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, N, inputChannels, L, dataType, typeSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);

    // 3. 获取卷积属性参数
    int32_t H, W, kernelH, kernelW, strideVal, paddingVal, dilationVal;
    OP_CHECK_IF(
        GetConvAttrs(context, H, W, kernelH, kernelW, strideVal, paddingVal, dilationVal) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetConvAttrs error"),
        return ge::GRAPH_FAILED);

    // 4. 验证和计算派生参数
    int32_t C, outH, outW;
    OP_CHECK_IF(
        ValidateAndCalculate(context, inputChannels, L, H, W, kernelH, kernelW, 
                           strideVal, paddingVal, dilationVal, C, outH, outW) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateAndCalculate error"),
        return ge::GRAPH_FAILED);

    // 5. 获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 6. 初始化tiling数据
    Col2ImTilingData* tiling = context->GetTilingData<Col2ImTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(Col2ImTilingData), 0, sizeof(Col2ImTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);

    // 设置基础参数
    tiling->N = N;
    tiling->C = C;
    tiling->H = H;
    tiling->W = W;
    tiling->kernel_h = kernelH;
    tiling->kernel_w = kernelW;
    tiling->stride_val = strideVal;
    tiling->padding_val = paddingVal;
    tiling->dilation_val = dilationVal;
    tiling->input_channels = inputChannels;
    tiling->L = L;
    tiling->out_H = outH;
    tiling->out_W = outW;

    // 计算元素数量
    uint64_t inputElements = static_cast<uint64_t>(N) * inputChannels * L;
    uint64_t outputElements = static_cast<uint64_t>(N) * C * H * W;
    int64_t totalOutputPixels = outputElements;

    tiling->input_elements = inputElements;
    tiling->output_elements = outputElements;
    tiling->total_output_pixels = totalOutputPixels;

    // 7. 计算核间划分（大核小核策略）
    OP_CHECK_IF(
        CalculateCoreDistribution(totalOutputPixels, coreNum, *tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateCoreDistribution error"),
        return ge::GRAPH_FAILED);

    // 8. 计算核内tile大小
    int32_t tilePixelNum;
    OP_CHECK_IF(
        CalculateIntraCorePartition(coreNum, *tiling, ubSize, typeSize, tilePixelNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateIntraCorePartition error"),
        return ge::GRAPH_FAILED);

    tiling->tile_pixel_num = tilePixelNum;

    // 9. 计算每个核的循环参数
    CalculateCoreLoopParams(coreNum, tilePixelNum, *tiling);

    context->SetBlockDim(coreNum);

    // 10. 设置tiling key（根据数据类型）
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } 
    else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    }
    else {
        OP_LOGE(context, "Unsupported data type for tiling key");
        return ge::GRAPH_FAILED;
    }
        
    // 打印调试信息
    OP_LOGI(context, "Col2Im Tiling: N=%d, C=%d, H=%d, W=%d, kernelH=%d, kernelW=%d", 
           N, C, H, W, kernelH, kernelW);
    OP_LOGI(context, "Col2Im Tiling: outputElements=%ld, coreNum=%ld, tilePixelNum=%d", 
           outputElements, coreNum, tilePixelNum);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCol2Im([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(Col2Im).Tiling(Col2ImTilingFunc).TilingParse<Col2ImCompileInfo>(TilingParseForCol2Im);
} // namespace optiling