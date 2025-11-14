/**
 * FloorDiv tiling — align to angle_v2 style
 */
#include <sstream>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "util/math_util.h"
#include "log/log.h"
#include "floor_div_tiling.h"

namespace optiling {

constexpr uint64_t KEY_FP32  = 1UL;
constexpr uint64_t KEY_FP16  = 2UL;
constexpr uint64_t KEY_BF16  = 3UL;
constexpr uint64_t KEY_INT32 = 4UL;
constexpr uint64_t KEY_INT16 = 5UL;
constexpr uint64_t KEY_INT8  = 6UL;
constexpr uint64_t KEY_UINT8 = 7UL;

constexpr uint32_t SIZE_OF_B8  = 1;
constexpr uint32_t SIZE_OF_B16 = 2;
constexpr uint32_t SIZE_OF_B32 = 4;
constexpr uint32_t BYTE_BLOCK  = 32;

static inline uint64_t MakeDtypeKey(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:   return KEY_FP32;
        case ge::DT_FLOAT16: return KEY_FP16;
        case ge::DT_BF16:    return KEY_BF16;
        case ge::DT_INT32:   return KEY_INT32;
        case ge::DT_INT16:   return KEY_INT16;
        case ge::DT_INT8:    return KEY_INT8;
        case ge::DT_UINT8:   return KEY_UINT8;
        default:             return KEY_FP32;
    }
}

class FloorDivTiling {
public:
    explicit FloorDivTiling(gert::TilingContext* ctx) : ctx_(ctx) {}
    ge::graphStatus Init();
    ge::graphStatus RunKernelTiling();
    void Print() const;

private:
    void SetTilingKey(ge::DataType dt) { ctx_->SetTilingKey(MakeDtypeKey(dt)); }
    void GetAlignNum(ge::DataType dt) {
        switch (dt) {
            case ge::DT_FLOAT16: alignNum_ = BYTE_BLOCK / SIZE_OF_B16; break; // 16
            case ge::DT_INT8:    alignNum_ = BYTE_BLOCK / SIZE_OF_B8;  break; // 32
            case ge::DT_INT16:   alignNum_ = BYTE_BLOCK / SIZE_OF_B16; break; // 16
            default:             alignNum_ = BYTE_BLOCK / SIZE_OF_B32; break; // 8
        }
    }

private:
    FloorDivTilingData    td_;
    gert::TilingContext*  ctx_{nullptr};
    uint32_t              blockDim_{0};
    uint32_t              alignNum_{0};
    uint32_t              totalLen_{1};
};

ge::graphStatus FloorDivTiling::Init()
{
    OP_LOGD(ctx_, "FloorDiv tiling init.");

    // 与 angle_v2 相同：用 GetInputShape()->GetStorageShape()->GetShapeSize()
    auto inputShape0 = ctx_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, inputShape0);
    auto xShape = inputShape0->GetStorageShape();
    totalLen_   = xShape.GetShapeSize();

    // 平台信息与 blockDim
    auto platformInfo = ctx_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, platformInfo);
    platform_ascendc::PlatformAscendC plat(platformInfo);
    blockDim_ = plat.GetCoreNumAiv();
    if (blockDim_ == 0) blockDim_ = 1;

    // dtype key
    auto inDesc0 = ctx_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, inDesc0);
    auto dt = inDesc0->GetDataType();
    SetTilingKey(dt);
    GetAlignNum(dt);

    OP_LOGD(ctx_, "FloorDiv tiling init done. totalLen=%u blockDim=%u alignNum=%u",
            totalLen_, blockDim_, alignNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FloorDivTiling::RunKernelTiling()
{
    ctx_->SetBlockDim(blockDim_);

    td_.set_totalLength(totalLen_);
    td_.set_alignNum(alignNum_);

    auto raw = ctx_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, raw);
    td_.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(td_.GetDataSize());

    Print();
    return ge::GRAPH_SUCCESS;
}

void FloorDivTiling::Print() const
{
    OP_LOGD(ctx_, "FloorDiv tiling: blockDim=%u totalLen=%u alignNum=%u",
            blockDim_, totalLen_, alignNum_);
}

static ge::graphStatus TilingFloorDiv(gert::TilingContext* context)
{
    FloorDivTiling obj(context);
    auto st = obj.Init();
    if (st != ge::GRAPH_SUCCESS) return st;
    return obj.RunKernelTiling();
}

// 注册方式与 angle_v2 一致
IMPL_OP_OPTILING(FloorDiv).Tiling(TilingFloorDiv);

} // namespace optiling
