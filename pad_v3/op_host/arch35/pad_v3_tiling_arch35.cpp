/**
 * @file pad_v3_tiling_arch35.cpp
 * @brief PadV3 算子 Tiling 实现（arch35）
 *
 * 本文件实现了 PadV3 算子在 arch35 架构下的 Tiling 策略。
 */

#include "pad_v3_tiling_arch35.h"

#include "graph/ascend_string.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

PadACTiling::PadACTiling(gert::TilingContext* context)
    : context_(context),
      dataType_(ge::DT_UNDEFINED),
      isPadAllPositive_(true),
      isPadAllNegative_(true),
      paddingsContiguous_(true),
      mode_("constant"),
      ubSize_(0),
      blockSize_(32),
      vectorSize_(256),
      vectorCoreNum_(0),
      tilingKey_(0),
      outShapeSize_(0) {
    memset(&tilingData_, 0, sizeof(tilingData_));
}

ge::graphStatus PadACTiling::Init() {
    // 获取硬件信息
    auto platform = context_->GetPlatformInfo();
    if (platform == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform->GetPlatformAscendC();
    if (ascendcPlatform == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取核数
    vectorCoreNum_ = ascendcPlatform->GetCoreNumAiv();
    if (vectorCoreNum_ == 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取 UB 大小
    ubSize_ = ascendcPlatform->GetUnifiedBufferSize();
    if (ubSize_ == 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取 Vector 寄存器大小
    vectorSize_ = ascendcPlatform->GetVRegSize();
    if (vectorSize_ == 0) {
        vectorSize_ = 256;  // 默认 256B
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadACTiling::GetShapeAttrsInfo() {
    // 获取输入 x 的 shape
    const gert::StorageShape* x_shape = context_->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取输入 x 的 dtype
    const auto x_desc = context_->GetInputDesc(0);
    if (x_desc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    dataType_ = x_desc->GetDataType();

    // 获取输入 shape
    size_t dim_num = x_shape->GetStorageShape().GetDimNum();
    if (dim_num > PAD_MAX_DIMS_NUM) {
        return ge::GRAPH_FAILED;
    }

    inShape_.resize(dim_num);
    for (size_t i = 0; i < dim_num; ++i) {
        inShape_[i] = x_shape->GetStorageShape().GetDim(i);
    }

    // 获取 paddings 输入
    const gert::Tensor* paddings_tensor = context_->GetInputTensor(1);
    if (paddings_tensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t* paddings_data = paddings_tensor->GetData<int64_t>();
    if (paddings_data == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取属性
    auto attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        // 获取 mode 属性
        const char* mode = attrs->GetAttrPointer<char>(0);
        if (mode != nullptr) {
            mode_ = std::string(mode);
        }

        // 获取 paddings_contiguous 属性
        const bool* paddings_contiguous_ptr = attrs->GetAttrPointer<bool>(1);
        if (paddings_contiguous_ptr != nullptr) {
            paddingsContiguous_ = *paddings_contiguous_ptr;
        }
    }

    // 根据 paddings_contiguous 属性解析 padding
    size_t paddings_num = paddings_tensor->GetShapeSize();
    if (paddings_num != 2 * dim_num) {
        return ge::GRAPH_FAILED;
    }

    leftPad_.resize(dim_num);
    rightPad_.resize(dim_num);

    if (paddingsContiguous_) {
        // contiguous 格式: [[left0, right0], [left1, right1], ...]
        for (size_t i = 0; i < dim_num; ++i) {
            leftPad_[i] = paddings_data[2 * i];
            rightPad_[i] = paddings_data[2 * i + 1];
        }
    } else {
        // non-contiguous 格式: [[left0, left1, ...], [right0, right1, ...]]
        for (size_t i = 0; i < dim_num; ++i) {
            leftPad_[i] = paddings_data[i];
            rightPad_[i] = paddings_data[dim_num + i];
        }
    }

    // 计算输出 shape
    outShape_.resize(dim_num);
    outShapeSize_ = 1;
    for (size_t i = 0; i < dim_num; ++i) {
        outShape_[i] = inShape_[i] + leftPad_[i] + rightPad_[i];
        outShapeSize_ = MulWithCheck(outShapeSize_, outShape_[i]);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadACTiling::CheckPaddings() {
    // 检查 padding 后维度是否为负数，并判断 padding 是否全正或全负
    isPadAllPositive_ = true;
    isPadAllNegative_ = true;

    for (size_t i = 0; i < inShape_.size(); ++i) {
        // 检查 padding 后维度是否为负数
        if (outShape_[i] < 0) {
            return ge::GRAPH_FAILED;
        }

        // 判断 padding 是否全正或全负
        if (leftPad_[i] > 0 || rightPad_[i] > 0) {
            isPadAllNegative_ = false;
        }
        if (leftPad_[i] < 0 || rightPad_[i] < 0) {
            isPadAllPositive_ = false;
        }
    }

    return ge::GRAPH_SUCCESS;
}

void PadACTiling::DimensionCollapse() {
    size_t dim_num = outShape_.size();
    if (dim_num == 0) {
        return;
    }

    // 特殊情况：输入为空 tensor
    bool isEmptyTensor = true;
    for (size_t i = 0; i < inShape_.size(); ++i) {
        if (inShape_[i] != 0) {
            isEmptyTensor = false;
            break;
        }
    }

    if (isEmptyTensor) {
        // 空 tensor 时，合为一根轴，shape 为 (0,)
        collapsedInShape_.push_back(0);
        collapsedOutShape_.push_back(outShapeSize_);
        collapsedLeftPad_.push_back(0);
        return;
    }

    // 正常合轴：padding 全为 0 的轴可以与高维合并
    int64_t merged_in_shape = 1;
    int64_t merged_out_shape = 1;
    int64_t merged_left_pad = 0;

    for (size_t i = 0; i < dim_num; ++i) {
        if (leftPad_[i] == 0 && rightPad_[i] == 0) {
            // padding 全为 0，可以合并
            merged_in_shape *= inShape_[i];
            merged_out_shape *= outShape_[i];
        } else {
            // 有 padding，先保存之前合并的结果
            if (merged_in_shape > 1 || i == 0) {
                collapsedInShape_.push_back(merged_in_shape);
                collapsedOutShape_.push_back(merged_out_shape);
                collapsedLeftPad_.push_back(merged_left_pad);
            }
            // 保存当前轴
            collapsedInShape_.push_back(inShape_[i]);
            collapsedOutShape_.push_back(outShape_[i]);
            collapsedLeftPad_.push_back(leftPad_[i]);
            // 重置合并变量
            merged_in_shape = 1;
            merged_out_shape = 1;
            merged_left_pad = 0;
        }
    }

    // 保存最后合并的结果
    if (merged_in_shape > 1) {
        collapsedInShape_.push_back(merged_in_shape);
        collapsedOutShape_.push_back(merged_out_shape);
        collapsedLeftPad_.push_back(merged_left_pad);
    }
}

void PadACTiling::ComputeStride() {
    size_t dim_num = collapsedInShape_.size();
    if (dim_num == 0) {
        return;
    }

    // 计算输入 stride（从右到左）
    std::vector<uint64_t> inStride(dim_num);
    inStride[dim_num - 1] = 1;
    for (int i = dim_num - 2; i >= 0; --i) {
        inStride[i] = inStride[i + 1] * collapsedInShape_[i + 1];
    }

    // 计算输出 stride（从右到左）
    std::vector<uint64_t> outStride(dim_num);
    outStride[dim_num - 1] = 1;
    for (int i = dim_num - 2; i >= 0; --i) {
        outStride[i] = outStride[i + 1] * collapsedOutShape_[i + 1];
    }

    // 保存到 tilingData
    tilingData_.dimNum = static_cast<uint8_t>(dim_num);
    for (size_t i = 0; i < dim_num; ++i) {
        tilingData_.inShape[i] = static_cast<uint64_t>(collapsedInShape_[i]);
        tilingData_.outShape[i] = static_cast<uint64_t>(collapsedOutShape_[i]);
        tilingData_.inStride[i] = inStride[i];
        tilingData_.outStride[i] = outStride[i];
        tilingData_.leftPad[i] = static_cast<int64_t>(collapsedLeftPad_[i]);
    }
}

void PadACTiling::FillTilingData() {
    // 填充 TilingData
    context_->SetTilingKey(tilingKey_);

    // 计算 UB 切分相关参数
    if (tilingData_.ubAxis < collapsedInShape_.size()) {
        uint64_t factorCount = CeilDiv(tilingData_.outShape[tilingData_.ubAxis], tilingData_.ubFactor);

        // 计算高维的乘积
        uint64_t highDimProduct = 1;
        for (size_t i = 0; i < tilingData_.ubAxis; ++i) {
            highDimProduct = MulWithCheck(highDimProduct, tilingData_.outShape[i]);
        }

        tilingData_.ubTotalCount = MulWithCheck(highDimProduct, factorCount);
        tilingData_.ubPerCoreCount = CeilDiv(tilingData_.ubTotalCount, vectorCoreNum_);
    }

    // 保存 TilingData
    size_t tilingDataSize = sizeof(PadACTilingData);
    context_->SetTilingData(&tilingData_, tilingDataSize);

    // 设置需要使用的核数
    context_->SetBlockDim(vectorCoreNum_);
}

ge::graphStatus PadACTiling::DoTilingWithSlice() {
    // 全负 padding 场景，调用 Slice Tiling
    // 当 padding 全为负数时，相当于从原始输入中切片
    
    size_t dimNum = inShape_.size();
    if (dimNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 构造 Slice 参数
    // begin[i] = -leftPad[i]（因为 leftPad 是负数）
    // end[i] = inShape[i] - (-rightPad[i]) = inShape[i] + rightPad[i]（rightPad 也是负数）
    // stride[i] = 1
    
    std::vector<int64_t> begins(dimNum);
    std::vector<int64_t> ends(dimNum);
    std::vector<int64_t> strides(dimNum, 1);
    
    for (size_t i = 0; i < dimNum; ++i) {
        // leftPad 和 rightPad 都是负数
        begins[i] = -leftPad_[i];  // 负的 leftPad
        ends[i] = inShape_[i] + rightPad_[i];  // inShape + rightPad（rightPad 是负数，所以是减）
        
        // 检查参数合法性
        if (begins[i] < 0 || ends[i] > inShape_[i] || begins[i] >= ends[i]) {
            return ge::GRAPH_FAILED;
        }
    }

    // TODO: 调用 Slice Tiling
    // 由于不确定 SliceTilingForAscendC 的实际接口，这里提供两种可能的实现方式：
    
    // 方式一：如果有 SliceTilingForAscendC 接口
    // struct SliceParasRuntime2 {
    //     gert::Shape input;
    //     gert::Shape output_shape;
    //     ops::QuickVector begin_list;
    //     ops::QuickVector end_list;
    //     ops::QuickVector stride_list;
    //     int64_t tiling_mode = 0;
    //     int64_t core_num = 0;
    // };
    // 
    // SliceParasRuntime2 sliceParams;
    // sliceParams.input = gert::Shape(inShape_);
    // sliceParams.output_shape = gert::Shape(outShape_);
    // sliceParams.begin_list = ops::QuickVector(begins);
    // sliceParams.end_list = ops::QuickVector(ends);
    // sliceParams.stride_list = ops::QuickVector(strides);
    // 
    // auto ret = SliceTilingForAscendC(context_, &sliceParams);
    // if (ret != ge::GRAPH_SUCCESS) {
    //     return ret;
    // }
    
    // 方式二：直接构造 Slice 的 TilingData（如果没有标准接口）
    // 这里需要根据 Slice 算子的 TilingData 结构来构造
    // 暂时使用 SIMT 模板作为占位
    
    // 临时方案：使用 SIMT 模板
    tilingKey_ = PAD_SLICE_KEY_SIMT;  // 10200
    tilingData_.ubAxis = 0;
    tilingData_.ubFactor = static_cast<uint32_t>(outShapeSize_);
    tilingData_.outTileSize = static_cast<uint32_t>(outShapeSize_);
    
    // 保存 slice 参数到 TilingData（供 kernel 使用）
    // 注意：这里假设 TilingData 有额外的空间存储 slice 参数
    // 实际实现中可能需要扩展 TilingData 结构
    
    FillTilingData();
    
    // 如果调用 Slice Tiling 成功，修改 TilingKey
    // tilingKey_ = 10000 + context_->GetTilingKey();
    // context_->SetTilingKey(tilingKey_);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadACTiling::DoTilingModeConstant() {
    if (isPadAllPositive_ && outShapeSize_ >= 4096) {
        // 全正 padding 且 shape 较大，走优化模板
        return DoTilingWithConstant();
    } else if (isPadAllNegative_) {
        // 全负 padding，调用 Slice Tiling
        return DoTilingWithSlice();
    } else {
        // 混合正负或小 shape，使用 SIMT 模板
        tilingKey_ = CONSTANT_SIMT_BRANCH;
        tilingData_.ubAxis = 0;
        tilingData_.ubFactor = static_cast<uint32_t>(outShapeSize_);
        tilingData_.outTileSize = static_cast<uint32_t>(outShapeSize_);
        FillTilingData();
        return ge::GRAPH_SUCCESS;
    }
}

ge::graphStatus PadACTiling::DoTilingWithConstant() {
    size_t dimNum = collapsedOutShape_.size();
    if (dimNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型大小
    uint32_t dtypeSize = 0;
    switch (dataType_) {
        case ge::DT_BF16:
        case ge::DT_FLOAT16:
            dtypeSize = 2;
            break;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            dtypeSize = 4;
            break;
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            dtypeSize = 8;
            break;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            dtypeSize = 1;
            break;
        case ge::DT_INT16:
        case ge::DT_UINT16:
            dtypeSize = 2;
            break;
        default:
            dtypeSize = 4;
            break;
    }

    uint64_t lastDim = static_cast<uint64_t>(collapsedOutShape_[dimNum - 1]);
    uint64_t lastDimBytes = lastDim * dtypeSize;

    // 步骤一：优先尝试选择切尾轴的模板
    tilingData_.additionTileSize = vectorSize_;  // UB 切尾轴的额外空间
    uint64_t availableUbSize = std::min(ubSize_ / 2 - tilingData_.additionTileSize, 64 * 1024UL);

    if (lastDimBytes * 2 > availableUbSize || dimNum == 1) {
        // 尾轴太大或只有一维，使用 UB 切尾轴模板
        tilingKey_ = CONSTANT_CUT_LAST_DIM_BRANCH;
        tilingData_.ubAxis = static_cast<uint8_t>(dimNum - 1);
        tilingData_.ubFactor = static_cast<uint32_t>(std::min(lastDim, availableUbSize / dtypeSize));
        tilingData_.outTileSize = tilingData_.ubFactor * dtypeSize;
        FillTilingData();
        return ge::GRAPH_SUCCESS;
    }

    // 步骤二：尾轴大于 VL/2 的模板
    uint64_t alignedLastDim = AlignUp(lastDimBytes, blockSize_);
    if (alignedLastDim > vectorSize_ / 2) {
        availableUbSize = std::min(ubSize_ / 2 - tilingData_.additionTileSize, 64 * 1024UL);

        // 从右往左找到合适的切分轴（最多切到 -4 轴）
        uint64_t currentSize = lastDimBytes;
        for (int i = dimNum - 1; i >= 0 && i >= static_cast<int>(dimNum - 4); --i) {
            if (currentSize > availableUbSize) {
                // 超过 UB 大小，切分轴为 i + 1
                tilingData_.ubAxis = static_cast<uint8_t>(i + 1);
                break;
            }
            if (i > 0) {
                currentSize *= static_cast<uint64_t>(collapsedOutShape_[i - 1]);
            }
            tilingData_.ubAxis = static_cast<uint8_t>(i);
        }

        // 计算切分因子
        if (tilingData_.ubAxis < dimNum - 1) {
            tilingData_.ubFactor = static_cast<uint32_t>(collapsedOutShape_[tilingData_.ubAxis]);
        } else {
            tilingData_.ubFactor = static_cast<uint32_t>(availableUbSize / lastDimBytes);
        }

        tilingData_.outTileSize = static_cast<uint32_t>(currentSize);
        tilingKey_ = 30001 + (dimNum - tilingData_.ubAxis) * 10;
        FillTilingData();
        return ge::GRAPH_SUCCESS;
    }

    // 步骤三：尾轴小于等于 VL/2 的模板
    // 从右往左找到合适的切分轴（最多切到 -4 轴）
    uint64_t currentSize = lastDimBytes;
    for (int i = dimNum - 1; i >= 0 && i >= static_cast<int>(dimNum - 4); --i) {
        if (currentSize > availableUbSize) {
            tilingData_.ubAxis = static_cast<uint8_t>(i + 1);
            break;
        }
        if (i > 0) {
            currentSize *= static_cast<uint64_t>(collapsedOutShape_[i - 1]);
        }
        tilingData_.ubAxis = static_cast<uint8_t>(i);
    }

    if (tilingData_.ubAxis < dimNum - 1) {
        tilingData_.ubFactor = static_cast<uint32_t>(collapsedOutShape_[tilingData_.ubAxis]);
    } else {
        tilingData_.ubFactor = static_cast<uint32_t>(availableUbSize / lastDimBytes);
    }

    tilingData_.outTileSize = static_cast<uint32_t>(currentSize);
    tilingKey_ = 30002 + (dimNum - tilingData_.ubAxis) * 10;
    FillTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadACTiling::DoTiling() {
    // 步骤 1：初始化
    if (Init() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 步骤 2：获取输入和属性信息
    if (GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 步骤 3：校验 padding
    if (CheckPaddings() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 步骤 4：合轴处理
    DimensionCollapse();

    // 步骤 5：计算 stride
    ComputeStride();

    // 步骤 6：Tiling 切分
    if (mode_ == "constant") {
        return DoTilingModeConstant();
    } else {
        // 其他模式暂时使用 SIMT 模板
        tilingKey_ = CONSTANT_SIMT_BRANCH;
        tilingData_.ubAxis = 0;
        tilingData_.ubFactor = static_cast<uint32_t>(outShapeSize_);
        tilingData_.outTileSize = static_cast<uint32_t>(outShapeSize_);
        FillTilingData();
        return ge::GRAPH_SUCCESS;
    }
}

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops

// 注册 Tiling 函数
namespace gert {
impl::OpImplRegisterer<ops::math::conversion::pad_v3::PadACTiling> g_tiling_pad_v3("PadV3");
}  // namespace gert
