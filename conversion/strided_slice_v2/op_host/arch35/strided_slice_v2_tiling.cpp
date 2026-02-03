/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file strided_slice_v2_tiling.cc
 * \brief
 */
#include "strided_slice_v2_tiling.h"
#include "../../../../tests/ut/op_api/stub/opdev/platform.h"

namespace {
const std::string OP_NAME = "StridedSliceV2";
const int INDEX_X = 0;
const int INDEX_BEGIN = 1;
const int INDEX_END = 2;
const int INDEX_AXES = 3;
const int INDEX_STRIDES = 4;
const int INDEX_Y = 0;
static const size_t IDX_MASK_BEGIN = 0;
static const size_t IDX_MASK_END = 1;
static const size_t IDX_MASK_ELLIPSIS = 2;
static const size_t IDX_MASK_NEW_AXIS = 3;
static const size_t IDX_MASK_SHRINK_AXIS = 4;
}  // namespace

namespace optiling {
static void ConstructSliceShape(const gert::StorageShape *storage, gert::Shape &param)
{
    const gert::Shape &shape = ops::EnsureNotScalar(storage->GetStorageShape());
    int32_t dimNum = static_cast<int32_t>(shape.GetDimNum());
    param.SetDimNum(dimNum);
    for (int32_t i = 0; i < dimNum; i++) {
        param[i] = shape.GetDim(i);
    }
}

static bool CheckStride(ops::QuickVector &stride, const gert::TilingContext *context)
{
    auto compileInfo = reinterpret_cast<const StridedSliceV2CompileInfo *>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    for (size_t i = 0; i < stride.GetDimNum(); i++) {
        if (stride[i] == 0) {
            OP_LOGE(OP_NAME, "stride is %ld, it must be non-zero.", stride[i]);
            return false;
        }
    }
    return true;
}

static void MakeSameDims(SliceParametersRuntime2 *parametersPtr)
{
    auto &parameters = *parametersPtr;
    bool sameSize = parameters.inputShape.GetDimNum() == parameters.beginList.GetDimNum() &&
        parameters.inputShape.GetDimNum() == parameters.endList.GetDimNum() &&
        parameters.inputShape.GetDimNum() == parameters.strideList.GetDimNum();
    if (!sameSize) {
        return;
    }

    parameters.outputShape.SetDimNum(0);
    for (size_t i = 0; i < parameters.inputShape.GetDimNum(); i++) {
        auto interval = parameters.endList[i] - parameters.beginList[i];
        auto strideI = parameters.strideList[i];
        if (strideI == 0) {
            strideI = 1;
        }
        int64_t outputSize = interval / strideI + (interval % strideI != 0 ? 1 : 0);
        parameters.outputShape.AppendDim(outputSize);
    }
}

template <typename T>
static void PositiveAxisImpl(int32_t inputDims, const gert::Tensor* axesTensor, std::vector<int64_t>& newAxes) {
    int32_t axesSize = static_cast<int32_t>(axesTensor->GetShapeSize());
    const T* data = axesTensor->GetData<T>();
    if (data == nullptr) {
        OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
        return;
    }
    for (int32_t i = 0; i < axesSize; i++) {
        int32_t value = static_cast<int32_t>(data[i]);
        if (value >= 0 && value < inputDims) {
        newAxes.push_back(value);
        } else if (value < 0 && value >= -inputDims) {
        newAxes.push_back(value + inputDims);
        }
    }
    return;
}

static std::vector<int64_t> ConstructValidAxis(const gert::Tensor* axesTensor, int32_t inputDims) {
    std::vector<int64_t> newAxes;
    if (!axesTensor || axesTensor->GetShapeSize() == 0) {
        newAxes.resize(inputDims);
        std::iota(newAxes.begin(), newAxes.end(), 0);
        return newAxes;
    }
    if (axesTensor->GetDataType() == ge::DT_INT32) {
        PositiveAxisImpl<int32_t>(inputDims, axesTensor, newAxes);
    } else {
        PositiveAxisImpl<int64_t>(inputDims, axesTensor, newAxes);
    }
    return newAxes;
}

static int64_t GetConstIndexValue(const gert::Tensor* tensor, int32_t idx) {
    // idx must be valid
    int64_t value = 0;
    if (tensor->GetDataType() == ge::DT_INT32) {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = static_cast<int64_t>(data[idx]);
    } else {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = data[idx];
    }
    OP_LOGD(OP_NAME.c_str(), "const tensor[%d] is %ld.", idx, value);
    return value;
}

static int64_t GetConstIndexValue(const gert::Tensor* tensor, int32_t idx, int64_t inputSize) {
    // idx must be valid
    int64_t value = 0;
    if (tensor->GetDataType() == ge::DT_INT32) {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = static_cast<int64_t>(data[idx]);
    } else {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = data[idx];
    }

    OP_LOGD(OP_NAME.c_str(), "const tensor[%d] is %ld.", idx, value);
    return value;
}

static void ConstructStrideList(const gert::Tensor* strideTensor, int32_t dimNum, const std::vector<int64_t>& axes,
                                ops::QuickVector& list_strides)
{
    for (int32_t i = 0; i < dimNum; i++) {
        list_strides.AppendDim(1);
    }
    if (!strideTensor) {
        OP_LOGD(OP_NAME.c_str(), "Stride tensor is null. Set stride as 1.");
        return;
    }

    // update list_strides with const value of strideTensor
    const int32_t strideSize = static_cast<int32_t>(strideTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0; i < axesSize && i < strideSize; i++) {
        int64_t axesValue = axes[i];
        list_strides.SetDim(axesValue, GetConstIndexValue(strideTensor, i));
    }
    return;
}

static void ConstructBeginList(const gert::Tensor* beginTensor, const gert::Shape& xShape,
                               const std::vector<int64_t>& axes, ops::QuickVector& beginList) {
    // init beginList with 0
    const int32_t dimNum = static_cast<int32_t>(xShape.GetDimNum());
    for (int32_t i = 0; i < dimNum; i++) {
        beginList.AppendDim(0);
    }

    // update beginList with const value of beginTensor
    const int32_t beginsSize = static_cast<int32_t>(beginTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0; i < axesSize && i < beginsSize; i++) {
        int64_t axesValue = axes[i];
        beginList.SetDim(axesValue, GetConstIndexValue(beginTensor, i, xShape.GetDim(axesValue)));
    }
    return;
}

static void ConstructEndList(const gert::Tensor* endTensor, const gert::Shape& xShape,
                             const std::vector<int64_t>& axes, ops::QuickVector& endList) {
    // init endList with input_shape
    const int32_t dimNum = static_cast<int32_t>(xShape.GetDimNum());
    for (int32_t i = 0; i < dimNum; i++) {
        endList.AppendDim(xShape.GetDim(i));
    }

    // update endList with const value of endTensor
    const int32_t endSize = static_cast<int32_t>(endTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0;  i < axesSize && i < endSize; i++) {
        int64_t axesValue = axes[i];
        endList.SetDim(axesValue, GetConstIndexValue(endTensor, i, xShape.GetDim(axesValue)));
    }
    return;
}

static ge::graphStatus ConstructSliceParam(const gert::TilingContext *context, SliceParametersRuntime2 &sliceParam)
{
    // construct slice_param.input, slice_param.output_shape
    const gert::StorageShape *xStorage = context->GetInputShape(INDEX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    const gert::StorageShape *yStorage = context->GetOutputShape(INDEX_Y);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yStorage);
    ConstructSliceShape(xStorage, sliceParam.inputShape);
    ConstructSliceShape(yStorage, sliceParam.outputShape);

    // construct slice_param.begin_list, slice_param.end_list, slice_param.stride_list
    int32_t inputDimNum = static_cast<int32_t>(sliceParam.inputShape.GetDimNum());
    std::vector<int64_t> axes = ConstructValidAxis(context->GetOptionalInputTensor(INDEX_AXES), inputDimNum);
    const gert::Tensor *tensorBegin = context->GetInputTensor(INDEX_BEGIN);
    OPS_CHECK_NULL_WITH_CONTEXT(context, tensorBegin);
    ConstructBeginList(tensorBegin, sliceParam.inputShape, axes, sliceParam.beginList);

    const gert::Tensor *tensorEnd = context->GetInputTensor(INDEX_END);
    OPS_CHECK_NULL_WITH_CONTEXT(context, tensorEnd);
    ConstructEndList(tensorEnd, sliceParam.inputShape, axes, sliceParam.endList);

    const gert::Tensor *tensorStrides = context->GetOptionalInputTensor(INDEX_STRIDES);
    ConstructStrideList(tensorStrides, inputDimNum, axes, sliceParam.strideList);

    // check slice_param.stride_list valid, only support value==1
    if (!CheckStride(sliceParam.strideList, context)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static void ReconstructSliceParamByInferShape(ops::StridedSliceParams &inputParams, gert::Shape &shapeOutput,
    SliceParametersRuntime2 &sliceParam)
{
    sliceParam.beginList = inputParams.begin;
    sliceParam.endList = inputParams.end;
    sliceParam.strideList = inputParams.strides;
    sliceParam.inputShape.SetDimNum(0);
    for (size_t i = 0; i < inputParams.input_shape.GetDimNum(); i++) {
        sliceParam.inputShape.AppendDim(inputParams.input_shape.GetDim(i));
    }
    for (size_t i = 0; i < shapeOutput.GetDimNum(); i++) {
        sliceParam.outputShape.AppendDim(shapeOutput.GetDim(i));
    }
}

static void MakePerformanceParamsNeg(SliceParametersRuntime2 &param)
{
    OP_LOGI("", "before handle negative perf slice params: %s", param.to_string().c_str());
    SliceParametersRuntime2 perfParams;
    size_t perfSize = 0;
    for (size_t i = 0; i < param.inputShape.GetDimNum(); i++) {
        const auto inputShapeI = param.inputShape[i];
        const auto outputShapeI = param.outputShape[i];
        const auto beginI = param.beginList[i];
        const auto endI = param.endList[i];
        const auto stride_i = endI > beginI ? std::min(param.strideList[i], endI - beginI) :
                                              std::max(param.strideList[i], endI - beginI);
        if (inputShapeI == 1 && outputShapeI == 1 && i != 0) {
            continue;
        }
        // Continuous stride=1 axis fused already. Continuous stride=-1 can fuse too.
        if (i == 0 || inputShapeI != outputShapeI || stride_i != -1 || perfParams.strideList[perfSize - 1] != -1) {
            perfParams.inputShape.AppendDim(inputShapeI);
            perfParams.outputShape.AppendDim(outputShapeI);
            perfParams.beginList.AppendDim(beginI);
            perfParams.endList.AppendDim(endI);
            perfParams.strideList.AppendDim(stride_i);
            perfSize++;
            continue;
        }

        const auto perfIndex = perfSize - 1;
        perfParams.inputShape[perfIndex] *= inputShapeI;
        perfParams.outputShape[perfIndex] *= outputShapeI;
        perfParams.beginList[perfIndex] = perfParams.beginList[perfIndex] * inputShapeI + inputShapeI - 1;
        perfParams.endList[perfIndex] = perfParams.endList[perfIndex] * inputShapeI + inputShapeI - 1;
        perfParams.strideList[perfIndex] = -1;
    }

    param = perfParams;

    for (size_t i = 0; i < param.inputShape.GetDimNum(); i++) {
        if (param.outputShape[i] == 1 && param.strideList[i] < 0) {
            param.strideList[i] = 1;
            param.endList[i] = param.beginList[i] + 1;
        }
    }
}

static void MakePerformanceParams(SliceParametersRuntime2 &param, bool isAdjustLastStride)
{
    if (param.outputShape.GetDimNum() == 0) {
        return;
    }

    bool hasNegStride = false;
    for (size_t i = 0; i < param.inputShape.GetDimNum(); i++) {
        if (param.strideList[i] < 0) {
            hasNegStride = true;
            break;
        }
    }

    // Adjust params while input[-1] can be divided by stride[-1]
    if (isAdjustLastStride && !hasNegStride) {
        size_t th = param.inputShape.GetDimNum();
        const auto inputLastDim = param.inputShape[th - 1];
        const auto beginLastDim = param.beginList[th - 1];
        const auto strideLastDim = param.strideList[th - 1];
        const auto outputLastDim = param.outputShape[th - 1];
        if (strideLastDim > 1 && inputLastDim % strideLastDim == 0 && beginLastDim / strideLastDim == 0 &&
            outputLastDim == inputLastDim / strideLastDim) {  
            param.inputShape[th - 1] = inputLastDim / strideLastDim;
            param.inputShape.AppendDim(strideLastDim);

            param.beginList[th - 1] = beginLastDim / strideLastDim;
            param.beginList.AppendDim(beginLastDim % strideLastDim);

            param.strideList[th - 1] = 1;
            param.strideList.AppendDim(1);

            param.outputShape.AppendDim(1);

            param.endList[th - 1] = param.beginList[th - 1] + outputLastDim;
            param.endList.AppendDim(param.beginList[th] + 1);
        }
    }

    SliceParametersRuntime2 perfParams;
    size_t perfSize = 0;
    for (size_t i = 0; i < param.inputShape.GetDimNum(); i++) {
        const auto inputShapeI = param.inputShape[i];
        const auto outputShapeI = param.outputShape[i];
        const auto beginI = param.beginList[i];
        const auto endI = param.endList[i];
        const auto stride_i = endI > beginI ? std::min(param.strideList[i], endI - beginI) : param.strideList[i];
        if (i == 0 || inputShapeI != outputShapeI || stride_i != 1 || perfParams.strideList[perfSize - 1] != 1) {
            perfParams.inputShape.AppendDim(inputShapeI);
            perfParams.outputShape.AppendDim(outputShapeI);
            perfParams.beginList.AppendDim(beginI);
            perfParams.endList.AppendDim(endI);
            perfParams.strideList.AppendDim(stride_i);
            perfSize++;
            continue;
        }

        const auto perfIndex = perfSize - 1;
        perfParams.inputShape[perfIndex] *= inputShapeI;
        perfParams.outputShape[perfIndex] *= outputShapeI;
        perfParams.beginList[perfIndex] *= inputShapeI;
        perfParams.endList[perfIndex] *= inputShapeI;
        perfParams.strideList[perfIndex] = 1;
    }

    param = perfParams;

    if (hasNegStride) {
        MakePerformanceParamsNeg(param);
    }
}

ge::graphStatus StrideSliceV2TilingForAscendC(gert::TilingContext* context, int64_t coreNum, int64_t ubSize,
                                              int64_t cachelineSize, SliceParametersRuntime2& sliceParam,
                                              const ge::DataType& dtype)
{
    StrideSliceTiling tilingObject(context);
    if (tilingObject.Init(coreNum, ubSize, cachelineSize, sliceParam, dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return tilingObject.RunStrideSliceTiling();
}

ge::graphStatus Tiling4StridedSliceV2(gert::TilingContext *context)
{
    SliceParametersRuntime2 sliceParam;
    if (ConstructSliceParam(context, sliceParam) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // get mask attr
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t *maskBegin = attrs->GetAttrPointer<int64_t>(IDX_MASK_BEGIN);
    OPS_CHECK_NULL_WITH_CONTEXT(context, maskBegin);
    const int64_t *maskEnd = attrs->GetAttrPointer<int64_t>(IDX_MASK_END);
    OPS_CHECK_NULL_WITH_CONTEXT(context, maskEnd);
    const int64_t *maskEllipsis = attrs->GetAttrPointer<int64_t>(IDX_MASK_ELLIPSIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, maskEllipsis);
    const int64_t *maskNewAxis = attrs->GetAttrPointer<int64_t>(IDX_MASK_NEW_AXIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, maskNewAxis);
    const int64_t *maskShrinkAxis = attrs->GetAttrPointer<int64_t>(IDX_MASK_SHRINK_AXIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, maskShrinkAxis);

    // infer shape
    const gert::StorageShape *xStorage = context->GetInputShape(INDEX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    const gert::Shape &shapeInput = ops::EnsureNotScalar(xStorage->GetStorageShape());
    ops::StridedSliceParams inputParams = {
        shapeInput,
        sliceParam.beginList,
        sliceParam.endList,
        sliceParam.strideList,
        static_cast<uint64_t>(*maskBegin),
        static_cast<uint64_t>(*maskEnd),
        static_cast<uint64_t>(*maskEllipsis),
        static_cast<uint64_t>(*maskNewAxis),
        static_cast<uint64_t>(*maskShrinkAxis),
        true, true, true,
    };
    gert::Shape shapeOutput;
    if (!ops::InferShape(inputParams, &shapeOutput)) {
        OP_LOGE(OP_NAME, "InferShape fail.");
        return ge::GRAPH_FAILED;
    }

    // reconstruct slice_param by infer shape
    ReconstructSliceParamByInferShape(inputParams, shapeOutput, sliceParam);

    // align slice param dims.
    MakeSameDims(&sliceParam);
    OP_LOGI(context->GetNodeName(), "align slice params: %s", sliceParam.to_string().c_str());
    // optimize formance slice param
    MakePerformanceParams(sliceParam, true);
    OP_LOGI(context->GetNodeName(), "perf slice params: %s", sliceParam.to_string().c_str());

    // infer tiling mode
    auto compileInfo = reinterpret_cast<const StridedSliceV2CompileInfo *>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD(context->GetNodeName(), "compile info: %s.", compileInfo->to_string().c_str());
    auto xDesc = context->GetInputDesc(INDEX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    return StrideSliceV2TilingForAscendC(context, compileInfo->coreNum, compileInfo->ubSize,
                                         compileInfo->cacheLineSize, sliceParam, xDesc->GetDataType());
}

ge::graphStatus TilingPrepare4StridedSliceV2(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start prase StridedSliceV2Tiling.");
    auto ci = GetCompileInfoPtr<StridedSliceV2CompileInfo>(context);
    OPS_CHECK_NULL_WITH_CONTEXT(context, ci);
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ci->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK((ci->coreNum <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Failed to core num."),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ci->ubSize = static_cast<int64_t>(ubSize);
    OP_TILING_CHECK((ci->ubSize <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Failed to get ub size."),
                    return ge::GRAPH_FAILED);

    ci->cacheLineSize = platform::GetCacheLineSize(context);
    OP_TILING_CHECK((ci->cacheLineSize == 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Failed to get cacheLineSize."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(StridedSliceV2)
    .Tiling(Tiling4StridedSliceV2)
    .TilingParse<StridedSliceV2CompileInfo>(TilingPrepare4StridedSliceV2);
} // namespace optiling