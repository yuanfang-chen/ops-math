/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <set>
#include <utility>
#include "op_host/util/math_util.h"

namespace optiling {
class DualSideTiling {
private:
    // tiling context
    gert::TilingContext* context_;

    // 输入
    const uint32_t ubBlockElements_; // UB block 对应元素个数
    const uint64_t* axisSizeList_; // 每根轴大小
    const size_t* outAxisPerm_;    // 输出轴的排列
    const size_t rank_;            // 轴的数量
    uint32_t maxBufElements_;      // 单侧最大缓存元素个数

    // 中间变量
    int startIdx_{0};                  // 起始轴
    uint32_t commAxisProd_{1};         // 公共轴的积
    uint64_t maxInnerAxisProd_{0};     // 每一侧内轴积最大值
    std::set<size_t> inAxisSet_{};     // 输入轴集合
    std::set<size_t> outAxisSet_{};    // 输出轴集合
    std::set<size_t> commAxisSet_{};   // 公共轴集合
    std::set<size_t> kernelAxisSet_{}; // 所有核间轴集合
    bool isCommAxisUpdated_{false};    // 公共轴是否有更新
public:
    // 输出
    size_t inAxis{0};       // 输入切分轴
    size_t outAxis{0};      // 输出切分轴（按输入索引）
    uint32_t inFactor{1};   // 输入切分轴维度数量
    uint32_t outFactor{1};  // 输出切分轴维度数量
    uint64_t totalCount{1}; // 块数
public:
    DualSideTiling(
        gert::TilingContext* context, const uint32_t ubBlockElements, const uint64_t* axisSizeList,
        const size_t* outAxisPerm, const size_t rank)
        : context_(context),
          ubBlockElements_(ubBlockElements),
          axisSizeList_(axisSizeList),
          outAxisPerm_(outAxisPerm),
          rank_(rank) {};
    ~DualSideTiling() {};

    void DoTiling(uint32_t maxBufElements);

private:
    // block 对齐
    template <typename T>
    inline T CeilAlignBlockElement(T elementCount);
    template <typename T>
    inline T FloorAlignBlockElement(T elementCount);

    // 初始化
    void Init();
    // 新增公共轴
    inline void AddCommonAxis(size_t axis);
    // 计算应该切哪根轴
    template <typename IdxAxisMapFunc>
    inline size_t ComputeCutAxis(
        IdxAxisMapFunc idxAxisMap, int16_t& currIdx, uint64_t& uncommInnerProd, std::set<size_t>& currAxisSet,
        std::set<size_t>& otherAxisSet);
    // 计算切分轴上的维度数量
    inline uint32_t ComputeAxisFactor(size_t axis, uint64_t uncommInnerProd);
    // 切轴
    void CutAxis();
    // 计算总块数
    void ComputeTotalCount();

    // 全载
    bool TryFullLoad();
    // 非全载
    void DoNonFullLoad();
};

template <typename T>
inline T DualSideTiling::CeilAlignBlockElement(T elementCount)
{
    return Ops::Base::CeilAlign(elementCount, static_cast<T>(ubBlockElements_));
}

template <typename T>
inline T DualSideTiling::FloorAlignBlockElement(T elementCount)
{
    return Ops::Base::FloorAlign(elementCount, static_cast<T>(ubBlockElements_));
}

void DualSideTiling::Init()
{
    startIdx_ = rank_ - 1;
    // 核间轴初始为 0 ~ -2 轴，必不包含 -1 轴
    for (size_t i = 0; i < rank_ - 1; ++i) {
        kernelAxisSet_.emplace_hint(kernelAxisSet_.end(), i);
    }
    // 本模板尾轴小，如果存在公共尾轴则从-2轴开始切
    if (static_cast<size_t>(startIdx_) == outAxisPerm_[startIdx_]) {
        AddCommonAxis(startIdx_--);
    } else {
        maxInnerAxisProd_ = FloorAlignBlockElement(static_cast<uint64_t>(std::sqrt(maxBufElements_)));
    }
}

bool DualSideTiling::TryFullLoad()
{
    uint64_t allElements = 1;
    for (size_t i = 0; i < rank_; ++i) {
        allElements *= axisSizeList_[i];
    }
    // 能全载
    if (allElements > maxBufElements_) {
        return false;
    }
    inAxis = 0;
    inFactor = axisSizeList_[0];
    outAxis = outAxisPerm_[0];
    outFactor = axisSizeList_[outAxis];
    totalCount = 1;
    return true;
}

inline void DualSideTiling::AddCommonAxis(size_t axis)
{
    commAxisProd_ *= axisSizeList_[axis];
    commAxisSet_.insert(axis);
    maxInnerAxisProd_ = FloorAlignBlockElement(static_cast<uint64_t>(std::sqrt(maxBufElements_ * commAxisProd_)));
}

template <typename IdxAxisMapFunc>
inline size_t DualSideTiling::ComputeCutAxis(
    IdxAxisMapFunc idxAxisMap, int16_t& currIdx, uint64_t& uncommInnerProd, std::set<size_t>& currAxisSet,
    std::set<size_t>& otherAxisSet)
{
    size_t currAxis;
    for (; currIdx >= 0; --currIdx) {
        currAxis = idxAxisMap(currIdx);
        // 如果另一边已经放下了这跟轴，则表示为公共轴，必然能放下，跳过
        if (otherAxisSet.find(currAxis) != otherAxisSet.end()) {
            AddCommonAxis(currAxis);
            otherAxisSet.erase(currAxis);
            isCommAxisUpdated_ = true;
            continue;
        }
        uint64_t tmp = uncommInnerProd * axisSizeList_[currAxis];
        if (tmp * commAxisProd_ > maxInnerAxisProd_) {
            // 放不下，当前轴即为切分轴
            return currAxis;
        }
        uncommInnerProd = tmp;
        currAxisSet.emplace(currAxis);
        kernelAxisSet_.erase(currAxis);
    }
    return idxAxisMap(0);
}

inline uint32_t DualSideTiling::ComputeAxisFactor(size_t axis, uint64_t uncommInnerProd)
{
    uint64_t axisFactor = Ops::Base::FloorDiv(maxInnerAxisProd_, uncommInnerProd * commAxisProd_);
    return static_cast<uint32_t>(std::clamp(axisFactor, 1UL, axisSizeList_[axis]));
}

void DualSideTiling::CutAxis()
{
    // 起始索引
    int16_t xIdx = startIdx_;
    int16_t yIdx = startIdx_;

    // idx => axis 映射
    auto inMap = [](int16_t idx) { return idx; };
    auto outMap = [&](int16_t idx) { return outAxisPerm_[idx]; };

    // 非公共内轴，即为另一侧的外轴
    uint64_t inUncommInnerProd = 1;
    uint64_t outUncommInnerProd = 1;
    while (true) {
        isCommAxisUpdated_ = false;
        // 遍历输入切分轴
        inAxis = ComputeCutAxis(inMap, xIdx, inUncommInnerProd, inAxisSet_, outAxisSet_);
        // 遍历输出切分轴
        outAxis = ComputeCutAxis(outMap, yIdx, outUncommInnerProd, outAxisSet_, inAxisSet_);
        if (isCommAxisUpdated_) {
            continue;
        }
        // 切同一根轴，即当前切分轴为公共轴
        if (inAxis == outAxis) {
            uint64_t axisElements = axisSizeList_[inAxis];
            // 能放下
            if (inUncommInnerProd * CeilAlignBlockElement(outUncommInnerProd * commAxisProd_ * axisElements) <=
                    maxBufElements_ &&
                outUncommInnerProd * CeilAlignBlockElement(inUncommInnerProd * commAxisProd_ * axisElements) <=
                    maxBufElements_) {
                AddCommonAxis(inAxis);
                kernelAxisSet_.erase(inAxis);
                xIdx--;
                yIdx--;
                continue;
            }
            // 放不下，就切这根轴，内轴要block对齐
            // 即每侧的最大值为：最大元素数/当前侧的UB外轴，然后向下block对齐
            uint64_t factor = std::min(
                // 输入侧当前轴切分最大值
                Ops::Base::FloorDiv(
                    FloorAlignBlockElement(maxBufElements_ / outUncommInnerProd), inUncommInnerProd * commAxisProd_),
                // 输出侧当前轴切分最大值
                Ops::Base::FloorDiv(
                    FloorAlignBlockElement(maxBufElements_ / inUncommInnerProd), outUncommInnerProd * commAxisProd_));
            factor = std::clamp(factor, 1UL, axisElements);
            inFactor = factor;
            outFactor = factor;
            break;
        }
        // 计算切分大小
        inFactor = ComputeAxisFactor(inAxis, inUncommInnerProd);
        outFactor = ComputeAxisFactor(outAxis, outUncommInnerProd);
        break;
    }
    // 剔除当前切分轴
    kernelAxisSet_.erase(inAxis);
    kernelAxisSet_.erase(outAxis);
}

void DualSideTiling::ComputeTotalCount()
{
    // 核间轴乘积即为总块数
    totalCount = 1;
    // 被切的轴的外轴
    if (inAxis == outAxis) {
        totalCount *= Ops::Base::CeilDiv(axisSizeList_[inAxis], static_cast<uint64_t>(inFactor));
    } else {
        totalCount *= Ops::Base::CeilDiv(axisSizeList_[inAxis], static_cast<uint64_t>(inFactor));
        totalCount *= Ops::Base::CeilDiv(axisSizeList_[outAxis], static_cast<uint64_t>(outFactor));
    }
    // 剩余核间轴
    for (auto i : kernelAxisSet_) {
        totalCount *= axisSizeList_[i];
    }
}

void DualSideTiling::DoNonFullLoad()
{
    Init();

    CutAxis();

    // 计算核间轴
    ComputeTotalCount();
}

void DualSideTiling::DoTiling(uint32_t maxBufElements)
{
    maxBufElements_ = maxBufElements;
    // 全载
    if (TryFullLoad()) {
        return;
    }

    DoNonFullLoad();
}
} // namespace optiling
