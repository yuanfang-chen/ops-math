/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file split_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
    constexpr size_t GMM_INDEX_IN_X = 0UL;
    constexpr size_t GMM_INDEX_IN_INDICES = 1UL;
    constexpr size_t GMM_INDEX_OUT_Y = 0UL;
    constexpr size_t GMM_MIN_FM_DIM = 1UL;
    constexpr size_t GMM_NORM_AXIS = -1UL;
    constexpr size_t ATTRPOS0 = 0;
    constexpr size_t ATTRPOS1 = 1;

    struct SplitSetOutputParams {
            bool isSingleY;
            size_t xDimM;
            int64_t indices_or_sections[10];
            int64_t axis;
    };
    static ge::graphStatus UpdateShapeY(gert::InferShapeContext* context, size_t idxY, std::vector<int64_t> yDims) {
        gert::Shape* yShape = context->GetOutputShape(idxY);
        OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
        yShape->SetDimNum(yDims.size());
        for (size_t dim = 0; dim < yDims.size(); ++dim) {
            yShape->SetDim(dim, yDims[dim]);
        }
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus UpdateMultipleShapeYNorm(gert::InferShapeContext* context, size_t xDimM,
                                                  int64_t* indices_or_sections) {
        // 获取输入x的shape
        const gert::Shape* xShape = context->GetDynamicInputShape(GMM_INDEX_IN_X, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
        // 计算x的总长度（一维展开）
        int64_t xAxisLen = 1;
        for (size_t dim = 0; dim < xShape->GetDimNum(); ++dim) {
            xAxisLen *= xShape->GetDim(dim);
        }
        // 计算分组数量
        int64_t groupNum = 0;
        bool isUniformSplit = true;
        int64_t splitSize = 0;
        // 检查是否是均匀切分
        for (int i = 1; (indices_or_sections[i] != 0) && (i < 10); ++i) {
            if (indices_or_sections[i] != 0) {
                isUniformSplit = false;
                break;
            }
        }
        // 处理均匀切分
        if (isUniformSplit) {
            groupNum = indices_or_sections[0]; // indices_or_sections[0] is the number of splits when uniform
            if (xAxisLen % groupNum != 0) {
                OP_LOGE(context->GetNodeName(), "When splitting uniformly, xAxisLen %ld must be divisible by groupNum %ld.", xAxisLen, groupNum);
                return GRAPH_FAILED;
            }
            splitSize = xAxisLen / groupNum; // splitSize is the size per split
        } 
        // 处理索引切分
        else {
            // 统计索引数量
            int numIndices = 0;
            for (int i = 0; indices_or_sections[i] != 0; ++i) {
                // 验证索引的有效性
                if (indices_or_sections[i] > xAxisLen) {
                    OP_LOGE(context->GetNodeName(), "Index %ld exceeds xAxisLen %ld.", indices_or_sections[i], xAxisLen);
                    return GRAPH_FAILED;
                }
                numIndices++;
            }
            // 索引切分的分组数是索引数 + 1
            groupNum = numIndices + 1;
        }
        // 更新每个输出y的shape
        int64_t preOffset = 0;
        for (int idx = 0; idx < groupNum; ++idx) {
            // 计算当前分组的大小
            int64_t currentSize = 0;
            if (isUniformSplit) {
                currentSize = splitSize;
            } else {
                if (idx == groupNum - 1) {
                    // 最后一个分组，从最后一个索引到结束
                    currentSize = xAxisLen - indices_or_sections[idx - 1];
                } else {
                    // 前几个分组，从当前索引到下一个索引
                    currentSize = indices_or_sections[idx] - preOffset;
                    preOffset = indices_or_sections[idx];
                }
            }
            // 创建y的shape向量
            std::vector<int64_t> yDims;
            yDims.push_back(currentSize);
            // 更新输出shape
            OP_CHECK_IF(UpdateShapeY(context, GMM_INDEX_OUT_Y + idx, yDims) != GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "Failed to update shape of y[%d].", idx),
                    return GRAPH_FAILED);
        }
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus UpdateMultipleShapeY(gert::InferShapeContext* context, size_t xDimM,
                                                    int64_t* indices_or_sections, int64_t axis) {
        //当indices_or_sections只有第一个数不为零是按照这个数均分，否则以indices_or_sections中的数据为索引切分左开右闭
        //当axis！=0时，切分要求该轴上数量%indices_or_sections==0或按照索引切分时不能出现索引超过该轴上的数量的情况  
        //xDimM = xShape->GetDimNum() -1;                                          
        const gert::Shape* xShape = context->GetDynamicInputShape(GMM_INDEX_IN_X, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
        int64_t xAxisLen = xShape->GetDim(axis);
        // 计算分组数量
        int64_t groupNum = 0;
        bool isUniformSplit = true;
        int64_t splitSize = 0;
        // 检查是否是均匀切分
        for (int i = 1; indices_or_sections[i] != 0; ++i) {
            if (indices_or_sections[i] != 0) {
                isUniformSplit = false;
                break;
            }
        }
        // 处理均匀切分
        if (isUniformSplit) {
            groupNum = indices_or_sections[0]; // indices_or_sections[0] is the number of splits when uniform
            if (xAxisLen % groupNum != 0) {
                OP_LOGE(context->GetNodeName(), "When splitting uniformly, xAxisLen %ld must be divisible by groupNum %ld.", xAxisLen, groupNum);
                return GRAPH_FAILED;
            }
            splitSize = xAxisLen / groupNum; // splitSize is the size per split
        } 
        // 处理索引切分
        else {
            // 统计索引数量
            int numIndices = 0;
            for (int i = 0; indices_or_sections[i] != 0; ++i) {
                // 验证索引的有效性
                if (indices_or_sections[i] > xAxisLen) {
                    OP_LOGE(context->GetNodeName(), "Index %ld exceeds xAxisLen %ld.", indices_or_sections[i], xAxisLen);
                    return GRAPH_FAILED;
                }
                numIndices++;
            }
            // 索引切分的分组数是索引数 + 1
            groupNum = numIndices + 1;
        }
        // 更新每个输出y的shape
        int64_t preOffset = 0;
        for (int idx = 0; idx < groupNum; ++idx) {
            // 计算当前分组的大小
            int64_t currentSize = 0;
            if (isUniformSplit) {
                currentSize = splitSize;
            } else {
                if (idx == groupNum - 1) {
                    // 最后一个分组，从最后一个索引到结束
                    currentSize = xAxisLen - indices_or_sections[idx - 1];
                } else {
                    // 前几个分组，从当前索引到下一个索引
                    currentSize = indices_or_sections[idx] - preOffset;
                    preOffset = indices_or_sections[idx];
                }
            }
            // 创建y的shape向量
            std::vector<int64_t> yDims;
            // 复制x的所有维度，除了需要切分的axis轴
            for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
                if (i == static_cast<size_t>(axis)) {
                    yDims.push_back(currentSize);
                } else {
                    yDims.push_back(xShape->GetDim(i));
                }
            }
            // 更新输出shape
            OP_CHECK_IF(UpdateShapeY(context, GMM_INDEX_OUT_Y + idx, yDims) != GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "Failed to update shape of y[%d].", idx),
                    return GRAPH_FAILED);
        }
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus XSingleYSeparatedNorm(gert::InferShapeContext* context,
                                         size_t xDimM, int64_t* indices_or_sections) {
        OP_CHECK_IF(UpdateMultipleShapeYNorm(context, xDimM, indices_or_sections) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Failed to update shape of y."),
                return GRAPH_FAILED);
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus XSingleYSeparated(gert::InferShapeContext* context,
                                            size_t xDimM, int64_t* indices_or_sections, int64_t axis) {

        OP_CHECK_IF(UpdateMultipleShapeY(context, xDimM, indices_or_sections, axis) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Failed to update shape of y."),
                return GRAPH_FAILED);
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus SplitSetOutputShape(gert::InferShapeContext* context,
                                            const SplitSetOutputParams& outputParams,
                                            const gert::Shape* x0Shape) {
        bool isSingleY = outputParams.isSingleY;
        size_t xDimM = outputParams.xDimM;
        int64_t indices_or_sections[10];
        memcpy(
            indices_or_sections,                  // 目标数组（可写）
            outputParams.indices_or_sections,     // 源数组（const 只读，合法访问）
            sizeof(indices_or_sections)           // 拷贝大小：整个数组的字节数（避免计算错误）
        );
        int64_t axis = outputParams.axis;
        // X单 Y多
        if(axis == GMM_NORM_AXIS) {
            OP_CHECK_IF(XSingleYSeparatedNorm(context, xDimM , indices_or_sections) != GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "Failed to update shape of y."), return GRAPH_FAILED);
        } else {
            OP_CHECK_IF(XSingleYSeparated(context, xDimM , indices_or_sections, axis ) != GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "Failed to update shape of y."), return GRAPH_FAILED);
        }
        return GRAPH_SUCCESS;
    }
    static ge::graphStatus InferShapeSplit(gert::InferShapeContext* context)
    {
        size_t numY = context->GetComputeNodeOutputNum();//获取算子的输出个数。
        const gert::Shape* x0Shape = context->GetInputShape(0);//获取输入形状
        OP_CHECK_NULL_WITH_CONTEXT(context, x0Shape);
        size_t xDimNum = x0Shape->GetDimNum();
        bool isSingleY = (numY == 1UL);
        auto attrs = context->GetAttrs();
        int64_t axis = -1; // 默认值
        int64_t* src_indices;
        if(attrs) {
            const int64_t* src_indices_const = nullptr;
            if (attrs->GetInt(ATTRPOS0) != nullptr) {
                src_indices_const = attrs->GetInt(ATTRPOS0);
            }
            int64_t* src_indices = const_cast<int64_t*>(src_indices_const);
            if (attrs->GetInt(ATTRPOS1) != nullptr) {
                axis = *(attrs->GetInt(ATTRPOS1));
            }
        }
        SplitSetOutputParams outputParams;
        // 声明并初始化缺失的变量
        bool isSingleY = (numY == 1); // 根据输出数量判断是否为单个输出
        size_t xDimM = xDimNum - 1; // x的维度数减一
        outputParams.isSingleY = isSingleY;
        outputParams.xDimM = xDimM;
        memset(outputParams.indices_or_sections, 0, sizeof(outputParams.indices_or_sections));
        if (src_indices != NULL) {
            memcpy(
                outputParams.indices_or_sections, // 目标：结构体数组成员
                src_indices,                      // 源：GetInt 返回的指针（指向有效内存）
                sizeof(outputParams.indices_or_sections) // 拷贝大小：整个数组的字节数
            );
        }
        outputParams.axis = axis;
        OP_CHECK_IF(SplitSetOutputShape(context, outputParams, x0Shape) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "SplitSetOutputShape failed"), return GRAPH_FAILED);

        return GRAPH_SUCCESS;
    }

IMPL_OP_INFERSHAPE(Split).InferShape(InferShapeSplit);
} // namespace ops