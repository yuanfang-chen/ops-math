/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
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

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "experiment_ops.h"
#include "nn_other.h"
#include "../op_graph/col2_im_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                             \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                            \
    auto placeholder##inputIndex = op::Data("placeholder" #inputIndex).set_attr_index(0);                    \
    TensorDesc placeholder##inputIndex##_desc =                                                              \
        TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND, inputDtype);                       \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                         \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                     \
    Tensor tensor_placeholder##inputIndex;                                                                   \
    ret = GenSequentialData(                                                                                 \
        placeholder##inputIndex##_shape, tensor_placeholder##inputIndex, placeholder##inputIndex##_desc);    \
    if (ret != SUCCESS) {                                                                                    \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                       \
        return FAILED;                                                                                       \
    }                                                                                                        \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                             \
    input.push_back(tensor_placeholder##inputIndex);                                                         \
    graph.AddOp(placeholder##inputIndex);                                                                    \
    col2im_op.set_input_##inputName(placeholder##inputIndex);                                                \
    inputs.push_back(placeholder##inputIndex);

#define ADD_CONST_INPUT(inputIndex, inputName, inputDtype, inputShape, valueData)                       \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                       \
    auto placeholder##inputIndex = op::Const("placeholder" #inputIndex);                                \
    TensorDesc placeholder##inputIndex##_desc =                                                         \
        TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND, inputDtype);                  \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                    \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                \
    Tensor tensor_placeholder##inputIndex;                                                              \
    ret = GenConstData(                                                                                 \
        placeholder##inputIndex##_shape, tensor_placeholder##inputIndex, placeholder##inputIndex##_desc,\
        inputDtype, valueData);                                                                         \
    if (ret != SUCCESS) {                                                                               \
        printf("%s - ERROR - [XIR]: Generate const input data failed\n", GetTime().c_str());            \
        return FAILED;                                                                                  \
    }                                                                                                   \
    placeholder##inputIndex.SetAttr("value", tensor_placeholder##inputIndex);                           \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                       \
    graph.AddOp(placeholder##inputIndex);                                                               \
    col2im_op.set_input_##inputName(placeholder##inputIndex);                                           \
    col2im_op.update_input_desc_##inputName(placeholder##inputIndex##_desc);                            \
    inputs.push_back(placeholder##inputIndex);

// 基本属性添加宏
#define ADD_ATTR(attrName, attrValue) \
    col2im_op.set_attr_##attrName(attrValue)

#define ADD_INT_LIST_ATTR(attrName, listValues) \
    std::vector<int64_t> attrName##_list = listValues; \
    col2im_op.SetAttr(#attrName, attrName##_list);
    
#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                       \
    TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    col2im_op.update_output_desc_##outputName(outputName##outputIndex##_desc);

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        return fourByte;
    } else if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return twoByte;
    } else if (dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
        return twoByte;
    } else if (dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return fourByte;
    } else if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return eightByte;
    } else if (dt == ge::DT_INT8 || dt == ge::DT_UINT8) {
        return oneByte;
    }
    return fourByte;
}

// 生成顺序数据 (i % 10)
int32_t GenSequentialData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t byteSizeFloat32 = 4;
    uint32_t data_len = size * byteSizeFloat32;
    float* pData = new (std::nothrow) float[size];

    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = static_cast<float>(i % 10);
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

// 生成常量数据
int32_t GenConstData(
    vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type, 
    const vector<int64_t>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    int64_t* pData = new (std::nothrow) int64_t[size];
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = values[i];
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp;
    fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) {
        printf("Failed to open file: %s\n", bin_file.c_str());
        return FAILED;
    }
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(
    DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
    Graph& graph)
{
    Status ret = SUCCESS;
    
    // 创建 Col2Im 算子
    auto col2im_op = op::Col2Im("col2im_op");
    
    // 设置测试参数 - 与 Python 参考实现完全一致
    int64_t N = 1;
    int64_t C = 3;
    int64_t H = 4;  // 目标输出高度
    int64_t W = 4;  // 目标输出宽度
    int64_t kernel_h = 2;
    int64_t kernel_w = 2;
    int64_t stride_val = 1;
    int64_t padding_val = 0;
    int64_t dilation_val = 1;
    
    // 计算输入参数
    // out_H = (H + 2*padding - dilation*(kernel_h-1) - 1) / stride + 1
    // out_W = (W + 2*padding - dilation*(kernel_w-1) - 1) / stride + 1
    int64_t out_H = (H + 2 * padding_val - dilation_val * (kernel_h - 1) - 1) / stride_val + 1;
    int64_t out_W = (W + 2 * padding_val - dilation_val * (kernel_w - 1) - 1) / stride_val + 1;
    int64_t input_channels = C * kernel_h * kernel_w;  // C * kH * kW = 3 * 2 * 2 = 12
    int64_t L = out_H * out_W;  // 3 * 3 = 9
    
    printf("%s - INFO - [XIR]: Col2Im Test Parameters:\n", GetTime().c_str());
    printf("  Target output shape: [%ld, %ld, %ld, %ld]\n", N, C, H, W);
    printf("  Kernel size: [%ld, %ld]\n", kernel_h, kernel_w);
    printf("  Stride: %ld, Padding: %ld, Dilation: %ld\n", stride_val, padding_val, dilation_val);
    printf("  Calculated: out_H=%ld, out_W=%ld, L=%ld\n", out_H, out_W, L);
    printf("  Input col shape: [%ld, %ld, %ld]\n", N, input_channels, L);
    
    // 输入: [N, C*kH*kW, L] = [1, 12, 9]
    std::vector<int64_t> inputShape = {N, input_channels, L};
    ADD_INPUT(1, col, inDtype, inputShape);
    
    ADD_ATTR(output_h, 4);
    ADD_ATTR(output_w, 4);
    ADD_ATTR(kernel_h, 2);
    ADD_ATTR(kernel_w, 2);
    ADD_ATTR(stride_val, 1);
    ADD_ATTR(padding_val, 0);
    ADD_ATTR(dilation_val, 1);

    // // 设置属性 - 注意: Col2Im 需要 output_size 而不是 kernel_size 作为第一个参数
    // // output_size: [H, W] = [4, 4]
    // std::vector<int64_t> outputSizeData = {H, W};
    // ADD_INT_LIST_ATTR(output_size, outputSizeData);
    
    // // kernel_size: [2, 2]
    // std::vector<int64_t> kernelSizeData = {kernel_h, kernel_w};
    // ADD_INT_LIST_ATTR(kernel_size, kernelSizeData);
    
    // // dilation: [1, 1]
    // std::vector<int64_t> dilationData = {dilation_val, dilation_val};
    // ADD_INT_LIST_ATTR(dilation, dilationData);
    
    // // padding: [0, 0]
    // std::vector<int64_t> paddingData = {padding_val, padding_val};
    // ADD_INT_LIST_ATTR(padding, paddingData);
    
    // // stride: [1, 1]
    // std::vector<int64_t> strideData = {stride_val, stride_val};
    // ADD_INT_LIST_ATTR(stride, strideData);
    
    // 输出: [N, C, H, W] = [1, 3, 4, 4]
    std::vector<int64_t> outputShape = {N, C, H, W};
    ADD_OUTPUT(1, x, inDtype, outputShape);
    
    outputs.push_back(col2im_op);
    
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "test_geir_col2_im";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_FLOAT;
    printf("%s - INFO - [XIR]: Input data type: %d (DT_FLOAT)\n", GetTime().c_str(), inDtype);

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create Col2Im op in graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);

    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph to session failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // 保存和打印输入数据
    int input_num = input.size();
    printf("\n%s - INFO - [XIR]: Processing %d input tensors\n", GetTime().c_str(), input_num);
    for (int i = 0; i < input_num; i++) {
        std::cout << "Input " << i << " dtype: " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./test_geir_col2_im_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape_size = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "Input " << i << " shape size: " << input_shape_size << std::endl;
        uint32_t data_size = input_shape_size * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile(input_file.c_str(), data_size, input_data_i);
        
        // 打印输入数据
        if (i == 0) {
            float* inputFloatData = (float*)input_data_i;
            printf("\n=== Col2Im Input Data (column format) ===\n");
            printf("Shape: [1, 12, 9], Total elements: %ld\n", input_shape_size);
            for (int64_t j = 0; j < input_shape_size; j++) {
                printf("input[%ld] = %.1f\n", j, inputFloatData[j]);
            }
        }
    }

    // 保存和打印输出数据
    int output_num = output.size();
    printf("\n%s - INFO - [XIR]: Processing %d output tensors\n", GetTime().c_str(), output_num);
    for (int i = 0; i < output_num; i++) {
        std::cout << "Output " << i << " dtype: " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./test_geir_col2_im_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "Output " << i << " shape size: " << output_shape_size << std::endl;
        uint32_t data_size = output_shape_size * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(output_file.c_str(), data_size, output_data_i);
        
        // 打印输出结果
        float* resultData = (float*)output_data_i;
        printf("\n=== Col2Im Output Results (image format) ===\n");
        printf("Shape: [1, 3, 4, 4], Total elements: %ld\n", output_shape_size);
        for (int64_t j = 0; j < output_shape_size; j++) {
            LOG_PRINT("col2im result[%ld] is: %.6f\n", j, resultData[j]);
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    if (!error_str.empty()) {
        std::cout << "Error message: " << error_str << std::endl;
    }
    
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    if (!warning_str.empty()) {
        std::cout << "Warning message: " << warning_str << std::endl;
    }
    
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    
    return SUCCESS;
}