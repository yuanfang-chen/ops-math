/**
* @file main.cpp
*
* Copyright (C) 2023. Huawei Technologies Co., Ltd. All rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/
#include <cstdint>
#include <iostream>
#include <fstream>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>

#include "acl/acl.h"
#include "op_runner.h"

#include "common.h"

bool g_isDevice = false;
int deviceId = 0;

OperatorDesc CreateOpDesc()
{
    // // define operator
    // // 定义 4D 形状：N=1, C=1, H=8, W=2048
    // std::vector<int64_t> shape {1, 3, 16, 16 };
    // aclDataType dataType = ACL_FLOAT16;
    // aclFormat format = ACL_FORMAT_ND;
    // OperatorDesc opDesc;
    // opDesc.AddInputTensorDesc(dataType, shape.size(), shape.data(), format);
    // opDesc.AddOutputTensorDesc(dataType, shape.size(), shape.data(), format);
    // return opDesc;
    // 从 config/shape_tile.txt 读取输入 shape 和 multiples
    // 文件格式：
    //   第一行：in_n in_c in_h in_w
    //   第二行：mul_n mul_c mul_h mul_w
    std::array<int64_t, 4> in_shape  {1, 3, 8, 8};
    std::array<int64_t, 4> multiples {1, 1, 1, 1};

    std::ifstream fin("../config/shape_tile.txt");
    if (!fin.is_open()) {
        std::cerr << "[WARN] cannot open ../config/shape_tile.txt, "
                  << "use default in_shape = {1,3,8,8}, multiples = {1,1,1,1}" << std::endl;
    } else {
        for (int i = 0; i < 4; ++i) {
            if (!(fin >> in_shape[i])) {
                std::cerr << "[ERROR] failed to read in_shape from shape_tile.txt, "
                          << "fall back to default" << std::endl;
                in_shape  = {1, 3, 8, 8};
                multiples = {1, 1, 1, 1};
                break;
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (!(fin >> multiples[i])) {
                std::cerr << "[ERROR] failed to read multiples from shape_tile.txt, "
                          << "fall back to default" << std::endl;
                in_shape  = {1, 3, 8, 8};
                multiples = {1, 1, 1, 1};
                break;
            }
        }
    }

    // 根据 multiples 计算输出 shape：out_i = in_i * mul_i
    std::array<int64_t, 4> out_shape;
    for (int i = 0; i < 4; ++i) {
        out_shape[i] = in_shape[i] * multiples[i];
    }

    std::cout << "[INFO] in_shape  = ["
              << in_shape[0]  << "," << in_shape[1]  << ","
              << in_shape[2]  << "," << in_shape[3]  << "]" << std::endl;
    std::cout << "[INFO] multiples = ["
              << multiples[0] << "," << multiples[1] << ","
              << multiples[2] << "," << multiples[3] << "]" << std::endl;
    std::cout << "[INFO] out_shape = ["
              << out_shape[0] << "," << out_shape[1] << ","
              << out_shape[2] << "," << out_shape[3] << "]" << std::endl;

    // 与 op_host 中注册的保持一致：DT_FLOAT16 + FORMAT_ND
    aclDataType dataType = ACL_FLOAT16;
    aclFormat   format   = ACL_FORMAT_ND;

    OperatorDesc opDesc;
    opDesc.AddInputTensorDesc (dataType,  in_shape.size(),  in_shape.data(),  format);
    opDesc.AddOutputTensorDesc(dataType, out_shape.size(), out_shape.data(), format);

    return opDesc;
}

bool SetInputData(OpRunner &runner)
{
    size_t fileSize = 0;
    ReadFile("../input/input0.bin", fileSize, runner.GetInputBuffer<void>(0), runner.GetInputSize(0));
    INFO_LOG("Set input success");
    return true;
}

bool ProcessOutputData(OpRunner &runner)
{
    WriteFile("../output/output0.bin", runner.GetOutputBuffer<void>(0), runner.GetOutputSize(0));
    INFO_LOG("Write output success");
    return true;
}

void DestoryResource()
{
    bool flag = false;
    if (aclrtResetDevice(deviceId) != ACL_SUCCESS) {
        ERROR_LOG("Reset device %d failed", deviceId);
        flag = true;
    }
    INFO_LOG("Reset Device success");
    if (aclFinalize() != ACL_SUCCESS) {
        ERROR_LOG("Finalize acl failed");
        flag = true;
    }
    if (flag) {
        ERROR_LOG("Destory resource failed");
    } else {
        INFO_LOG("Destory resource success");
    }
}

bool InitResource()
{
    std::string output = "../output";
    if (access(output.c_str(), 0) == -1) {
        int ret = mkdir(output.c_str(), 0700);
        if (ret == 0) {
            INFO_LOG("Make output directory successfully");
        }
        else {
            ERROR_LOG("Make output directory fail");
            return false;
        }
    }

    // acl.json is dump or profiling config file
    if (aclInit("../scripts/acl.json") != ACL_SUCCESS) {
        ERROR_LOG("acl init failed");
        return false;
    }

    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        ERROR_LOG("Set device failed. deviceId is %d", deviceId);
        (void)aclFinalize();
        return false;
    }
    INFO_LOG("Set device[%d] success", deviceId);

    // runMode is ACL_HOST which represents app is running in host
    // runMode is ACL_DEVICE which represents app is running in device
    aclrtRunMode runMode;
    if (aclrtGetRunMode(&runMode) != ACL_SUCCESS) {
        ERROR_LOG("Get run mode failed");
        DestoryResource();
        return false;
    }
    g_isDevice = (runMode == ACL_DEVICE);
    INFO_LOG("Get RunMode[%d] success", runMode);

    return true;
}

bool RunOp()
{
    // create op desc
    OperatorDesc opDesc = CreateOpDesc();

    // create Runner
    OpRunner opRunner(&opDesc);
    if (!opRunner.Init()) {
        ERROR_LOG("Init OpRunner failed");
        return false;
    }

    // Load inputs
    if (!SetInputData(opRunner)) {
        ERROR_LOG("Set input data failed");
        return false;
    }

    // Run op
    if (!opRunner.RunOp()) {
        ERROR_LOG("Run op failed");
        return false;
    }

    // process output data
    if (!ProcessOutputData(opRunner)) {
        ERROR_LOG("Process output data failed");
        return false;
    }

    INFO_LOG("Run op success");
    return true;
}

int main(int argc, char **argv)
{
    if (!InitResource()) {
        ERROR_LOG("Init resource failed");
        return FAILED;
    }
    INFO_LOG("Init resource success");

    if (!RunOp()) {
        DestoryResource();
        return FAILED;
    }

    DestoryResource();

    return SUCCESS;
}
