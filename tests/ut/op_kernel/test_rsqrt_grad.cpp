#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "tiling_case_executor.h"
// 替换为 RsqrtGrad 实际的头文件
#include "../op_host/rsqrt_grad_tiling.h"

using namespace std;

// 1. 修改算子入口声明：RsqrtGrad 有两个输入 (y, dy) 和一个输出 (z)
extern "C" __global__ __aicore__ void rsqrt_grad(GM_ADDR y, GM_ADDR dy, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling);

class RsqrtGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "rsqrt_grad_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./rsqrt_grad_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "rsqrt_grad_test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

// 根据你的工程目录结构进行对应修改
const std::string RsqrtGradTest::rootPath = "../../../../";
const std::string RsqrtGradTest::dataPath = rootPath + "math/rsqrt_grad/tests/ut/op_kernel/rsqrt_grad_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

// 测试用例 1: FLOAT16
TEST_F(RsqrtGradTest, test_case_float16_1)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, false};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            // 两个输入的 Shape 和 Dtype 必须一致
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // input y
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // input dy
        },
        {
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // output z
        },
        &compileInfo);
    
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    // 调用 Python 脚本生成测试数据，假设脚本会生成 y 和 dy 两个输入文件
    system("cd ./rsqrt_grad_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half); // float16 使用 half 大小
    
    // 分配并读取输入 y
    std::string fileNameY = "./rsqrt_grad_data/float16_input_y_rsqrt_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameY, inputByteSize, y, inputByteSize);

    // 分配并读取输入 dy
    std::string fileNameDy = "./rsqrt_grad_data/float16_input_dy_rsqrt_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameDy, inputByteSize, dy, inputByteSize);

    // 分配输出 z
    size_t outputByteSize = dataCount * sizeof(half);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    // 分配 Tiling 和 Workspace
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE); // 或者是 AIC_MODE，取决于你的算子类型
    
    // 2. 将 y, dy, z 传入 Kernel 进行执行
    ICPU_RUN_KF(rsqrt_grad, tilingInfo.blockNum, y, dy, z, workspace, tiling);

    // 将结果写回 bin 文件
    std::string fileNameZ = "./rsqrt_grad_data/float16_output_z_rsqrt_grad.bin";
    WriteFile(fileNameZ, z, outputByteSize);

    // 释放全局内存
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)(dy));
    AscendC::GmFree((void*)(z));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    // 调用 Python 脚本对比结果
    system("cd ./rsqrt_grad_data/ && python3 compare_data.py 'float16'");
}

// 测试用例 2: FLOAT32
TEST_F(RsqrtGradTest, test_case_float32_1)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, false};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{256, 33}, {256, 33}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{256, 33}, {256, 33}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{256, 33}, {256, 33}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./rsqrt_grad_data/ && python3 gen_data.py '(256, 33)' 'float32'");
    
    uint32_t dataCount = 256 * 33;
    size_t inputByteSize = dataCount * sizeof(float); // float32 使用 float
    
    std::string fileNameY = "./rsqrt_grad_data/float32_input_y_rsqrt_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameY, inputByteSize, y, inputByteSize);

    std::string fileNameDy = "./rsqrt_grad_data/float32_input_dy_rsqrt_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameDy, inputByteSize, dy, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(float);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(rsqrt_grad, tilingInfo.blockNum, y, dy, z, workspace, tiling);

    std::string fileNameZ = "./rsqrt_grad_data/float32_output_z_rsqrt_grad.bin";
    WriteFile(fileNameZ, z, outputByteSize);

    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)(dy));
    AscendC::GmFree((void*)(z));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./rsqrt_grad_data/ && python3 compare_data.py 'float32'");
}

// 测试用例 3: INT32 (展示整型大小的处理)
TEST_F(RsqrtGradTest, test_case_int32_1)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, false};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{64, 64}, {64, 64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{64, 64}, {64, 64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{64, 64}, {64, 64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        &compileInfo);
    
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./rsqrt_grad_data/ && python3 gen_data.py '(64, 64)' 'int32'");
    
    uint32_t dataCount = 64 * 64;
    size_t inputByteSize = dataCount * sizeof(int32_t); // int32_t 的内存占用
    
    std::string fileNameY = "./rsqrt_grad_data/int32_input_y_rsqrt_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameY, inputByteSize, y, inputByteSize);

    std::string fileNameDy = "./rsqrt_grad_data/int32_input_dy_rsqrt_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileNameDy, inputByteSize, dy, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(int32_t);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(rsqrt_grad, tilingInfo.blockNum, y, dy, z, workspace, tiling);

    std::string fileNameZ = "./rsqrt_grad_data/int32_output_z_rsqrt_grad.bin";
    WriteFile(fileNameZ, z, outputByteSize);

    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)(dy));
    AscendC::GmFree((void*)(z));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./rsqrt_grad_data/ && python3 compare_data.py 'int32'");
}