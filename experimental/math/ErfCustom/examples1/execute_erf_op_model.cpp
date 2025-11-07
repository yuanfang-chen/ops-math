#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>
#include <map>
#include <dirent.h>

#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"

#define SUCCESS 0
#define FAILED 1

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

struct TestCase {
    int id;
    std::vector<int64_t> shape;
    aclDataType dtype;
};

std::vector<TestCase> GetTestCases() {
    return {
        {1,  {1022}, ACL_FLOAT},
        {2,  {2, 1024}, ACL_FLOAT16},
        {3,  {4, 8, 512}, ACL_FLOAT},
        {4,  {16, 32, 64}, ACL_FLOAT16},
        {5,  {2, 4, 8, 16}, ACL_FLOAT},
        {6,  {1024}, ACL_FLOAT},
        {7,  {2, 1024}, ACL_FLOAT16},
        {8,  {4, 8, 512}, ACL_FLOAT},
        {9,  {16, 32, 64}, ACL_FLOAT16},
        {10, {2, 4, 8, 16}, ACL_FLOAT},
        {11, {2048}, ACL_FLOAT},
        {12, {2, 2048}, ACL_FLOAT16},
        {13, {4, 8, 1024}, ACL_FLOAT},
        {14, {16, 32, 64}, ACL_FLOAT16},
        {15, {2, 4, 8, 16}, ACL_FLOAT},
        {16, {1024}, ACL_FLOAT},
        {17, {2, 1024}, ACL_FLOAT16},
        {18, {4, 8, 512}, ACL_FLOAT},
        {19, {16, 32, 64}, ACL_FLOAT16},
        {20, {2, 4, 8, 16}, ACL_FLOAT},
        {21, {1024}, ACL_FLOAT},
        {22, {2, 1024}, ACL_FLOAT16},
        {23, {4, 8, 512}, ACL_FLOAT},
        {24, {16, 32, 64}, ACL_FLOAT16},
        {25, {2, 4, 8, 16}, ACL_FLOAT},
        {26, {2, 4, 8, 16, 32}, ACL_FLOAT},
        {27, {2, 4, 8, 16, 32, 64}, ACL_FLOAT16},
        {28, {2, 4, 8, 16, 32, 64, 128}, ACL_FLOAT},
        {29, {2, 3, 4, 5, 6, 7, 32, 32}, ACL_FLOAT16},
        {30, {2, 3, 4, 5, 6, 7, 8, 8}, ACL_FLOAT},
        {31, {2, 4, 8, 16, 32}, ACL_FLOAT},
        {32, {2, 4, 8, 16, 32, 64}, ACL_FLOAT16},
        {33, {2, 4, 8, 16, 32, 64, 128}, ACL_FLOAT},
        {34, {2, 4, 8, 8, 8, 8, 16, 15}, ACL_FLOAT16},
        {35, {2, 4, 8, 7, 8, 7, 7, 6}, ACL_FLOAT},
        {36, {2}, ACL_FLOAT},
        {37, {2, 4}, ACL_FLOAT16},
        {38, {2, 4, 6}, ACL_FLOAT},
        {39, {2, 4, 6, 8}, ACL_FLOAT16},
        {40, {2, 4, 6, 8, 10}, ACL_FLOAT},
        {41, {2}, ACL_FLOAT},
        {42, {2, 4}, ACL_FLOAT16},
        {43, {2, 4, 6}, ACL_FLOAT},
        {44, {2, 4, 6, 8}, ACL_FLOAT16},
        {45, {2, 4, 6, 8, 10}, ACL_FLOAT},
        {46, {1000000}, ACL_FLOAT},
        {47, {1000, 1000}, ACL_FLOAT16},
        {48, {100, 100, 100}, ACL_FLOAT},
        {49, {50, 50, 50, 50}, ACL_FLOAT16},
        {50, {20, 20, 20, 20, 20}, ACL_FLOAT}
    };
}

// 文件读写函数与之前相同
bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize) {
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("failed to get file %s", filePath.c_str());
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file", filePath.c_str());
        return false;
    }
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed: %s", filePath.c_str());
        return false;
    }
    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0 || size > bufferSize) {
        ERROR_LOG("file size invalid: %s", filePath.c_str());
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    fileSize = size;
    file.close();
    return true;
}

bool WriteFile(const std::string &filePath, const void *buffer, size_t size) {
    if (buffer == nullptr) {
        ERROR_LOG("buffer is nullptr");
        return false;
    }
    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        ERROR_LOG("Open file failed: %s", filePath.c_str());
        return false;
    }
    auto writeSize = write(fd, buffer, size);
    (void)close(fd);
    if (writeSize != static_cast<ssize_t>(size)) {
        ERROR_LOG("Write file failed: %s", filePath.c_str());
        return false;
    }
    return true;
}

int64_t GetShapeSize(const std::vector<int64_t> &shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// 扫描模型目录，构建模型文件映射
std::map<int, std::string> ScanModelFiles(const std::string& modelDir) {
    std::map<int, std::string> modelMap;
    DIR* dir = opendir(modelDir.c_str());
    if (!dir) {
        ERROR_LOG("Open model directory failed: %s", modelDir.c_str());
        return modelMap;
    }
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string filename = entry->d_name;
        if (filename.length() > 3 && filename.substr(filename.length() - 3) == ".om") {
            // 提取文件名开头的数字
            size_t underscore_pos = filename.find('_');
            if (underscore_pos != std::string::npos) {
                std::string num_str = filename.substr(0, underscore_pos);
                try {
                    int model_id = std::stoi(num_str);
                    modelMap[model_id] = filename;
                    INFO_LOG("Found model file: %s -> id: %d", filename.c_str(), model_id);
                } catch (const std::exception& e) {
                    ERROR_LOG("Parse model id failed for file: %s", filename.c_str());
                }
            }
        }
    }
    closedir(dir);
    return modelMap;
}

class OmModelExecutor {
private:
    aclrtStream stream_;
    aclopAttr* attr_;
    std::string modelDir_;
    std::map<int, std::string> modelMap_;
    
public:
    OmModelExecutor(const std::string& modelDir) : attr_(nullptr), modelDir_(modelDir) {}
    
    ~OmModelExecutor() {
        if (attr_) {
            aclopDestroyAttr(attr_);
        }
    }
    
    int Initialize(int32_t deviceId) {
        // 扫描模型文件
        modelMap_ = ScanModelFiles(modelDir_);
        if (modelMap_.empty()) {
            ERROR_LOG("No model files found in directory: %s", modelDir_.c_str());
            return FAILED;
        }
        
        // 1. 初始化
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclInit failed: %d", ret); return ret);
        
        // 2. 设置设备
        ret = aclrtSetDevice(deviceId);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtSetDevice failed: %d", ret); return ret);
        
        // 获取运行模式
        aclrtRunMode runMode;
        ret = aclrtGetRunMode(&runMode);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtGetRunMode failed: %d", ret); return ret);
        
        // 创建流
        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtCreateStream failed: %d", ret); return ret);
        
        // 创建算子属性
        attr_ = aclopCreateAttr();
        CHECK_RET(attr_ != nullptr, ERROR_LOG("aclopCreateAttr failed"); return FAILED);
        
        return SUCCESS;
    }
    
    int ExecuteErfOp(const TestCase& testCase, const std::string& inputPath, const std::string& outputPath) {
        // 查找对应的模型文件（测试用例id从1开始，模型文件编号从0开始）
        int model_id = testCase.id - 1;
        auto it = modelMap_.find(model_id);
        if (it == modelMap_.end()) {
            ERROR_LOG("Model file for test case %d (model id %d) not found", testCase.id, model_id);
            return FAILED;
        }
        
        std::string modelFile = it->second;
        INFO_LOG("Loading model: %s for test case %d", modelFile.c_str(), testCase.id);
        
        // 设置模型目录
        auto ret = aclopSetModelDir(modelDir_.c_str());
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclopSetModelDir failed for %s: %d", modelDir_.c_str(), ret); return ret);
        
        size_t elemCount = GetShapeSize(testCase.shape);
        size_t byteSize = elemCount * ((testCase.dtype == ACL_FLOAT16) ? sizeof(uint16_t) : sizeof(float));
        
        // 读取输入数据
        std::vector<uint8_t> inputData(byteSize);
        size_t fileSize;
        if (!ReadFile(inputPath, fileSize, inputData.data(), byteSize)) {
            ERROR_LOG("Read input file failed: %s", inputPath.c_str());
            return FAILED;
        }
        
        // 分配设备内存
        void* inputDev = nullptr;
        void* outputDev = nullptr;
        
        ret = aclrtMalloc(&inputDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMalloc input failed: %d", ret); return ret);
        
        ret = aclrtMalloc(&outputDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMalloc output failed: %d", ret); 
                 aclrtFree(inputDev); return ret);
        
        // 拷贝输入数据到设备
        ret = aclrtMemcpy(inputDev, byteSize, inputData.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMemcpy input failed: %d", ret); 
                 aclrtFree(inputDev); aclrtFree(outputDev); return ret);
        
        // 创建Tensor描述
        aclTensorDesc* inputDesc = aclCreateTensorDesc(testCase.dtype, 
                                                      testCase.shape.size(), 
                                                      testCase.shape.data(), 
                                                      ACL_FORMAT_ND);
        aclTensorDesc* outputDesc = aclCreateTensorDesc(testCase.dtype, 
                                                       testCase.shape.size(), 
                                                       testCase.shape.data(), 
                                                       ACL_FORMAT_ND);
        
        CHECK_RET(inputDesc && outputDesc, ERROR_LOG("Create tensor desc failed");
                 aclrtFree(inputDev); aclrtFree(outputDev); return FAILED);
        
        // 准备输入输出数组
        aclDataBuffer* inputBuffer = aclCreateDataBuffer(inputDev, byteSize);
        aclDataBuffer* outputBuffer = aclCreateDataBuffer(outputDev, byteSize);
        
        const char* opType = "Erf";  // 算子类型
        
        // 执行算子
        ret = aclopExecuteV2(opType, 
                            1, &inputDesc, &inputBuffer,
                            1, &outputDesc, &outputBuffer, 
                            attr_, stream_);
        
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclopExecuteV2 failed for model %s: %d", 
                 modelFile.c_str(), ret);
                 aclDestroyDataBuffer(inputBuffer);
                 aclDestroyDataBuffer(outputBuffer);
                 aclDestroyTensorDesc(inputDesc);
                 aclDestroyTensorDesc(outputDesc);
                 aclrtFree(inputDev);
                 aclrtFree(outputDev);
                 return ret);
        
        // 同步流
        ret = aclrtSynchronizeStream(stream_);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtSynchronizeStream failed: %d", ret);
                 aclDestroyDataBuffer(inputBuffer);
                 aclDestroyDataBuffer(outputBuffer);
                 aclDestroyTensorDesc(inputDesc);
                 aclDestroyTensorDesc(outputDesc);
                 aclrtFree(inputDev);
                 aclrtFree(outputDev);
                 return ret);
        
        // 拷贝输出数据到主机
        std::vector<uint8_t> outputData(byteSize);
        ret = aclrtMemcpy(outputData.data(), byteSize, outputDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMemcpy output failed: %d", ret);
                 aclDestroyDataBuffer(inputBuffer);
                 aclDestroyDataBuffer(outputBuffer);
                 aclDestroyTensorDesc(inputDesc);
                 aclDestroyTensorDesc(outputDesc);
                 aclrtFree(inputDev);
                 aclrtFree(outputDev);
                 return ret);
        
        // 写入输出文件
        if (!WriteFile(outputPath, outputData.data(), byteSize)) {
            ERROR_LOG("Write output file failed: %s", outputPath.c_str());
            ret = FAILED;
        }
        
        // 释放资源
        aclDestroyDataBuffer(inputBuffer);
        aclDestroyDataBuffer(outputBuffer);
        aclDestroyTensorDesc(inputDesc);
        aclDestroyTensorDesc(outputDesc);
        aclrtFree(inputDev);
        aclrtFree(outputDev);
        
        return ret;
    }
    
    void Finalize() {
        if (stream_) {
            aclrtDestroyStream(stream_);
        }
        aclrtResetDevice(0);
        aclFinalize();
    }
};

int main(int argc, char* argv[]) {
    // 获取模型目录路径
    std::string modelDir = "/home/ma-user/work/ErfCustom/examples1/op_model";
    if (argc > 1) {
        modelDir = argv[1];
    }
    
    OmModelExecutor executor(modelDir);
    
    // 初始化
    auto ret = executor.Initialize(0);
    CHECK_RET(ret == SUCCESS, ERROR_LOG("Executor initialize failed"); return FAILED);
    
    auto cases = GetTestCases();
    for (const auto& c : cases) {
        INFO_LOG("Processing case %d", c.id);
        
        std::string inPath = "../input/input_x_" + std::to_string(c.id) + ".bin";
        std::string outPath = "../output/output_out_" + std::to_string(c.id) + ".bin";
        
        ret = executor.ExecuteErfOp(c, inPath, outPath);
        if (ret != SUCCESS) {
            ERROR_LOG("Execute case %d failed", c.id);
            continue;
        }
        
        INFO_LOG("Case %d output saved to %s", c.id, outPath.c_str());
    }
    
    executor.Finalize();
    INFO_LOG("All 50 erf test cases completed using .om models!");
    return SUCCESS;
}