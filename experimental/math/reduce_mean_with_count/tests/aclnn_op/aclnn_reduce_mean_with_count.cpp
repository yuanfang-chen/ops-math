#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>
#include <cstring>
#include <map>
#include <regex>


#include "acl/acl.h"
#include "aclnn_reduce_mean_with_count.h"

#define SUCCESS 0
#define FAILED 1

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)



// --- Utility functions for file I/O and tensor creation ---

bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    fileSize = static_cast<size_t>(size);

    if (fileSize > bufferSize) {
        ERROR_LOG("File size (%zu) is larger than buffer size (%zu). If the use case file has been modified, please add '--build' in your command", fileSize, bufferSize);
        file.close();
        return false;
    }

    if (!file.read(static_cast<char *>(buffer), size)) {
        ERROR_LOG("Failed to read the entire file: %s", filePath.c_str());
        file.close();
        return false;
    }

    file.close();
    return true;
}


bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed, buffer is nullptr.");
        return false;
    }

    size_t lastSlash = filePath.find_last_of('/');
    if (lastSlash != std::string::npos) {
        std::string dirPath = filePath.substr(0, lastSlash);
        std::string cmd = "mkdir -p " + dirPath;
        int ret = system(cmd.c_str());
        if (ret != 0) {
            ERROR_LOG("Failed to create directory: %s", dirPath.c_str());
            return false;
        }
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    const char *data = static_cast<const char *>(buffer);
    size_t bytesWritten = 0;
    const size_t chunkSize = 1024 * 1024 * 1024; // 1GB chunk size

    while (bytesWritten < size) {
        size_t bytesToWrite = std::min(chunkSize, size - bytesWritten);
        ssize_t writeResult = write(fd, data + bytesWritten, bytesToWrite);

        if (writeResult < 0) {
            ERROR_LOG("Write file failed with error.");
            close(fd);
            return false;
        }
        
        bytesWritten += static_cast<size_t>(writeResult);

        if (static_cast<size_t>(writeResult) != bytesToWrite) {
            ERROR_LOG("Partial write occurred. Wrote %zu of %zu bytes.", static_cast<size_t>(writeResult), bytesToWrite);
            break;
        }
    }

    close(fd);

    if (bytesWritten != size) {
        ERROR_LOG("Write file size mismatch. Expected %zu, but wrote %zu.", size, bytesWritten);
        return false;
    }

    return true;
}

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return FAILED);
    return SUCCESS;
}

template <typename T>
int CreateInputTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

int CreateOutputTensor(const std::vector<int64_t> &shape, size_t type_size, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * type_size;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

// --- Helper: Parse Python-style shape dict string: {'name': [(d1, d2)], ...} ---
std::map<std::string, std::vector<int64_t>> ParseOutputShapesStr(const std::string& input) {
    std::map<std::string, std::vector<int64_t>> shapeMap;
    if (input.empty()) return shapeMap;

    // Regex to match: 'name': [(dim1, dim2, ...)]
    std::regex re(R"('(\w+)':\s*\[\(([\d,\s]+)\)\])");
    std::sregex_iterator next(input.begin(), input.end(), re);
    std::sregex_iterator end;

    while (next != end) {
        std::smatch match = *next;
        std::string name = match[1].str();
        std::string dims_str = match[2].str();

        std::vector<int64_t> dims;
        std::regex num_re(R"(\d+)");
        std::sregex_iterator num_next(dims_str.begin(), dims_str.end(), num_re);
        std::sregex_iterator num_end;

        while (num_next != num_end) {
            dims.push_back(std::stoll(num_next->str()));
            num_next++;
        }
        shapeMap[name] = dims;
        next++;
    }
    return shapeMap;
}


int run_case_Test_001(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, -1};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_001_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {64, 64};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {64, 64};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<aclFloat16> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(uint16_t));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT16, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {64, 64};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<aclFloat16> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(uint16_t));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT16, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(uint16_t), &yDeviceAddr, aclDataType::ACL_FLOAT16, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<aclFloat16> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(uint16_t), yDeviceAddr, ySize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_002(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, 1};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_002_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {64, 64};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {64, 64};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {64, 64};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_003(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, 3, 6, 4};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_003_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {2, 13, 17, 19, 5, 3, 7, 11};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {2, 13, 17, 19, 5, 3, 7, 11};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {2, 13, 17, 19, 5, 3, 7, 11};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {13, 17, 3, 11};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {13, 17, 3, 11};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_004(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, 2, 4, -1};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_004_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {13, 5, 31, 11, 7, 19, 23};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {13, 5, 31, 11, 7, 19, 23};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {13, 5, 31, 11, 7, 19, 23};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {5, 11, 19};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {5, 11, 19};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_005(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, 1, -1};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_005_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {27, 64, 7, 65};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {27, 64, 7, 65};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {27, 64, 7, 65};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {7};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {7};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_006(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {-1, -3};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_006_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {27, 8, 2, 13};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {27, 8, 2, 13};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {27, 8, 2, 13};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {54};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {54};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_007(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {-1, -3};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_007_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {72, 8, 2, 13};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {72, 8, 2, 13};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<aclFloat16> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(uint16_t));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT16, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {72, 8, 2, 13};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<aclFloat16> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(uint16_t));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT16, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {144};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(uint16_t), &yDeviceAddr, aclDataType::ACL_FLOAT16, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {144};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<aclFloat16> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(uint16_t), yDeviceAddr, ySize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_008(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {-1, -3};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_008_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {27, 8, 2, 13};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {27, 8, 2, 13};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<float> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(float));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_FLOAT, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {27, 8, 2, 13};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<float> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(float));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_FLOAT, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {54};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(float), &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {54};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<float> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_009(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {-1, -3};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_009_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {27, 8, 1, 13};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {27, 8, 1, 13};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<int16_t> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(uint16_t));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_BF16, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {27, 8, 1, 13};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<int16_t> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(uint16_t));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_BF16, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {27};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(uint16_t), &yDeviceAddr, aclDataType::ACL_BF16, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {27};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<int16_t> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(uint16_t), yDeviceAddr, ySize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_Test_010(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::vector<int64_t> axes = {0, 1, 2, 3, 4};
    aclIntArray* axesAcl = nullptr;
    bool keep_dims = false;

    // Scalar Inputs

    // Tensor Pointers
    void* countDeviceAddr = nullptr;
    aclTensor* countTensor = nullptr;
    void* count_sumDeviceAddr = nullptr;
    aclTensor* count_sumTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/opt/atomgit/ops-math/experimental/math/reduce_mean_with_count/tests";
    std::string defaultDataDir = casePath + "/op_test/reducemeanwithcount_test_010_" + timestamp;

    // Prepare ACL Objects from Attributes
    axesAcl = aclCreateIntArray(axes.data(), axes.size());

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {9007, 27, 8, 2, 13};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count.bin";
        std::vector<int64_t> countShape = {9007, 27, 8, 2, 13};
        if (outputShapes.count("count") > 0) {
            countShape = outputShapes.at("count");
            INFO_LOG("Output Shape Override applied for input count");
        }
        size_t countSize = GetShapeSize(countShape);
        std::vector<int16_t> countHostData(countSize);
        size_t countFileSize = 0;
        ReadFile(finalDataPath, countFileSize, countHostData.data(), countSize * sizeof(uint16_t));
        ret = CreateInputTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_BF16, &countTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'count_sum'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/count_sum.bin";
        std::vector<int64_t> count_sumShape = {9007, 27, 8, 2, 13};
        if (outputShapes.count("count_sum") > 0) {
            count_sumShape = outputShapes.at("count_sum");
            INFO_LOG("Output Shape Override applied for input count_sum");
        }
        size_t count_sumSize = GetShapeSize(count_sumShape);
        std::vector<int16_t> count_sumHostData(count_sumSize);
        size_t count_sumFileSize = 0;
        ReadFile(finalDataPath, count_sumFileSize, count_sumHostData.data(), count_sumSize * sizeof(uint16_t));
        ret = CreateInputTensor(count_sumHostData, count_sumShape, &count_sumDeviceAddr, aclDataType::ACL_BF16, &count_sumTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) {
            yShape = outputShapes.at("y");
            INFO_LOG("Output Shape Override applied for output y");
        }
        ret = CreateOutputTensor(yShape, sizeof(uint16_t), &yDeviceAddr, aclDataType::ACL_BF16, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnReduceMeanWithCountGetWorkspaceSize(xTensor, countTensor, count_sumTensor, axesAcl, keep_dims, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnReduceMeanWithCount(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {1};
        if (outputShapes.count("y") > 0) { yShape = outputShapes.at("y"); }
        size_t ySize = GetShapeSize(yShape);
        std::vector<int16_t> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(uint16_t), yDeviceAddr, ySize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (countTensor) aclDestroyTensor(countTensor);
    if (countDeviceAddr) aclrtFree(countDeviceAddr);
    if (count_sumTensor) aclDestroyTensor(count_sumTensor);
    if (count_sumDeviceAddr) aclrtFree(count_sumDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (axesAcl) aclDestroyIntArray(axesAcl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    std::string case_name;
    std::string timestamp;
    std::string output_shapes_str;

    // Robust argument parsing
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case_name") == 0 && i + 1 < argc) {
            case_name = argv[++i];
        } else if (strcmp(argv[i], "--timestamp") == 0 && i + 1 < argc) {
            timestamp = argv[++i];
        } else if (strcmp(argv[i], "--output_shapes") == 0 && i + 1 < argc) {
            output_shapes_str = argv[++i];
        }
    }

    if (case_name.empty() || timestamp.empty()) {
        std::cout << "Usage: " << argv[0] << " --case_name <case> --timestamp <ts> [--output_shapes <dict_str>]" << std::endl;
        return FAILED;
    }

    // Parse Output Shapes
    auto outputShapes = ParseOutputShapesStr(output_shapes_str);
    auto ret = FAILED;

    if (case_name == "Test_001") {
        INFO_LOG("Running case: Test_001");
        ret = run_case_Test_001(timestamp, outputShapes);
    }
    else if (case_name == "Test_002") {
        INFO_LOG("Running case: Test_002");
        ret = run_case_Test_002(timestamp, outputShapes);
    }
    else if (case_name == "Test_003") {
        INFO_LOG("Running case: Test_003");
        ret = run_case_Test_003(timestamp, outputShapes);
    }
    else if (case_name == "Test_004") {
        INFO_LOG("Running case: Test_004");
        ret = run_case_Test_004(timestamp, outputShapes);
    }
    else if (case_name == "Test_005") {
        INFO_LOG("Running case: Test_005");
        ret = run_case_Test_005(timestamp, outputShapes);
    }
    else if (case_name == "Test_006") {
        INFO_LOG("Running case: Test_006");
        ret = run_case_Test_006(timestamp, outputShapes);
    }
    else if (case_name == "Test_007") {
        INFO_LOG("Running case: Test_007");
        ret = run_case_Test_007(timestamp, outputShapes);
    }
    else if (case_name == "Test_008") {
        INFO_LOG("Running case: Test_008");
        ret = run_case_Test_008(timestamp, outputShapes);
    }
    else if (case_name == "Test_009") {
        INFO_LOG("Running case: Test_009");
        ret = run_case_Test_009(timestamp, outputShapes);
    }
    else if (case_name == "Test_010") {
        INFO_LOG("Running case: Test_010");
        ret = run_case_Test_010(timestamp, outputShapes);
    }
    else {
        ERROR_LOG("Unknown case name: %s", case_name.c_str());
    }

    // 3. PRINT FINAL STATUS
    if (ret == SUCCESS) {
        INFO_LOG("Successfully generated output for '%s' !", case_name.c_str());
    } else {
        ERROR_LOG("Failed to generate output for '%s' !", case_name.c_str());
    }
    return ret;
}