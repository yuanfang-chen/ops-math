#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>

#include "acl/acl.h"
#include "aclnn_erf_custom.h"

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

/* 50 组测试用例：shape/dtype 与原 SwiGlu 完全一致，仅去掉 dim */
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

/* 以下文件读写、内存管理、tensor 创建等函数与 SwiGlu 版本完全一致 */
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

int Init(int32_t deviceId, aclrtStream *stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclInit failed: %d", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtSetDevice failed: %d", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtCreateStream failed: %d", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape,
                    void **deviceAddr, aclDataType dataType, aclTensor **tensor) {
    size_t size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMalloc failed: %d", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclrtMemcpy failed: %d", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, ERROR_LOG("Init failed"); return FAILED);

    auto cases = GetTestCases();
    for (const auto &c : cases) {
        INFO_LOG("Processing case %d", c.id);
        size_t elemCount = GetShapeSize(c.shape);
        size_t byteSize = elemCount * ((c.dtype == ACL_FLOAT16) ? sizeof(uint16_t) : sizeof(float));

        std::vector<uint16_t> input16, output16;
        std::vector<float> input32, output32;
        void *inDev = nullptr, *outDev = nullptr;
        aclTensor *inT = nullptr, *outT = nullptr;

        std::string inPath = "../input/input_x_" + std::to_string(c.id) + ".bin";
        std::string outPath = "../output/output_out_" + std::to_string(c.id) + ".bin";

        if (c.dtype == ACL_FLOAT16) {
            input16.resize(elemCount);
            output16.resize(elemCount, 0);
            size_t fs;
            CHECK_RET(ReadFile(inPath, fs, input16.data(), byteSize), continue);
            CHECK_RET(CreateAclTensor(input16, c.shape, &inDev, ACL_FLOAT16, &inT), continue);
            CHECK_RET(CreateAclTensor(output16, c.shape, &outDev, ACL_FLOAT16, &outT), continue);
        } else {
            input32.resize(elemCount);
            output32.resize(elemCount, 0);
            size_t fs;
            CHECK_RET(ReadFile(inPath, fs, input32.data(), byteSize), continue);
            CHECK_RET(CreateAclTensor(input32, c.shape, &inDev, ACL_FLOAT, &inT), continue);
            CHECK_RET(CreateAclTensor(output32, c.shape, &outDev, ACL_FLOAT, &outT), continue);
        }

        uint64_t wsSize = 0;
        aclOpExecutor *exec = nullptr;
        ret = aclnnErfCustomGetWorkspaceSize(inT, outT, &wsSize, &exec);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("GetWorkspaceSize failed: %d", ret); continue);

        void *wsAddr = nullptr;
        if (wsSize) {
            ret = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("Malloc workspace failed: %d", ret); continue);
        }

        ret = aclnnErfCustom(wsAddr, wsSize, exec, stream);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclnnErfCustom failed: %d", ret); continue);

        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("SyncStream failed: %d", ret); continue);

        if (c.dtype == ACL_FLOAT16) {
            CHECK_RET(aclrtMemcpy(output16.data(), byteSize, outDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, ;);
            WriteFile(outPath, output16.data(), byteSize);
        } else {
            CHECK_RET(aclrtMemcpy(output32.data(), byteSize, outDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, ;);
            WriteFile(outPath, output32.data(), byteSize);
        }
        INFO_LOG("Case %d output saved to %s", c.id, outPath.c_str());

        aclDestroyTensor(inT);
        aclDestroyTensor(outT);
        aclrtFree(inDev);
        aclrtFree(outDev);
        if (wsSize) aclrtFree(wsAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    INFO_LOG("All 50 erf test cases completed!");
    return SUCCESS;
}