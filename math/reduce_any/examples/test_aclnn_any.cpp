/**
 * 本示例用于展示当前本地 ReduceAny 自定义算子的二段式 aclnn 调用方式。
 * 目录命名与 ops-math 保持一致，方便后续直接迁入 examples/。
 */

#include "acl/acl.h"
#include "aclnn_any.h"

#include <cstdio>
#include <vector>

#define CHECK_RET(cond, ret_stmt) \
    do { \
        if (!(cond)) { \
            ret_stmt; \
        } \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

static int Init(int32_t device_id, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(device_id);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return ACL_SUCCESS;
}

template <typename T>
static int CreateAclTensor(const std::vector<T> &host_data,
                           const std::vector<int64_t> &shape,
                           void **device_addr,
                           aclDataType data_type,
                           aclTensor **tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(device_addr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*device_addr, size, host_data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }

    *tensor = aclCreateTensor(shape.data(),
                              shape.size(),
                              data_type,
                              strides.data(),
                              0,
                              ACL_FORMAT_ND,
                              shape.data(),
                              shape.size(),
                              *device_addr);
    return (*tensor == nullptr) ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

int main()
{
    constexpr int32_t device_id = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(device_id, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<uint8_t> x_host = {0, 1, 0, 0, 0, 1};
    std::vector<int64_t> x_shape = {2, 3};
    std::vector<int64_t> axes_data = {1};
    std::vector<uint8_t> y_host = {0, 0};
    std::vector<int64_t> y_shape = {2};

    void *x_dev = nullptr;
    void *y_dev = nullptr;
    aclTensor *x = nullptr;
    aclTensor *y = nullptr;
    aclIntArray *axes = nullptr;

    ret = CreateAclTensor(x_host, x_shape, &x_dev, ACL_BOOL, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(y_host, y_shape, &y_dev, ACL_BOOL, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    axes = aclCreateIntArray(axes_data.data(), axes_data.size());
    CHECK_RET(axes != nullptr, return ACL_ERROR_FAILURE);

    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    ret = aclnnAnyGetWorkspaceSize(x, axes, false, y, &workspace_size, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void *workspace = nullptr;
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnAny(workspace, workspace_size, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(y_host.data(),
                      y_host.size() * sizeof(uint8_t),
                      y_dev,
                      y_host.size() * sizeof(uint8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    for (size_t i = 0; i < y_host.size(); ++i) {
        std::printf("y[%zu] = %u\n", i, static_cast<unsigned>(y_host[i]));
    }

    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyIntArray(axes);
    aclrtFree(x_dev);
    aclrtFree(y_dev);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return ACL_SUCCESS;
}
