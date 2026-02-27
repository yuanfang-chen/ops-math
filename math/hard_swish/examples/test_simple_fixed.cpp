#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_hard_swish.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

int main() {
  std::cout << "=== 简化测试（大数组） ===" << std::endl;
  
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "aclInit failed: " << ret << std::endl; return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "aclrtSetDevice failed: " << ret << std::endl; return ret);
  ret = aclrtCreateStream(&stream);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "aclrtCreateStream failed: " << ret << std::endl; return ret);

  // 使用更大的数据量，避免边界情况
  std::vector<int64_t> selfShape = {1024};  // 更大的数据量
  std::vector<int64_t> outShape = {1024};

  void* selfDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;

  aclTensor* self = nullptr;
  aclTensor* out = nullptr;

  // 创建输入数据（全为 1.0，避免特殊值）
  std::vector<float> selfHostData(1024, 1.0f);
  std::vector<float> outHostData(1024, 0.0f);

  std::cout << "创建输入 tensor（1024个元素，全为1.0）..." << std::endl;
  
  // 创建输入 tensor
  auto size = 1024 * sizeof(float);
  ret = aclrtMalloc(&selfDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "malloc input failed: " << ret << std::endl; return ret);
  ret = aclrtMemcpy(selfDeviceAddr, size, selfHostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "memcpy input failed: " << ret << std::endl; return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  self = aclCreateTensor(selfShape.data(), selfShape.size(), aclDataType::ACL_FLOAT, 
                         strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                         selfShape.data(), selfShape.size(), selfDeviceAddr);
  CHECK_RET(self != nullptr, std::cout << "create input tensor failed" << std::endl; return -1);

  std::cout << "创建输出 tensor..." << std::endl;
  
  // 创建输出 tensor
  ret = aclrtMalloc(&outDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "malloc output failed: " << ret << std::endl; return ret);
  ret = aclrtMemcpy(outDeviceAddr, size, outHostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, std::cout << "memcpy output failed: " << ret << std::endl; return ret);

  out = aclCreateTensor(outShape.data(), outShape.size(), aclDataType::ACL_FLOAT,
                        strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                        outShape.data(), outShape.size(), outDeviceAddr);
  CHECK_RET(out != nullptr, std::cout << "create output tensor failed" << std::endl; return -1);

  std::cout << "调用 aclnnHardSwishGetWorkspaceSize..." << std::endl;
  
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnHardSwishGetWorkspaceSize(self, out, &workspaceSize, &executor);
  std::cout << "  返回值: " << ret << std::endl;
  std::cout << "  workspaceSize: " << workspaceSize << std::endl;
  
  if (ret != ACL_SUCCESS) {
    std::cout << "❌ GetWorkspaceSize 失败" << std::endl;
    return ret;
  }

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "malloc workspace failed: " << ret << std::endl; return ret);
  }

  std::cout << "调用 aclnnHardSwish..." << std::endl;
  ret = aclnnHardSwish(workspaceAddr, workspaceSize, executor, stream);
  std::cout << "  返回值: " << ret << std::endl;
  
  if (ret != ACL_SUCCESS) {
    std::cout << "❌ aclnnHardSwish 调用失败" << std::endl;
    return ret;
  }

  std::cout << "同步流..." << std::endl;
  ret = aclrtSynchronizeStream(stream);
  std::cout << "  返回值: " << ret << std::endl;
  
  if (ret != ACL_SUCCESS) {
    std::cout << "\n❌❌❌ 同步失败！错误码: " << ret << std::endl;
    std::cout << "\n这可能是因为：" << std::endl;
    std::cout << "1. 内核执行时发生异常（内存访问、除零等）" << std::endl;
    std::cout << "2. Tiling 参数不正确" << std::endl;
    std::cout << "3. 数据类型不匹配" << std::endl;
  } else {
    std::cout << "✅ 成功！" << std::endl;
    
    // 读取结果
    std::vector<float> resultData(1024);
    ret = aclrtMemcpy(resultData.data(), size, outDeviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret == ACL_SUCCESS) {
      std::cout << "\n前10个结果：" << std::endl;
      for (int i = 0; i < 10 && i < 1024; i++) {
        std::cout << "  result[" << i << "] = " << resultData[i] << std::endl;
      }
    }
  }

  aclDestroyTensor(self);
  aclDestroyTensor(out);
  aclrtFree(selfDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  
  return ret;
}
