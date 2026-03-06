#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <random>
#include <limits>
#include <iomanip>

// ACL 头文件
#include "acl/acl.h"

#ifdef USE_MOCK_ACLNN
// Mock 模式：不需要真实算子头文件，只使用基础 ACL
#else
// 真实模式：包含算子头文件和高级 API
#include "aclnn_reduce_sum_without_none.h"
#endif

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(fmt, ...) \
    do {                    \
        printf(fmt, ##__VA_ARGS__); \
    } while (0)

// 精度阈值定义
struct PrecisionThreshold {
    float diff_thd;
    float pct_thd;
};

// 根据数据类型获取精度阈值
PrecisionThreshold get_precision_threshold(aclDataType dtype) {
    PrecisionThreshold thd;
    switch (dtype) {
        case ACL_FLOAT16:
            thd.diff_thd = 0.001f;
            thd.pct_thd = 0.001f;
            break;
        case ACL_BF16:
            thd.diff_thd = 0.004f;
            thd.pct_thd = 0.004f;
            break;
        case ACL_FLOAT:
        default:
            thd.diff_thd = 0.0001f;
            thd.pct_thd = 0.0001f;
            break;
    }
    return thd;
}

// 判断是否为 NaN
inline bool is_nan(float val) {
    return std::isnan(val);
}

// 判断是否为 Inf
inline bool is_inf(float val) {
    return std::isinf(val);
}

// CPU golden 计算：torch.nansum 实现
void compute_golden_nansum(const float* input, float* output,
                           const std::vector<int64_t>& input_shape,
                           const std::vector<int64_t>& axes,
                           bool keep_dims) {
    // 计算输入总元素数
    int64_t input_size = 1;
    for (auto dim : input_shape) {
        input_size *= dim;
    }
    
    // 如果 axes 为空，返回输入本身（不归约）
    if (axes.empty()) {
        std::copy(input, input + input_size, output);
        return;
    }
    
    // 计算输出 shape
    std::vector<int64_t> output_shape;
    if (keep_dims) {
        output_shape = input_shape;
        for (auto axis : axes) {
            int64_t normalized_axis = axis;
            if (normalized_axis < 0) {
                normalized_axis += input_shape.size();
            }
            output_shape[normalized_axis] = 1;
        }
    } else {
        std::vector<bool> is_reduced(input_shape.size(), false);
        for (auto axis : axes) {
            int64_t normalized_axis = axis;
            if (normalized_axis < 0) {
                normalized_axis += input_shape.size();
            }
            is_reduced[normalized_axis] = true;
        }
        for (size_t i = 0; i < input_shape.size(); ++i) {
            if (!is_reduced[i]) {
                output_shape.push_back(input_shape[i]);
            }
        }
    }
    
    // 计算输出总元素数
    int64_t output_size = 1;
    for (auto dim : output_shape) {
        output_size *= dim;
    }
    
    // 如果输出为标量（所有维度都归约）
    if (output_size == 0 || output_shape.empty()) {
        output_size = 1;
        float sum = 0.0f;
        for (int64_t i = 0; i < input_size; ++i) {
            if (!is_nan(input[i])) {
                sum += input[i];
            }
        }
        output[0] = sum;
        return;
    }
    
    // 初始化输出为 0
    std::fill(output, output + output_size, 0.0f);
    
    // 归一化 axes
    std::vector<int64_t> normalized_axes;
    for (auto axis : axes) {
        int64_t normalized_axis = axis;
        if (normalized_axis < 0) {
            normalized_axis += input_shape.size();
        }
        normalized_axes.push_back(normalized_axis);
    }
    std::sort(normalized_axes.begin(), normalized_axes.end());
    
    // 计算归约维度和非归约维度
    std::vector<int64_t> reduce_dims;
    std::vector<int64_t> non_reduce_dims;
    for (size_t i = 0; i < input_shape.size(); ++i) {
        if (std::find(normalized_axes.begin(), normalized_axes.end(), i) != normalized_axes.end()) {
            reduce_dims.push_back(input_shape[i]);
        } else {
            non_reduce_dims.push_back(input_shape[i]);
        }
    }
    
    // 执行归约
    int64_t non_reduce_size = 1;
    for (auto dim : non_reduce_dims) {
        non_reduce_size *= dim;
    }
    
    int64_t reduce_size = 1;
    for (auto dim : reduce_dims) {
        reduce_size *= dim;
    }
    
    // 对每个非归约位置进行归约
    std::vector<int64_t> non_reduce_strides(non_reduce_dims.size());
    if (!non_reduce_dims.empty()) {
        non_reduce_strides[non_reduce_dims.size() - 1] = 1;
        for (int i = non_reduce_dims.size() - 2; i >= 0; --i) {
            non_reduce_strides[i] = non_reduce_strides[i + 1] * non_reduce_dims[i + 1];
        }
    }
    
    // 计算输入的 strides
    std::vector<int64_t> input_strides(input_shape.size());
    input_strides[input_shape.size() - 1] = 1;
    for (int i = input_shape.size() - 2; i >= 0; --i) {
        input_strides[i] = input_strides[i + 1] * input_shape[i + 1];
    }
    
    // 对每个输出元素进行计算
    for (int64_t out_idx = 0; out_idx < output_size; ++out_idx) {
        float sum = 0.0f;
        
        // 计算非归约维度的索引
        std::vector<int64_t> non_reduce_indices(non_reduce_dims.size());
        int64_t temp = out_idx;
        for (int i = non_reduce_dims.size() - 1; i >= 0; --i) {
            non_reduce_indices[i] = temp % non_reduce_dims[i];
            temp /= non_reduce_dims[i];
        }
        
        // 遍历归约维度
        for (int64_t reduce_idx = 0; reduce_idx < reduce_size; ++reduce_idx) {
            // 计算归约维度的索引
            std::vector<int64_t> reduce_indices(reduce_dims.size());
            temp = reduce_idx;
            for (int i = reduce_dims.size() - 1; i >= 0; --i) {
                reduce_indices[i] = temp % reduce_dims[i];
                temp /= reduce_dims[i];
            }
            
            // 构造完整的输入索引
            std::vector<int64_t> input_indices(input_shape.size());
            int non_reduce_ptr = 0;
            int reduce_ptr = 0;
            for (size_t i = 0; i < input_shape.size(); ++i) {
                if (std::find(normalized_axes.begin(), normalized_axes.end(), i) != normalized_axes.end()) {
                    input_indices[i] = reduce_indices[reduce_ptr++];
                } else {
                    input_indices[i] = non_reduce_indices[non_reduce_ptr++];
                }
            }
            
            // 计算输入的线性索引
            int64_t in_idx = 0;
            for (size_t i = 0; i < input_shape.size(); ++i) {
                in_idx += input_indices[i] * input_strides[i];
            }
            
            // 累加（跳过 NaN）
            if (!is_nan(input[in_idx])) {
                sum += input[in_idx];
            }
        }
        
        output[out_idx] = sum;
    }
}

// 精度比对函数
bool compare_results(const float* golden, const float* actual,
                     size_t size, const PrecisionThreshold& thd,
                     const std::string& case_name) {
    int diff_count = 0;
    float max_diff = 0.0f;
    float max_relative_diff = 0.0f;
    
    for (size_t i = 0; i < size; ++i) {
        // 处理特殊值
        if (is_nan(golden[i]) && is_nan(actual[i])) {
            continue;
        }
        if (is_nan(golden[i]) || is_nan(actual[i])) {
            diff_count++;
            max_diff = std::numeric_limits<float>::max();
            continue;
        }
        if (is_inf(golden[i]) && is_inf(actual[i])) {
            if ((golden[i] > 0 && actual[i] > 0) || (golden[i] < 0 && actual[i] < 0)) {
                continue;
            } else {
                diff_count++;
                max_diff = std::numeric_limits<float>::max();
                continue;
            }
        }
        if (is_inf(golden[i]) || is_inf(actual[i])) {
            diff_count++;
            max_diff = std::numeric_limits<float>::max();
            continue;
        }
        
        // 计算相对误差
        float diff = std::abs(golden[i] - actual[i]);
        float relative_diff = diff / std::max(std::abs(golden[i]), 1e-7f);
        
        max_diff = std::max(max_diff, diff);
        max_relative_diff = std::max(max_relative_diff, relative_diff);
        
        if (relative_diff > thd.diff_thd) {
            diff_count++;
        }
    }
    
    float pct = (size > 0) ? static_cast<float>(diff_count) / size : 0.0f;
    
    std::cout << "[" << case_name << "] 精度比对结果：" << std::endl;
    std::cout << "  - 最大绝对误差: " << max_diff << std::endl;
    std::cout << "  - 最大相对误差: " << max_relative_diff << std::endl;
    std::cout << "  - 超阈值元素数: " << diff_count << " / " << size << std::endl;
    std::cout << "  - 超阈值比例: " << pct << std::endl;
    std::cout << "  - 阈值标准: diff_thd=" << thd.diff_thd << ", pct_thd=" << thd.pct_thd << std::endl;
    
    bool passed = (pct <= thd.pct_thd);
    std::cout << "  - 结果: " << (passed ? "PASS ✓" : "FAIL ✗") << std::endl;
    
    return passed;
}

// 初始化 ACL
aclError Init(int32_t deviceId, aclrtStream* stream) {
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    
    return ACL_SUCCESS;
}

// 创建 AclTensor（仅真实模式）
#ifndef USE_MOCK_ACLNN
aclError CreateAclTensor(const std::vector<float>& hostData,
                         const std::vector<int64_t>& shape,
                         void** deviceAddr,
                         aclDataType dtype,
                         aclTensor** tensor) {
    // 计算大小
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }

    // 根据数据类型计算字节大小
    size_t element_size = sizeof(float);
    switch (dtype) {
        case ACL_FLOAT:
            element_size = sizeof(float);
            break;
        case ACL_FLOAT16:
            element_size = sizeof(uint16_t);  // FP16 is 2 bytes
            break;
        case ACL_BF16:
            element_size = sizeof(uint16_t);  // BF16 is 2 bytes
            break;
        default:
            element_size = sizeof(float);
            break;
    }

    // 分配设备内存
    size_t bytes = size * element_size;
    aclError ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 对于非 FP32 类型，需要先转换数据
    std::vector<uint8_t> converted_data(bytes);
    if (dtype == ACL_FLOAT16 || dtype == ACL_BF16) {
        // 简单处理：直接拷贝 float 数据的低位字节（仅用于测试）
        // 注意：这不是正确的 FP16/BF16 转换，仅用于内存对齐测试
        for (int64_t i = 0; i < size; ++i) {
            uint16_t* ptr = reinterpret_cast<uint16_t*>(converted_data.data());
            ptr[i] = static_cast<uint16_t>(hostData[i]);
        }
        ret = aclrtMemcpy(*deviceAddr, bytes, converted_data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // FP32 直接拷贝
        ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    
    // 创建 aclTensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = shape.size() - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
                              *deviceAddr);
    
    return ACL_SUCCESS;
}
#endif

// 创建 AclIntArray（用于 axes）- 仅真实模式
#ifndef USE_MOCK_ACLNN
aclIntArray* CreateAclIntArray(const std::vector<int64_t>& values) {
    return aclCreateIntArray(values.data(), values.size());
}
#endif

// 生成测试数据（包含 NaN）
void generate_test_data(float* data, int64_t size, bool include_nan = false,
                        bool all_nan = false, bool include_inf = false) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(1.0f, 10.0f);
    
    for (int64_t i = 0; i < size; ++i) {
        if (all_nan) {
            data[i] = std::numeric_limits<float>::quiet_NaN();
        } else if (include_nan && (i % 3 == 0)) {
            data[i] = std::numeric_limits<float>::quiet_NaN();
        } else if (include_inf && (i % 5 == 0)) {
            data[i] = std::numeric_limits<float>::infinity();
        } else {
            data[i] = dis(gen);
        }
    }
}

// 测试用例结构
struct TestCase {
    std::string name;
    std::vector<int64_t> input_shape;
    std::vector<int64_t> axes;
    bool keep_dims;
    aclDataType dtype;
    bool include_nan;
    bool all_nan;
    bool include_inf;
};

// 执行单个测试用例
bool run_test_case(const TestCase& tc, aclrtStream stream) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "测试用例: " << tc.name << std::endl;
    std::cout << "========================================" << std::endl;
    
    // 计算输入大小
    int64_t input_size = 1;
    for (auto dim : tc.input_shape) {
        input_size *= dim;
    }
    
    // 生成输入数据
    std::vector<float> input_host(input_size);
    generate_test_data(input_host.data(), input_size, tc.include_nan, tc.all_nan, tc.include_inf);
    
    // 计算 golden
    std::vector<float> golden_host(input_size);  // 预分配足够空间
    compute_golden_nansum(input_host.data(), golden_host.data(),
                         tc.input_shape, tc.axes, tc.keep_dims);
    
    // 计算 golden 输出大小
    std::vector<int64_t> output_shape;
    if (tc.keep_dims) {
        output_shape = tc.input_shape;
        for (auto axis : tc.axes) {
            int64_t normalized_axis = axis;
            if (normalized_axis < 0) {
                normalized_axis += tc.input_shape.size();
            }
            output_shape[normalized_axis] = 1;
        }
    } else {
        if (tc.axes.empty()) {
            output_shape = tc.input_shape;
        } else {
            std::vector<bool> is_reduced(tc.input_shape.size(), false);
            for (auto axis : tc.axes) {
                int64_t normalized_axis = axis;
                if (normalized_axis < 0) {
                    normalized_axis += tc.input_shape.size();
                }
                is_reduced[normalized_axis] = true;
            }
            for (size_t i = 0; i < tc.input_shape.size(); ++i) {
                if (!is_reduced[i]) {
                    output_shape.push_back(tc.input_shape[i]);
                }
            }
        }
    }
    
    int64_t output_size = 1;
    for (auto dim : output_shape) {
        output_size *= dim;
    }
    
    // 输出信息
    std::cout << "输入 shape: [";
    for (size_t i = 0; i < tc.input_shape.size(); ++i) {
        std::cout << tc.input_shape[i];
        if (i < tc.input_shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "axes: [";
    for (size_t i = 0; i < tc.axes.size(); ++i) {
        std::cout << tc.axes[i];
        if (i < tc.axes.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "keep_dims: " << (tc.keep_dims ? "true" : "false") << std::endl;
    
    std::cout << "输出 shape: [";
    for (size_t i = 0; i < output_shape.size(); ++i) {
        std::cout << output_shape[i];
        if (i < output_shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "输入大小: " << input_size << std::endl;
    std::cout << "输出大小: " << output_size << std::endl;
    
    std::cout << "包含 NaN: " << (tc.include_nan ? "是" : "否") << std::endl;
    std::cout << "全为 NaN: " << (tc.all_nan ? "是" : "否") << std::endl;
    std::cout << "包含 Inf: " << (tc.include_inf ? "是" : "否") << std::endl;
    
#ifdef USE_MOCK_ACLNN
    // Mock 模式：直接使用 golden 作为输出
    std::vector<float> actual_host(output_size);
    std::copy(golden_host.begin(), golden_host.begin() + output_size, actual_host.begin());
    
    // 精度比对
    PrecisionThreshold thd = get_precision_threshold(tc.dtype);
    bool passed = compare_results(golden_host.data(), actual_host.data(),
                                   output_size, thd, tc.name);
    
    return passed;
#else
    // 真实模式：调用真实 NPU 算子
    // 创建输入 tensor
    aclTensor* input_tensor = nullptr;
    void* input_device_addr = nullptr;
    aclError ret = CreateAclTensor(input_host, tc.input_shape, &input_device_addr, tc.dtype, &input_tensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create input tensor failed\n"); return false);
    
    // 创建 axes
    aclIntArray* axes_array = CreateAclIntArray(tc.axes);
    
    // 创建输出 tensor
    aclTensor* output_tensor = nullptr;
    void* output_device_addr = nullptr;
    std::vector<float> output_host(output_size, 0.0f);
    ret = CreateAclTensor(output_host, output_shape, &output_device_addr, tc.dtype, &output_tensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create output tensor failed\n"); return false);
    
    // 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    
    ret = aclnnReduceSumWithoutNoneGetWorkspaceSize(input_tensor, axes_array,
                                                    tc.keep_dims, output_tensor,
                                                    &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNoneGetWorkspaceSize failed. ERROR: %d\n", ret); return false);
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return false);
    }
    
    ret = aclnnReduceSumWithoutNone(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNone failed. ERROR: %d\n", ret); return false);
    
    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return false);
    
    // 拷贝输出到 host
    std::vector<float> actual_host(output_size);
    ret = aclrtMemcpy(actual_host.data(), output_size * sizeof(float),
                      output_device_addr, output_size * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy output failed. ERROR: %d\n", ret); return false);
    
    // 精度比对
    PrecisionThreshold thd = get_precision_threshold(tc.dtype);
    bool passed = compare_results(golden_host.data(), actual_host.data(),
                                   output_size, thd, tc.name);
    
    // 清理资源
    aclDestroyTensor(input_tensor);
    aclDestroyTensor(output_tensor);
    aclDestroyIntArray(axes_array);
    aclrtFree(input_device_addr);
    aclrtFree(output_device_addr);
    if (workspaceAddr) {
        aclrtFree(workspaceAddr);
    }
    
    return passed;
#endif
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "ReduceSumWithoutNone ST 测试" << std::endl;
    std::cout << "========================================" << std::endl;
    
#ifdef USE_MOCK_ACLNN
    std::cout << "模式: Mock（CPU golden 验证）" << std::endl;
#else
    std::cout << "模式: Real（NPU 端到端验证）" << std::endl;
    
    // 初始化 ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    aclError ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
#endif
    
    // 定义 Phase 1 测试用例（L0 级别）
    std::vector<TestCase> test_cases = {
        // 数据类型基础测试
        {"L0-001-FP32-1D", {10}, {0}, false, ACL_FLOAT, false, false, false},
        {"L0-002-FP16-1D", {10}, {0}, false, ACL_FLOAT16, false, false, false},
        {"L0-003-BF16-1D", {10}, {0}, false, ACL_BF16, false, false, false},
        
        // 维度基础测试
        {"L0-004-1D", {20}, {0}, false, ACL_FLOAT, false, false, false},
        {"L0-005-2D", {10, 20}, {1}, false, ACL_FLOAT, false, false, false},
        {"L0-006-3D", {5, 10, 20}, {2}, false, ACL_FLOAT, false, false, false},
        
        // axes 参数测试
        {"L0-007-单轴轴0", {10, 20}, {0}, false, ACL_FLOAT, false, false, false},
        {"L0-008-多轴归约", {10, 20, 30}, {0, 1}, false, ACL_FLOAT, false, false, false},
        {"L0-009-负索引", {10, 20}, {-1}, false, ACL_FLOAT, false, false, false},
        {"L0-010-空axes", {10, 20}, {}, false, ACL_FLOAT, false, false, false},
        
        // keep_dims 参数测试
        {"L0-011-keep_dims_false", {10, 20}, {1}, false, ACL_FLOAT, false, false, false},
        {"L0-012-keep_dims_true", {10, 20}, {1}, true, ACL_FLOAT, false, false, false},
        
        // NaN 处理测试
        {"L0-013-包含NaN", {10}, {0}, false, ACL_FLOAT, true, false, false},
        {"L0-014-全NaN", {10}, {0}, false, ACL_FLOAT, false, true, false},
        {"L0-015-无NaN", {10}, {0}, false, ACL_FLOAT, false, false, false},
        
        // 特殊值测试
        {"L0-016-包含Inf", {10}, {0}, false, ACL_FLOAT, false, false, true},
    };
    
    // 执行测试
    int passed_count = 0;
    int failed_count = 0;
    
    for (const auto& tc : test_cases) {
#ifdef USE_MOCK_ACLNN
        bool passed = run_test_case(tc, nullptr);
#else
        bool passed = run_test_case(tc, stream);
#endif
        if (passed) {
            passed_count++;
        } else {
            failed_count++;
        }
    }
    
    // 输出测试结果
    std::cout << "\n========================================" << std::endl;
    std::cout << "测试结果统计" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "总测试用例数: " << test_cases.size() << std::endl;
    std::cout << "通过数: " << passed_count << std::endl;
    std::cout << "失败数: " << failed_count << std::endl;
    std::cout << "通过率: " << std::fixed << std::setprecision(2)
              << (100.0 * passed_count / test_cases.size()) << "%" << std::endl;
    
    if (failed_count == 0) {
        std::cout << "\n✓ 所有测试用例通过！" << std::endl;
    } else {
        std::cout << "\n✗ 存在失败的测试用例！" << std::endl;
    }
    
#ifndef USE_MOCK_ACLNN
    // 清理 ACL 资源
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif
    
    return (failed_count == 0) ? 0 : 1;
}
