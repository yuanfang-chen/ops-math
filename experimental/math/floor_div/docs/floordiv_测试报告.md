# `aclnn_floor_div` 测试报告

## 1. 测试概述

本报告基于示例源码 `test_aclnn_floor_div.cpp` 与一次完整的示例运行日志，记录 `aclnn_floor_divide` / `aclnn_floor_divides` 接口在不同输入场景下的功能正确性验证情况。  
本次测试覆盖：

- `float32` 张量 / 张量逐元素整除并向下取整（包含正负数场景）；
- `float32` 张量 / 张量广播整除并向下取整（二维与高维广播）；
- `float32` 张量 / 标量整除并向下取整（`aclnnFloorDivides` 接口）；
- `int32` 张量 / 张量整除（正整数场景，与 C 语言整除结果一致）；
- `int32` 张量 / 张量广播整除。

所有测试用例均成功通过，整体结果为 `All aclnn_floor_div examples PASS`。

---

## 2. 测试环境

本测试依托 AscendCL 示例工程，通过 `build.sh` 脚本在自定义 vendor 模式下运行示例，相关信息如下：

- **执行命令**：

  ```bash
  bash build.sh --run_example floor_div eager cust --vendor_name=custom
  ```

- **示例源文件**：`../experimental/math/floor_div/examples/test_aclnn_floor_div.cpp`
- **AscendCL 接口**：
  - 设备与上下文管理：`aclInit` / `aclrtSetDevice` / `aclrtCreateStream` / `aclrtDestroyStream` / `aclrtResetDevice` / `aclFinalize`
  - 张量创建：`aclCreateTensor`、`aclrtMalloc`、`aclrtMemcpy`
  - 标量创建：`aclCreateScalar` / `aclDestroyScalar`
  - FloorDiv 核心算子：
    - `aclnnFloorDivideGetWorkspaceSize` + `aclnnFloorDivide`
    - `aclnnFloorDividesGetWorkspaceSize` + `aclnnFloorDivides`

> 注：具体 CANN 版本号与操作系统版本依实际部署环境为准，本报告不做展开。

---

## 3. 测试用例设计

### 3.1 公共测试流程

全部用例均遵循如下通用流程：

1. **初始化**：
   - 调用 `Init(deviceId, &stream)` 完成 `aclInit`、`aclrtSetDevice`、`aclrtCreateStream`。

2. **构造 Host 数据与期望结果**：
   - 使用 `std::vector` 构造输入张量（或标量）数据；
   - 通过 C++ `std::floor`（对 `float32`）或整除运算（对 `int32`）在 Host 端计算期望输出：
     - 浮点场景：`expect[i] = floor(self[i] / other[i])` 或 `floor(self[i] / scalar)`；
     - 整型场景：正整数下 `self[i] / other[i]` 与数学意义上的向下取整结果一致。

3. **构造 Device 张量与标量**：
   - 通过 `CreateAclTensor`（模板函数）在 Device 端分配内存并拷贝 Host 数据，创建 ND 连续 `aclTensor`；
   - 输出张量通过 `CreateOutputTensor` 仅分配 Device 内存并创建 `aclTensor`；
   - 标量场景使用 `aclCreateScalar` 创建 `aclScalar`。

4. **获取 Workspace 并执行算子**：
   - 调用 `aclnnFloorDivideGetWorkspaceSize` 或 `aclnnFloorDividesGetWorkspaceSize` 获取 `workspaceSize` 与 `aclOpExecutor`；
   - 若 `workspaceSize > 0`，通过 `aclrtMalloc` 分配工作空间；
   - 调用 `aclnnFloorDivide` 或 `aclnnFloorDivides` 执行算子，并使用 `aclrtSynchronizeStream` 等待计算完成。

5. **结果校验**：
   - 将 Device 输出通过 `aclrtMemcpy` 拷贝回 Host；
   - 对 `float32` 结果调用 `CheckResultFloat`，逐元素比较 `|result - expect|`，容差 `atol=1e-6`；
   - 对 `int32` 结果调用 `CheckResultInt32`，逐元素比较是否完全相等；
   - 校验通过后打印 `[...] PASS`。

6. **资源释放**：
   - 销毁所有 `aclTensor` / `aclScalar` 对象，释放 Device 内存与工作空间；
   - 主程序退出前调用 `aclrtDestroyStream`、`aclrtResetDevice`、`aclFinalize` 完成收尾。

### 3.2 用例列表概览

| 序号 | 用例名称                                         | 数据类型 | 输入形状                          | 功能点                         |
|------|--------------------------------------------------|----------|-----------------------------------|--------------------------------|
| 1    | `FloorDivide_float32_tensor_tensor_basic`        | float32  | self: `[2, 3]` / other: `[2, 3]` | 基础张量 / 张量逐元素 FloorDiv |
| 2    | `FloorDivide_float32_tensor_tensor_broadcast`    | float32  | self: `[2, 3]` / other: `[1, 3]` | 二维广播 FloorDiv              |
| 3    | `FloorDivides_float32_tensor_scalar`             | float32  | self: `[4]` / scalar: `1` 元     | 张量 / 标量 FloorDivides       |
| 4    | `FloorDivide_int32_tensor_tensor_basic`          | int32    | self: `[2, 3]` / other: `[2, 3]` | 整型张量基础 FloorDiv          |
| 5    | `FloorDivide_float32_highdim_broadcast`          | float32  | self: `[2, 2, 3]` / other: `[1, 2, 1]` | 高维广播 FloorDiv      |
| 6    | `FloorDivide_int32_tensor_tensor_broadcast`      | int32    | self: `[2, 3]` / other: `[1, 3]` | 整型张量广播 FloorDiv          |

### 3.3 各测试用例设计详情

#### 3.3.1 用例 1：`FloorDivide_float32_tensor_tensor_basic`

- **名称**：`RunFloorDivideTensorTensorFloat32Basic`
- **数据类型**：`float32`
- **形状**：`shape = [2, 3]`
- **输入数据**：

  - `self`：

    ```text
    [  1.0,  -1.0,  5.5,
      -5.5,   0.0,  7.0 ]
    ```

  - `other`：

    ```text
    [  2.0,  2.0, -2.0,
      -2.0,  3.0, -3.0 ]
    ```

- **期望行为**：对每个位置 `i`，计算 `v = self[i] / other[i]`，输出为 `floor(v)`。该用例同时覆盖：
  - 正数 / 正数、正数 / 负数；
  - 负数 / 正数、负数 / 负数；
  - 被除数为 `0` 的场景。

- **校验方法**：`CheckResultFloat`，逐元素误差 `<= 1e-6` 为通过。

#### 3.3.2 用例 2：`FloorDivide_float32_tensor_tensor_broadcast`

- **名称**：`RunFloorDivideTensorTensorFloat32Broadcast`
- **数据类型**：`float32`
- **形状**：
  - `selfShape = [2, 3]`
  - `otherShape = [1, 3]`
  - 输出形状：`outShape = [2, 3]`
- **广播规则**：
  - `other` 在第 0 维进行广播：`[1, 3]` → `[2, 3]`；
  - 每一行 `self` 与同一行的 `other` 相除。

- **输入数据**：

  - `self`：

    ```text
    [ 1, 2, 3,
      4, 5, 6 ]
    ```

  - `other`：

    ```text
    [ 2, 3, 4 ]
    ```

- **期望行为**：对每个位置 `i`，根据列索引 `col = i % 3`，计算 `a = self[i]`，`b = other[col]`，输出 `floor(a / b)`。验证 `aclnnFloorDivide` 对二维广播语义的支持。

#### 3.3.3 用例 3：`FloorDivides_float32_tensor_scalar`

- **名称**：`RunFloorDividesTensorScalarFloat32`
- **数据类型**：`float32`
- **形状**：`shape = [4]`
- **输入数据**：

  - `self`：`[1.0, 2.5, -3.0, 4.2]`
  - `scalar`：`2.0`（通过 `aclCreateScalar` 创建）

- **期望行为**：使用 `aclnnFloorDivides` 执行张量 / 标量运算：

  ```text
  out[i] = floor(self[i] / 2.0)
  ```

  覆盖正数、小数、负数三种情况，验证标量接口的正确性。

#### 3.3.4 用例 4：`FloorDivide_int32_tensor_tensor_basic`

- **名称**：`RunFloorDivideTensorTensorInt32`
- **数据类型**：`int32`
- **形状**：`shape = [2, 3]`
- **输入数据**：

  - `self`：

    ```text
    [ 1, 2, 3,
      4, 5, 6 ]
    ```

  - `other`：

    ```text
    [ 2, 2, 2,
      3, 3, 4 ]
    ```

- **期望行为**：

  ```text
  out[i] = self[i] / other[i]
  ```

  在正整数场景下，整除结果与数学意义下的 `floor(self / other)` 一致，用于验证 `int32` 类型基础场景的正确性。

- **校验方法**：`CheckResultInt32`，逐元素完全相等。

#### 3.3.5 用例 5：`FloorDivide_float32_highdim_broadcast`

- **名称**：`RunFloorDivideTensorTensorFloat32HighDimBroadcast`
- **数据类型**：`float32`
- **形状**：
  - `selfShape = [2, 2, 3]`（可视为 N、C、W）
  - `otherShape = [1, 2, 1]`
  - 输出形状：`outShape = [2, 2, 3]`
- **输入数据**：

  - `self`：按顺序填充 `0.0 ~ 11.0` 共 12 个元素：

    ```text
    [ 0, 1, 2,
      3, 4, 5,
      6, 7, 8,
      9, 10, 11 ]
    ```

  - `other`：`[2.0, 4.0]`，对应 C 维的两个通道。

- **广播与索引逻辑**：

  - `other` 在第 0、2 维广播；
  - 通过

    ```cpp
    int64_t c = (idx / dim2) % dim1;
    float b = otherHost[c];
    ```

    得到当前元素所属的通道索引 `c`，从而选择除数为 `2.0` 或 `4.0`。

- **期望行为**：验证 `aclnnFloorDivide` 在三维张量场景下对 `[1, 2, 1]` 形状的广播能力是否与手工计算一致。

#### 3.3.6 用例 6：`FloorDivide_int32_tensor_tensor_broadcast`

- **名称**：`RunFloorDivideTensorTensorInt32Broadcast`
- **数据类型**：`int32`
- **形状**：
  - `selfShape = [2, 3]`
  - `otherShape = [1, 3]`
  - 输出形状：`outShape = [2, 3]`

- **输入数据**：

  - `self`：

    ```text
    [ 10, 11, 12,
      13, 14, 15 ]
    ```

  - `other`：

    ```text
    [ 2, 3, 4 ]
    ```

- **期望行为**：同用例 2 的广播方式，对每个位置 `i`：

  ```text
  col = i % 3
  out[i] = self[i] / other[col]
  ```

  在全正整数场景下，整除结果即为 FloorDiv 结果，用于验证 `int32` 类型在广播场景下的正确性。

---

## 4. 测试执行与结果

### 4.1 执行命令

```bash
bash build.sh --run_example floor_div eager cust --vendor_name=custom
```

### 4.2 关键运行日志

```text
[2025-11-18 00:58:35] This environment does not have the ASAN library, no need enable ASAN
[2025-11-18 00:58:35] CMAKE_ARGS:  -DENABLE_UT_EXEC=TRUE
[2025-11-18 00:58:35] ----------------------------------------------------------------
[2025-11-18 00:58:35] Start to run examples,name:floor_div mode:eager
[2025-11-18 00:58:36] Start compile and run examples file: ../experimental/math/floor_div/examples/test_aclnn_floor_div.cpp
[2025-11-18 00:58:36] pkg_mode:cust vendor_name:custom
[2025-11-18 00:58:46] [FloorDivide_float32_tensor_tensor_basic] PASS
[2025-11-18 00:58:46] [FloorDivide_float32_tensor_tensor_broadcast] PASS
[2025-11-18 00:58:46] [FloorDivides_float32_tensor_scalar] PASS
[2025-11-18 00:58:46] [FloorDivide_int32_tensor_tensor_basic] PASS
[2025-11-18 00:58:46] [FloorDivide_float32_highdim_broadcast] PASS
[2025-11-18 00:58:46] [FloorDivide_int32_tensor_tensor_broadcast] PASS
[2025-11-18 00:58:46] All aclnn_floor_div examples PASS
```

### 4.3 用例结果汇总

| 序号 | 用例名称                                   | 结果  | 备注                       |
|------|--------------------------------------------|-------|----------------------------|
| 1    | FloorDivide_float32_tensor_tensor_basic    | PASS  | 覆盖正负数、0 等基础场景   |
| 2    | FloorDivide_float32_tensor_tensor_broadcast| PASS  | 验证二维广播               |
| 3    | FloorDivides_float32_tensor_scalar         | PASS  | 验证标量接口               |
| 4    | FloorDivide_int32_tensor_tensor_basic      | PASS  | 正整数整除基础场景         |
| 5    | FloorDivide_float32_highdim_broadcast      | PASS  | 验证三维高维广播           |
| 6    | FloorDivide_int32_tensor_tensor_broadcast  | PASS  | 验证 int32 广播场景        |

主函数通过按位或聚合各用例返回值：

```cpp
int rc = 0;
rc |= RunFloorDivideTensorTensorFloat32Basic(stream);
rc |= RunFloorDivideTensorTensorFloat32Broadcast(stream);
rc |= RunFloorDividesTensorScalarFloat32(stream);
rc |= RunFloorDivideTensorTensorInt32(stream);
rc |= RunFloorDivideTensorTensorFloat32HighDimBroadcast(stream);
rc |= RunFloorDivideTensorTensorInt32Broadcast(stream);

if (rc == 0) {
    LOG_PRINT("All aclnn_floor_div examples PASS\n");
} else {
    LOG_PRINT("Some aclnn_floor_div examples FAILED, rc = %d\n", rc);
}
```

本次运行中 `rc == 0`，因此所有用例均执行成功。

---

## 5. 测试结论

TBE算子性能与精度
Benchmark FloorDiv(TBE) with N=1048576, warmup=10, repeat=200
Total time: 12336.4 us for 200 runs.
Average per run: 61.6819 us (0.0616819 ms).
Max abs diff (TBE vs CPU floor(x/y)) = 0 at index -1
Sample outputs (idx: x, y, tbe, ref, diff):
  [0]: 1 / 1 -> TBE=1, REF=1, diff=0
  [1]: 2 / 2 -> TBE=1, REF=1, diff=0
  [2]: 3 / 3 -> TBE=1, REF=1, diff=0
  [3]: 4 / 4 -> TBE=1, REF=1, diff=0
  [4]: 5 / 5 -> TBE=1, REF=1, diff=0
  [5]: 6 / 6 -> TBE=1, REF=1, diff=0
  [6]: 7 / 7 -> TBE=1, REF=1, diff=0
  [7]: 8 / 8 -> TBE=1, REF=1, diff=0


Ascend C 算子性能与精度
[2025-11-20 12:52:11] [FloorDivide_perf_float32_large] shape=[1024, 1024], elemNum=1048576, warmup=10, repeat=200
[2025-11-20 12:52:11] [FloorDivide_perf_float32_large] Total time: 7.798 ms for 200 runs, avg: 0.039 ms (38.989 us)
[2025-11-20 12:52:11] [FloorDivide_perf_float32_large] Max abs diff (ACLNN vs CPU floor(x/y)) = 0.00000000 at index -1
[2025-11-20 12:52:11] [FloorDivide_perf_float32_large] Sample outputs (idx: x, y, nn, ref, diff):
[2025-11-20 12:52:11]   [0]: 1.0 / 1.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [1]: 2.0 / 2.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [2]: 3.0 / 3.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [3]: 4.0 / 4.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [4]: 5.0 / 5.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [5]: 6.0 / 6.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [6]: 7.0 / 7.0 -> NN=1.0, REF=1.0, diff=0.00000000
[2025-11-20 12:52:11]   [7]: 8.0 / 8.0 -> NN=1.0, REF=1.0, diff=0.00000000
