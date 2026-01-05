/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <complex>
#include <iostream>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

class TEST_SINH_UT : public testing::Test {
protected:
  std::float_t *float_null_{nullptr};
  std::float_t float_0_[0];
  std::float_t float_12_[12]{1.0f};
  std::float_t float_16_[16]{0.0f};
  std::int32_t int32_22_[22]{1};
  std::int64_t int64_22_[22]{0L};
  bool bool_22_[22]{true};
};

template <typename T>
inline aicpu::DataType ToDataType() {
  return aicpu::DataType::DT_UNDEFINED;
}

template <>
inline aicpu::DataType ToDataType<bool>() {
  return aicpu::DataType::DT_BOOL;
}

template <>
inline aicpu::DataType ToDataType<Eigen::half>() {
  return aicpu::DataType::DT_FLOAT16;
}

template <>
inline aicpu::DataType ToDataType<std::float_t>() {
  return aicpu::DataType::DT_FLOAT;
}

template <>
inline aicpu::DataType ToDataType<std::double_t>() {
  return aicpu::DataType::DT_DOUBLE;
}

template <>
inline aicpu::DataType ToDataType<std::int8_t>() {
  return aicpu::DataType::DT_INT8;
}

template <>
inline aicpu::DataType ToDataType<std::int16_t>() {
  return aicpu::DataType::DT_INT16;
}

template <>
inline aicpu::DataType ToDataType<std::int32_t>() {
  return aicpu::DataType::DT_INT32;
}

template <>
inline aicpu::DataType ToDataType<std::int64_t>() {
  return aicpu::DataType::DT_INT64;
}

template <>
inline aicpu::DataType ToDataType<std::uint8_t>() {
  return aicpu::DataType::DT_UINT8;
}

template <>
inline aicpu::DataType ToDataType<std::uint16_t>() {
  return aicpu::DataType::DT_UINT16;
}

template <>
inline aicpu::DataType ToDataType<std::uint32_t>() {
  return aicpu::DataType::DT_UINT32;
}

template <>
inline aicpu::DataType ToDataType<std::uint64_t>() {
  return aicpu::DataType::DT_UINT64;
}

template <>
inline aicpu::DataType ToDataType<std::complex<std::float_t> >() {
  return aicpu::DataType::DT_COMPLEX64;
}
template <>
inline aicpu::DataType ToDataType<std::complex<std::double_t> >() {
  return aicpu::DataType::DT_COMPLEX128;
}

template <typename T>
inline const char *ToDataName() {
  return typeid(T).name();
}

template <>
inline const char *ToDataName<Eigen::half>() {
  return "float16";
}

template <>
inline const char *ToDataName<std::float_t>() {
  return "float32";
}

template <>
inline const char *ToDataName<std::double_t>() {
  return "float64";
}

template <>
inline const char *ToDataName<std::int8_t>() {
  return "int8";
}

template <>
inline const char *ToDataName<std::int16_t>() {
  return "int16";
}

template <>
inline const char *ToDataName<std::int32_t>() {
  return "int32";
}

template <>
inline const char *ToDataName<std::int64_t>() {
  return "int64";
}

template <>
inline const char *ToDataName<std::uint8_t>() {
  return "uint8";
}

template <>
inline const char *ToDataName<std::uint16_t>() {
  return "uint16";
}

template <>
inline const char *ToDataName<std::uint32_t>() {
  return "uint32";
}

template <>
inline const char *ToDataName<std::uint64_t>() {
  return "uint64";
}

template <>
inline const char *ToDataName<std::complex<std::float_t> >() {
  return "complex64";
}
template <>
inline const char *ToDataName<std::complex<std::double_t> >() {
  return "complex128";
}
inline std::uint64_t SizeOf(std::vector<std::int64_t> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

template <std::shared_ptr<aicpu::Device> aicpu::CpuKernelContext::*DEVICE_PTR>
struct Friend {
  friend void SetDeviceNull(aicpu::CpuKernelContext &ctx) {
    ctx.*DEVICE_PTR = nullptr;
  }
};

template struct Friend<&aicpu::CpuKernelContext::device_>;
void SetDeviceNull(aicpu::CpuKernelContext &ctx);

inline void RunKernelSinh(std::shared_ptr<aicpu::NodeDef> node_def,
                          aicpu::DeviceType device_type, uint32_t expect,
                          bool bad_kernel = false) {
  std::string node_def_str;
  node_def->SerializeToString(node_def_str);
  aicpu::CpuKernelContext ctx(device_type);
  EXPECT_EQ(ctx.Init(node_def.get()), aicpu::KERNEL_STATUS_OK);
  if (bad_kernel) {
    SetDeviceNull(ctx);
  }
  std::uint32_t ret{aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx)};
  EXPECT_EQ(ret, expect);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinh(
    const std::vector<std::int64_t> &dims_in,
    const std::vector<std::int64_t> &dims_out, Tin *input, Tout *output,
    aicpu::KernelStatus status = aicpu::KERNEL_STATUS_OK,
    bool bad_kernel = false) {
  const auto data_type_in{ToDataType<Tin>()};
  const auto data_type_out{ToDataType<Tout>()};
  EXPECT_NE(data_type_in, aicpu::DataType::DT_UNDEFINED);
  EXPECT_NE(data_type_out, aicpu::DataType::DT_UNDEFINED);
  auto node_def{aicpu::CpuKernelUtils::CreateNodeDef()};
  aicpu::NodeDefBuilder(node_def.get(), "Sinh", "Sinh")
      .Input({"x", data_type_in, dims_in, input})
      .Output({"y", data_type_out, dims_out, output});
  RunKernelSinh(node_def, aicpu::DeviceType::HOST, status, bad_kernel);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinh(
    const std::vector<std::int64_t> &dims, Tin *input, Tout *output,
    aicpu::KernelStatus status = aicpu::KERNEL_STATUS_OK,
    bool bad_kernel = false) {
  CreateAndRunKernelSinh(dims, dims, input, output, status, bad_kernel);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinhParamInvalid(
    const std::vector<std::int64_t> &dims_in,
    const std::vector<std::int64_t> &dims_out, Tin *input, Tout *output) {
  CreateAndRunKernelSinh(dims_in, dims_out, input, output,
                         aicpu::KERNEL_STATUS_PARAM_INVALID);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinhParamInvalid(const std::vector<std::int64_t> &dims,
                                        Tin *input, Tout *output) {
  CreateAndRunKernelSinhParamInvalid(dims, dims, input, output);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinhInnerError(const std::vector<std::int64_t> &dims_in,
                                      const std::vector<std::int64_t> &dims_out,
                                      Tin *input, Tout *output) {
  CreateAndRunKernelSinh(dims_in, dims_out, input, output,
                         aicpu::KERNEL_STATUS_INNER_ERROR, true);
}

template <typename Tin, typename Tout>
void CreateAndRunKernelSinhInnerError(const std::vector<std::int64_t> &dims,
                                      Tin *input, Tout *output) {
  CreateAndRunKernelSinhInnerError(dims, dims, input, output);
}

// exception inssinhce
TEST_F(TEST_SINH_UT, BAD_KERNEL_EXCEPTION) {
  CreateAndRunKernelSinhInnerError({2, 6}, float_12_, float_12_);
}

TEST_F(TEST_SINH_UT, INPUT_SHAPE_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({2, 6}, {2, 8}, float_12_, float_16_);
}

TEST_F(TEST_SINH_UT, INPUT_DIM_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({2, 6}, {6, 2}, float_12_, float_12_);
}

TEST_F(TEST_SINH_UT, INPUT_DIMSIZE_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({2, 2, 3}, {6, 2}, float_12_, float_12_);
}

TEST_F(TEST_SINH_UT, INPUT_DTYPE_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({2, 11}, int32_22_, int64_22_);
}

TEST_F(TEST_SINH_UT, INPUT_NULL_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({0, 0}, float_null_, float_null_);
}

TEST_F(TEST_SINH_UT, OUTPUT_NULL_EXCEPTION) {
  CreateAndRunKernelSinhParamInvalid({0, 0}, float_0_, float_null_);
}

TEST_F(TEST_SINH_UT, NO_OUTPUT_EXCEPTION) {
  const auto data_type_in{ToDataType<std::float_t>()};
  auto node_def{aicpu::CpuKernelUtils::CreateNodeDef()};
  aicpu::NodeDefBuilder(node_def.get(), "Sinh", "Sinh")
      .Input({"x", data_type_in, {2, 6}, float_12_});
  RunKernelSinh(node_def, aicpu::DeviceType::HOST,
                aicpu::KERNEL_STATUS_PARAM_INVALID);
}
TEST_F(TEST_SINH_UT, NO_INPUT_EXCEPTION) {
  const auto data_type_in{ToDataType<std::float_t>()};
  auto node_def{aicpu::CpuKernelUtils::CreateNodeDef()};
  aicpu::NodeDefBuilder(node_def.get(), "Sinh", "Sinh")
      .Input({"y", data_type_in, {2, 6}, float_12_});
  RunKernelSinh(node_def, aicpu::DeviceType::HOST,
                aicpu::KERNEL_STATUS_PARAM_INVALID);
}
TEST_F(TEST_SINH_UT, INPUT_BOOL_UNSUPPORT) {
  CreateAndRunKernelSinhParamInvalid({2, 11}, bool_22_, bool_22_);
}

ADD_CASE(Eigen::half, DT_FLOAT16)
ADD_CASE(std::float_t, DT_FLOAT)
ADD_CASE(std::double_t, DT_DOUBLE)
ADD_CASE(std::complex<std::float_t>, DT_COMPLEX64)
ADD_CASE(std::complex<std::double_t>, DT_COMPLEX128)
