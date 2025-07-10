/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file vector_tiling_rt2.cc
 * \brief tiling function of vector ops
 */

#include <vector>
#include "register/op_tiling_attr_utils.h"
#include "vector_tiling_log.h"
#include "error_log.h"
#include "vector_tiling_rt2.h"

namespace optiling {
using std::vector;
namespace {
constexpr int32_t VAR_ATTR_MODE_NOT_EXIST = -1;
constexpr int32_t VAR_ATTR_MODE_CONSISTENT = 0;
constexpr int32_t VAR_ATTR_MODE_INDEPENDENT = 1;
}  // namespace

gert::AttrDataType GetGeAttrDataType(const std::string& attr_data_type) {
  static const std::unordered_map<std::string, gert::AttrDataType> attr_data_type_map{
      {"bool", gert::AttrDataType::kBool},
      {"str", gert::AttrDataType::kString},
      {"string", gert::AttrDataType::kString},
      {"int", gert::AttrDataType::kInt32},
      {"int32", gert::AttrDataType::kInt32},
      {"int64", gert::AttrDataType::kInt64},
      {"uint", gert::AttrDataType::kUint32},
      {"uint32", gert::AttrDataType::kUint32},
      {"float", gert::AttrDataType::kFloat32},
      {"float32", gert::AttrDataType::kFloat32},
      {"float16", gert::AttrDataType::kFloat16},
      {"list_bool", gert::AttrDataType::kListBool},
      {"list_str", gert::AttrDataType::kListString},
      {"list_string", gert::AttrDataType::kListString},
      {"list_int", gert::AttrDataType::kListInt32},
      {"list_int32", gert::AttrDataType::kListInt32},
      {"list_int64", gert::AttrDataType::kListInt64},
      {"list_uint", gert::AttrDataType::kListUint32},
      {"list_uint32", gert::AttrDataType::kListUint32},
      {"list_float", gert::AttrDataType::kListFloat32},
      {"list_float32", gert::AttrDataType::kListFloat32},
      {"list_float16", gert::AttrDataType::kListFloat16},
      {"list_list_int", gert::AttrDataType::kListListInt32},
      {"list_list_int32", gert::AttrDataType::kListListInt32},
      {"list_list_int64", gert::AttrDataType::kListListInt64},
      {"int8", gert::AttrDataType::kInt8},
      {"int16", gert::AttrDataType::kInt16},
      {"list_int8", gert::AttrDataType::kListInt8},
      {"list_int16", gert::AttrDataType::kListInt16},
      {"bfloat16", gert::AttrDataType::kBfloat16}};
  auto findit = attr_data_type_map.find(attr_data_type);
  if (findit == attr_data_type_map.end()) {
    return gert::AttrDataType::kTypeEnd;
  }
  return findit->second;
}

void OpInfoImpl::SetInputShape(const std::vector<gert::Shape>* _op_input_ge_shapes) {
  op_input_ge_shapes_ptr = _op_input_ge_shapes;
  if (_op_input_ge_shapes != nullptr) {
    input_num_ = _op_input_ge_shapes->size();
  }
  if (_op_input_ge_shapes) {
    op_input_shapes.resize(input_num_);
    for (size_t i = 0; i < input_num_; i++) {
      std::vector<int64_t> shape(_op_input_ge_shapes->at(i).GetDimNum());
      for (size_t j = 0; j < _op_input_ge_shapes->at(i).GetDimNum(); j++) {
        shape[j] = _op_input_ge_shapes->at(i).GetDim(j);
      }
      op_input_shapes[i] = shape;
    }
  }
  op_input_shapes_vec_.resize(input_num_);
  for (size_t i = 0; i < input_num_; i++) {
    op_input_shapes_vec_[i] = _op_input_ge_shapes->at(i);
    max_dim_num_ = std::max(max_dim_num_, op_input_shapes_vec_[i].GetDimNum());
  }
}

void OpInfoImpl::SetInputShape(const gert::Shape* const* _op_input_shapes, size_t num) {
  input_num_ = num;
  op_input_shapes_array = _op_input_shapes;
  op_input_shapes_vec_.resize(input_num_);
  for (size_t i = 0; i < input_num_; i++) {
    op_input_shapes_vec_[i] = *_op_input_shapes[i];
    max_dim_num_ = std::max(max_dim_num_, op_input_shapes_vec_[i].GetDimNum());
  }
}

void OpInfoImpl::AddInputShape(const gert::Shape& shape, size_t num) {
  for (size_t i = 0; i < num; i++) {
    op_input_shapes_vec_.push_back(shape);
  }
  max_dim_num_ = std::max(max_dim_num_, shape.GetDimNum());
  input_num_ += num;
}

void OpInfoImpl::AddOutputShape(const gert::Shape& shape, size_t num) {
  for (size_t i = 0; i < num; i++) {
    op_output_shapes_vec_.push_back(shape);
  }
}

const size_t OpInfoImpl::GetMaxDimNum() const {
  return max_dim_num_;
}

void OpInfoImpl::SetInputShape(const std::vector<std::vector<int64_t>>* _op_input_shapes, bool is_vector) {
  op_input_shapes_ptr = _op_input_shapes;
  if (_op_input_shapes != nullptr) {
    input_num_ = _op_input_shapes->size();
  }
  op_input_shapes_vec_.resize(input_num_);
  for (size_t i = 0; i < input_num_; i++) {
    gert::Shape shape;
    for (size_t j = 0; j < _op_input_shapes->at(i).size(); j++) {
      shape.AppendDim(_op_input_shapes->at(i)[j]);
    }
    max_dim_num_ = std::max(max_dim_num_, shape.GetDimNum());
    op_input_shapes_vec_[i] = shape;
  }
}

void OpInfoImpl::SetAxes(const std::vector<int64_t>* _op_axes) {
  op_axes_ptr = _op_axes;
  axes_num_ = std::min(MAX_AXIS_NUM, _op_axes->size());
  for (size_t i = 0; i < axes_num_; i++) {
    axes_[i] = _op_axes->at(i);
  }
}

void OpInfoImpl::SetAxes(const std::vector<int32_t>* _op_axes) {
  if (_op_axes) {
    op_axes_d = {*_op_axes};
    op_axes.resize(_op_axes->size());
    for (size_t i = 0; i < _op_axes->size(); i++) {
      op_axes[i] = static_cast<int64_t>(_op_axes->at(i));
    }
    axes_num_ = std::min(MAX_AXIS_NUM, _op_axes->size());
    for (size_t i = 0; i < axes_num_; i++) {
      axes_[i] = _op_axes->at(i);
    }
  }
}

void OpInfoImpl::AddAxes(const int64_t axis) {
  if (axes_num_ < MAX_AXIS_NUM) {
    axes_[axes_num_++] = axis;
  }
}

void OpInfoImpl::SetInputType(const ge::DataType* _op_in_type) {
  op_in_type = _op_in_type;
}

const std::vector<std::vector<int64_t>>* OpInfoImpl::GetInputShape() const {
  if (op_input_shapes_ptr) {
    return op_input_shapes_ptr;
  }
  if (op_input_shapes.empty()) {
    return nullptr;
  }
  return &op_input_shapes;
}

const InputShapeVector& OpInfoImpl::GetInputShapeVector() const {
  return op_input_shapes_vec_;
}

const OutputShapeVector& OpInfoImpl::GetOutputShapeVector() const {
  return op_output_shapes_vec_;
}

const std::vector<int64_t>* OpInfoImpl::GetAxes() const {
  if (op_axes_ptr) {
    return op_axes_ptr;
  }
  if (op_axes.empty()) {
    return nullptr;
  }
  return &op_axes;
}

const int64_t* OpInfoImpl::GetAllAxes(size_t& num) const {
  num = axes_num_;
  return axes_;
}

const ge::DataType* OpInfoImpl::GetInType() const {
  return op_in_type;
}

const size_t OpInfoImpl::GetInputNum() const {
  return input_num_;
}

const size_t OpInfoImpl::GetOutputNum() const {
  return op_output_shapes_vec_.size();
}
const AutoTilingCompileInfo* OpInfoImpl::GetCompileInfo() const {
  return compile_info;
}

bool VarAttrWrap_rt2::IsEmpty() const {
  return is_empty;
}

bool VarAttrWrap_rt2::ParseVarAttr(const nlohmann::json& json_info) {
  if (json_info.count("_var_attr_mode") <= 0) {
    return true;
  }

  is_empty = false;
  mode = json_info.at("_var_attr_mode").get<std::int32_t>();
  if (mode == VAR_ATTR_MODE_CONSISTENT) {
    const auto& json_var_attrs = json_info.at("_var_attrs");
    var_attrs.reserve(json_var_attrs.size());
    for (const auto& var : json_var_attrs) {
      var_attrs.emplace_back(var.at("name"), var.at("index"), var.at("type"), var.at("src_type"), var.at("length"));
    }
  } else {
    const auto& json_var_attr_map = json_info.at("_var_attrs");
    for (const auto& item : json_var_attr_map.items()) {
      const std::uint64_t& tiling_key = std::stoull(item.key());
      const auto& json_var_attrs = item.value();

      const auto& ret =
          var_attr_map.emplace(std::piecewise_construct, std::forward_as_tuple(tiling_key), std::forward_as_tuple());
      auto& var_attrs_of_map = ret.first->second;
      var_attrs_of_map.reserve(json_var_attrs.size());
      for (const auto& var : json_var_attrs) {
        var_attrs_of_map.emplace_back(var.at("name"), var.at("index"), var.at("type"), var.at("src_type"),
                                      var.at("length"));
      }
    }
  }
  return true;
}

bool VarAttrWrap_rt2::WriteVarAttrs(const uint64_t tiling_key, gert::TilingContext& context) const {
  if (mode == VAR_ATTR_MODE_CONSISTENT) {
    return SetVarAttrs(var_attrs, context);
  }

  if (mode == VAR_ATTR_MODE_INDEPENDENT) {
    auto findit = var_attr_map.find(tiling_key);
    if (findit == var_attr_map.end()) {
      OP_LOGD(context.GetNodeType(), "TilingKey of %lu do not has var attrs.", tiling_key);
      return true;
    } else {
      return SetVarAttrs(findit->second, context);
    }
  }

  return true;
}

bool VarAttrWrap_rt2::SetVarAttrs(const std::vector<VarAttr_rt2>& var_attrs, gert::TilingContext& context) const {
  try {
    gert::TilingData* tiling_data = context.GetRawTilingData();
    for (VarAttr_rt2 var_attr : var_attrs) {
      ge::graphStatus graphStatus = tiling_data->AppendConvertedAttrVal(context.GetAttrs(), var_attr.index,
                                                                        var_attr.ge_var_src_type, var_attr.ge_var_type);
      if (graphStatus != ge::GRAPH_SUCCESS) {
        VECTOR_INNER_ERR_REPORT_TILIING(context.GetNodeType(),
                                        "getAttrVars from GE error. Error message: var index is %zu , var type is %s, "
                                        "var_src_type is %s",
                                        var_attr.index, var_attr.type.c_str(), var_attr.src_type.c_str());
        return false;
      }
    }
  } catch (const std::exception& e) {
    VECTOR_INNER_ERR_REPORT_TILIING(context.GetNodeType(), "SetAttrVars error. Error message: %s", e.what());
    return false;
  }
  return true;
}

bool VarAttrWrap_rt2::WriteVarAttrs(const uint64_t tiling_key, const std::string& op_type, const ge::Operator& op_paras,
                                    utils::OpRunInfo& run_info) const {
  if (mode == VAR_ATTR_MODE_CONSISTENT) {
    return SetVarAttrs(op_type, op_paras, run_info, var_attrs);
  }

  if (mode == VAR_ATTR_MODE_INDEPENDENT) {
    auto findit = var_attr_map.find(tiling_key);
    if (findit == var_attr_map.end()) {
      OP_LOGD(op_type.c_str(), "TilingKey of %lu do not has var attrs.", tiling_key);
      return true;
    } else {
      return SetVarAttrs(op_type, op_paras, run_info, findit->second);
    }
  }

  return true;
}

bool VarAttrWrap_rt2::SetVarAttrs(const std::string& op_type, const ge::Operator& op_paras, utils::OpRunInfo& run_info,
                                  const vector<VarAttr_rt2>& var_attrs) const {
  try {
    for (VarAttr_rt2 varAttr : var_attrs) {
      const char* var_name = varAttr.name.c_str();
      const char* var_type = varAttr.type.c_str();
      const char* var_src_type = varAttr.src_type.c_str();

      AttrDataPtr data;
      ge::graphStatus graphStatus = GetOperatorAttrValue(op_paras, var_name, var_src_type, data, var_type);
      if (graphStatus != ge::GRAPH_SUCCESS) {
        VECTOR_INNER_ERR_REPORT_TILIING(op_type,
                                        "getAttrVars from FE error. Error message: var name is %s , var type is %s, "
                                        "var_src_type is %s",
                                        var_name, var_type, var_src_type);
        return false;
      }

      run_info.AddTilingData(reinterpret_cast<const char*>(data->GetData()), data->GetSize());
    }
  } catch (const std::exception& e) {
    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "SetAttrVars error. Error message: %s", e.what());
    return false;
  }
  return true;
}

// Compatible code, please do not use
const std::vector<std::vector<int64_t>>& OpInfoImpl::GetInputShapeD() const {
  return *op_input_shapes_ptr;
}

// Compatible code, please do not use
const std::vector<std::vector<int32_t>>& OpInfoImpl::GetReduceAxesD() const {
  return op_axes_d;
}

// Compatible code, please do not use
const ge::DataType& OpInfoImpl::GetInTypeD() const {
  return *op_in_type;
}
}  // namespace optiling