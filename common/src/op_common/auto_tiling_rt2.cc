/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
 * \file auto_tiling_rt2.cpp
 * \brief Auto-Tiling Private Declarations and Implementations
 */
#include <map>
#include <mutex>

#include "exe_graph/runtime/kernel_run_context.h"
#include "register/op_impl_registry.h"
#include "vector_tiling_log.h"
#include "error_log.h"
#include "auto_tiling_register.h"
#include "vector_tiling_rt2.h"
#include "auto_tiling_rt2.h"

namespace optiling {
constexpr int32_t BLOCK_SYNC_BATCH_MODE = 1;
constexpr int32_t NUM_TOW = 2;

static const std::map<SchPattern, std::string> pattern_enum_maps {
    {SchPattern::ELETWISE,     "ElemWise"},
    {SchPattern::BROADCAST,    "Broadcast"},
    {SchPattern::COMMONREDUCE, "CommReduce"},
    {SchPattern::TUPLEREDUCE,  "TupleReduce"},
    {SchPattern::NORM,         "Norm"},
    {SchPattern::GENERICVECTOR, "GenericVector"},
    {SchPattern::CONCAT,       "Concat"},
    {SchPattern::SPARSEAPPLY,  "SparseApply"},
    {SchPattern::SPLIT,        "Split"},
    {SchPattern::SLICE,        "Slice"},
    {SchPattern::GATHER,       "Gather"},
    {SchPattern::TRANSPOSE,    "Transpose"},
    {SchPattern::TRANSDATA,    "Transdata"},
    {SchPattern::POOLINGGRADWITHARG, "PoolingGradWithArg"},
    {SchPattern::POOLINGGRAD, "PoolGrad"},
    {SchPattern::POOLING,      "Pooling"},
    {SchPattern::POOLINGWITHARG, "PoolingWithArg"},
    {SchPattern::SORT,         "Sort"},
    {SchPattern::SCATTER,      "Scatter"},
    {SchPattern::SEGMENT,      "Segment"},
    {SchPattern::AVGPOOLUPDATE, "AvgPoolUpdate"},
    {SchPattern::RESIZE, "Resize"}
};
std::string GetStrPattern(const SchPattern pattern) {
  auto findit = pattern_enum_maps.find(pattern);
  if (findit == pattern_enum_maps.end()) {
    return "default";
  }
  return findit->second;
}

const std::unordered_map<std::string, SchPattern> pattern_str_maps {
    {"ElemWise",    SchPattern::ELETWISE},
    {"Broadcast",   SchPattern::BROADCAST},
    {"CommReduce",  SchPattern::COMMONREDUCE},
    {"TupleReduce", SchPattern::TUPLEREDUCE},
    {"Norm",        SchPattern::NORM},
    {"GenericVector", SchPattern::GENERICVECTOR},
    {"Concat",      SchPattern::CONCAT},
    {"SparseApply", SchPattern::SPARSEAPPLY},
    {"Split",       SchPattern::SPLIT},
    {"Slice",       SchPattern::SLICE},
    {"Gather",      SchPattern::GATHER},
    {"Transpose",   SchPattern::TRANSPOSE},
    {"Transdata",   SchPattern::TRANSDATA},
    {"PoolingGradWithArg", SchPattern::POOLINGGRADWITHARG},
    {"PoolGrad", SchPattern::POOLINGGRAD},
    {"Pooling",     SchPattern::POOLING},
    {"PoolingWithArg", SchPattern::POOLINGWITHARG},
    {"Sort",        SchPattern::SORT},
    {"Segment",     SchPattern::SEGMENT},
    {"Scatter",     SchPattern::SCATTER},
    {"AvgPoolUpdate",        SchPattern::AVGPOOLUPDATE},
    {"Resize",        SchPattern::RESIZE}
};
SchPattern GetSchPattern(const std::string& s_pattern) {
  auto findit = pattern_str_maps.find(s_pattern);
  if (findit == pattern_str_maps.end()) {
    return SchPattern::DEFAULT;
  }
  return findit->second;
}

bool AutoTilingRun(SchPattern pattern, gert::TilingContext* context, const OpInfoImpl* op_info) {
  auto finder = AutoTilingRegister::RegisterTiling();
  size_t index = PatternIndex(pattern);
  if (index >= PATTERN_SIZE || finder[index] == nullptr) {
    OP_LOGE(context->GetNodeName(), "Pattern %s is not supported by AutoTiling",
            GetStrPattern(pattern).c_str());
    return false;
  }
  if (!finder[index](context, op_info)) {
    OP_LOGE(context->GetNodeName(), "Autotiling func failed");
    return false;
  }

  return true;
}

AutoTilingCompileInfo* ParseAutoTilingRun(const char* op_type, const nlohmann::json& json_compile_info) {
  // Default parsing sequence, parse compile info directly to nlohmann::json object
  OP_TILING_CHECK((json_compile_info.find("_pattern") == json_compile_info.end()),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "compile info not contain [_pattern]"),
                  return nullptr;);
  OP_TILING_CHECK(!json_compile_info["_pattern"].is_string(),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "compile info[_pattern] not is string"),
                  return nullptr;);
  const string& s_pattern = json_compile_info["_pattern"];
  SchPattern pattern = GetSchPattern(s_pattern);
  auto finder = AutoTilingRegister::RegisterParser();
  size_t index = PatternIndex(pattern);
  if (index >= PATTERN_SIZE || finder[index] == nullptr) {
    OP_LOGE(op_type, "Pattern %s is not supported by AutoTiling Compile Info Parser",
            s_pattern.c_str());
    return nullptr;
  }
  AutoTilingCompileInfo* compile_info = finder[index](op_type, json_compile_info);
  if (compile_info == nullptr) {
    OP_LOGE(op_type, "Failed to parse %s pattern compilation information",
            s_pattern.c_str());
    return nullptr;
  }
  compile_info->pattern = pattern;

  // set int64_mode
  compile_info->int64_mode = false;
  OP_TILING_CHECK((json_compile_info.find("_int64_mode") != json_compile_info.end()),
                  OP_LOGD(op_type, "get _int64_mode from compile info. will set int64_mode"),
                  compile_info->int64_mode = json_compile_info["_int64_mode"].get<bool>());

  OP_TILING_CHECK((json_compile_info.find("_block_sync_tiling_keys") != json_compile_info.end()),
                  OP_LOGD(op_type, "get _block_sync_tiling_keys from compile info."),
                  compile_info->block_sync_tiling_keys
                        = json_compile_info["_block_sync_tiling_keys"].get<std::vector<int64_t>>());

  if (json_compile_info.contains("_int4_index_list")) {
    compile_info->int4_index_list = json_compile_info.at("_int4_index_list").get<std::vector<int64_t>>();
  }
  return compile_info;
}

/*
 * @brief: tiling function of custom ops
 * @param [in] context: inputs/outputs/attrs of ops
 * @param [in] op_info: inputs/in_type/attrs/compile_info of ops
 * @return bool: success or not
 */
bool DoAutoTiling(gert::TilingContext* context, const OpInfo* op_info) {
  OP_LOGI(context->GetNodeName(), "Entering customized autoTiling.");
  auto op_info_impl = OpInfoImplGetter::GetOpInfoImpl(op_info);
  if (op_info == nullptr || op_info_impl == nullptr || op_info_impl->GetCompileInfo() == nullptr) {
    OP_LOGE(context->GetNodeName(), "Op info cannot be empty");
    return false;
  }

  auto pattern = op_info_impl->GetCompileInfo()->pattern;

  auto* compile_info = reinterpret_cast<const AutoTilingCompileInfo*>(op_info_impl->GetCompileInfo());

  if (!AutoTilingRun(pattern, context, op_info_impl.get())) {
    return false;
  }
  SetBlockSyncMode(compile_info, context);

  return true;
}

AutoTilingCompileInfo* ParseAutoTilingRun(
    const gert::TilingParseContext* context, const nlohmann::json& json_compile_info) {
  const char* op_type = context->GetNodeName();
  AutoTilingCompileInfo* compile_info = ParseAutoTilingRun(op_type, json_compile_info);
  if (compile_info == nullptr) {
    return nullptr;
  }

  compile_info->soc_info.core_num = context->GetPlatformInfo()->GetCoreNum();
  if (compile_info->soc_info.core_num <= 0) {
    OP_LOGE(op_type, "Fail to get core num from GE, core num get is %d.", compile_info->soc_info.core_num);
    return nullptr;
  }
  OP_LOGI(op_type, "Core num get from GE is %d.", compile_info->soc_info.core_num);

  compile_info->soc_info.vec_core_num = context->GetPlatformInfo()->GetCoreNumByType("VectorCore");
  if (compile_info->soc_info.vec_core_num < 0) {
    OP_LOGE(op_type, "Fail to get vec core num from GE, vec core num get is %ld.", compile_info->soc_info.vec_core_num);
    return nullptr;
  }
  OP_LOGI(op_type, "Vector Core num get from GE is %ld.", compile_info->soc_info.vec_core_num);

  compile_info->soc_info.ai_core_num = context->GetPlatformInfo()->GetCoreNumByType("AiCore");
  if (compile_info->soc_info.ai_core_num <= 0) {
    OP_LOGE(op_type, "Fail to get ai core num from GE, ai core num get is %ld.", compile_info->soc_info.ai_core_num);
    return nullptr;
  }
  OP_LOGI(op_type, "Ai Core num get from GE is %ld.", compile_info->soc_info.ai_core_num);

  return compile_info;
}

/*
 * @brief: tiling parser function of custom ops
 * @param [in] op_type: op_type of ops
 * @param [in] json_compile_info: compile_info of ops
 * @return std::shared_ptr<AutoTilingCompileInfo>: AutoTilingCompileInfo pointer
 */
std::shared_ptr<AutoTilingCompileInfo> ParseAutoTiling(
    const gert::TilingParseContext* context, const nlohmann::json& json_compile_info) {
  return std::shared_ptr<AutoTilingCompileInfo>(ParseAutoTilingRun(context, json_compile_info));
}

/*
 * @brief: tiling parser function of custom ops
 * @param [in] op_type: op_type of ops
 * @param [in] json_compile_info: compile_info of ops
 * @return std::shared_ptr<AutoTilingCompileInfo>: AutoTilingCompileInfo pointer
 */
std::shared_ptr<AutoTilingCompileInfo> ParseAutoTiling(
    const char* op_type, const nlohmann::json& json_compile_info) {
  return std::shared_ptr<AutoTilingCompileInfo>(ParseAutoTilingRun(op_type, json_compile_info));
}

/*
 * @brief: tiling function of ops
 * @param [in] context: inputs/outputs/attrs of ops
 * @return bool: success or not
 */
ge::graphStatus AutoTiling(gert::TilingContext* context) {
  OP_LOGI(context->GetNodeName(), "Entering AutoTiling.");
  auto* compile_info = reinterpret_cast<const AutoTilingCompileInfo*>(context->GetCompileInfo());
  if (compile_info == nullptr) {
    OP_LOGE(context->GetNodeName(), "Autotiling compile info is null");
    return ge::GRAPH_FAILED;
  }
  if (!AutoTilingRun(compile_info->pattern, context, nullptr)) {
    return ge::GRAPH_FAILED;
  }

  SetBlockSyncMode(compile_info, context);

  if (!compile_info->int4_index_list.empty()) {
    auto int4_index_vec = compile_info->int4_index_list;
    for (auto int4_index : int4_index_vec) {
      auto shape = context->GetInputShape(int4_index)->GetStorageShape();
      if ((shape.GetDim(shape.GetDimNum() - 1) % NUM_TOW) != 0) {
        OP_LOGE(context->GetNodeName(),
                "The last dimension of the input with data type int4 must be a multiple of 2.");
        return ge::GRAPH_FAILED;
      }
    }
  }

  return ge::GRAPH_SUCCESS;
}

/*
 * @brief: tiling parser function of ops
 * @param [in] context: compile info of ops
 * @return bool: success or not
 */
ge::graphStatus AutoTilingParser(gert::TilingParseContext *context) {
  OP_LOGI(context->GetNodeName(), "Entering AutoTiling parser.");
  auto json_str = context->GetCompiledJson();
  if (json_str == nullptr) {
    OP_LOGE(context->GetNodeName(), "No json_str gotten from context.");
    return ge::GRAPH_FAILED;
  }

  const nlohmann::json& json_compile_info = nlohmann::json::parse(json_str);
  AutoTilingCompileInfo* compile_info = ParseAutoTilingRun(context, json_compile_info);
  if (compile_info == nullptr) {
    return ge::GRAPH_FAILED;
  }

  auto out = reinterpret_cast<gert::KernelContext *>(context)->GetOutput(0);
  auto deleter = [](void* obj) {
    delete static_cast<AutoTilingCompileInfo*>(obj);
  };
  out->Set(compile_info, deleter);
  return ge::GRAPH_SUCCESS;
}


/*
 * @brief: tiling function of block sync mode
 * @param [in] compileInfo: compile_info of ops
 * @param [in] context: inputs/outputs/attrs of ops
 * @return bool: success or not
 */
void SetBlockSyncMode(const AutoTilingCompileInfo* compileInfo, gert::TilingContext *context) {
  // set bacth mode for block sync schedule
  int64_t tiling_key = context->GetTilingKey();
  if (!compileInfo->block_sync_tiling_keys.empty()) {
    bool exists_block_sync = std::find(compileInfo->block_sync_tiling_keys.begin(),
                                       compileInfo->block_sync_tiling_keys.end(),
                                       tiling_key) != compileInfo->block_sync_tiling_keys.end();
    if (exists_block_sync) {
      context->SetScheduleMode(BLOCK_SYNC_BATCH_MODE);
      OP_LOGD(context->GetNodeName(), "Set block sync batch mode success, tiling_key is %ld.", tiling_key);
    }
  }
}

// register AutoTiling for runtime 2.0
IMPL_OP_OPTILING(DefaultImpl).Tiling(AutoTiling).TilingParse<AutoTilingCompileInfo>(AutoTilingParser);
}  // namespace optiling
