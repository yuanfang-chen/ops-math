# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

set(COMMON_NAME common_${PKG_NAME})
set(OPHOST_NAME ophost_${PKG_NAME})
set(GRAPH_PLUGIN_NAME graph_plugin_${PKG_NAME})
# interface, 用于收集aclnn/aclnn_inner/aclnn_exclude的def文件
add_library(${OPHOST_NAME}_opdef_aclnn_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_inner_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_exclude_obj INTERFACE)

if(BUILD_OPEN_PROJECT)
  set(MSPROF_INCLUDE  ${OPENSDK_DIR}/include/msprof)
else()
  set(MSPROF_INCLUDE  ${TOP_DIR}/abl/msprof/inc/)
endif()

set(OPAPI_INCLUDE
  ${C_SEC_INCLUDE}
  ${JSON_INCLUDE}
  ${METADEF_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${MSPROF_INCLUDE}
  ${OPS_MATH_DIR}/
  ${OPS_MATH_DIR}/common/include/external
  ${OPS_INCLUDE}
  ${TOP_DIR}/ace/comop/inc/
  ${TOP_DIR}/output/${PRODUCT}/aclnnop_resource
  ${OPS_DIR}/built-in/op_api/inc
  ${OPS_DIR}/built-in/op_api/src
  ${OPS_DIR}/built-in/op_api/inc/level2
)

set(OP_TILING_INCLUDE
  ${C_SEC_INCLUDE}
  ${JSON_INCLUDE}
  ${OPBASE_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${OPS_INCLUDE}
  ${OPS_DIR}
  ${OPS_DIR}/common
  ${OPS_DIR}/utils/inc
  ${OPS_DIR}/built-in
  ${OPS_DIR}/built-in/op_tiling
  ${OPS_DIR}/built-in/op_tiling/runtime
  ${FWKACLLIB_INCLUDE}
  ${CMAKE_BINARY_DIR}/proto/opp
  ${CMAKE_BINARY_DIR}/proto/op_proto
  ${Protobuf_INCLUDE}
)

set(OP_PROTO_INCLUDE
  ${C_SEC_INCLUDE}
  ${OPBASE_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${OPS_INCLUDE}
  ${FWKACLLIB_INCLUDE}
  ${OPS_DIR}
  ${OPS_DIR}/built-in/op_proto/util
  ${OPS_DIR}/built-in/op_proto/inc
  ${OPS_DIR}/built-in/op_proto/runtime
  ${CMAKE_BINARY_DIR}/proto/opp
  ${CMAKE_BINARY_DIR}/proto/op_proto
  ${Protobuf_INCLUDE}
)