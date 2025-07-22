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

if(DEFINED ENV{ASCEND_CUSTOM_PATH})
    set(ASCEND_DIR $ENV{ASCEND_CUSTOM_PATH})
else()
    if ("$ENV{USER}" STREQUAL "root")
        set(ASCEND_DIR /usr/local/Ascend/latest)
    else ()
        set(ASCEND_DIR $ENV{HOME}/Ascend/latest)
    endif()
endif()
message(STATUS "Search libs under install path ${ASCEND_DIR}")

if(BUILD_OPEN_PROJECT)
    set(C_SEC_INCLUDE ${OPENSDK_DIR}/c_sec/include/)
    set(ACL_EXTERNAL_INCLUDE ${OPENSDK_DIR}/include/ascendcl/external/)
    set(HCCL_EXTERNAL_INCLUDE ${OPENSDK_DIR}/include/hccl/external)
    set(ACL_EXTERNAL_INC_INCLUDE ${ASCEND_DIR}/runtime/include/acl)
    set(RUNTIME_INCLUDE ${OPENSDK_DIR}/include/runtime/)
    set(MSPROF_INCLUDE  ${OPENSDK_DIR}/include/msprof)
    set(NNOPBASE_INCLUDE ${OPENSDK_DIR}/include/nnopbase/
                         ${OPENSDK_DIR}/include/nnopbase/external/)
    set(JSON_INCLUDE ${OPENSDK_DIR}/json/include)
else()
    set(C_SEC_INCLUDE ${TOP_DIR}/abl/libc_sec/include/)
    set(ACL_EXTERNAL_INCLUDE ${TOP_DIR}/ace/npuruntime/acl/inc/external/)
    set(HCCL_EXTERNAL_INCLUDE ${TOP_DIR}/ace/comop/inc/external)
    set(ACL_EXTERNAL_INC_INCLUDE ${ACL_EXTERNAL_INCLUDE}/acl/)
    set(RUNTIME_INCLUDE ${TOP_DIR}/ace/npuruntime/inc/runtime
                        ${TOP_DIR}/ace/npuruntime/inc/)
    set(MSPROF_INCLUDE  ${TOP_DIR}/abl/msprof/inc/)
    set(NNOPBASE_INCLUDE ${TOP_DIR}/ace/npuruntime/inc/nnopbase/
                         ${TOP_DIR}/ace/npuruntime/inc/external/)
    set(JSON_INCLUDE ${TOP_DIR}/open_source/json/include/)
endif()

set(OPAPI_INCLUDE
    ${OPS_INCLUDE}
    ${C_SEC_INCLUDE}
    ${RUNTIME_INCLUDE}
    ${MSPROF_INCLUDE}
    ${NNOPBASE_INCLUDE}
    ${JSON_INCLUDE}
    ${METADEF_DIR}
    ${METADEF_DIR}/inc
    ${METADEF_DIR}/inc/external
    ${METADEF_DIR}/external
    ${ACL_EXTERNAL_INCLUDE}
    ${HCCL_EXTERNAL_INCLUDE}
    ${ACL_EXTERNAL_INC_INCLUDE}
    ${TOP_DIR}/ace/comop/inc/
    ${TOP_DIR}/output/${PRODUCT}/aclnnop_resource
    ${OPS_DIR}/built-in/op_api/inc
    ${OPS_DIR}/built-in/op_api/src
    ${OPS_DIR}/built-in/op_api/inc/level2)

set(OP_TILING_INCLUDE
    ${ASCEND_DIR}/include # for BUILD_OPEN_PROJECT
    ${OPS_INCLUDE}
    ${C_SEC_INCLUDE}
    ${RUNTIME_INCLUDE}
    ${MSPROF_INCLUDE}
    ${NNOPBASE_INCLUDE}
    ${JSON_INCLUDE}
    ${ACL_EXTERNAL_INCLUDE}
    ${OPS_DIR}
    ${OPS_DIR}/common
    ${OPS_DIR}/utils/inc
    ${OPS_DIR}/built-in
    ${OPS_DIR}/conv
    ${OPS_DIR}/built-in/op_tiling
    ${OPS_DIR}/built-in/op_tiling/runtime
    ${FWKACLLIB_INCLUDE}
    ${METADEF_DIR}
    ${METADEF_INCLUDE}
    ${METADEF_INCLUDE}/common
    ${METADEF_INCLUDE}/common/util
    ${METADEF_INCLUDE}/external
    ${METADEF_INCLUDE}/external/graph
    ${METADEF_INCLUDE}/external/exe_graph
    ${METADEF_INCLUDE}/exe_graph
    ${GRAPHENGINE_INCLUDE}
    ${GRAPHENGINE_INCLUDE}/external
    ${CMAKE_BINARY_DIR}/proto/opp
    ${CMAKE_BINARY_DIR}/proto/op_proto
    ${Protobuf_INCLUDE}
)

set(OP_HOST_INCLUDE
    ${ASCEND_DIR}/include # for BUILD_OPEN_PROJECT
    ${C_SEC_INCLUDE}
    ${NNOPBASE_INCLUDE}
    ${METADEF_INCLUDE}
    ${METADEF_INCLUDE}/external
)

set(OP_PROTO_INCLUDE
    ${ASCEND_DIR}/include # for BUILD_OPEN_PROJECT
    ${OPS_INCLUDE}
    ${C_SEC_INCLUDE}
    ${RUNTIME_INCLUDE}
    ${MSPROF_INCLUDE}
    ${FWKACLLIB_INCLUDE}
    ${OPS_DIR}
    ${OPS_DIR}/built-in/op_proto/util
    ${OPS_DIR}/built-in/op_proto/inc
    ${OPS_DIR}/built-in/op_proto/runtime
    ${METADEF_DIR}
    ${METADEF_DIR}/third_party/transformer/inc
    ${METADEF_INCLUDE}
    ${METADEF_INCLUDE}/external
    ${METADEF_INCLUDE}/external/ge
    ${METADEF_INCLUDE}/external/exe_graph
    ${METADEF_INCLUDE}/external/graph
    ${METADEF_INCLUDE}/exe_graph
    ${GRAPHENGINE_INCLUDE}
    ${GRAPHENGINE_INCLUDE}/external
    ${CMAKE_BINARY_DIR}/proto/opp
    ${CMAKE_BINARY_DIR}/proto/op_proto
    ${Protobuf_INCLUDE}
)