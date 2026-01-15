# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

# 再次安全检查：确保包含路径存在（防止某些构建系统未继承根目录配置）
if(DEFINED ASCEND_CANN_PACKAGE_PATH)
    include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
endif()

# 自动扫描并添加算子源文件
# OPTYPE: 算子类型名 (需与 op_def.cpp 中的 OP_ADD(LpLoss) 保持一致)
# ACLNNTYPE: 生成的 API 接口前缀
add_modules_sources(OPTYPE LpLoss ACLNNTYPE aclnn)