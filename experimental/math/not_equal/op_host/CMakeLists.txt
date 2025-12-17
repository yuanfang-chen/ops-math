add_modules_sources(OPTYPE not_equal ACLNNTYPE aclnn_exclude)

target_compile_options(ophost_math_tiling_obj PRIVATE -Wno-error)
