if (UT_TEST_ALL OR OP_KERNEL_UT)
    # TileCustom 自己的 tiling 源码
    set(tile_custom_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/tile_custom.cpp
        )

    # AddOpTestCase 参数：
    # 1. kernel 名称（与 AscendC kernel 函数名保持一致）
    # 2. soc 版本，例如 "ascend910B3"、"Ascend910B1" 等
    # 3. 自定义编译宏，这里不需要则传空字符串
    # 4. tiling 源码文件列表
    AddOpTestCase(tile_custom "ascend910B3" "" "${tile_custom_tiling_files}")
endif()
