if (json_FOUND)
    message(STATUS "Package json has been found.")
    return()
endif()

find_path(JSON_INCLUDE
    NAMES nlohmann/json.hpp
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(json
    FOUND_VAR
        json_FOUND
    REQUIRED_VARS
        JSON_INCLUDE
    )

if(json_FOUND)
    set(JSON_INCLUDE_DIR ${JSON_INCLUDE})

    add_library(json INTERFACE IMPORTED)
    set_target_properties(json PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${JSON_INCLUDE}")
    target_compile_definitions(json INTERFACE nlohmann=ascend_nlohmann)
endif()
