# ops-math tf_plugin 构建设计文档

## 1. 概述

在 ops-math 仓中建立 TensorFlow 插件（tf_plugin）的编译机制，参照现有的 onnx_plugin 构建方式，生成 `libop_math_tf_plugin.so` 共享库。插件源文件后续从 canndev 仓迁移。

## 2. 目录结构设计

### 2.1 整体目录结构

```
ops-math/
├── cmake/
│   ├── func.cmake                   # 编译函数定义
│   ├── variables.cmake              # 变量定义
│   └── symbol.cmake                 # 符号生成函数
├── common/
│   └── src/
│       └── framework/
│           ├── *_onnx_plugin.cpp    # 现有 ONNX 插件
│           ├── *_tf_plugin.cpp       # 新增 TF 插件（从 canndev 迁移）
│           └── CMakeLists.txt         # 编译配置入口
├── math/
│   └── <op_name>/                   # 算子目录（可选）
│       └── framework/               # 算子特定插件（可选）
│           └── <op>_tf_plugin.cpp
└── build/                           # 编译输出目录
```

### 2.2 文件组织方式

**类型 1：通用插件**（推荐）
- 位置：`common/src/framework/`
- 命名：`<算子名>_tf_plugin.cpp`
- 示例：`add_tf_plugin.cpp`, `mul_tf_plugin.cpp`

**类型 2：算子特定插件**（可选）
- 位置：`math/<算子>/framework/`
- 命名：`<算子>_tf_plugin.cpp`
- 示例：`math/concat/framework/concat_d_tf_plugin.cpp`

**原则**：
- 优先放在 `common/src/framework/`，便于统一管理
- 复杂算子或算子特定逻辑可放在算子目录下

## 3. 编译结构设计

### 3.1 编译层次

```
[第一层] 变量定义 (variables.cmake)
    ↓
    TF_PLUGIN_NAME = "op_math_tf_plugin"

[第二层] 宏调用 (CMakeLists.txt)
    ↓
    add_tf_plugin_sources()

[第三层] 宏展开 (func.cmake)
    ↓
    file(GLOB *_tf_plugin.cpp)
    ↓
    add_tf_plugin_modules()

[第四层] 函数执行 (func.cmake)
    ↓
    + 生成 TF protobuf
    + 创建 OBJECT 库
    + 配置编译选项

[第五层] 符号生成 (symbol.cmake)
    ↓
    gen_tf_plugin_symbol()
    ↓
    链接为共享库
```

### 3.2 核心组件

| 组件 | 类型 | 作用 | 定义位置 |
|------|------|------|---------|
| `TF_PLUGIN_NAME` | 变量 | 库名称 | `cmake/variables.cmake` |
| `add_tf_plugin_sources()` | 宏 | 扫描源文件 | `cmake/func.cmake` |
| `add_tf_plugin_modules()` | 函数 | 创建 OBJECT 库 | `cmake/func.cmake` |
| `gen_tf_plugin_symbol()` | 函数 | 生成共享库 | `cmake/symbol.cmake` |

## 4. 编译方式设计

### 4.1 自动扫描机制

**文件扫描规则**：
```cmake
file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
```

**扫描路径**：
1. `common/src/framework/` - 自动扫描所有 `*_tf_plugin.cpp`
2. `math/<算子>/framework/` - 可选扫描

**优点**：
- 新增插件无需修改 CMakeLists.txt
- 自动发现所有符合命名规则的文件

### 4.2 编译产物链路

```
*_tf_plugin.cpp (源文件)
    ↓
[op_math_tf_plugin_obj] (OBJECT 库)
    ├── TF protobuf 生成的 .o 文件
    └── *_tf_plugin.cpp 编译的 .o 文件
    ↓
[op_math_tf_plugin] (共享库)
    ↓
libop_math_tf_plugin.so (最终产物)
```

### 4.3 库名和符号

| 组件 | 名称 | 说明 |
|------|------|------|
| OBJECT 库 | `op_math_tf_plugin_obj` | 中间产物 |
| 共享库 | `op_math_tf_plugin` | CMake 目标名 |
| 文件名 | `libop_math_tf_plugin.so` | 最终文件名 |
| 安装目录 | `${TF_PLUGIN_LIB_INSTALL_DIR}` | 安装路径 |

## 5. CMake 修改清单

### 5.1 需要修改的文件

| 文件 | 修改内容 | 新增代码行数（估计） |
|------|---------|-------------------|
| `cmake/variables.cmake` | 添加 `TF_PLUGIN_NAME` 变量 | 1 |
| `cmake/func.cmake` | 添加 `add_tf_plugin_modules()` 函数 | ~50 |
| `cmake/func.cmake` | 添加 `add_tf_plugin_sources()` 宏 | ~10 |
| `cmake/symbol.cmake` | 添加 `gen_tf_plugin_symbol()` 函数 | ~30 |
| `cmake/symbol.cmake` | 集成到 `gen_norm_symbol()` | 1 |
| `common/src/framework/CMakeLists.txt` | 调用编译宏 | 1 |
| **总计** | - | **~93 行** |

### 5.2 具体修改内容

#### 5.2.1 `cmake/variables.cmake`

**新增**：
```cmake
set(TF_PLUGIN_NAME op_${PKG_NAME}_tf_plugin)
```

**插入位置**：紧接 `set(ONNX_PLUGIN_NAME ...)` 后

#### 5.2.2 `cmake/func.cmake`

**新增函数 1**：`add_tf_plugin_modules()`

```cmake
function(add_tf_plugin_modules)
  if (NOT TARGET ${TF_PLUGIN_NAME}_obj)
    # 生成 TF protobuf（完整11个文件，与canndev保持一致）
    set(tf_proto_srcs
      ${ASCEND_DIR}/include/proto/tensorflow/versions.proto
      ${ASCEND_DIR}/include/proto/tensorflow/resource_handle.proto
      ${ASCEND_DIR}/include/proto/tensorflow/tensor_shape.proto
      ${ASCEND_DIR}/include/proto/tensorflow/function.proto
      ${ASCEND_DIR}/include/proto/tensorflow/node_def.proto
      ${ASCEND_DIR}/include/proto/tensorflow/graph.proto
      ${ASCEND_DIR}/include/proto/tensorflow/tensor.proto
      ${ASCEND_DIR}/include/proto/tensorflow/attr_value.proto
      ${ASCEND_DIR}/include/proto/tensorflow/graph_library.proto
      ${ASCEND_DIR}/include/proto/tensorflow/types.proto
      ${ASCEND_DIR}/include/proto/tensorflow/op_def.proto
    )

    protobuf_generate_external(tf tf_proto_cc tf_proto_h ${tf_proto_srcs})

    # 创建 OBJECT 库
    add_library(${TF_PLUGIN_NAME}_obj OBJECT ${tf_proto_h})

    set_target_properties(${TF_PLUGIN_NAME}_obj PROPERTIES
      CXX_STANDARD 14
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )

    target_include_directories(${TF_PLUGIN_NAME}_obj
      PRIVATE
      ${OP_PROTO_INCLUDE}
      ${Protobuf_INCLUDE}
      ${CMAKE_BINARY_DIR}/proto
      ${TF_PLUGIN_COMMON_INCLUDE}
    )

    target_compile_options(${TF_PLUGIN_NAME}_obj
      PRIVATE -Dgoogle=ascend_private
              -fvisibility=hidden
              -Wno-shadow
              -Wno-unused-parameter
    )

    target_link_libraries(${TF_PLUGIN_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>
              $<BUILD_INTERFACE:dlog_headers>
              json
    )
  endif()
endfunction()
```

**新增函数 2**：`add_tf_plugin_sources()` 宏

```cmake
macro(add_tf_plugin_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
  if (TF_PLUGIN_SRCS)
    add_tf_plugin_modules()
    target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
  else()
    message(WARNING "No TF plugin source files found in ${SOURCE_DIR}")
  endif()
endmacro()
```

**插入位置**：紧接 `add_onnx_plugin_sources()` 宏后

#### 5.2.3 `cmake/symbol.cmake`

**新增函数**：`gen_tf_plugin_symbol()`

```cmake
function(gen_tf_plugin_symbol)
  if (NOT TARGET ${TF_PLUGIN_NAME}_obj)
    return()
  endif()

  add_library(
    ${TF_PLUGIN_NAME} SHARED
    $<$<TARGET_EXISTS:${TF_PLUGIN_NAME}_obj>:$<TARGET_OBJECTS:${TF_PLUGIN_NAME}_obj>>
  )

  target_link_libraries(
    ${TF_PLUGIN_NAME}
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
            -Wl,--whole-archive
            rt2_registry_static
            -Wl,--no-whole-archive
            unified_dlog
            $<$<CONFIG:Release>:-s>
  )

  target_link_directories(${TF_PLUGIN_NAME} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)

  install(
    TARGETS ${TF_PLUGIN_NAME}
    LIBRARY DESTINATION ${TF_PLUGIN_LIB_INSTALL_DIR}
  )
endfunction()
```

**修改函数**：`gen_norm_symbol()`

```cmake
function(gen_norm_symbol)
  gen_common_symbol()

  gen_ophost_symbol()
  gen_opgraph_symbol()
  gen_opapi_symbol()

  gen_onnx_plugin_symbol()
  gen_tf_plugin_symbol()  # 新增
endfunction()
```

#### 5.2.4 `common/src/framework/CMakeLists.txt`

**修改**：在 `add_onnx_plugin_sources()` 后添加

```cmake
add_onnx_plugin_sources()
add_tf_plugin_sources()  # 新增
```

## 6. 与 onnx_plugin 对比

| 特性 | onnx_plugin | tf_plugin |
|------|-------------|-----------|
| 文件后缀 | `*_onnx_plugin.cpp` | `*_tf_plugin.cpp` |
| 扫描宏 | `add_onnx_plugin_sources()` | `add_tf_plugin_sources()` |
| OBJECT 库名 | `op_math_onnx_plugin_obj` | `op_math_tf_plugin_obj` |
| 共享库名 | `op_math_onnx_plugin` | `op_math_tf_plugin` |
| 共享库文件 | `libop_math_onnx_plugin.so` | `libop_math_tf_plugin.so` |
| Proto 文件 | `ge_onnx.proto` (1个) | TF proto (11个): versions.proto, resource_handle.proto, tensor_shape.proto, function.proto, node_def.proto, graph.proto, tensor.proto, attr_value.proto, graph_library.proto, types.proto, op_def.proto |
| 命名空间 | `ge::onnx::NodeProto` | `ge::tensorflow::NodeDef` |
| 头文件 | `onnx_common.h` | `tf_common.h` |

## 7. 从 canndev 迁移说明

### 7.1 迁移范围

**源文件**：
- 从：`canndev/ops/built-in/framework/tf_plugin/*_plugin.cc`
- 到：`ops-math/common/src/framework/*_tf_plugin.cpp`

**重命名规则**：
- `add_plugin.cc` → `add_tf_plugin.cpp`
- `mul_plugin.cc` → `mul_tf_plugin.cpp`
- 保持相同的算子名称

### 7.2 代码调整

**需要修改的部分**：
1. 头文件包含路径
2. 命名空间引用
3. Proto 文件路径（如有差异）

**无需修改的部分**：
1. 算子注册逻辑（`REGISTER_CUSTOM_OP`）
2. 参数解析逻辑
3. 核心业务逻辑

### 7.3 迁移步骤

```
[1] 复制文件
    cp canndev/.../add_plugin.cc ops-math/common/src/framework/add_tf_plugin.cpp

[2] 调整头文件
    // 修改前
    #include "register/register.h"

    // 修改后（如路径不同）
    #include "tf_common.h"

[3] 编译验证
    cd ops-math/build
    make -j8

[4] 符号验证
    nm -D libop_math_tf_plugin.so | grep Add
```

## 8. 编译和验证

### 8.1 编译命令

```bash
# 完整编译
cd ops-math
mkdir build && cd build
cmake ..
make -j8

# 仅编译 TF 插件
make op_math_tf_plugin
```

### 8.2 预期产物

```
build/
├── common/src/framework/CMakeFiles/op_math_tf_plugin_obj.dir/
│   ├── add_tf_plugin.cpp.o
│   ├── mul_tf_plugin.cpp.o
│   └── ...
└── libop_math_tf_plugin.so
```

### 8.3 验证方法

```bash
# 1. 检查符号导出
nm -D build/libop_math_tf_plugin.so | grep "_Z.*ParseParams"

# 2. 检查依赖
ldd build/libop_math_tf_plugin.so

# 3. 检查文件大小
ls -lh build/libop_math_tf_plugin.so
```

## 9. 安装和部署

### 9.1 安装路径

```
${INSTALL_PATH}/opp/built-in/framework/tensorflow/
└── libop_math_tf_plugin.so
```

### 9.2 使用方式

**在 CANN 框架中自动加载**：
```cpp
// 初始化时自动加载
AclGrphParseUtil::AclParserInitialize(options);
// 自动从安装路径加载 libop_math_tf_plugin.so
```

**手动加载（测试用）**：
```cpp
void* handle = dlopen("libop_math_tf_plugin.so", RTLD_LAZY);
```

## 10. 依赖项

### 10.1 编译时依赖

| 依赖 | 版本 | 来源 |
|------|------|------|
| TensorFlow protobuf | TF SDK | `${ASCEND_DIR}/include/proto/` |
| Protobuf 编译器 | 3.x | CANN third_party |
| intf_pub_cxx14 | CANN SDK | CANN 库 |
| register | CANN SDK | CANN 库 |

**链接库说明**：
- **架构保持与 onnx_plugin 一致**：使用 ops-math 的标准链接库集合
- **链接库列表**：`intf_pub_cxx14`, `c_sec`, `register`, `rt2_registry_static`, `unified_dlog`
- **与 canndev 的差异**：canndev 使用 `graph`, `graph_base`, `alog`, `error_manager`, `_caffe_parser`, `ascend_protobuf`，但 ops-math 采用不同的库架构
- **迁移注意事项**：从 canndev 迁移的源文件可能需要调整头文件路径和依赖库名称

### 10.2 运行时依赖

```
libop_math_tf_plugin.so
├── libregister.so
├── librt2_registry_static.so
├── libunified_dlog.so
├── libc_sec.so
└── libintf_pub_cxx14.so
```

## 11. 实施检查清单

### 11.1 基础设施

- [ ] variables.cmake 添加 TF_PLUGIN_NAME
- [ ] func.cmake 添加 add_tf_plugin_modules()
- [ ] func.cmake 添加 add_tf_plugin_sources()
- [ ] symbol.cmake 添加 gen_tf_plugin_symbol()
- [ ] symbol.cmake 集成 gen_tf_plugin_symbol()

### 11.2 集成测试

- [ ] CMakeLists.txt 调用 add_tf_plugin_sources()
- [ ] 创建测试插件文件
- [ ] 编译通过
- [ ] 符号导出正确

### 11.3 迁移验证

- [ ] 从 canndev 迁移 10 个算子
- [ ] 编译验证
- [ ] 运行时加载测试
- [ ] 与 onnx_plugin 共存验证

---

**文档版本**：v1.0
**创建日期**：2026-03-19
**作者**：CANN ops-math 团队
