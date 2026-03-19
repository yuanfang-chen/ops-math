# ops-math tf_plugin 构建设计文档

## 1. 概述

在 ops-math 仓中建立 TensorFlow 插件（tf_plugin）的编译机制，参照现有的 onnx_plugin 构建方式，生成 `libop_math_tf_plugin.so` 共享库。插件源文件后续从 canndev 仓迁移。

**核心设计理念**：分离初始化和收集阶段，避免重复判断，提升编译效率。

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

### 3.1 三阶段编译架构

```
┌─────────────────────────────────────────────────────────────┐
│  阶段1: 初始化（顶层 CMakeLists.txt，只调用一次）              │
│  init_tf_plugin_modules()                                    │
│  ├─ 生成 TF protobuf（11个文件）                             │
│  ├─ 创建 OBJECT 库：op_math_tf_plugin_obj                   │
│  └─ 配置编译选项、include、链接库                            │
└──────────────────┬──────────────────────────────────────────┘
                   ↓
┌─────────────────────────────────────────────────────────────┐
│  阶段2: 收集（各子目录 CMakeLists.txt，可多次调用）            │
│  add_tf_plugin_sources()                                     │
│  ├─ 扫描 *_tf_plugin.cpp 文件                                │
│  ├─ 找到文件 → target_sources() 添加到 OBJECT 库             │
│  └─ 无文件 → 跳过，输出 WARNING                              │
└──────────────────┬──────────────────────────────────────────┘
                   ↓
┌─────────────────────────────────────────────────────────────┐
│  阶段3: 链接（symbol.cmake，统一调用）                        │
│  gen_tf_plugin_symbol()                                      │
│  ├─ 创建共享库：op_math_tf_plugin                           │
│  ├─ 链接 OBJECT 库：$<TARGET_OBJECTS:op_math_tf_plugin_obj> │
│  └─ 安装到指定目录                                          │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 核心组件

| 组件 | 类型 | 作用 | 定义位置 | 调用次数 |
|------|------|------|---------|---------|
| `TF_PLUGIN_NAME` | 变量 | 库名称 | `cmake/variables.cmake` | - |
| `init_tf_plugin_modules()` | 函数 | 初始化 OBJECT 库 | `cmake/func.cmake` | **1次（顶层）** |
| `add_tf_plugin_sources()` | 宏 | 收集源文件 | `cmake/func.cmake` | **多次（各目录）** |
| `gen_tf_plugin_symbol()` | 函数 | 生成共享库 | `cmake/symbol.cmake` | 1次 |

### 3.3 设计优势

```
旧设计（每次调用都检查）：
  add_tf_plugin_sources()
    └─ if (NOT TARGET obj) ?     ← 冗余判断
        └─ add_tf_plugin_modules()
            └─ if (NOT TARGET obj) ? ← 再次判断
                └─ 创建库

新设计（零冗余判断）：
  init_tf_plugin_modules()         ← 顶层调用1次
    └─ 创建库（无条件）

  add_tf_plugin_sources()          ← 各目录调用多次
    └─ target_sources()            ← 无if判断，直接添加
```

## 4. 编译方式设计

### 4.1 条件编译机制

**编译条件**：源文件存在即编译

```cmake
# 在各目录的 CMakeLists.txt 中
file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
if (TF_PLUGIN_SRCS)
    target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
else()
    message(WARNING "No TF plugin source files found in ${SOURCE_DIR}")
endif()
```

**扫描路径**：
1. `common/src/framework/` - 自动扫描所有 `*_tf_plugin.cpp`
2. `math/<算子>/framework/` - 可选扫描

**特点**：
- 新增插件无需修改 CMakeLists.txt
- 自动发现所有符合命名规则的文件
- 无源文件时跳过编译，不影响其他模块

### 4.2 编译产物链路

```
*_tf_plugin.cpp (源文件)
    ↓
[op_math_tf_plugin_obj] (OBJECT 库 - 阶段1创建)
    ├── TF protobuf 生成的 .o 文件
    └── *_tf_plugin.cpp 编译的 .o 文件 (阶段2添加)
    ↓
[op_math_tf_plugin] (共享库 - 阶段3链接)
    ↓
libop_math_tf_plugin.so (最终产物)
```

### 4.3 库名和符号

| 组件 | 名称 | 说明 |
|------|------|------|
| OBJECT 库 | `op_math_tf_plugin_obj` | 中间产物，阶段1创建 |
| 共享库 | `op_math_tf_plugin` | CMake 目标名，阶段3创建 |
| 文件名 | `libop_math_tf_plugin.so` | 最终文件名 |
| 安装目录 | `${TF_PLUGIN_LIB_INSTALL_DIR}` | 安装路径 |

## 5. CMake 修改清单

### 5.1 需要修改的文件

| 文件 | 修改内容 | 新增代码行数（估计） |
|------|---------|-------------------|
| `cmake/variables.cmake` | 添加 `TF_PLUGIN_NAME` 变量 | 1 |
| `cmake/func.cmake` | 添加 `init_tf_plugin_modules()` 函数 | ~50 |
| `cmake/func.cmake` | 添加 `add_tf_plugin_sources()` 宏 | ~10 |
| `cmake/symbol.cmake` | 添加 `gen_tf_plugin_symbol()` 函数 | ~30 |
| `cmake/symbol.cmake` | 集成到 `gen_norm_symbol()` | 1 |
| **顶层 CMakeLists.txt** | 调用 `init_tf_plugin_modules()` | 1 |
| `common/src/framework/CMakeLists.txt` | 调用 `add_tf_plugin_sources()` | 1 |
| **总计** | - | **~94 行** |

### 5.2 具体修改内容

#### 5.2.1 `cmake/variables.cmake`

**新增**：
```cmake
set(TF_PLUGIN_NAME op_${PKG_NAME}_tf_plugin)
set(TF_PLUGIN_LIB_INSTALL_DIR ${OPP_PREFIX}/built-in/framework/tensorflow)
set(TF_PLUGIN_COMMON_INCLUDE
  ${OPS_MATH_DIR}
  ${OPS_MATH_DIR}/common/inc/framework
  ${OPS_MATH_DIR}/common/inc/op_graph
  ${OPS_MATH_DIR}/common/stub/inc/framework
)
```

**插入位置**：紧接 `set(ONNX_PLUGIN_NAME ...)` 后

#### 5.2.2 `cmake/func.cmake`

**新增函数 1**：`init_tf_plugin_modules()`（顶层初始化，只调用一次）

```cmake
function(init_tf_plugin_modules)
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

  # 创建 OBJECT 库（只创建一次）
  add_library(${TF_PLUGIN_NAME}_obj OBJECT ${tf_proto_h})

  # 配置编译选项
  set_target_properties(${TF_PLUGIN_NAME}_obj PROPERTIES
    CXX_STANDARD 17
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
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            $<BUILD_INTERFACE:dlog_headers>
            json
  )
endfunction()
```

**新增函数 2**：`add_tf_plugin_sources()` 宏（收集源文件，可多次调用）

```cmake
macro(add_tf_plugin_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  # 扫描源文件
  file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
  if (TF_PLUGIN_SRCS)
    # 直接添加源文件，无需检查 TARGET 是否存在（已在阶段1创建）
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
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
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

#### 5.2.4 **顶层 CMakeLists.txt**（新增调用）

**在 `add_subdirectory(common/src/framework)` 之前添加**：

```cmake
# ===================================================
# 阶段1: 插件模块初始化（只调用一次）
# ===================================================
init_onnx_plugin_modules()  # 现有 ONNX 插件
init_tf_plugin_modules()    # 新增 TF 插件

# ===================================================
# 阶段2: 添加子目录（收集源文件）
# ===================================================
add_subdirectory(common/src/framework)
```

#### 5.2.5 `common/src/framework/CMakeLists.txt`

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
| 初始化函数 | `init_onnx_plugin_modules()` | `init_tf_plugin_modules()` |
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
    cmake ..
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
├── proto/tf/proto/
│   ├── versions.pb.cc
│   ├── resource_handle.pb.cc
│   └── ... (其他9个proto生成的文件)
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

# 4. 检查是否包含预期的proto符号
nm build/libop_math_tf_plugin.so | grep tensorflow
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
| intf_pub_cxx17 | CANN SDK | CANN 库 |
| register | CANN SDK | CANN 库 |

**链接库说明**：
- **架构保持与 onnx_plugin 一致**：使用 ops-math 的标准链接库集合
- **链接库列表**：`intf_pub_cxx17`, `c_sec`, `register`, `rt2_registry_static`, `unified_dlog`
- **与 canndev 的差异**：canndev 使用 `graph`, `graph_base`, `alog`, `error_manager`, `_caffe_parser`, `ascend_protobuf`，但 ops-math 采用不同的库架构
- **迁移注意事项**：从 canndev 迁移的源文件可能需要调整头文件路径和依赖库名称

### 10.2 运行时依赖

```
libop_math_tf_plugin.so
├── libregister.so
├── librt2_registry_static.so
├── libunified_dlog.so
├── libc_sec.so
└── libintf_pub_cxx17.so
```

## 11. 实施检查清单

### 11.1 基础设施

- [ ] variables.cmake 添加 TF_PLUGIN_NAME 和 TF_PLUGIN_LIB_INSTALL_DIR
- [ ] variables.cmake 添加 TF_PLUGIN_COMMON_INCLUDE
- [ ] func.cmake 添加 init_tf_plugin_modules()
- [ ] func.cmake 添加 add_tf_plugin_sources()
- [ ] symbol.cmake 添加 gen_tf_plugin_symbol()
- [ ] symbol.cmake 集成 gen_tf_plugin_symbol()
- [ ] **顶层 CMakeLists.txt 调用 init_tf_plugin_modules()**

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

### 11.4 性能验证

- [ ] 验证 init_tf_plugin_modules() 只调用一次
- [ ] 验证 add_tf_plugin_sources() 无冗余 TARGET 检查
- [ ] 对比旧设计，确认编译时间无退化

## 12. 设计优势总结

### 12.1 与旧设计对比

| 方面 | 旧设计 | 新设计 |
|------|--------|--------|
| 冗余判断 | 每次调用都检查 `if (NOT TARGET ...)` | 零冗余判断 |
| 函数职责 | `add_tf_plugin_modules()` 既创建又配置 | `init_tf_plugin_modules()` 只初始化一次 |
| 调用次数 | 多次（带检查） | 初始化1次，收集多次 |
| 代码可读性 | 两阶段不清晰 | 三阶段明确：初始化→收集→链接 |
| 扩展性 | 难以添加新插件类型 | 统一模式，易于扩展 |

### 12.2 关键改进点

```
改进1: 零冗余判断
  ❌ 旧: if (NOT TARGET obj) → 每次都检查
  ✅ 新: 提前创建 → 无需检查

改进2: 职责分离
  ❌ 旧: add_tf_plugin_modules() 职责混杂
  ✅ 新: init_...() 初始化 + add_...() 收集

改进3: 调用明确
  ❌ 旧: 不清楚何时调用、调用几次
  ✅ 新: init_...() 顶层1次 + add_...() 各目录多次

改进4: 扩展友好
  ❌ 旧: 添加 torch_plugin 需重复模式
  ✅ 新: 统一接口，复制即可
```

---

**文档版本**：v2.0
**创建日期**：2026-03-19
**作者**：CANN ops-math 团队
**更新日期**：2026-03-19
**更新说明**：采用"先创建库target"设计，避免冗余判断
