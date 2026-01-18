# -----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# -----------------------------------------------------------------------------

# 1. 基础路径设置
set(OP_JSON_FILE "${CMAKE_CURRENT_SOURCE_DIR}/LpLoss.json")
set(ASCEND_AUTOGEN_PATH ${CMAKE_CURRENT_BINARY_DIR}/autogen)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

# -----------------------------------------------------------------------------
# 2. [最终修正版] 生成符合严格校验规则的 INI 配置文件
#    修复点：将 .type 改为 .dtype，以匹配 opdesc_parser.py
# -----------------------------------------------------------------------------
set(GEN_INI_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/gen_ini_compat.py")
file(WRITE ${GEN_INI_SCRIPT} "
import sys
import json
import re

src_json = sys.argv[1]
dst_ini = sys.argv[2]

def get_str(val):
    if isinstance(val, list):
        return ','.join(val)
    return str(val)

try:
    with open(src_json, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        data = data[0]
        
    op_type = data['op']
    op_file = re.sub(r'(?<!^)(?=[A-Z])', '_', op_type).lower()
    
    with open(dst_ini, 'w') as f:
        f.write(f'[{op_type}]\\n')
        
        # 基础信息
        f.write(f'opFile.value={op_file}\\n')
        f.write(f'opInterface.value={op_file}\\n')
        f.write(f'dynamicFormat.flag=true\\n')
        
        # 写入 Inputs 定义
        inputs = data.get('input_desc', [])
        for i, item in enumerate(inputs):
            name = item.get('name', f'input{i}')
            types = get_str(item.get('type', 'float'))
            fmt = get_str(item.get('format', 'ND'))
            p_type = item.get('param_type', 'required')
            
            # format 数量补齐逻辑
            type_count = len(types.split(','))
            fmt_count = len(fmt.split(','))
            if fmt_count == 1 and type_count > 1:
                fmt = ','.join([fmt] * type_count)
                
            f.write(f'input{i}.name={name}\\n')
            f.write(f'input{i}.dtype={types}\\n')   # [核心修复] type -> dtype
            f.write(f'input{i}.format={fmt}\\n')
            f.write(f'input{i}.paramType={p_type}\\n')
            
        # 写入 Outputs 定义
        outputs = data.get('output_desc', [])
        for i, item in enumerate(outputs):
            name = item.get('name', f'output{i}')
            types = get_str(item.get('type', 'float'))
            fmt = get_str(item.get('format', 'ND'))
            p_type = item.get('param_type', 'required')
            
            type_count = len(types.split(','))
            fmt_count = len(fmt.split(','))
            if fmt_count == 1 and type_count > 1:
                fmt = ','.join([fmt] * type_count)
                
            f.write(f'output{i}.name={name}\\n')
            f.write(f'output{i}.dtype={types}\\n')  # [核心修复] type -> dtype
            f.write(f'output{i}.format={fmt}\\n')
            f.write(f'output{i}.paramType={p_type}\\n')

        print(f'-- Generated Valid INI for {op_type}')

except Exception as e:
    print(f'Error generating INI: {e}')
    sys.exit(1)
")

# -----------------------------------------------------------------------------
# 3. 执行生成
# -----------------------------------------------------------------------------
foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
    message(STATUS "Generating INI config for ${compute_unit}...")
    execute_process(
        COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${GEN_INI_SCRIPT}
                ${OP_JSON_FILE}
                ${ASCEND_AUTOGEN_PATH}/aic-${compute_unit}-ops-info.ini
        RESULT_VARIABLE EXEC_RESULT
    )
    
    if(NOT "${EXEC_RESULT}" STREQUAL "0")
        message(FATAL_ERROR "Failed to generate .ini config!")
    endif()
endforeach()