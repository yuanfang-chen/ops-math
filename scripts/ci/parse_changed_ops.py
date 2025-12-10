# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import sys
import re

NEW_OPS_PATH = [
    "math",
    "conversion"
    # 添加更多算子路径
]


EXPERIMENTAL_OPS_PATH = [
    "math",
    "conversion",
    "random",
    "npu_ops_math_ext"
    # 添加更多算子路径
]


class OperatorChangeInfo:
    def __init__(self, changed_operators=None, operator_file_map=None, experimental_operators=None):
        self.changed_operators = [] if changed_operators is None else changed_operators
        self.operator_file_map = {} if operator_file_map is None else operator_file_map
        self.experimental_operators = set() if experimental_operators is None else experimental_operators


def extract_operator_name(file_path):
    clean_path = file_path.lstrip('/')
    path_parts = clean_path.split('/')
    default_name = ''

    if len(path_parts) >= 2:
        domain = path_parts[0]
        operator_name = path_parts[1]

        # 检查是否是experimental目录下的算子
        if len(path_parts) >= 3 and path_parts[0] == "experimental":
            domain = path_parts[1]
            operator_name = path_parts[2]
            if domain in EXPERIMENTAL_OPS_PATH:
                return operator_name, True
        
            return default_name, False
        
        if domain in NEW_OPS_PATH:
            return operator_name, False
        
    return default_name, False


def get_operator_info_from_ci(changed_file_info_from_ci):
    """
      get operator change info from ci, ci will write `git diff > /or_filelist.txt`
      :param changed_file_info_from_ci: git diff result file from ci
      :return: None or OperatorChangeInf
      """
    or_file_path = os.path.realpath(changed_file_info_from_ci)
    if not os.path.exists(or_file_path):
        print("[ERROR] change file is not exist, can not get file change info in this pull request.")
        return None
    with open(or_file_path) as or_f:
        lines = or_f.readlines()
        changed_operators = set()
        experimental_operators = set()
        operator_file_map = {}

        for line in lines:
            line = line.strip()
            ext = os.path.splitext(line)[-1].lower()
            if ext in (".md",):
                continue

            operator_name, is_experimental = extract_operator_name(line)
            
            if operator_name:
                # 为experimental算子添加前缀
                if is_experimental:
                    operator_key = f"experimental/{operator_name}"
                    experimental_operators.add(operator_name)
                else:
                    operator_key = operator_name
                    changed_operators.add(operator_name)
                
                if operator_key not in operator_file_map:
                    operator_file_map[operator_key] = []
                operator_file_map[operator_key].append(line)

    return OperatorChangeInfo(changed_operators=list(changed_operators), operator_file_map=operator_file_map,
                              experimental_operators=experimental_operators)


def get_change_ops_list(changed_file_info_from_ci):
    ops_change_info = get_operator_info_from_ci(changed_file_info_from_ci)
    if not ops_change_info:
        print("[INFO] not found ops change info, run all c++.")
        return None

    return ";".join(ops_change_info.changed_operators), ";".join(ops_change_info.experimental_operators)


if __name__ == '__main__':
    result = get_change_ops_list(sys.argv[1])
    
    if result and result[0] and result[1]:
        normal_ops, experimental_ops = result
        # 使用单引号包裹，避免特殊字符被shell解释
        print(f"COMPILED_OPS='{normal_ops}';EXPERIMENTAL_OPS='{experimental_ops}'")
    elif result and result[0]:
        print(f"COMPILED_OPS='{result[0]}';EXPERIMENTAL_OPS=''")
    elif result and result[1]:
        print(f"COMPILED_OPS='';EXPERIMENTAL_OPS='{result[1]}'")
    else:
        print("COMPILED_OPS='';EXPERIMENTAL_OPS=''")
