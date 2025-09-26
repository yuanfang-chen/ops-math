#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#/
import numpy as np
import sys

caseflat_params = [326, 326, 0, 326, 3, 160, 6, 2101, 128, 59, 64, 64, 64, 64, 0, 0, 0, 0]
case0_params = [326, 326, 0, 326, 3, 160, 6, 2101, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0]
case1_params = [326, 326, 0, 326, 3, 160, 6, 2101, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0]
case2_params = [64, 64, 0, 64, 2, 32, 32, 2405, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0]
case3_params = [128, 128, 0, 128, 2, 64, 64, 2104, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0]
case4_params = [326, 326, 0, 326, 3, 160, 6, 2101, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0]
case5_params = [64, 64, 0, 64, 2, 32, 32, 2405, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0]

params_info = {
    "case0": case0_params,
    "case1": case1_params,
    "case2": case2_params,
    "case3": case3_params,
    "case4": case4_params,
    "case5": case5_params,
    "caseflat": caseflat_params,
}

def main():
    params_list = params_info[sys.argv[1]]   # python gen_tiling.py case0  sys.argv[1]="case0"

    base_params = np.array(params_list, dtype=np.int64)

    tiling_file = open("tiling.bin", "wb")
    base_params.tofile(tiling_file)


if __name__ == '__main__':
    main()