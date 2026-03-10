/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file is_close_dag.h
 * atan:
 * atan(x) = x - x^3/3 + x^5/5 - x^7/7 + x^9/9 - x^11/11 + x^13/13... (|x|<=1)
 *         = pi/4 + atan((x-1)/(x+1)) (x>1)
 *         = pi/8 + atan((x-tan(pi/8))/(1+tan(pi/8)*x)) (tan(pi/8)=0.4142135623730950) (x > tan(pi/8) and x <
 * tan(pi/4)))
 */

 #ifndef ATAN_DAG_H
 #define ATAN_DAG_H
 #include "op_kernel/atvoss/atp/dag.h"
 #include "op_kernel/atvoss/atp/vec.h"
 #include "op_kernel/atvoss/atp/placeholder.h"
 
 namespace AtanOp {
 using namespace AscendC;
 
 template <typename T>
 struct AtanDag {
     using InputX1T = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
 
     // cast
     using InputX1 = Bind<Vec::Cast<float, T, 0>, InputX1T>;
 
     using AtanRes = Bind<Vec::AtanPolyApprox<float>, InputX1>;
     using OpCastRes = Bind<Vec::Cast<T, float, 1>, AtanRes>;
     using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpCastRes>;
 
     // 指定输出节点
     using Outputs = Elems<OpCopyOut>;
     using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
     using OpDag = DAGSch<Outputs, void, MemCfg>;
 };
 } // namespace AtanOp
 
 #endif // ATAN_DAG_H