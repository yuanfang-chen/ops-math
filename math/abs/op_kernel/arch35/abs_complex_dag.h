// namespace AbsOp {
// using namespace AscendC;
// using namespace Ops::Base;

// #ifdef __CCE_AICORE__
// constexpr static AscendC::MicroAPI::CastTrait castTrait0 = { AscendC::MicroAPI::RegLayout::ZERO,
// AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };
// constexpr static AscendC::MicroAPI::CastTrait castTrait1 = { AscendC::MicroAPI::RegLayout::ZERO,
// AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };
// #endif

// namespace ComplexNormalizeVf {

// // 复数归一化算子 (complex64: 实部和虚部都是float，输出float)
// template <class T, class U>
// struct ComplexNormalizeCustom : public Vec::ElemwiseUnaryOP<T, U> {
//     __aicore__ inline ComplexNormalizeCustom(LocalTensor<T>& dst, LocalTensor<U>& src, uint32_t count)
//     {
// #ifdef __CCE_AICORE__
//         // 常量定义 - float精度
//         constexpr float FLT_MIN_NORMAL = 1.1754943508222875e-38f;
//         constexpr float SCALE_UP = 16777216.0f;              // 2^24
//         constexpr float SCALE_DOWN = 5.9604644775390625e-8f; // 2^-24

//         // 寄存器定义
//         MicroAPI::RegTensor<U, MicroAPI::RegTraitNumTwo> vSrcReg0;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vDstReg0;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vA1;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vB1;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSumSq;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vS;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vResult;

//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vRealFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vImagFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAbsRealFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAbsImagFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vBFloat;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vANormalFloat;

//         MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vABits;
//         MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vExponentBits;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vExponentFloat;

//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vFLT_MIN_NORMAL;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSCALE_UP;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSCALE_DOWN;
//         MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vZero;
//         MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vExponentMask;
//         MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vShiftBits;

//         uint32_t sreg = (uint32_t)count;
//         MicroAPI::MaskReg preg;

//         static constexpr uint32_t repeatStride =
//             static_cast<uint32_t>(VECTOR_REG_WIDTH / sizeof(U) * MicroAPI::RegTraitNumTwo.REG_NUM);
//         uint16_t repeatTime = static_cast<uint16_t>(CeilDivision(count, repeatStride));

//         __ubuf__ U* srcAddr = (__ubuf__ U*)(src.GetPhyAddr());
//         __ubuf__ float* dstAddr = (__ubuf__ float*)(dst.GetPhyAddr());

//         // 加载常量
//         MicroAPI::Duplicate(vFLT_MIN_NORMAL, FLT_MIN_NORMAL);
//         MicroAPI::Duplicate(vSCALE_UP, SCALE_UP);
//         MicroAPI::Duplicate(vSCALE_DOWN, SCALE_DOWN);
//         MicroAPI::Duplicate(vZero, 0);
//         MicroAPI::Duplicate(vExponentMask, 0xFF);
//         MicroAPI::Duplicate(vShiftBits, 23);

//         preg = MicroAPI::UpdateMask<U, MicroAPI::RegTraitNumTwo>(sreg);
//         preg2 = MicroAPI::UpdateMask<float, MicroAPI::RegTraitNumOne>(sreg);

//         __VEC_SCOPE__
//         {
//             for (uint16_t i = 0; i < repeatTime; ++i) {
//                 MicroAPI::LoadAlign(vSrcReg0, srcAddr + i * repeatStride);

//                 MicroAPI::Real<U, T, MicroAPI::RegTraitNumOne>(vRealFloat, vSrcReg0);
//                 MicroAPI::Imag<U, T, MicroAPI::RegTraitNumOne>(vImagFloat, vSrcReg0);

//                 if constexpr (complexdtype == complex32) {
//                     MicroAPI::Cast<float, T, castTrait0>(vRealFloat, vRealFloat, preg2);
//                     MicroAPI::Cast<float, T, castTrait0>(vImagFloat, vImagFloat, preg2);
//                 }
//                 MicroAPI::Abs<float, MicroAPI::RegTraitNumOne>(vAbsRealFloat, vRealFloat);
//                 MicroAPI::Abs<float, MicroAPI::RegTraitNumOne>(vAbsImagFloat, vImagFloat);

//                 MicroAPI::Max<float, MicroAPI::RegTraitNumOne>(vAFloat, vAbsRealFloat, vAbsImagFloat, preg2);
//                 MicroAPI::Min<float, MicroAPI::RegTraitNumOne>(vBFloat, vAbsRealFloat, vAbsImagFloat, preg2);

//                 if constexpr (tilingdata->complexchoice == 0) {
//                     MicroAPI::StoreAlign(dstAddr + i * repeatStride, vAFloat, preg2);
//                 } else {
//                     if constexpr (tilingdata->complexchoice == 1) {
//                         // 提取A的指数因子 (对vAForExp操作)
//                         MicroAPI::ShiftRights<uint32_t, MicroAPI::RegTraitNumOne>(
//                             vExponentBits, MicroAPI::Reinterpret<float, uint32_t>(vAFloat), vShiftBits);
//                         MicroAPI::And<uint32_t, MicroAPI::RegTraitNumOne>(vExponentBits, vExponentBits, vExponentMask);
//                         MicroAPI::ShiftLefts<uint32_t, MicroAPI::RegTraitNumOne>(
//                             vExponentBits, vExponentBits, vShiftBits);
//                         MicroAPI::Reinterpret<uint32_t, float, MicroAPI::RegTraitNumOne>(vExponentFloat, vExponentBits);
//                         // 计算归化值
//                         MicroAPI::Div(vA1, vAFloat, vExponentFloat, preg2);
//                         MicroAPI::Div(vB1, vBFloat, vExponentFloat, preg2);
//                         MicroAPI::Mul(vA1Sq, vA1, vA1, preg2);
//                         MicroAPI::Mul(vB1Sq, vB1, vB1, preg2);
//                         MicroAPI::Add(vSumSq, vA1Sq, vB1Sq, preg2);
//                         MicroAPI::Sqrt(vS, vSumSq, preg2);
//                         MicroAPI::Mul(vResult, vExponentFloat, vS, preg2);
//                         MicroAPI::Mul(vResult, vSCALE_DOWN, vResult, preg2);
//                         MicroAPI::StoreAlign(dstAddr + i * repeatStride, vResult, preg2);
//                     } else {
//                         MicroAPI::Mul(vA1Sq, vAFloat, vAFloat, preg2);
//                         MicroAPI::Mul(vB1Sq, vBFloat, vBFloat, preg2);
//                         MicroAPI::Add(vSumSq, vA1Sq, vB1Sq, preg2);
//                         MicroAPI::Sqrt(vS, vSumSq, preg2);
//                         MicroAPI::StoreAlign(dstAddr + i * repeatStride, vS, preg2);
//                     }
//                 }
//             }
//         }
// #endif
//     }
// };
// } // namespace ComplexNormalizeVf

// // DAG 定义
// template <typename U, typename T>
// struct ComplexNormalizeDag {
//     using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
//     using OpResult = Bind<ComplexNormalizeVf::ComplexNormalizeCustom<T, U>, OpCopyIn0>;
//     using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;

//     using Outputs = Elems<OpCopyOut>;
//     using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
//     using OpDag = DAGSch<Outputs, void, MemCfg>;
// };

// } // namespace AbsOp