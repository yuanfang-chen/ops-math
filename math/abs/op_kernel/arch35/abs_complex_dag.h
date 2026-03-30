namespace AbsOp {
using namespace AscendC;
using namespace Ops::Base;

namespace ComplexNormalizeVf {

// 复数归一化算子 (complex64: 实部和虚部都是float，输出float)
template <>
struct ComplexNormalizeCustom<float, complex64_t> : public Vec::ElemwiseUnaryOP<float, complex64_t> {
    __aicore__ inline ComplexNormalizeCustom(LocalTensor<float>& dst, LocalTensor<complex64_t>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        // 常量定义 - float精度
        constexpr float FLT_MIN_NORMAL = 1.1754943508222875e-38f;
        constexpr float SCALE_UP = 16777216.0f;                    // 2^24
        constexpr float SCALE_DOWN = 5.9604644775390625e-8f;       // 2^-24
        
        // 寄存器定义
        MicroAPI::RegTensor<complex64_t, MicroAPI::RegTraitNumTwo> vSrcReg0;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vDstReg0;
        
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vRealFloat;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vImagFloat;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAbsRealFloat;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAbsImagFloat;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAFloat;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vBFloat;
        
        MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vABits;
        MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vExponentBits;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vExponentFloat;
        
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vFLT_MIN_NORMAL;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSCALE_UP;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSCALE_DOWN;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vZero;
        MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vExponentMask;
        MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vShiftBits;
        
        uint32_t sreg = (uint32_t)count;
        MicroAPI::MaskReg preg;
        
        static constexpr uint32_t repeatStride =
            static_cast<uint32_t>(VECTOR_REG_WIDTH / sizeof(complex64_t) * MicroAPI::RegTraitNumTwo.REG_NUM);
        uint16_t repeatTime = static_cast<uint16_t>(CeilDivision(count, repeatStride));
        
        __ubuf__ complex64_t* srcAddr = (__ubuf__ complex64_t*)(src.GetPhyAddr());
        __ubuf__ float* dstAddr = (__ubuf__ float*)(dst.GetPhyAddr());
        
        // 加载常量
        MicroAPI::Dup<float, MicroAPI::RegTraitNumOne>(vFLT_MIN_NORMAL, FLT_MIN_NORMAL);
        MicroAPI::Dup<float, MicroAPI::RegTraitNumOne>(vSCALE_UP, SCALE_UP);
        MicroAPI::Dup<float, MicroAPI::RegTraitNumOne>(vSCALE_DOWN, SCALE_DOWN);
        MicroAPI::Dup<float, MicroAPI::RegTraitNumOne>(vZero, 0.0f);
        MicroAPI::Dup<uint32_t, MicroAPI::RegTraitNumOne>(vExponentMask, 0xFF);
        MicroAPI::Dup<uint32_t, MicroAPI::RegTraitNumOne>(vShiftBits, 23);
        
        __VEC_SCOPE__
        {
            for (uint16_t i = 0; i < repeatTime; ++i) {
                preg = MicroAPI::UpdateMask<complex64_t, MicroAPI::RegTraitNumTwo>(sreg);
                
                MicroAPI::LoadAlign(vSrcReg0, srcAddr + i * repeatStride);
                
                MicroAPI::Real<complex64_t, float, MicroAPI::RegTraitNumOne>(vRealFloat, vSrcReg0);
                MicroAPI::Imag<complex64_t, float, MicroAPI::RegTraitNumOne>(vImagFloat, vSrcReg0);
                
                MicroAPI::Abs<float, MicroAPI::RegTraitNumOne>(vAbsRealFloat, vRealFloat);
                MicroAPI::Abs<float, MicroAPI::RegTraitNumOne>(vAbsImagFloat, vImagFloat);
                
                MicroAPI::Max<float, MicroAPI::RegTraitNumOne>(vAFloat, vAbsRealFloat, vAbsImagFloat);
                MicroAPI::Min<float, MicroAPI::RegTraitNumOne>(vBFloat, vAbsRealFloat, vAbsImagFloat);
                
                // 检查B是否为0
                MicroAPI::MaskReg bZeroMask = MicroAPI::CompareEQ<float, MicroAPI::RegTraitNumOne>(vBFloat, vZero);
                
                // 对于B != 0的情况，才需要执行后续计算
                // 先计算所有情况下的结果（包括B=0的情况，但B=0时结果会被覆盖）
                
                // 检查A是否小于FLT_MIN_NORMAL（仅在B!=0时有效）
                MicroAPI::MaskReg subnormalMask = MicroAPI::CompareLT<float, MicroAPI::RegTraitNumOne>(vAFloat, vFLT_MIN_NORMAL);
                
                // 如果A是次正规数，A和B都乘以SCALE_UP；否则保持不变
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vAForExp;
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vBForCalc;
                
                MicroAPI::Select<float, MicroAPI::RegTraitNumOne>(vAForExp, 
                    MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vAFloat, vSCALE_UP), 
                    vAFloat, 
                    subnormalMask);
                MicroAPI::Select<float, MicroAPI::RegTraitNumOne>(vBForCalc, 
                    MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vBFloat, vSCALE_UP), 
                    vBFloat, 
                    subnormalMask);
                
                // 提取A的指数因子 (对vAForExp操作)
                MicroAPI::ShiftRight<uint32_t, MicroAPI::RegTraitNumOne>(vExponentBits, 
                    MicroAPI::Reinterpret<float, uint32_t>(vAForExp), vShiftBits);
                MicroAPI::And<uint32_t, MicroAPI::RegTraitNumOne>(vExponentBits, vExponentBits, vExponentMask);
                MicroAPI::ShiftLeft<uint32_t, MicroAPI::RegTraitNumOne>(vExponentBits, vExponentBits, vShiftBits);
                MicroAPI::Reinterpret<uint32_t, float, MicroAPI::RegTraitNumOne>(vExponentFloat, vExponentBits);
                
                // 计算归一化值
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vA1;
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vB1;
                MicroAPI::Div<float, MicroAPI::RegTraitNumOne>(vA1, vAForExp, vExponentFloat);
                MicroAPI::Div<float, MicroAPI::RegTraitNumOne>(vB1, vBForCalc, vExponentFloat);
                
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vA1Sq;
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vB1Sq;
                MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vA1Sq, vA1, vA1);
                MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vB1Sq, vB1, vB1);
                
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vSumSq;
                MicroAPI::Add<float, MicroAPI::RegTraitNumOne>(vSumSq, vA1Sq, vB1Sq);
                
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vS;
                MicroAPI::Sqrt<float, MicroAPI::RegTraitNumOne>(vS, vSumSq);
                
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vResult;
                MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vResult, vExponentFloat, vS);
                
                // 如果A是次正规数，需要缩放回来
                MicroAPI::Select<float, MicroAPI::RegTraitNumOne>(vResult, 
                    MicroAPI::Mul<float, MicroAPI::RegTraitNumOne>(vResult, vSCALE_DOWN), 
                    vResult, 
                    subnormalMask);
                
                // 根据B是否为0选择最终结果
                // B == 0: 选择原始vAFloat
                // B != 0: 选择计算后的vResult
                MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vFinalResult;
                MicroAPI::Select<float, MicroAPI::RegTraitNumOne>(vFinalResult, vAFloat, vResult, bZeroMask);
                
                MicroAPI::StoreAlign(dstAddr + i * repeatStride, vFinalResult, preg);
            }
        }
#endif
    }
};

} // namespace ComplexNormalizeVf

// DAG 定义
template <typename U, typename T = float>
struct ComplexNormalizeDag {
    static_assert(std::is_same<U, complex64_t>::value,
                  "U must be complex64_t");
    
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpResult = Bind<ComplexNormalizeVf::ComplexNormalizeCustom<T, U>, OpCopyIn0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;
    
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace AbsOp