/**
 * @file pad_v3_def.cpp
 * @brief PadV3 算子信息库定义
 *
 * 本文件定义了 PadV3 算子的信息库，包括输入输出的数据类型、格式等。
 */

#include "register/op_def_registry.h"

using namespace ge;

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

// 支持的格式（全部为 ND 格式）
static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

// x 和 constant_values 支持的数据类型
static const std::vector<ge::DataType> valueDataType = {
    ge::DT_INT8,    ge::DT_UINT8, ge::DT_INT16,   ge::DT_UINT16,  ge::DT_INT32,   ge::DT_UINT32,  ge::DT_INT64,
    ge::DT_UINT64,  ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_DOUBLE,  ge::DT_BOOL,
    ge::DT_INT8,    ge::DT_UINT8, ge::DT_INT16,   ge::DT_UINT16,  ge::DT_INT32,   ge::DT_UINT32,  ge::DT_INT64,
    ge::DT_UINT64,  ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_DOUBLE,  ge::DT_BOOL
};

// paddings 支持的数据类型
static const std::vector<ge::DataType> padDataType = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32
};

/**
 * @brief PadV3 算子定义类
 */
class PadV3 : public OpDef {
 public:
    explicit PadV3(const char* name) : OpDef(name) {
        // 输入 x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);

        // 输入 paddings（支持值依赖）
        this->Input("paddings")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(padDataType)
            .Format(format)
            .UnknownShapeFormat(format);

        // 可选输入 constant_values（支持值依赖）
        this->Input("constant_values")
            .ParamType(OPTIONAL)
            .ValueDepend(OPTIONAL)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);

        // 输出 y
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);

        // 属性 mode（默认值为 "constant"）
        this->Attr("mode")
            .AttrType(OPTIONAL)
            .String("constant");

        // 属性 paddings_contiguous（默认值为 true）
        this->Attr("paddings_contiguous")
            .AttrType(OPTIONAL)
            .Bool(true);

        // AICore 配置
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "pad_v3_apt");

        // 添加芯片配置（Ascend 910_95 和 mc62cm12a）
        this->AICore().AddConfig("ascend910_95", aicore_config);
        this->AICore().AddConfig("mc62cm12a", aicore_config);
    }
};

// 注册算子
OP_ADD(PadV3);

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops
