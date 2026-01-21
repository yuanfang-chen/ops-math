#include "register/op_def_registry.h"

namespace ops {
class SmoothL1LossGradV2 : public OpDef {
public:
    explicit SmoothL1LossGradV2(const char* name) : OpDef(name)
    {
        // Define input predict
        this->Input("predict")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, 
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND});
        
        // Define input label
        this->Input("label")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND});
        
        // Define input dout
        this->Input("dout")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND});
        
        // Define output gradient
        this->Output("gradient")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                     ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND,
                                 ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, ge::FORMAT_NHWC, ge::FORMAT_ND});
        
        // Define attribute: sigma
        this->Attr("sigma")
            .AttrType(OPTIONAL)
            .Float(1.0)
            .ValueRange(0.0, 1000.0);
        
        // Define attribute: reduction
        this->Attr("reduction")
            .AttrType(OPTIONAL)
            .String("mean")
            .ValueSet({"none", "mean", "sum"});
        
        // Configure AI Core
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "smooth_l1_loss_grad_v2");
        
        this->AICore()
            .AddConfig("ascend910b")
            .AddConfig("ascend310b")
            .AddConfig(aicoreConfig);
    }
};

// Register operator
OP_ADD(SmoothL1LossGradV2);
} // namespace ops