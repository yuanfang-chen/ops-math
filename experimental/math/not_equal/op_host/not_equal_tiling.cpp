#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "../op_kernel/not_equal_tiling_data.h"
#include "../op_kernel/not_equal_tiling_key.h"

namespace optiling
{
    struct NotEqualCompileInfo {};

    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {
        auto &x1 = context->GetInputShape(0)->GetStorageShape();
        auto size = 1;
        for (auto i = 0; i < x1.GetDimNum(); i++)
            size *= x1[i];

        auto &tiling = *context->GetTilingData<NotEqualTilingData>();
        tiling.size = size;

        auto plaform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        auto dtype = context->GetInputTensor(0)->GetDataType();
        auto data_size = ge::GetSizeInBytes(size, dtype);
        auto block_dim = plaform.GetCoreNumAiv();
        if (dtype == ge::DT_FLOAT || dtype == ge::DT_BF16)
        {
            if (size < 1 << 13)
                block_dim = 1;
            else if (size < 1 << 21)
                block_dim /= 2;
        }
        else
        {
            if (data_size < 1 << 16)
                block_dim = 1;
            else if (data_size < 1 << 24)
                block_dim /= 2;
        }
        context->SetBlockDim(block_dim);
        auto tiling_key = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tiling_key);
        auto workspace_sizes = context->GetWorkspaceSizes(1);
        workspace_sizes[0] = plaform.GetLibApiWorkSpaceSize();

        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus TilingParse([[maybe_unused]] gert::TilingParseContext *context)
    {
        return ge::GRAPH_SUCCESS;
    }

    IMPL_OP_OPTILING(NotEqual).Tiling(TilingFunc).TilingParse<NotEqualCompileInfo>(TilingParse);
}
