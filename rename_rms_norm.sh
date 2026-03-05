#!/bin/bash

# 脚本用途：将 rms_norm 算子重命名为 my_rms_norm
# 执行位置：ops-math_8504 目录下

set -e

echo "开始重命名 rms_norm → my_rms_norm"

# 1. 重命名目录
echo "步骤 1: 重命名目录"
if [ -d "norm/rms_norm" ]; then
    mv norm/rms_norm norm/my_rms_norm
    echo "  ✓ 目录重命名: norm/rms_norm → norm/my_rms_norm"
fi

# 2. 重命名文件（需要先重命名再修改内容）
echo "步骤 2: 重命名文件"
cd norm/my_rms_norm

# 重命名文件名中的 rms_norm
find . -name "*rms_norm*" -type f | while read file; do
    newfile=$(echo "$file" | sed 's/rms_norm/my_rms_norm/g')
    if [ "$file" != "$newfile" ]; then
        mv "$file" "$newfile"
        echo "  ✓ 文件重命名: $file → $newfile"
    fi
done

# 3. 修改文件内容
echo "步骤 3: 修改文件内容"

# 定义替换规则（顺序很重要，先替换长的再替换短的）
# 1. RMS_NORM_TPL_ → MY_RMS_NORM_TPL_
# 2. ACLNN_RMS_NORM_ → ACLNN_MY_RMS_NORM_
# 3. RMS_NORM_ → MY_RMS_NORM_
# 4. aclnnRmsNorm → aclnnMyRmsNorm
# 5. RmsNormTilingData → MyRmsNormTilingData
# 6. RmsNormNs → MyRmsNormNs
# 7. RmsNormKernel → MyRmsNormKernel
# 8. RmsNorm → MyRmsNorm
# 9. rms_norm → my_rms_norm (文件内容中的字符串)

find . -type f \( -name "*.cpp" -o -name "*.h" -o -name "*.py" -o -name "*.txt" -o -name "*.md" -o -name "*.json" -o -name "CMakeLists.txt" \) | while read file; do
    if [ -f "$file" ]; then
        # 执行多次替换
        sed -i \
            -e 's/RMS_NORM_TPL_/MY_RMS_NORM_TPL_/g' \
            -e 's/ACLNN_RMS_NORM_/ACLNN_MY_RMS_NORM_/g' \
            -e 's/RMS_NORM_/MY_RMS_NORM_/g' \
            -e 's/aclnnRmsNorm/aclnnMyRmsNorm/g' \
            -e 's/RmsNormTilingData/MyRmsNormTilingData/g' \
            -e 's/RmsNormNs/MyRmsNormNs/g' \
            -e 's/RmsNormKernel/MyRmsNormKernel/g' \
            -e 's/RmsNorm/MyRmsNorm/g' \
            -e 's/rms_norm/my_rms_norm/g' \
            "$file"
        echo "  ✓ 修改文件: $file"
    fi
done

# 4. 修改 shell 脚本
echo "步骤 4: 修改 shell 脚本"
find . -name "*.sh" -type f | while read file; do
    if [ -f "$file" ]; then
        sed -i \
            -e 's/RMS_NORM_TPL_/MY_RMS_NORM_TPL_/g' \
            -e 's/ACLNN_RMS_NORM_/ACLNN_MY_RMS_NORM_/g' \
            -e 's/RMS_NORM_/MY_RMS_NORM_/g' \
            -e 's/aclnnRmsNorm/aclnnMyRmsNorm/g' \
            -e 's/RmsNormTilingData/MyRmsNormTilingData/g' \
            -e 's/RmsNormNs/MyRmsNormNs/g' \
            -e 's/RmsNormKernel/MyRmsNormKernel/g' \
            -e 's/RmsNorm/MyRmsNorm/g' \
            -e 's/rms_norm/my_rms_norm/g' \
            "$file"
        echo "  ✓ 修改脚本: $file"
    fi
done

cd ../..

echo ""
echo "重命名完成！"
echo ""
echo "修改摘要："
echo "  - 目录: rms_norm → my_rms_norm"
echo "  - 文件名: *rms_norm* → *my_rms_norm*"
echo "  - 宏定义: RMS_NORM_* → MY_RMS_NORM_*"
echo "  - API名称: aclnnRmsNorm → aclnnMyRmsNorm"
echo "  - 类名: RmsNorm* → MyRmsNorm*"
echo "  - 命名空间: RmsNormNs → MyRmsNormNs"
echo ""
echo "请检查修改结果，然后编译验证。"
