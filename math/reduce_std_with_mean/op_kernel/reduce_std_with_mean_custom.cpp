// 工具链要求 kernel 源文件名与 kernel entry 名都和 opFile/opInterface 保持一致。
// 真实实现继续复用当前已经完成的 reduce_std_with_mean.cpp，只在入口符号层做别名改写。
#define reduce_std_with_mean reduce_std_with_mean_custom
#define reduce_std_with_mean_do reduce_std_with_mean_custom_do
#include "reduce_std_with_mean.cpp"
#undef reduce_std_with_mean_do
#undef reduce_std_with_mean
