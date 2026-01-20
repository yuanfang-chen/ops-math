/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "utils/status.h"
#include <string>
#include <vector>

using namespace aicpu;
using namespace std;

const std::complex<float> input1_complex64[] = {
    {4.066885f, 3.1013591f},    {2.1455927f, 3.5270388f},   {3.3657398f, 3.8865576f},   {1.1514148f, 4.523085f},
    {1.7927516f, 2.7380912f},   {1.1196287f, 4.8965106f},   {0.51372814f, 2.8664746f},  {3.0956697f, 2.3197f},
    {4.160164f, 3.4839141f},    {2.4792826f, 3.5239441f},   {3.4359655f, 4.8985763f},   {3.371679f, 2.375053f},
    {2.3182335f, 2.7002437f},   {2.718958f, 4.8857436f},    {4.9337134f, 1.0397223f},   {3.5362527f, 3.279314f},
    {4.628797f, 3.1099267f},    {4.6274157f, 0.80807716f},  {4.987247f, 2.079827f},     {4.926566f, 4.6903806f},
    {2.3441787f, 1.5812883f},   {0.74573284f, 3.873243f},   {3.9208841f, 2.2749999f},   {2.3221624f, 2.1194339f},
    {4.7279615f, 1.2429669f},   {1.8122914f, 1.5072379f},   {2.66668f, 0.19988492f},    {2.6432607f, 1.9216192f},
    {0.48048463f, 3.2923093f},  {0.33077428f, 2.7632825f},  {2.315298f, 1.2494293f},    {0.72638255f, 3.9879322f},
    {1.1144843f, 3.9344358f},   {2.2646213f, 4.391658f},    {4.6588264f, 0.8677123f},   {4.336344f, 4.993191f},
    {3.9473667f, 2.9176714f},   {3.9590478f, 1.8252908f},   {4.4498286f, 2.7541091f},   {0.61253494f, 3.1019018f},
    {0.4901091f, 0.9501337f},   {1.0597618f, 3.5279386f},   {3.7470157f, 0.9129048f},   {3.240709f, 2.0965068f},
    {2.5207283f, 4.4816713f},   {2.5101244f, 2.982279f},    {2.0777626f, 2.4324188f},   {3.5572853f, 3.0831304f},
    {3.4414093f, 0.59693736f},  {3.557225f, 1.5026215f},    {4.2420645f, 3.478341f},    {4.5659323f, 2.315277f},
    {1.5281588f, 1.7886698f},   {3.3469627f, 4.9425983f},   {0.4347359f, 2.843819f},    {2.4932811f, 1.0266153f},
    {2.5300028f, 2.1379166f},   {2.4454634f, 1.4631522f},   {3.0100932f, 2.318369f},    {3.158713f, 2.2637992f},
    {3.8612568f, 4.4704566f},   {1.2073442f, 4.988473f},    {0.9388145f, 1.8307923f},   {2.9880052f, 1.5318438f},
    {3.8573833f, 3.4537487f},   {2.249639f, 3.5149858f},    {3.083747f, 1.0340145f},    {3.3981147f, 3.48709f},
    {4.188513f, 2.333951f},     {4.172678f, 2.8476894f},    {4.2398534f, 4.8787866f},   {4.272809f, 2.8855968f},
    {1.9775685f, 1.1294518f},   {3.8925204f, 4.2587395f},   {4.297794f, 3.1511936f},    {3.8926978f, 1.1323856f},
    {1.9210924f, 3.593027f},    {0.14533433f, 4.1989083f},  {1.7598218f, 0.8414667f},   {2.3571138f, 2.6461904f},
    {0.32876185f, 0.5376472f},  {1.8271929f, 4.7419343f},   {2.783371f, 3.853734f},     {0.3381109f, 2.1074295f},
    {4.905381f, 3.7368112f},    {3.7485917f, 1.7687957f},   {1.5010399f, 0.37155053f},  {1.7114172f, 2.9634128f},
    {4.6982856f, 0.074993655f}, {0.62227064f, 4.6101575f},  {3.4743328f, 1.7802651f},   {2.8620415f, 2.0067039f},
    {1.956705f, 3.589497f},     {3.5051126f, 4.3535395f},   {0.42789426f, 4.0219336f},  {2.414832f, 0.096433714f},
    {4.902303f, 4.7885404f},    {1.837936f, 1.9614158f},    {1.1335276f, 3.216427f},    {1.6976919f, 2.9342613f},
    {2.6514177f, 3.4256654f},   {1.573659f, 1.2670579f},    {2.5114787f, 4.0700793f},   {1.8199244f, 1.210941f},
    {4.5907736f, 3.3728917f},   {0.78699887f, 4.983968f},   {1.9366486f, 0.1430948f},   {2.0573785f, 1.8597817f},
    {2.6739302f, 4.8993397f},   {2.7516727f, 3.4095647f},   {1.2486396f, 2.6137435f},   {2.6536021f, 2.9101598f},
    {0.20019703f, 1.3662772f},  {0.96676385f, 2.0754097f},  {0.14377584f, 2.50642f},    {3.0137806f, 3.5688736f},
    {0.50986475f, 3.8248274f},  {2.6911695f, 3.3528922f},   {1.4211f, 0.0031461364f},   {1.0921841f, 2.194122f},
    {1.7637194f, 4.5865f},      {4.255952f, 1.8234923f},    {1.0186864f, 4.943301f},    {2.724863f, 1.499133f},
    {4.955383f, 3.8022346f},    {1.3135638f, 0.48128453f},  {2.9302683f, 0.9571157f},   {4.9751725f, 0.49590087f},
    {2.9307013f, 4.038752f},    {1.5284196f, 4.1941338f},   {1.0300854f, 4.017332f},    {0.31518057f, 2.6711524f},
    {4.910473f, 3.2912767f},    {1.8113672f, 0.68511426f},  {4.471781f, 4.387662f},     {1.5145149f, 2.8889213f},
    {0.77910966f, 4.4300737f},  {2.4079924f, 1.5324388f},   {1.1908774f, 0.4793374f},   {0.48827633f, 3.4481847f},
    {0.5282045f, 3.3149981f},   {2.3737867f, 4.0442147f},   {4.4830465f, 2.1571147f},   {0.63442314f, 3.2947826f},
    {4.1903067f, 3.4841602f},   {0.56725293f, 4.1823435f},  {2.2364373f, 0.90332335f},  {3.5793486f, 1.6951096f},
    {0.81829f, 2.2271528f},     {4.039487f, 1.9270661f},    {0.04171595f, 3.3149953f},  {3.6537316f, 2.0413349f},
    {1.9134607f, 4.1262174f},   {4.7524962f, 4.750091f},    {2.0561197f, 1.7653577f},   {3.3361447f, 4.737871f},
    {4.2020965f, 2.0283065f},   {3.415495f, 3.777795f},     {0.23462087f, 0.43871522f}, {4.133655f, 2.1237214f},
    {3.0880272f, 1.7730618f},   {0.37487218f, 2.4194267f},  {2.7164724f, 4.9667983f},   {4.472608f, 2.20988f},
    {4.6705174f, 3.108627f},    {3.9212396f, 0.64014673f},  {0.6650981f, 1.9582292f},   {1.067125f, 1.7898266f},
    {4.8594766f, 3.784327f},    {2.087721f, 3.2386959f},    {0.24947192f, 4.940392f},   {0.26539373f, 4.278952f},
    {0.9269213f, 3.9111004f},   {2.3225074f, 3.325467f},    {1.5345359f, 2.0126038f},   {2.320025f, 1.5429845f},
    {4.772965f, 1.7792349f},    {1.722685f, 3.8353453f},    {2.3804605f, 4.4726863f},   {4.0297947f, 4.2327185f},
    {3.0796895f, 0.79881287f},  {4.7423983f, 3.8484156f},   {0.42335278f, 2.6664894f},  {3.1408563f, 4.01005f},
    {0.63529134f, 4.539673f},   {3.753767f, 1.7230017f},    {1.6681606f, 0.039756242f}, {3.9766157f, 0.30041346f},
    {3.692396f, 3.9615402f},    {1.5100307f, 4.764362f},    {4.0099835f, 1.9234798f},   {0.9618995f, 1.3317295f},
    {1.5766513f, 1.9306026f},   {4.2131605f, 0.5789188f},   {1.670743f, 4.5918117f},    {1.115389f, 4.484378f},
    {4.8630357f, 4.2017236f},   {3.6284738f, 0.5492683f},   {0.31839764f, 3.3997078f},  {1.1883159f, 4.2261333f},
    {3.205759f, 1.9472035f},    {3.9531286f, 2.7290857f},   {3.576371f, 4.926f},        {1.2265544f, 4.5340776f},
    {0.8794898f, 3.0599532f},   {3.7001503f, 2.147123f},    {3.4368026f, 4.985422f},    {4.491003f, 1.7717806f},
    {1.560691f, 3.8225124f},    {4.6430454f, 0.822945f},    {2.1256423f, 2.775679f},    {4.243976f, 0.8390316f},
    {0.40005928f, 3.9333637f},  {2.5959933f, 3.1815934f},   {3.8132296f, 2.1233213f},   {4.8137226f, 1.6354864f},
    {4.281015f, 0.15771325f},   {2.6709044f, 3.9795501f},   {3.9582772f, 2.6875246f},   {0.06954691f, 3.981313f},
    {1.6290389f, 3.1685715f},   {2.727382f, 0.81371725f},   {0.5731901f, 4.1725144f},   {3.5911903f, 3.0783162f},
    {4.596265f, 0.5380236f},    {0.545711f, 3.2628658f},    {4.387642f, 0.4142825f},    {4.830813f, 3.0198803f},
    {2.2801204f, 3.0645652f},   {0.22349583f, 4.2216682f},  {2.3266115f, 4.031525f},    {0.32214022f, 2.5962844f},
    {2.190656f, 2.8521469f},    {2.107104f, 4.033335f},     {4.0114894f, 2.739892f},    {3.8549485f, 2.4668927f},
    {4.383233f, 3.5813625f},    {0.48003092f, 3.9811022f},  {0.19291155f, 2.787337f},   {0.9336814f, 1.4291912f},
    {0.1757502f, 3.4977114f},   {2.5542197f, 4.8450856f},   {2.371391f, 2.4256907f},    {4.874235f, 1.2779192f},
    {2.4011517f, 4.567924f},    {0.37098387f, 4.9837213f},  {3.1158576f, 0.27609816f},  {1.4089174f, 2.8386538f},
    {2.0035043f, 0.7648087f},   {1.8867341f, 4.390831f},    {3.0635986f, 2.8986657f},   {4.7272444f, 1.4982445f},
    {3.0878248f, 0.94113785f},  {2.8773708f, 2.319985f},    {0.4657227f, 0.8402738f},   {0.36888137f, 0.2749227f},
    {3.0063384f, 0.96891725f},  {1.2240518f, 0.8778665f},   {2.1474845f, 0.7063719f},   {2.0751886f, 0.41808102f},
    {3.833104f, 3.337023f},     {3.550304f, 0.5762272f},    {0.48543197f, 3.4218252f},  {3.3579562f, 4.902277f},
    {2.584241f, 3.2293644f},    {1.3042462f, 3.9672034f},   {1.3896929f, 1.3337364f},   {2.1582587f, 1.6218771f},
    {1.9511582f, 0.6031618f},   {2.144535f, 0.6841816f},    {3.4761407f, 2.8850613f},   {2.4669645f, 2.8729663f},
    {2.4309f, 4.7805023f},      {1.8234499f, 4.8839917f},   {1.9927074f, 2.783078f},    {0.32366008f, 0.36059964f},
    {0.09443283f, 4.333688f},   {3.1637177f, 4.4774685f},   {1.8618286f, 2.234866f},    {2.193641f, 4.9743543f},
    {0.9952716f, 1.598999f},    {2.4036224f, 3.3158202f},   {1.6556308f, 1.1130785f},   {3.5058122f, 3.9694123f},
    {1.6018329f, 3.6816952f},   {2.6240895f, 4.0041523f},   {0.8876386f, 0.432692f},    {3.8265924f, 2.407583f},
    {2.940734f, 3.6658568f},    {0.49474767f, 0.7325427f},  {2.2056677f, 0.9585632f},   {2.2325232f, 1.592339f},
    {2.9005017f, 2.1972406f},   {2.4477894f, 1.8334134f},   {1.9618744f, 0.7286674f},   {0.1136943f, 0.9505987f},
    {3.149056f, 3.095873f},     {4.471824f, 3.6945481f},    {3.3492782f, 1.997442f},    {2.5178068f, 4.963667f},
    {0.42028442f, 3.298828f},   {2.9269104f, 4.3376813f},   {3.6929371f, 4.5922465f},   {2.4332995f, 0.8087004f},
    {4.825093f, 4.993584f},     {2.2668495f, 4.382856f},    {4.54889f, 3.2840314f},     {0.09253388f, 2.8868656f},
    {2.9047089f, 0.24956277f},  {4.8966107f, 0.8523069f},   {1.4858973f, 2.2348301f},   {3.6429858f, 3.898932f},
    {3.7912784f, 4.508568f},    {2.4014661f, 0.3872854f},   {2.1625524f, 4.353931f},    {4.734344f, 1.1852627f},
    {3.7907186f, 4.7125793f},   {1.9148608f, 4.582686f},    {4.3596015f, 3.886654f},    {4.772888f, 3.520579f},
    {3.4260848f, 1.378973f},    {1.4722314f, 2.122346f},    {2.605268f, 3.247002f},     {3.4137294f, 3.8258986f},
    {4.7430053f, 0.16022167f},  {1.81124f, 3.2760513f},     {2.6665208f, 1.1914084f},   {1.7381529f, 3.93438f},
    {0.25502825f, 3.064742f},   {4.49731f, 0.4669014f},     {0.9536113f, 1.2350826f},   {3.9373357f, 3.1427696f},
    {1.4354689f, 2.1198223f},   {1.7438031f, 4.736775f},    {0.012388522f, 4.567259f},  {1.3576827f, 3.8131754f},
    {1.3971097f, 0.5436936f},   {3.8264647f, 1.3021934f},   {4.685503f, 0.2169776f},    {0.47439852f, 1.8130996f},
    {0.042688683f, 3.6467109f}, {4.971945f, 2.3620815f},    {0.061088514f, 3.692026f},  {3.6312358f, 0.43943116f},
    {0.29356936f, 1.204875f},   {4.335133f, 1.3659812f},    {4.052637f, 4.6929183f},    {2.8371804f, 3.201609f},
    {0.94280905f, 2.505483f},   {0.45691678f, 0.75858444f}, {3.0328171f, 1.2318404f},   {1.5735215f, 0.88922566f},
    {4.580952f, 2.555113f},     {0.7329918f, 3.8260658f},   {1.8235993f, 0.9295919f},   {2.318068f, 2.6050887f},
    {2.860609f, 1.5709938f},    {1.2481401f, 3.0658228f},   {1.7941135f, 3.6170566f},   {3.8070583f, 2.1777475f},
    {0.18799564f, 1.9347241f},  {1.7663109f, 0.5756986f},   {4.8861785f, 3.0612953f},   {0.42655942f, 4.3986325f},
    {4.1834984f, 3.4454718f},   {4.129528f, 1.726135f},     {2.1316833f, 4.9661846f},   {4.799163f, 2.2400384f},
    {1.037361f, 4.005308f},     {3.6561644f, 0.37830555f},  {3.1333363f, 3.200613f},    {2.4667897f, 3.7789574f},
    {4.348556f, 1.7582839f},    {4.19401f, 1.3035771f},     {2.9937172f, 1.8908136f},   {0.89615494f, 4.11108f},
    {4.5684233f, 1.1336799f},   {0.6572024f, 0.787558f},    {1.7258788f, 2.2680995f},   {2.2318108f, 1.3743591f},
    {4.434577f, 0.21777987f},   {1.0667726f, 4.3759556f},   {1.7229995f, 2.2652893f},   {3.069803f, 2.0852218f},
    {3.3407385f, 2.3616285f},   {3.7830875f, 1.1018726f},   {0.48900133f, 4.3516793f},  {4.973532f, 2.664968f},
    {4.2227497f, 0.35466716f},  {1.6177388f, 2.5533066f},   {2.761792f, 3.8755734f},    {1.1679329f, 4.868055f},
    {4.647508f, 4.569278f},     {3.280581f, 2.946865f},     {0.54425323f, 0.33719274f}, {1.4218187f, 4.448909f},
    {4.597368f, 0.7486514f},    {2.573436f, 3.3000228f},    {4.7566714f, 3.0015168f},   {0.73800844f, 0.8823842f},
    {1.5567135f, 2.736024f},    {3.870772f, 4.98712f},      {3.1089284f, 0.47025222f},  {0.41137683f, 1.7005713f},
    {4.705231f, 4.627644f},     {3.3150468f, 4.5972614f},   {2.335912f, 2.385486f},     {4.3762584f, 3.8631034f},
    {3.8997967f, 1.9818076f},   {1.3851814f, 0.34475034f},  {4.8973117f, 0.1463623f},   {1.889216f, 2.6508672f},
    {4.280257f, 3.9031444f},    {4.7860165f, 4.064922f},    {0.45036075f, 3.129089f},   {4.626502f, 4.888936f},
    {0.81084085f, 1.725963f},   {0.40401024f, 3.1683109f},  {4.0374894f, 3.6378336f},   {0.3425056f, 4.821178f}};

const std::complex<float> output_complex64_exp_data[] = {
    {2.9284675f, 3.011567f},  {3.029234f, 2.3054361f},   {1.9345096f, 3.565597f},  {2.6952348f, 4.122668f},
    {3.2826355f, 2.947889f},  {2.6520188f, 2.6311784f},  {2.230144f, 2.0141735f},  {2.1430097f, 2.7281322f},
    {3.1247337f, 3.0181866f}, {1.8589027f, 2.5429747f},  {2.4725063f, 3.7280183f}, {2.3188617f, 2.0512516f},
    {1.8301866f, 3.5400076f}, {1.9965692f, 2.757987f},   {3.7798681f, 1.0596923f}, {1.6998236f, 3.0909407f},
    {4.3024316f, 2.1226177f}, {2.978096f, 2.7227705f},   {2.9340084f, 2.8450751f}, {2.529458f, 4.3203855f},
    {1.8355092f, 2.4768183f}, {1.3488128f, 1.9925842f},  {3.7282944f, 1.7313104f}, {3.0113678f, 2.6021247f},
    {2.6855671f, 2.497523f},  {1.6850035f, 2.9095435f},  {3.0842595f, 2.2036204f}, {2.0237134f, 3.221506f},
    {1.5289998f, 1.801048f},  {1.5074515f, 2.4462528f},  {2.085174f, 2.2505107f},  {2.0280871f, 4.4890027f},
    {2.182762f, 2.7735436f},  {2.3181357f, 2.1635993f},  {2.0012927f, 2.4106014f}, {2.0670874f, 3.6309376f},
    {2.7526333f, 2.0318027f}, {3.6079912f, 2.344043f},   {1.955187f, 2.6599417f},  {2.1282938f, 2.9766212f},
    {1.6097572f, 2.659058f},  {2.721013f, 1.875125f},    {2.9155824f, 1.6537437f}, {2.1826208f, 2.5651753f},
    {2.708249f, 2.3566897f},  {0.77717936f, 2.1267304f}, {2.6260357f, 1.5045924f}, {2.8952441f, 2.7871275f},
    {2.6919875f, 2.613008f},  {2.968008f, 1.7828829f},   {3.8852103f, 3.3198426f}, {3.612504f, 2.471499f},
    {2.5570621f, 2.8070822f}, {1.9942253f, 3.5722246f},  {2.702199f, 2.1438026f},  {2.5047226f, 2.4918733f},
    {1.6903394f, 2.4175093f}, {2.9171877f, 2.4525278f},  {3.4069674f, 1.6087469f}, {3.2418706f, 1.9868553f},
    {3.0386982f, 3.0266862f}, {2.2269576f, 2.738337f},   {1.2735105f, 2.2971697f}, {2.8492026f, 3.1170657f},
    {2.5424056f, 2.7124705f}, {1.814337f, 2.2584393f},   {1.1275865f, 3.5056524f}, {2.3029382f, 3.535237f},
    {2.860663f, 2.4948764f},  {2.8103983f, 3.0490692f},  {2.8345594f, 2.2806606f}, {2.9845996f, 3.0830827f},
    {2.582354f, 2.185711f},   {3.5003858f, 3.2638762f},  {2.8867903f, 3.4047284f}, {3.0895672f, 2.4527311f},
    {2.1797655f, 3.1855474f}, {2.260697f, 3.4605646f},   {2.7804983f, 2.8660598f}, {1.0078515f, 2.0638998f},
    {1.9275038f, 1.9170302f}, {2.5813112f, 1.7806703f},  {3.058481f, 2.4128528f},  {2.808742f, 2.725975f},
    {2.2788236f, 2.5280561f}, {2.3572457f, 1.8447245f},  {2.3706918f, 2.4465685f}, {2.7172053f, 2.264704f},
    {3.1680253f, 1.0879815f}, {2.379013f, 4.69832f},     {2.081263f, 3.540183f},   {3.2469747f, 3.2328985f},
    {3.4135938f, 3.148529f},  {2.5391517f, 2.635939f},   {1.956621f, 3.3966005f},  {3.196188f, 1.6432139f},
    {3.8233843f, 3.363131f},  {2.4467745f, 3.4193563f},  {2.512702f, 3.0162473f},  {1.9810383f, 2.4939027f},
    {3.1159918f, 3.1741385f}, {2.3660722f, 2.9693437f},  {2.7994425f, 3.3796847f}, {2.4548926f, 2.2646432f},
    {2.9347193f, 3.3427362f}};

struct ReduceMeanKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "reduce_mean_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "reduce_mean_test TearDown\n" << endl;
    }
};

template <typename T1, typename T2>
void RunReduceMeanKernel(
    DataType data_type1, DataType data_type2, std::vector<std::vector<int64_t>>& shapes,
    const T1* input_data1, // 本地输入数据1
    const T2* input_data2, // 本地输入数据2
    const T1* output_exp_data)
{ // 本地期望输出

    uint64_t input1_size = CalTotalElements(shapes, 0);
    uint64_t input2_size = CalTotalElements(shapes, 1);
    uint64_t output_size = CalTotalElements(shapes, 2);

    T1* input1_tensor_buffer = new T1[input1_size];
    T2* input2_tensor_buffer = new T2[input2_size];
    T1* output_tensor_buffer = new T1[output_size];
    T1* output_expect_tensor_buffer = new T1[output_size];

    for (uint64_t i = 0; i < input1_size; ++i) {
        input1_tensor_buffer[i] = input_data1[i];
    }
    for (uint64_t i = 0; i < input2_size; ++i) {
        input2_tensor_buffer[i] = input_data2[i];
    }
    for (uint64_t i = 0; i < output_size; ++i) {
        output_expect_tensor_buffer[i] = output_exp_data[i];
    }

    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, shapes[0], (void*)input1_tensor_buffer})
        .Input({"axes", data_type2, shapes[1], (void*)input2_tensor_buffer})
        .Output({"y", data_type1, shapes[2], (void*)output_tensor_buffer})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

    bool compare = CompareResult(output_tensor_buffer, output_expect_tensor_buffer, output_size);
    EXPECT_EQ(compare, true);

    delete[] input1_tensor_buffer;
    delete[] input2_tensor_buffer;
    delete[] output_tensor_buffer;
}

TEST_F(ReduceMeanKernelTest, INT32_INT32_SUCC)
{
    std::vector<std::vector<int64_t>> shapes = {{3, 4, 2}, {3}, {1}};
    const int32_t input1[] = {3, 8, 1, 5, 3, 2, 4, 4, 4, 2, 3, 1, 8, 1, 6, 4, 5, 8, 9, 6, 7, 7, 8, 8};
    const int32_t input2[] = {0, 1, 2};
    const int32_t output_exp_data[] = {4};
    RunReduceMeanKernel<int32_t, int32_t>(DT_INT32, DT_INT32, shapes, input1, input2, output_exp_data);
}

TEST_F(ReduceMeanKernelTest, INT32_ALL_DIM1_SUCC)
{
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 1}, {1}, {1}};
    const int32_t input1[] = {3};
    const int32_t input2[] = {0};
    const int32_t output_exp_data[] = {3};
    RunReduceMeanKernel<int32_t, int32_t>(DT_INT32, DT_INT32, shapes, input1, input2, output_exp_data);
}

TEST_F(ReduceMeanKernelTest, INT32_DIM1_SUCC)
{
    std::vector<std::vector<int64_t>> shapes = {{3, 3, 1, 4}, {1}, {3, 4}};
    const int32_t input1[] = {3, 8, 1, 5, 3, 2, 4, 4, 4, 2, 3, 1, 8, 1, 6, 4, 5, 8,
                              9, 6, 7, 7, 8, 8, 7, 5, 1, 2, 6, 8, 6, 4, 8, 1, 9, 9};
    const int32_t input2[] = {1};
    const int32_t output_exp_data[] = {3, 4, 2, 3, 6, 5, 7, 6, 7, 4, 5, 5};
    RunReduceMeanKernel<int32_t, int32_t>(DT_INT32, DT_INT32, shapes, input1, input2, output_exp_data);
}

TEST_F(ReduceMeanKernelTest, COMPLEX64_INT32_SUCC)
{
    std::vector<std::vector<int64_t>> shapes = {{4, 5, 3, 7}, {1}, {5, 3, 7}};
    const int32_t axes[] = {0};
    RunReduceMeanKernel<std::complex<float>, int32_t>(
        DT_COMPLEX64, DT_INT32, shapes, input1_complex64, axes, output_complex64_exp_data);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_INT8)
{
    DataType data_type1 = DT_INT8;
    vector<int64_t> input1_shape{0};
    int8_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    int8_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_INT16)
{
    DataType data_type1 = DT_INT16;
    vector<int64_t> input1_shape{0};
    int16_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    int16_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_INT32)
{
    DataType data_type1 = DT_INT32;
    vector<int64_t> input1_shape{0};
    int32_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    int32_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_INT64)
{
    DataType data_type1 = DT_INT64;
    vector<int64_t> input1_shape{0};
    int64_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    int64_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_UINT8)
{
    DataType data_type1 = DT_UINT8;
    vector<int64_t> input1_shape{0};
    uint8_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    uint8_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_UINT16)
{
    DataType data_type1 = DT_UINT16;
    vector<int64_t> input1_shape{0};
    uint16_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    uint16_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_UINT32)
{
    DataType data_type1 = DT_UINT32;
    vector<int64_t> input1_shape{0};
    uint32_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    uint32_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_UINT64)
{
    DataType data_type1 = DT_UINT64;
    vector<int64_t> input1_shape{0};
    uint64_t input1[] = {0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    uint64_t output_tensor[] = {0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_FLOAT16)
{
    DataType data_type1 = DT_FLOAT16;
    vector<int64_t> input1_shape{0};
    Eigen::half input1[] = {(Eigen::half)0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    Eigen::half output_tensor[] = {(Eigen::half)0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_FLOAT)
{
    DataType data_type1 = DT_FLOAT;
    vector<int64_t> input1_shape{0};
    float input1[] = {0.0f};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    float output_tensor[] = {0.0f};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_DOUBLE)
{
    DataType data_type1 = DT_DOUBLE;
    vector<int64_t> input1_shape{0};
    double input1[] = {0.0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    double output_tensor[] = {0.0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_COMPLEX64)
{
    DataType data_type1 = DT_COMPLEX64;
    vector<int64_t> input1_shape{0};
    std::complex<float> input1[] = {0.0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    std::complex<float> output_tensor[] = {0.0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, EMPTY_TENSOR_COMPLEX128)
{
    DataType data_type1 = DT_COMPLEX128;
    vector<int64_t> input1_shape{0};
    std::complex<double> input1[] = {0.0};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    std::complex<double> output_tensor[] = {0.0};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(ReduceMeanKernelTest, DTYPE_FAILED)
{
    DataType data_type1 = DT_BOOL;
    vector<int64_t> input1_shape{2};
    bool input1[] = {true, true};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {0};
    vector<int64_t> output_shape{1};
    bool output_tensor[1];
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ReduceMeanKernelTest, AXES_FAILED)
{
    DataType data_type1 = DT_FLOAT;
    vector<int64_t> input1_shape{2};
    float input1[] = {1.0f, 2.0f};
    DataType data_type2 = DT_INT32;
    vector<int64_t> input2_shape{1};
    int32_t input2[] = {1};
    vector<int64_t> output_shape{1};
    float output_tensor[] = {0.0f};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ReduceMeanKernelTest, AXES_DTYPE_FAILED)
{
    DataType data_type1 = DT_FLOAT;
    vector<int64_t> input1_shape{2};
    float input1[] = {1.0f, 2.0f};
    DataType data_type2 = DT_FLOAT;
    vector<int64_t> input2_shape{1};
    float input2[] = {0.0f};
    vector<int64_t> output_shape{1};
    float output_tensor[] = {0.0f};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ReduceMean", "ReduceMean")
        .Input({"x", data_type1, input1_shape, (void*)input1})
        .Input({"axes", data_type2, input2_shape, (void*)input2})
        .Output({"y", data_type1, output_shape, (void*)output_tensor})
        .Attr("keep_dims", false)
        .Attr("noop_with_empty_axes", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}