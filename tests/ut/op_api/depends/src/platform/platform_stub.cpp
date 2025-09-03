#include <iostream>
#include <map>

#include "ut_stub.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"

using namespace std;

string fe::PlatformInfoManager::GetSoFilePath() {
//    return UtMock::GetInstance().GetSoFilePath();
    return "";
}
