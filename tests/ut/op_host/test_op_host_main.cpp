#include <gtest/gtest.h>

#include "platform/platform_info.h"

using namespace std;


class OpTilingUtEnvironment : public testing::Environment {
  public:
    OpTilingUtEnvironment() {}
    virtual void SetUp() {
      cout << "Global Environment SetpUp." << endl;
      fe::OptionalInfos opti_compilation_infos_ge;
      opti_compilation_infos_ge.Init();
      opti_compilation_infos_ge.SetSocVersion("soc_version");
      fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(opti_compilation_infos_ge);
    }

    virtual void TearDown() {
      cout << "Global Environment TearDown" << endl;
    }
};


int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc,argv);
  testing::AddGlobalTestEnvironment(new OpTilingUtEnvironment());
  return RUN_ALL_TESTS();
}
