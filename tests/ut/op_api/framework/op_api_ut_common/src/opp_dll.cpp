#include <iostream>
#include <string>
#include <dlfcn.h>

#include "graph/any_value.h"
#include "register/op_impl_space_registry.h"

#include "op_api_ut_common/op_tiling_dll.h"
#include "op_api_ut_common/opp_dll.h"
#include "op_api_ut_common/inner/c_shell.h"
#include "op_api_ut_common/inner/file_io.h"
#include "op_api_ut_common/inner/string_utils.h"

using namespace std;

static void CloseHandle(void * const handle) {
  if (handle != nullptr) {
    (void)dlclose(handle);
  }
}

static string GetOppPathOld(const string &opp_path) {
  return opp_path + "op_proto/built-in/";
}

static string GetOppPathNew(const string &opp_path) {
  return opp_path + "built-in/op_proto/";
}

static void GetOpsProtoPath(string& ops_proto_path) {
  string opp_path;
  GetOppPath(opp_path);
  if (!IsNewVersionOppPath(opp_path)) {
    ops_proto_path = GetOppPathOld(opp_path);
  } else {
    GetPathFromCustomOppPath("op_proto/", ops_proto_path);
    ops_proto_path += GetOppPathNew(opp_path);
  }
}

static void SaveSo(const string &so) {
  uint32_t len;
  const auto so_data = GetBinFromFile(so, len);
  string str_so_data(so_data.get(), so_data.get()+len);
  if (gert::OpImplRegistryHolderManager::GetInstance().GetOpImplRegistryHolder(str_so_data) != nullptr) {
    return;
  }

  void * const handle = dlopen(so.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    cout << "Failed to dlopen " << so << ", errmsg: " << dlerror() << endl;
    return;
  }

  const auto om_registry_holder = make_shared<gert::OpImplRegistryHolder>();
  size_t impl_num = 0U;
  const auto impl_funcs = om_registry_holder->GetOpImplFunctionsByHandle(handle, so, impl_num);
  if (impl_funcs == nullptr) {
    cout << "Failed to get funcs from so!" << endl;
    CloseHandle(handle);
    return;
  }

  for (size_t i = 0U; i < impl_num; ++i) {
    om_registry_holder->GetTypesToImpl()[impl_funcs[i].op_type] = impl_funcs[i].funcs;
  }
  gert::OpImplRegistryHolderManager::GetInstance().AddRegistry(str_so_data, om_registry_holder);
  auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  if (space_registry == nullptr) {
    space_registry = make_shared<gert::OpImplSpaceRegistry>();
    gert::DefaultOpImplSpaceRegistry::GetInstance().SetDefaultSpaceRegistry(space_registry);
  }
  const auto ret = space_registry->AddRegistry(om_registry_holder);
  if (ret != ge::GRAPH_SUCCESS) {
    cout << "Space registry add new holder failed." << endl;
    CloseHandle(handle);
    return ;
  }
  om_registry_holder->SetHandle(handle);
  return;
}

void OppDll::Load() {
  string ops_proto_path;
  GetOpsProtoPath(ops_proto_path);
  cout << "Get op_proto path: " << ops_proto_path << endl;

  string os_type = "linux";
#ifdef __x86_64__
  string cpu_type = "x86_64";
#elif __aarch64__
  string cpu_type = "aarch64";
#else
  string cpu_type = "unknown";
#endif

  vector<string> path_vec = Split(ops_proto_path, ":");
  for (const auto &path : path_vec) {
    string root_path = path + "lib/" + os_type + "/" + cpu_type + "/";
    vector<string> so_list;
    GetFilesWithSuffix(root_path, "rt2.0.so", so_list);
    for (const auto &so_path : so_list) {
      SaveSo(so_path);
    }
  }
}

OppDll &OppDll::GetInstance() {
  static OppDll instance;
  return instance;
}
