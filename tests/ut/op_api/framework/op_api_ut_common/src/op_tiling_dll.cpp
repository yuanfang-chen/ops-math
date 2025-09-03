#include <fstream>
#include <iostream>
#include <string>
#include <dlfcn.h>
#include <assert.h>

#include "op_api_ut_common/op_tiling_dll.h"
#include "op_api_ut_common/inner/c_shell.h"
#include "op_api_ut_common/inner/file_io.h"
#include "op_api_ut_common/inner/string_utils.h"

#include "register/op_impl_space_registry.h"

using namespace std;

static string GetOpTilingPathOld(const string &opp_path) {
  return opp_path + "op_impl/built-in/ai_core/tbe/";
}

static string GetOpTilingPathNew(const string &opp_path) {
  return opp_path + "built-in/op_impl/ai_core/tbe/";
}

void GetPathFromCustomOppPath(const string &sub_path, string &plugin_path) {
  plugin_path = "";
  string custom_opp_path;
  auto ret = GetEnv("ASCEND_CUSTOM_OPP_PATH", custom_opp_path);
  if (ret != 0 || custom_opp_path.empty()) {
    return;
  }
  cout << "env ASCEND_CUSTOM_OPP_PATH is " << custom_opp_path << endl;

  vector<string> custom_paths = Split(custom_opp_path, ":");
  for (const auto &custom_path : custom_paths) {
    if (!custom_path.empty() && IsDir((custom_path + "/" + sub_path).c_str())) {
      plugin_path += custom_path + "/" + sub_path + ":";
    }
  }
}

bool IsNewVersionOppPath(const string &path) {
  return IsDir(path+"built-in");
}

void GetOppPath(string& opp_path) {
  string path_env;
  auto ret = GetEnv("ASCEND_OPP_PATH", path_env);
  assert((ret == 0) && (path_env.length() > 0U) && "Get opp path from environment ASCEND_OPP_PATH failed.");
  opp_path = path_env;
  string file_path = RealPath(opp_path);
  if (file_path.empty()) {
    cout << "File path "<< opp_path << " is invalid." << endl;
  } else {
    cout << "Get opp path from env: " << opp_path << endl;
  }
  if (opp_path.back() != '/') {
    opp_path += '/';
  }
  return;
}

void GetOpTilingLibPath(string& op_tiling_path) {
  string opp_path;
  GetOppPath(opp_path);
  assert(opp_path.length() > 0U);

  if (!IsNewVersionOppPath(opp_path)) {
    op_tiling_path = GetOpTilingPathOld(opp_path);
  } else {
    GetPathFromCustomOppPath("op_impl/ai_core/tbe/", op_tiling_path);
    op_tiling_path += GetOpTilingPathNew(opp_path);
  }

  // reverse
  if (!op_tiling_path.empty() && op_tiling_path.find(":") != string::npos) {
    vector<string> path_vec = Split(op_tiling_path, ":");
    auto it = path_vec.crbegin();
    op_tiling_path = *(it++);
    while (it != path_vec.crend()) {
      op_tiling_path += ":" + *(it++);
    }
  }
}

void OpTilingDll::Clear() noexcept {
  for (const auto &handle : handles_) {
    if (handle.second != nullptr) {
      dlclose(handle.second);
    }
  }
  handles_.clear();
}

OpTilingDll::~OpTilingDll() { Clear(); }

void OpTilingDll::Load() {
  string op_tiling_path;
  GetOpTilingLibPath(op_tiling_path);
  cout << "Get op tiling path: " << op_tiling_path << endl;

  string os_type = "linux";
#ifdef __x86_64__
  string cpu_type = "x86_64";
#elif __aarch64__
  string cpu_type = "aarch64";
#else
  string cpu_type = "unknown";
#endif

  vector<string> path_vec = Split(op_tiling_path, ":");
  for (const auto &path : path_vec) {
    string root_path = path + "op_tiling/";
    string so_name = "liboptiling.so";
    string so_path = root_path + "lib/" + os_type + "/" + cpu_type + "/" + so_name;
    void *handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
      so_path = root_path + so_name;
      handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (handle != nullptr) {
        cout << "dlopen file " << so_path << " successfully!" << endl;
        handles_[so_path] = handle;
      }
    } else {
      cout << "dlopen file " << so_path << " successfully!" << endl;
      handles_[so_path] = handle;
    }
  }

  for (const auto &path : path_vec) {
    string root_path = path + "op_tiling/";
    string so_name = "libopmaster_rt.so";
    string so_path = root_path + "lib/" + os_type + "/" + cpu_type + "/" + so_name;
    gert::OpImplSpaceRegistry::LoadSoAndSaveToRegistry(so_path);
  }
}

OpTilingDll &OpTilingDll::GetInstance() {
  static OpTilingDll instance;
  return instance;
}
