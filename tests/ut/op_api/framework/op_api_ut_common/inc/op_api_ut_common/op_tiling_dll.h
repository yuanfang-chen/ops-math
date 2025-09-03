#ifndef _OP_API_UT_COMMON_OP_TILING_DLL_H_
#define _OP_API_UT_COMMON_OP_TILING_DLL_H_

#include <map>

using namespace std;

class OpTilingDll {
public:
    OpTilingDll() = default;
    static OpTilingDll &GetInstance();
    ~OpTilingDll();
    void Load();

private:
    void Clear() noexcept;
    map<string, void *> handles_;
};

void GetOpTilingLibPath(string &op_tiling_path);
void GetOppPath(string& opp_path);
bool IsNewVersionOppPath(const string &path);
void GetPathFromCustomOppPath(const string &sub_path, string &plugin_path);

#endif