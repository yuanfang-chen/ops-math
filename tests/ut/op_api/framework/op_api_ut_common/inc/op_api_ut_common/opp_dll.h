#ifndef _OP_API_UT_COMMON_OPP_DLL_H_
#define _OP_API_UT_COMMON_OPP_DLL_H_

#include <map>

using namespace std;

class OppDll {
public:
    OppDll() = default;
    static OppDll &GetInstance();
    ~OppDll() = default;
    void Load();
};

#endif