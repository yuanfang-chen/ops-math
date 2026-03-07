#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>
#include "acl/acl.h"
#include "tile_tiling.h"

#define DECL_LAUNCH(SUFFIX) \
    extern "C" uint32_t aclrtlaunch_tile_kernel_##SUFFIX( \
        uint32_t blockDim, void* stream, void* tiling, void* input, void* output);

DECL_LAUNCH(float32)
DECL_LAUNCH(float16)
DECL_LAUNCH(bfloat16)
DECL_LAUNCH(int32)
DECL_LAUNCH(int16)
DECL_LAUNCH(uint16)
DECL_LAUNCH(int8)
DECL_LAUNCH(uint8)
DECL_LAUNCH(uint32)
DECL_LAUNCH(uint64)
DECL_LAUNCH(bool_type)
DECL_LAUNCH(complex64)

typedef uint32_t (*LaunchFn)(uint32_t, void*, void*, void*, void*);

LaunchFn getLauncher(const std::string& dtype) {
    if (dtype == "float32") return aclrtlaunch_tile_kernel_float32;
    if (dtype == "float16") return aclrtlaunch_tile_kernel_float16;
    if (dtype == "bfloat16") return aclrtlaunch_tile_kernel_bfloat16;
    if (dtype == "int32") return aclrtlaunch_tile_kernel_int32;
    if (dtype == "int16") return aclrtlaunch_tile_kernel_int16;
    if (dtype == "uint16") return aclrtlaunch_tile_kernel_uint16;
    if (dtype == "int8") return aclrtlaunch_tile_kernel_int8;
    if (dtype == "uint8") return aclrtlaunch_tile_kernel_uint8;
    if (dtype == "uint32") return aclrtlaunch_tile_kernel_uint32;
    if (dtype == "uint64") return aclrtlaunch_tile_kernel_uint64;
    if (dtype == "bool") return aclrtlaunch_tile_kernel_bool_type;
    if (dtype == "complex64") return aclrtlaunch_tile_kernel_complex64;
    return nullptr;
}

static void mergeDims(std::vector<int32_t>& s, std::vector<int32_t>& m) {
    bool changed = true;
    while (changed) { changed = false;
        for (int i=(static_cast<int32_t>(s.size()))-1; i>=1; i--)
            if (m[i]==1) { s[i-1]*=s[i]; s.erase(s.begin()+i); m.erase(m.begin()+i); changed=true; break; }
    }
    std::vector<int32_t> ns, nm;
    for (size_t i=0;i<s.size();i++) { if(s[i]==1&&m[i]==1) continue; ns.push_back(s[i]); nm.push_back(m[i]); }
    if (ns.empty()) { ns.push_back(1); nm.push_back(1); }
    s = ns; m = nm;
}

#define CHK(x) do{aclError r=(x);if(r!=ACL_SUCCESS){std::cerr<<"ACL "<<r<<" L"<<__LINE__<<std::endl;return 1;}}while(0)

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: test_dtype <data.bin> <dtype>" << std::endl; return 1; }
    std::string dataFile = argv[1];
    std::string dtype = argv[2];

    std::ifstream fin(dataFile, std::ios::binary);
    int32_t ndim; fin.read((char*)&ndim, 4);
    std::vector<int32_t> shape(ndim), mult(ndim);
    for (int i=0;i<ndim;i++) fin.read((char*)&shape[i], 4);
    for (int i=0;i<ndim;i++) fin.read((char*)&mult[i], 4);
    int32_t elemBytes, totalIn, totalOut;
    fin.read((char*)&elemBytes, 4);
    fin.read((char*)&totalIn, 4);
    fin.read((char*)&totalOut, 4);
    size_t inBytes = static_cast<size_t>(totalIn) * elemBytes;
    std::vector<char> inputData(inBytes);
    fin.read(inputData.data(), inBytes);
    fin.close();

    mergeDims(shape, mult);
    TileTilingData td; memset(&td, 0, sizeof(td));
    td.numDims = shape.size();
    td.elemBytes = elemBytes;
    td.blockDim = 24;
    td.ubSize = 32 * 1024;
    td.totalInputElems = 1; td.totalOutputElems = 1;
    for (int i=0; i<td.numDims; i++) {
        td.inputShape[i] = shape[i]; td.multiples[i] = mult[i];
        td.outputShape[i] = shape[i]*mult[i];
        td.totalInputElems *= shape[i]; td.totalOutputElems *= td.outputShape[i];
    }
    td.inputStrides[td.numDims-1] = 1; td.outputStrides[td.numDims-1] = 1;
    for (int i=td.numDims-2; i>=0; i--) {
        td.inputStrides[i] = td.inputStrides[i+1] * td.inputShape[i+1];
        td.outputStrides[i] = td.outputStrides[i+1] * td.outputShape[i+1];
    }

    size_t outBytes = static_cast<size_t>(totalOut) * elemBytes;
    size_t inAlloc = ((inBytes+31)/32)*32 + 64;
    size_t outAlloc = ((outBytes+31)/32)*32 + 64;

    CHK(aclInit(nullptr)); CHK(aclrtSetDevice(0));
    aclrtStream stream; CHK(aclrtCreateStream(&stream));
    void *dI=0, *dO=0, *dT=0;
    CHK(aclrtMalloc(&dI, inAlloc, ACL_MEM_MALLOC_HUGE_FIRST));
    CHK(aclrtMalloc(&dO, outAlloc, ACL_MEM_MALLOC_HUGE_FIRST));
    CHK(aclrtMalloc(&dT, sizeof(td), ACL_MEM_MALLOC_HUGE_FIRST));
    CHK(aclrtMemcpy(dI, inAlloc, inputData.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHK(aclrtMemcpy(dT, sizeof(td), &td, sizeof(td), ACL_MEMCPY_HOST_TO_DEVICE));

    LaunchFn launch = getLauncher(dtype);
    if (!launch) { std::cerr << "Unknown dtype: " << dtype << std::endl; return 1; }
    launch(24, stream, dT, dI, dO);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        std::cerr << "Kernel execution error" << std::endl;
        aclrtFree(dI); aclrtFree(dO); aclrtFree(dT);
        aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
        return 1;
    }

    std::vector<char> outData(outBytes);
    CHK(aclrtMemcpy(outData.data(), outBytes, dO, outBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    std::string outFile = dataFile + ".out";
    std::ofstream fout(outFile, std::ios::binary);
    fout.write(outData.data(), outBytes);
    fout.close();

    aclrtFree(dI); aclrtFree(dO); aclrtFree(dT);
    aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
    return 0;
}
