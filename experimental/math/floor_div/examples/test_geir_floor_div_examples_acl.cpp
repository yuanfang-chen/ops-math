#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "experiment_ops.h"
#include "nn_other.h"

#include <iostream>
#include <vector>
#include <cstring>



#include <cmath>            // 为 std::floor

// 参考实现：整数向下取整除法（与 Python // 语义一致）
static inline int32_t floor_div_ref_i32(int32_t x, int32_t y) {
    if (y == 0) return 0;
    int32_t q = x / y;
    int32_t r = x - q * y;
    if (r != 0) {
        bool rp = (r > 0), yp = (y > 0);
        if (rp != yp) --q;
    }
    return q;
}

static inline float floor_div_ref_f32(float x, float y) {
    if (y == 0.f) return 0.f;
    return static_cast<float>(std::floor(static_cast<double>(x) / static_cast<double>(y)));
}

// 用“泛型 Operator”构图：Data -> FloorDiv -> NetOutput
ge::Graph BuildFloorDivGraph(const char* gname) {
    ge::Graph graph(gname);

    ge::Operator x("x", "Data");
    ge::Operator y("y", "Data");


    ge::Operator z("FloorDiv", "FloorDiv");
    // FloorDiv 输入命名因版本不同可能是 x1/x2 或 x/y，两个都连上，能识别哪个用哪个
    z.SetInput("x1", x);
    z.SetInput("x2", y);
    z.SetInput("x",  x);
    z.SetInput("y",  y);

    ge::Operator netout("netout", "NetOutput");
    netout.SetInput("x", z); // 默认取 z 的第 0 个输出

    // ★ 用索引版 SetOutputs，避免输出锚点名字差异
    std::vector<std::pair<ge::Operator, std::vector<size_t> > > outs;
    outs.emplace_back(netout, std::vector<size_t>{0});
    graph.SetOutputs(outs);

    // 输入也显式给出
    std::vector<ge::Operator> ins; ins.push_back(x); ins.push_back(y);
    graph.SetInputs(ins);
    return graph;
}

template<typename T>
static ge::Tensor MakeTensor(const std::vector<int64_t> &shape, const std::vector<T> &host) {
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND,
                        std::is_same<T,float>::value ? ge::DT_FLOAT : ge::DT_INT32);
    ge::Tensor t(desc);
    // 你这版 API 的 Tensor::SetData 支持 (const uint8_t*, size_t)
    t.SetData(reinterpret_cast<const uint8_t*>(host.data()), host.size() * sizeof(T));
    return t;
}

static bool RunCaseInt32Equal(ge::Session &sess, uint32_t gid) {
    const int64_t n = 16;
    std::vector<int32_t> a(n), b(n), expect(n);
    for (int i = 0; i < n; ++i) {
        a[i] = (i % 11) - 5;
        int t = (i % 7) - 3; b[i] = (t == 0) ? 1 : t;
        expect[i] = floor_div_ref_i32(a[i], b[i]);
    }

    std::vector<ge::Tensor> inputs;
    inputs.push_back(MakeTensor<int32_t>({n}, a));
    inputs.push_back(MakeTensor<int32_t>({n}, b));
    std::vector<ge::Tensor> outputs;

    if (sess.RunGraph(gid, inputs, outputs) != ge::GRAPH_SUCCESS) {
        std::cerr << "[Int32 Equal] RunGraph failed\n"; return false;
    }
    if (outputs.empty()) { std::cerr << "[Int32 Equal] empty outputs\n"; return false; }

    ge::Tensor &out = outputs[0];
    const int32_t *ptr = reinterpret_cast<const int32_t*>(out.GetData());
    size_t cnt = out.GetSize() / sizeof(int32_t);
    if (cnt != static_cast<size_t>(n)) { std::cerr << "[Int32 Equal] size mismatch\n"; return false; }

    for (int i = 0; i < n; ++i) {
        if (ptr[i] != expect[i]) {
            std::cerr << "[Int32 Equal] @" << i << " got " << ptr[i] << " expect " << expect[i] << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Int32_EqualShape_GE\n";
    return true;
}

static bool RunCaseFloat32Equal(ge::Session &sess, uint32_t gid) {
    const int64_t n = 12;
    std::vector<float> a(n), b(n), expect(n);
    for (int i = 0; i < n; ++i) {
        a[i] = float((i % 9) - 4) + 0.25f;
        float t = float((i % 5) - 2); b[i] = (t == 0.f) ? 1.f : t;
        expect[i] = floor_div_ref_f32(a[i], b[i]);
    }

    std::vector<ge::Tensor> inputs;
    inputs.push_back(MakeTensor<float>({n}, a));
    inputs.push_back(MakeTensor<float>({n}, b));
    std::vector<ge::Tensor> outputs;

    if (sess.RunGraph(gid, inputs, outputs) != ge::GRAPH_SUCCESS) {
        std::cerr << "[Float Equal] RunGraph failed\n"; return false;
    }
    if (outputs.empty()) { std::cerr << "[Float Equal] empty outputs\n"; return false; }

    ge::Tensor &out = outputs[0];
    const float *ptr = reinterpret_cast<const float*>(out.GetData());
    size_t cnt = out.GetSize() / sizeof(float);
    if (cnt != static_cast<size_t>(n)) { std::cerr << "[Float Equal] size mismatch\n"; return false; }

    for (int i = 0; i < n; ++i) {
        if (ptr[i] != expect[i]) {
            std::cerr << "[Float Equal] @" << i << " got " << ptr[i] << " expect " << expect[i] << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Float32_EqualShape_GE\n";
    return true;
}

int main() {
    // 1) GE 初始化（用 AscendString 版本，避免你的“deprecated”告警）
    std::map<ge::AscendString, ge::AscendString> options;
    options[ge::AscendString("ge.exec.deviceId")] = ge::AscendString("0");
    options[ge::AscendString("ge.exec.enableVariableMemory")] = ge::AscendString("1");
    options[ge::AscendString("ge.exec.precision_mode")] = ge::AscendString("allow_fp32_to_fp16");

    if (ge::GEInitialize(options) != ge::GRAPH_SUCCESS) {
        std::cerr << "GEInitialize failed\n"; return 1;
    }

    // 2) 会话（你这版 API 支持用 options 直接构造 Session）
    ge::Session sess(options);

    // 3) 添加两个图：int32 / float32
    uint32_t gid_i32 = 0;
    uint32_t gid_f32 = 1;
    if (sess.AddGraph(gid_i32, BuildFloorDivGraph("g_i32")) != ge::GRAPH_SUCCESS) {
        std::cerr << "AddGraph int32 failed\n"; return 1;
    }
    if (sess.AddGraph(gid_f32, BuildFloorDivGraph("g_f32")) != ge::GRAPH_SUCCESS) {
        std::cerr << "AddGraph float32 failed\n"; return 1;
    }

    // 4) 运行校验
    bool ok = true;
    ok &= RunCaseInt32Equal(sess, gid_i32);
    ok &= RunCaseFloat32Equal(sess, gid_f32);

    (void)ge::GEFinalize();
    std::cout << (ok ? "All FloorDiv GE examples PASS\n" : "Some FloorDiv GE examples FAILED\n");
    return ok ? 0 : 1;
}