#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "onnx_parser.h"
#include "parser_common.h"

using namespace ge;

class bernoulli_onnx_plugin_test : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "bernoulli_onnx_plugin_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "bernoulli_onnx_plugin_test TearDown" << std::endl;
  }
};

TEST_F(bernoulli_onnx_plugin_test, bernoulli_onnx_plugin_test_case_1) {
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string case_dir = __FILE__;
  std::size_t idx = case_dir.find_last_of("/");
  case_dir = case_dir.substr(0, idx);
  std::string model_file = case_dir + "/test_bernoulli_version_15.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;

  auto status = aclgrphParseONNX(model_file.c_str(), parser_params, graph);

  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
}

TEST_F(bernoulli_onnx_plugin_test, bernoulli_onnx_plugin_test_case_2) {
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string case_dir = __FILE__;
  std::size_t idx = case_dir.find_last_of("/");
  case_dir = case_dir.substr(0, idx);
  std::string model_file = case_dir + "/test_bernoulli_version_16.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;

  auto status = aclgrphParseONNX(model_file.c_str(), parser_params, graph);

  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
}

TEST_F(bernoulli_onnx_plugin_test, bernoulli_onnx_plugin_test_case_3) {
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string case_dir = __FILE__;
  std::size_t idx = case_dir.find_last_of("/");
  case_dir = case_dir.substr(0, idx);
  std::string model_file = case_dir + "/test_bernoulli_version_17.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;

  auto status = aclgrphParseONNX(model_file.c_str(), parser_params, graph);

  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
}
