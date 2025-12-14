#include <gtest/gtest.h>
#include <iostream>

int main(int argc, char **argv) {
    std::cout << "================================" << std::endl;
    std::cout << "Col2Im Tiling Test for Ascend 910B" << std::endl;
    std::cout << "================================" << std::endl;
    
    ::testing::InitGoogleTest(&argc, argv);
    
    // 可以添加全局设置
    testing::GTEST_FLAG(output) = "xml:test_report.xml";
    
    return RUN_ALL_TESTS();
}