file(REMOVE_RECURSE
  "libmath_aicpu_op_kernel_ut_cases.pdb"
  "libmath_aicpu_op_kernel_ut_cases.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/math_aicpu_op_kernel_ut_cases.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
