file(REMOVE_RECURSE
  "libmath_op_kernel_ut_tiling.pdb"
  "libmath_op_kernel_ut_tiling.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/math_op_kernel_ut_tiling.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
