file(REMOVE_RECURSE
  "libopapi_math_ut.pdb"
  "libopapi_math_ut.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/opapi_math_ut.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
