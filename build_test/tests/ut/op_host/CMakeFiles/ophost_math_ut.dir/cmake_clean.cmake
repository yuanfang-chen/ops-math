file(REMOVE_RECURSE
  "libophost_math_ut.pdb"
  "libophost_math_ut.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/ophost_math_ut.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
