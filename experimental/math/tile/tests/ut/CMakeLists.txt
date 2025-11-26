cmake_minimum_required(VERSION 3.16)
project(tile_ut)

enable_testing()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
add_subdirectory(op_api)