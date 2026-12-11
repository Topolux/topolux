cmake_minimum_required(VERSION 3.24)
project(topolux_core LANGUAGES CXX)

# C++ and CUDA core of Topolux. Placeholder; targets are added per module.
option(TOPOLUX_WITH_CUDA "Build CUDA kernels" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(TOPOLUX_WITH_CUDA)
  enable_language(CUDA)
endif()
