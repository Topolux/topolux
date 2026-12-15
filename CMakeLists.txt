cmake_minimum_required(VERSION 3.24)
project(topolux_core LANGUAGES CXX)

# Compiled core of Topolux, built as the Python extension topolux._core.
# Every kernel has a NumPy fallback, so the build can be switched off with
#   pip install . -Ccmake.define.TOPOLUX_BUILD_CORE=OFF
option(TOPOLUX_BUILD_CORE "Build the C++ core extension" ON)
option(TOPOLUX_WITH_CUDA "Build CUDA kernels" OFF)
option(TOPOLUX_WITH_OPENMP "Use OpenMP threads in the C++ core" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(TOPOLUX_WITH_CUDA)
  enable_language(CUDA)
endif()

if(TOPOLUX_BUILD_CORE)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_core NB_STATIC
    cpp/bindings/module.cpp
    cpp/ba/ba.cpp
    cpp/cloud/compare.cpp
    cpp/cloud/features.cpp
    cpp/cloud/octree.cpp
    cpp/cloud/planes.cpp
    cpp/dense/census_sgm.cpp
    cpp/dense/fusion.cpp
    cpp/dsm/morph.cpp
    cpp/dsm/rasterize.cpp
    cpp/mesh/raycast.cpp
    cpp/mesh/render.cpp
    cpp/mesh/views.cpp
    cpp/ortho/ortho.cpp
    cpp/vector/contour.cpp)
  if(TOPOLUX_WITH_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_core PRIVATE -O3)
  elseif(MSVC)
    # the kernels use OpenMP 2.0 only, so MSVC's /openmp runtime (vcomp) is enough
    target_compile_options(_core PRIVATE /O2 /EHsc /bigobj)
    target_compile_definitions(_core PRIVATE _USE_MATH_DEFINES NOMINMAX)
  endif()
  install(TARGETS _core LIBRARY DESTINATION topolux)
endif()
