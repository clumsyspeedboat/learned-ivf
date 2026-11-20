# The LIVF+PQ serving core: pure C++, no Python or NumPy headers. Built as a
# PIC static library so it can be linked into the pybind11 shared module and
# into the standalone C++ unit-test binary.
add_library(livfpq_serving STATIC
  src/candidates.cpp
  src/adc.cpp
  src/rerank.cpp
  src/search.cpp
)

target_include_directories(livfpq_serving PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(livfpq_serving PUBLIC cxx_std_17)
set_property(TARGET livfpq_serving PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_options(livfpq_serving PRIVATE -O3)

if(NOT LIVFPQ_NATIVE_ARCH STREQUAL "portable")
  target_compile_options(livfpq_serving PRIVATE -march=${LIVFPQ_NATIVE_ARCH})
endif()
if(LIVFPQ_FAST_MATH)
  target_compile_options(livfpq_serving PRIVATE -ffast-math)
endif()

# OpenMP stays in the module (kept per project decision). Build with gcc so the
# runtime is libgomp, matching the faiss-cpu wheel and keeping a single OpenMP
# runtime in-process.
find_package(OpenMP REQUIRED)
target_link_libraries(livfpq_serving PUBLIC OpenMP::OpenMP_CXX)

if(LIVFPQ_BUILD_TESTS)
  add_subdirectory(tests)
endif()
