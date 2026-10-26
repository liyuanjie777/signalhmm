cmake_minimum_required(VERSION 3.16)
project(fasthmm LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(zstd REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(fasthmm
        src/fileio.cpp
        apps/signal_map.cpp
        src/sparsetransition.cpp
        src/hmm.cpp
        src/variable.cpp
        src/hmm_gmm.cpp
        src/gaussianmixmodel.cpp
        src/gaussianmixmodel1d.cpp
        src/include/sparsematrix.h
        src/sparsematrix.cpp
        src/include/pelt.hpp
        src/include/segment.h
        src/segment.cpp
        src/include/json.hpp
        apps/view.cpp
        apps/stepfit.cpp
        apps/view.h
        apps/stepfit.h
)

include_directories(/usr/include/eigen3
    ${CMAKE_SOURCE_DIR}/src/include)
target_link_libraries(fasthmm PRIVATE zstd::libzstd_static)
target_link_libraries(fasthmm PRIVATE OpenMP::OpenMP_CXX)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address)
endif()
include(CTest)
if(BUILD_TESTING)
    add_executable(sparse_viterbi_test
        tests/sparse_viterbi_test.cpp
        src/hmm.cpp src/sparsetransition.cpp src/sparsematrix.cpp
        src/variable.cpp src/gaussianmixmodel1d.cpp)
    target_link_libraries(sparse_viterbi_test PRIVATE OpenMP::OpenMP_CXX)
    add_test(NAME sparse_viterbi COMMAND sparse_viterbi_test)
endif()
