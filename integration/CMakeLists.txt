cmake_minimum_required(VERSION 3.25) # cxx_std_26
project(rgbd_slam LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Keep the imported project and both teammates' sources byte-for-byte unchanged.
get_filename_component(SLAM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)
option(SLAM_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SLAM_TSAN "Enable ThreadSanitizer (cannot be combined with SLAM_SANITIZERS)" OFF)
option(SLAM_TRACY "Build with Tracy profiler zones" OFF)
if(SLAM_SANITIZERS AND SLAM_TSAN)
    message(FATAL_ERROR "SLAM_SANITIZERS and SLAM_TSAN need separate build directories")
endif()
if(SLAM_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if(SLAM_TSAN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()
if(SLAM_TRACY)
    include(FetchContent)
    set(TRACY_ENABLE ON CACHE BOOL "" FORCE)
    FetchContent_Declare(tracy GIT_REPOSITORY https://github.com/wolfpld/tracy.git GIT_TAG v0.14.1 GIT_SHALLOW TRUE SYSTEM)
    FetchContent_MakeAvailable(tracy)
    target_compile_options(TracyClient PRIVATE -w)
    add_compile_definitions(SLAM_TRACY)
    link_libraries(Tracy::TracyClient)
endif()
# serial_simd backend. "auto" uses NEON or SSE2 intrinsics when available and portable
# GCC/Clang vector extensions elsewhere; the other values force a backend for testing.
set(SLAM_SIMD_BACKEND "auto" CACHE STRING "serial_simd backend: auto, portable or scalar")
set_property(CACHE SLAM_SIMD_BACKEND PROPERTY STRINGS auto portable scalar)
if(SLAM_SIMD_BACKEND STREQUAL "portable")
    add_compile_definitions(SLAM_SIMD_FORCE_PORTABLE)
elseif(SLAM_SIMD_BACKEND STREQUAL "scalar")
    add_compile_definitions(SLAM_SIMD_FORCE_SCALAR)
elseif(NOT SLAM_SIMD_BACKEND STREQUAL "auto")
    message(FATAL_ERROR "SLAM_SIMD_BACKEND must be auto, portable or scalar")
endif()

add_library(slam_frontend
    ${SLAM_ROOT}/src/our/feature_extractor.cpp
    ${SLAM_ROOT}/src/our/kernels.cpp
    ${SLAM_ROOT}/src/our/parallel_extractor.cpp
    ${SLAM_ROOT}/src/our/processor.cpp
    ${SLAM_ROOT}/src/our/pose_estimation.cpp)
target_include_directories(slam_frontend PUBLIC ${SLAM_ROOT}/src/our ${OpenCV_INCLUDE_DIRS})
target_link_libraries(slam_frontend PUBLIC ${OpenCV_LIBS} Threads::Threads)

set(MAPPING_DIR ${SLAM_ROOT}/src/our/mapping)
add_library(slam_mapping
    ${MAPPING_DIR}/thread_pool.cpp
    ${MAPPING_DIR}/execution_context.cpp
    ${MAPPING_DIR}/linalg.cpp
    ${MAPPING_DIR}/se3.cpp
    ${MAPPING_DIR}/integration_adapters.cpp
    ${MAPPING_DIR}/teammate_interfaces.cpp
    ${MAPPING_DIR}/map.cpp
    ${MAPPING_DIR}/bundle_adjustment.cpp
    ${MAPPING_DIR}/pose_graph.cpp
    ${MAPPING_DIR}/loop_closing.cpp
    ${MAPPING_DIR}/map_pipeline.cpp)
target_include_directories(slam_mapping PUBLIC ${MAPPING_DIR})
target_link_libraries(slam_mapping PUBLIC slam_frontend Threads::Threads)
# Person 3's code and everything built on it use C++26; slam_frontend (persons 1 and 2) now builds as C++26 too
# (project-wide CMAKE_CXX_STANDARD), because the extractor uses C++26 compile-time tables.
target_compile_features(slam_mapping PUBLIC cxx_std_26)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(slam_mapping PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(slam_pipeline ${SLAM_ROOT}/src/our/rgbd_pipeline.cpp)
target_link_libraries(slam_pipeline PUBLIC slam_mapping)
add_executable(slam_rgbd ${SLAM_ROOT}/apps/slam_rgbd.cpp)
target_link_libraries(slam_rgbd PRIVATE slam_pipeline)
add_executable(slam_mapping_sequence ${SLAM_ROOT}/examples/mapping_sequence.cpp)
target_link_libraries(slam_mapping_sequence PRIVATE slam_mapping)
add_executable(slam_mapping_bench ${SLAM_ROOT}/bench/mapping_bench.cpp)
target_link_libraries(slam_mapping_bench PRIVATE slam_mapping)

# Lab3-style pipeline benchmarks (ours vs OpenCV), binaries in bench/compiled; see bench/BENCHMARK.md.
add_subdirectory(${SLAM_ROOT}/bench ${CMAKE_BINARY_DIR}/pipeline_bench)

include(CTest)
if(BUILD_TESTING)
    # Person 2's test needs only the frontend.
    add_executable(slam_pose_estimation_tests ${SLAM_ROOT}/tests/pose_estimation_tests.cpp)
    target_link_libraries(slam_pose_estimation_tests PRIVATE slam_frontend)
    add_test(NAME pose_estimation_tests COMMAND slam_pose_estimation_tests)
    foreach(test IN ITEMS mapping_adapter_tests mapping_modes_tests slam_pipeline_tests
                          paper_map_tests paper_loop_tests thread_pool_tests compile_time_tests)
        add_executable(slam_${test} ${SLAM_ROOT}/tests/${test}.cpp)
        target_link_libraries(slam_${test} PRIVATE slam_pipeline)
        add_test(NAME ${test} COMMAND slam_${test})
    endforeach()
endif()
