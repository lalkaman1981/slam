cmake_minimum_required(VERSION 3.25)

#! Check every comment after the "#!"

#! CHANGE YOUR PROJECT NAME
#  It is used as your project's main executable name. 
set(PROJECT_NAME orbslam)
project(${PROJECT_NAME} C CXX) # project(${PROJECT_NAME} C CXX ASM)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)

##########################################################
# User configurable options of the template
##########################################################
# Note: symbols like WARNINGS_AS_ERRORS in configuration are intentionally variables
# and not CMake options --using options creates too many problems for students.

#! It is a good practice to set "WARNINGS_AS_ERRORS" ON,
#  but sometimes it creates too much trouble, so default is OFF.
set(WARNINGS_AS_ERRORS OFF)

#! Always use PVS Studio while developing.
set(ENABLE_PVS_STUDIO OFF)

#! Select appropriate sanitizers.
#  Definitely enable sanitizers while developing.
#  Disable it for the production builds and before submitting for grading.
#  Only one of the Memory (MSAN), Address (ASAN), or Thread (TSan)
#  sanitizers is applicable at the time -- the first defined.

#! UndefinedBehaviorSanitizer (UBSan).
#  Info: https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html
set(ENABLE_UBSan OFF)
#! AddressSanitizer -- detects use after free or after scope exit,
#  memory overflows and leaks.
#  Info: https://github.com/google/sanitizers/wiki/AddressSanitizer
set(ENABLE_ASAN OFF)
#! ThreadSanitizer -- detects data races.
#  Info: https://clang.llvm.org/docs/ThreadSanitizer.html
set(ENABLE_TSan OFF)
#! MemorySanitizer -- detects uninitialized memory reads
#  Info: https://github.com/google/sanitizers/wiki/MemorySanitizer
set(ENABLE_MSAN OFF)

#! By default -- build release version if not specified otherwise.
if (NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif ()

# Warnings as errors should be imported here -- do not move this line
include(cmake/CompilerWarnings.cmake)

##########################################################
# Project files, packages, libraries and so on
##########################################################

#! Project main executable source compilation
file(GLOB ORBSLAM_SOURCES CONFIGURE_DEPENDS src/base/*.cpp src/base/*.h)
add_executable(${PROJECT_NAME} main.cpp
				options_parser/options_parser.cpp options_parser/options_parser.h
				${ORBSLAM_SOURCES})

#! Put path to your project headers
target_include_directories(${PROJECT_NAME} PRIVATE options_parser src/base)



find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)

#! Tracy profiler zones (see src/our/profiling.hpp): on by default except in Release; override with -DSLAM_TRACY=ON/OFF.
#  Needs network on first configure. Must come before the targets: link_libraries only applies to targets created after it.
if (CMAKE_BUILD_TYPE STREQUAL "Release")
	option(SLAM_TRACY "Build with Tracy profiler zones" OFF)
else ()
	option(SLAM_TRACY "Build with Tracy profiler zones" ON)
endif ()
if (SLAM_TRACY)
	include(FetchContent)
	set(TRACY_ENABLE ON CACHE BOOL "" FORCE)  # Tracy's own default is OFF
	FetchContent_Declare(tracy GIT_REPOSITORY https://github.com/wolfpld/tracy.git GIT_TAG v0.14.1 GIT_SHALLOW TRUE
		SYSTEM)  # Tracy headers count as system headers: no warnings from them in our files
	FetchContent_MakeAvailable(tracy)
	target_compile_options(TracyClient PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)  # not our code: no warnings from building it
	add_compile_definitions(SLAM_TRACY)
	link_libraries(Tracy::TracyClient)
endif ()

#! Implementation variant, chosen at configure time:
#  Only sets the DEFAULT slam::kMode; every variant can still be called explicitly.
#  cmake -DSLAM_MODE=SEQUENTIAL | SIMD | PARALLEL
set(SLAM_MODE SEQUENTIAL CACHE STRING "Default SLAM implementation variant")
set_property(CACHE SLAM_MODE PROPERTY STRINGS SEQUENTIAL SIMD PARALLEL)

#! Person 1's feature extractor: every target that compiles feature_extractor.cpp needs all of these
set(SLAM_FEATURE_SOURCES src/our/feature_extractor.cpp src/our/kernels.cpp src/our/parallel_extractor.cpp	)
find_package(Threads REQUIRED)

#! Person 2 tests (plain checks, work in Release too)
enable_testing()
add_executable(slam_pose_estimation_tests tests/pose_estimation_tests.cpp src/our/pose_estimation.cpp ${SLAM_FEATURE_SOURCES})
target_link_libraries(slam_pose_estimation_tests PRIVATE opencv_core opencv_imgproc Threads::Threads)
target_include_directories(slam_pose_estimation_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/our)
add_test(NAME pose_estimation_tests COMMAND slam_pose_estimation_tests)

#! Matrix backend microbenchmark (learning/MATRIX_BACKENDS.md). Eigen is benchmark only: never in SLAM targets.
option(SLAM_BENCH_EIGEN "Add the Eigen backend to bench_matrix_backends (benchmark only)" OFF)
add_executable(bench_matrix_backends bench/matrix_backends/main.cpp src/our/pose_estimation.cpp ${SLAM_FEATURE_SOURCES})
target_link_libraries(bench_matrix_backends PRIVATE opencv_core opencv_imgproc opencv_imgcodecs Threads::Threads)
target_include_directories(bench_matrix_backends PRIVATE src/our src/our/mapping)
if (SLAM_BENCH_EIGEN)
	find_package(Eigen3 REQUIRED NO_MODULE)
	target_link_libraries(bench_matrix_backends PRIVATE Eigen3::Eigen)
	target_compile_definitions(bench_matrix_backends PRIVATE SLAM_BENCH_EIGEN)
endif ()
#! Person 2 SIMD bench (SIMD-course style): RANSAC inlier count, old vs scalar vs auto vs std::simd
add_executable(slam_bench_inliers bench/inliers_simd.cpp src/our/pose_estimation.cpp ${SLAM_FEATURE_SOURCES})
target_link_libraries(slam_bench_inliers PRIVATE opencv_core opencv_imgproc Threads::Threads)
target_include_directories(slam_bench_inliers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/our)
add_executable(slam_bench_pose_system bench/pose_system_simd.cpp src/our/pose_estimation.cpp ${SLAM_FEATURE_SOURCES})
target_link_libraries(slam_bench_pose_system PRIVATE opencv_core opencv_imgproc Threads::Threads)
target_include_directories(slam_bench_pose_system PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/our)
#! Records one real frame pair as bench input: pairs + observations (bench/pose_input.hpp format)
add_executable(slam_record_pose_input bench/record_pose_input.cpp src/our/pose_estimation.cpp ${SLAM_FEATURE_SOURCES})
target_link_libraries(slam_record_pose_input PRIVATE opencv_core opencv_imgproc opencv_imgcodecs Threads::Threads)
target_include_directories(slam_record_pose_input PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/our)


#! Add external packages
# options_parser requires boost::program_options library
find_package(Boost 1.71.0 COMPONENTS program_options REQUIRED)
target_include_directories(${PROJECT_NAME} PRIVATE ${Boost_INCLUDE_DIR})
target_link_libraries(${PROJECT_NAME} Boost::program_options)

# Image processing, ORB features and PnP
find_package(OpenCV REQUIRED)
target_include_directories(${PROJECT_NAME} PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS})

# Linear algebra for geometry and optimization
find_package(Eigen3 REQUIRED NO_MODULE)
target_link_libraries(${PROJECT_NAME} Eigen3::Eigen)

##########################################################
# Fixed CMakeLists.txt part
##########################################################

INSTALL(PROGRAMS
		$<TARGET_FILE:${PROJECT_NAME}> # ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}
		$<TARGET_FILE:bench_matrix_backends>
		$<TARGET_FILE:slam_bench_inliers>
		$<TARGET_FILE:slam_bench_pose_system>
		$<TARGET_FILE:slam_record_pose_input>
		DESTINATION bin)

# Define ALL_TARGETS variable to use in PVS and Sanitizers
set(ALL_TARGETS ${PROJECT_NAME} slam_pose_estimation_tests slam_bench_inliers slam_bench_pose_system slam_record_pose_input)

# Include CMake setup
include(cmake/main-config.cmake)
