# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(semq_polar LANGUAGES C)
endif()

option(POLAR_FORCE_SCALAR "Disable the POLAR SIMD paths" OFF)
add_library(semq_polar STATIC polar.c)
target_include_directories(semq_polar PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
                                     PRIVATE ../../src/core)
target_compile_features(semq_polar PUBLIC c_std_11)
set_target_properties(semq_polar PROPERTIES POSITION_INDEPENDENT_CODE ON
                                            C_VISIBILITY_PRESET hidden
                                            C_EXTENSIONS OFF)
if(POLAR_FORCE_SCALAR)
    target_compile_definitions(semq_polar PRIVATE POLAR_FORCE_SCALAR=1)
endif()
if(MSVC)
    target_compile_options(semq_polar PRIVATE /fp:strict)
else()
    target_compile_options(semq_polar PRIVATE -fno-fast-math -ffp-contract=off)
    target_link_libraries(semq_polar PRIVATE m)
endif()

# Only the separate experimental wheel should install a Python extension.
if(SKBUILD AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
    Python_add_library(_native MODULE WITH_SOABI python/_native.c)
    target_link_libraries(_native PRIVATE semq_polar)
    install(TARGETS _native LIBRARY DESTINATION semq_polar)
    install(FILES ../../LICENSE.md ../../NOTICE DESTINATION semq_polar)
endif()
