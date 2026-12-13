cmake_minimum_required(VERSION 3.24)
project(RoboTools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ROBOTOOLS_BUILD_TESTS "Build C++ tests" OFF)

add_library(robotools_nn INTERFACE)
target_include_directories(robotools_nn INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)

if(ROBOTOOLS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
