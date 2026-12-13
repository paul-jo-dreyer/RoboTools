include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.7.1
)
FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)

add_executable(robotools_tests test_smoke.cpp)
target_link_libraries(robotools_tests PRIVATE robotools_nn Catch2::Catch2WithMain)
catch_discover_tests(robotools_tests)
