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

add_executable(robotools_f32_tests test_mlp_f32.cpp)
target_link_libraries(robotools_f32_tests PRIVATE robotools_nn Catch2::Catch2WithMain)
target_include_directories(robotools_f32_tests PRIVATE ${PROJECT_SOURCE_DIR}/test_data/mlp/generated)
target_compile_options(robotools_f32_tests PRIVATE -Wall -Wextra -ffp-contract=off)
catch_discover_tests(robotools_f32_tests)
target_compile_options(robotools_tests PRIVATE -Wall -Wextra -ffp-contract=off)

add_executable(robotools_i8_tests test_mlp_i8.cpp)
target_link_libraries(robotools_i8_tests PRIVATE robotools_nn Catch2::Catch2WithMain)
target_include_directories(robotools_i8_tests PRIVATE ${PROJECT_SOURCE_DIR}/test_data/mlp/generated)
target_compile_options(robotools_i8_tests PRIVATE -Wall -Wextra -ffp-contract=off)
catch_discover_tests(robotools_i8_tests)
