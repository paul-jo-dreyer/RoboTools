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

# --- CMSIS-NN host build (Task 7) -----------------------------------------------------------
# Compiles only the CMSIS-NN sources the per-channel s8 fully-connected path needs, with the
# host compiler (generic C paths: neither ARM_MATH_DSP nor ARM_MATH_MVEI is defined on x86).
# A failed download or compile disables only the cmsisnn test. CMSIS_NN_USE_SINGLE_ROUNDING
# is deliberately NOT defined (requantization must match robotools::nn::requantize).
option(ROBOTOOLS_WITH_CMSISNN_HOST "Build the CMSIS-NN host test (downloads CMSIS-NN)" OFF)
set(ROBOTOOLS_CMSISNN_TAG "v8.0.0")
set(ROBOTOOLS_CMSISNN_SHA256 "e6963ee017e12b091bb3896b44e4866140d83d78c11cf7af7f469ddb551a4746")

if(ROBOTOOLS_WITH_CMSISNN_HOST)
  set(_cmsisnn_ok FALSE)
  set(_cmsisnn_root "${CMAKE_BINARY_DIR}/_deps/cmsisnn")
  set(_cmsisnn_tgz "${_cmsisnn_root}/cmsis-nn-${ROBOTOOLS_CMSISNN_TAG}.tar.gz")
  string(REGEX REPLACE "^v" "" _cmsisnn_ver "${ROBOTOOLS_CMSISNN_TAG}")
  set(_cmsisnn_src "${_cmsisnn_root}/CMSIS-NN-${_cmsisnn_ver}")

  if(NOT EXISTS "${_cmsisnn_src}/Include/arm_nnfunctions.h")
    file(MAKE_DIRECTORY "${_cmsisnn_root}")
    file(DOWNLOAD
      "https://github.com/ARM-software/CMSIS-NN/archive/refs/tags/${ROBOTOOLS_CMSISNN_TAG}.tar.gz"
      "${_cmsisnn_tgz}" STATUS _dl_status)
    list(GET _dl_status 0 _dl_code)
    if(_dl_code EQUAL 0)
      file(SHA256 "${_cmsisnn_tgz}" _dl_hash)
      if(_dl_hash STREQUAL ROBOTOOLS_CMSISNN_SHA256)
        file(ARCHIVE_EXTRACT INPUT "${_cmsisnn_tgz}" DESTINATION "${_cmsisnn_root}")
      else()
        message(WARNING "CMSIS-NN ${ROBOTOOLS_CMSISNN_TAG}: SHA256 mismatch (${_dl_hash})")
      endif()
    else()
      message(WARNING "CMSIS-NN ${ROBOTOOLS_CMSISNN_TAG}: download failed: ${_dl_status}")
    endif()
  endif()

  set(_cmsisnn_sources
    "${_cmsisnn_src}/Source/FullyConnectedFunctions/arm_fully_connected_per_channel_s8.c"
    "${_cmsisnn_src}/Source/FullyConnectedFunctions/arm_fully_connected_get_buffer_sizes_s8.c"
    "${_cmsisnn_src}/Source/FullyConnectedFunctions/arm_vector_sum_s8.c"
    "${_cmsisnn_src}/Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_per_ch_s8.c")

  if(EXISTS "${_cmsisnn_src}/Include/arm_nnfunctions.h")
    include(CheckLanguage)
    check_language(C)
    if(CMAKE_C_COMPILER)
      enable_language(C)
      # Configure-time probe: if CMSIS-NN does not compile for the host, skip the test
      # instead of breaking the build.
      set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
      try_compile(_cmsisnn_builds "${_cmsisnn_root}/probe"
        SOURCES ${_cmsisnn_sources}
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${_cmsisnn_src}/Include"
        OUTPUT_VARIABLE _cmsisnn_probe_log)
      unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
      if(_cmsisnn_builds)
        set(_cmsisnn_ok TRUE)
      else()
        message(WARNING "CMSIS-NN does not build for the host; cmsisnn test disabled.\n"
                        "${_cmsisnn_probe_log}")
      endif()
    else()
      message(WARNING "No C compiler; cmsisnn test disabled.")
    endif()
  endif()

  if(_cmsisnn_ok)
    add_library(cmsisnn_host STATIC ${_cmsisnn_sources})
    target_include_directories(cmsisnn_host SYSTEM PUBLIC "${_cmsisnn_src}/Include")
    # Third-party sources: silence their warnings on this target only.
    target_compile_options(cmsisnn_host PRIVATE -w)

    add_executable(robotools_cmsisnn_tests test_mlp_i8_cmsisnn.cpp)
    target_link_libraries(robotools_cmsisnn_tests PRIVATE robotools_nn cmsisnn_host
                          Catch2::Catch2WithMain)
    target_include_directories(robotools_cmsisnn_tests PRIVATE
                               ${PROJECT_SOURCE_DIR}/test_data/mlp/generated)
    target_compile_definitions(robotools_cmsisnn_tests PRIVATE MLPB_HAVE_CMSISNN)
    target_compile_options(robotools_cmsisnn_tests PRIVATE -Wall -Wextra -ffp-contract=off)
    catch_discover_tests(robotools_cmsisnn_tests)
    message(STATUS "CMSIS-NN ${ROBOTOOLS_CMSISNN_TAG} host build enabled")
  else()
    message(WARNING "CMSIS-NN host build unavailable; [cmsisnn] test skipped. Bit-exactness "
                    "is then checked on the device (CHECK, Task 10).")
  endif()
endif()
