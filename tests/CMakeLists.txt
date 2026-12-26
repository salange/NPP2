CMAKE_MINIMUM_REQUIRED(VERSION 3.14)

project(NPP2_TESTS CXX)

# GoogleTest: the installed one, or fetched while configuring when there is none.
find_package(GTest QUIET)
IF(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
  FetchContent_MakeAvailable(googletest)
ENDIF()

add_executable(npp2_tests regression_tests.cpp convolution_tests.cpp crossentropy_tests.cpp old_and_new_layers_tests.cpp)
target_compile_definitions(npp2_tests PRIVATE NPP2_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_dependencies(npp2_tests npp2)

target_include_directories(npp2_tests PRIVATE ${NPP2_SOURCE_DIR}/core ${NPP2_SOURCE_DIR}/util ${NPP2_SOURCE_DIR}/advanced ${NPP2_SOURCE_DIR}/deep)
# N++2's demos link "cblas". Where the BLAS has another name: -DNPP2_BLAS=<library>
set(NPP2_BLAS "cblas" CACHE STRING "BLAS library the tests link")
target_link_libraries(npp2_tests npp2 GTest::gtest_main ${NPP2_BLAS} pthread)

include(GoogleTest)
gtest_discover_tests(npp2_tests)
