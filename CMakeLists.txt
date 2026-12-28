cmake_minimum_required(VERSION 3.21)
project(audiofeat VERSION 0.1.0 DESCRIPTION "Fast audio features"
  LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(AUDIOFEAT_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(AUDIOFEAT_BUILD_BENCHMARKS "Build the benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(AUDIOFEAT_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(AUDIOFEAT_BUILD_PYTHON "Build the Python module" OFF)
option(AUDIOFEAT_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
set(AUDIOFEAT_SANITIZE "" CACHE STRING "Sanitizers to use, e.g. thread or address,undefined")

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
add_library(audiofeat INTERFACE)
add_library(audiofeat::audiofeat ALIAS audiofeat)
target_compile_features(audiofeat INTERFACE cxx_std_20)
target_link_libraries(audiofeat INTERFACE Threads::Threads)
target_include_directories(audiofeat INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

function(audiofeat_program name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE audiofeat)
  set_target_properties(${name} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 $<$<BOOL:${AUDIOFEAT_WARNINGS_AS_ERRORS}>:/WX>)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
      $<$<BOOL:${AUDIOFEAT_WARNINGS_AS_ERRORS}>:-Werror>)
    if(AUDIOFEAT_SANITIZE)
      target_compile_options(${name} PRIVATE -fsanitize=${AUDIOFEAT_SANITIZE}
        -fno-sanitize-recover=all -fno-omit-frame-pointer)
      target_link_options(${name} PRIVATE -fsanitize=${AUDIOFEAT_SANITIZE})
    endif()
  endif()
endfunction()

if(AUDIOFEAT_BUILD_TESTS)
  enable_testing()
  audiofeat_program(audiofeat_tests tests/tests.cpp)
  add_test(NAME audiofeat_tests COMMAND audiofeat_tests)
  set_tests_properties(audiofeat_tests PROPERTIES TIMEOUT 300)
endif()
if(AUDIOFEAT_BUILD_BENCHMARKS)
  audiofeat_program(audiofeat_benchmark benchmarks/benchmark.cpp)
endif()
if(AUDIOFEAT_BUILD_EXAMPLES)
  audiofeat_program(audiofeat_example examples/mfcc.cpp)
endif()
if(AUDIOFEAT_BUILD_PYTHON)
  # For development. Users install it with pip, which uses setup.py.
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  Python_add_library(audiofeat_python MODULE WITH_SOABI python/module.cpp)
  target_link_libraries(audiofeat_python PRIVATE audiofeat)
  set_target_properties(audiofeat_python PROPERTIES OUTPUT_NAME audiofeat
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/python)
  if(NOT MSVC)
    target_compile_options(audiofeat_python PRIVATE -Wall -Wextra
      $<$<BOOL:${AUDIOFEAT_WARNINGS_AS_ERRORS}>:-Werror>)
  endif()
  if(AUDIOFEAT_BUILD_TESTS)
    add_test(NAME audiofeat_python COMMAND Python::Interpreter
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(audiofeat_python PROPERTIES
      ENVIRONMENT PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python)
  endif()
endif()

install(TARGETS audiofeat EXPORT audiofeatTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT audiofeatTargets NAMESPACE audiofeat::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/audiofeat)
configure_package_config_file(cmake/audiofeatConfig.cmake.in audiofeatConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/audiofeat)
write_basic_package_version_file(audiofeatConfigVersion.cmake
  COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/audiofeatConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/audiofeatConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/audiofeat)
