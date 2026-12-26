CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(NPP2 CXX C)

INCLUDE( configuration.cmake.in )

# find optional packages
MESSAGE( STATUS )
MESSAGE( STATUS "Searching for additional packages ---------------------------------------------" )
FIND_PACKAGE(Doxygen)
FIND_PACKAGE_HANDLE_STANDARD_ARGS(Doxygen DEFAULT_MSG DOXYGEN_EXECUTABLE)

MESSAGE (STATUS ${CMAKE_OSX_ARCHITECTURES})

IF(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
SET(CMAKE_INSTALL_PREFIX
"${NPP2_SOURCE_DIR}" CACHE PATH "NPP2 install prefix" FORCE
)
ENDIF(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)

OPTION( DEMOS "Set to OFF to prevent compilation of demos." OFF )
OPTION( TESTS "Set to ON to build the regression tests (needs GoogleTest). Run them with ctest." OFF )
OPTION( SANITIZE "Set to ON to build with the address and undefined-behavior sanitizers, to run the tests under them." OFF )

IF ( SANITIZE )
  SET( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address,undefined -fno-omit-frame-pointer -g" )
ENDIF()

MESSAGE( STATUS )
MESSAGE( STATUS "--N++2 package options ----------------------------------------------------" )
MESSAGE( STATUS "CMAKE_INSTALL_PREFIX   = ${CMAKE_INSTALL_PREFIX}" )
MESSAGE( STATUS "DEMOS                  = ${DEMOS}" )
MESSAGE( STATUS "TESTS                  = ${TESTS}" )
MESSAGE( STATUS "SANITIZE               = ${SANITIZE}" )
MESSAGE( STATUS "CMAKE_BUILD_TYPE       = ${CMAKE_BUILD_TYPE}")
MESSAGE( STATUS "Change a value with: cmake -D<VAR>=<VALUE>" )
MESSAGE( STATUS "-------------------------------------------------------------------------------" )
MESSAGE( STATUS )

SET( DEMOS "${DEMOS}" CACHE BOOL "Set to OFF to prevent compilation of demos." FORCE )

add_subdirectory(src)

# The BLAS library that demos and tests link: one with the C interface
# (cblas_...). N++2 always linked "cblas". Where no library has that name,
# as on Ubuntu, OpenBLAS or the system's BLAS carries the interface. To
# choose it yourself: -DNPP2_BLAS=<library>
IF ( NOT NPP2_BLAS )
  FIND_LIBRARY( NPP2_BLAS_FOUND NAMES cblas openblas blas )
  IF ( NPP2_BLAS_FOUND )
    SET( NPP2_BLAS "${NPP2_BLAS_FOUND}" CACHE STRING "BLAS library the demos and tests link" )
  ELSE()
    SET( NPP2_BLAS "cblas" CACHE STRING "BLAS library the demos and tests link" )
  ENDIF()
ENDIF()
MESSAGE( STATUS "NPP2_BLAS              = ${NPP2_BLAS}" )

IF ( DEMOS )
add_subdirectory(demo_src)
ENDIF()

IF ( TESTS )
enable_testing()
add_subdirectory(tests)
ENDIF()

# doc target
IF(DOXYGEN_FOUND)
  ADD_CUSTOM_TARGET(doc COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYFILE} 
	                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
ENDIF()
