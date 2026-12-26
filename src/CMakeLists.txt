CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(NPP2 CXX)

# if no option is given, standard is release
IF(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
   SET(CMAKE_BUILD_TYPE Release)
ENDIF(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)

set(CMAKE_CXX_FLAGS_RELEASE " -Wall -O2")

OPTION( NPP2_NATIVE "Set to ON to compile for the processor of this machine with -O3 -march=native. Faster loops, but the library then only runs on processors of that kind." OFF )
IF ( NPP2_NATIVE )
  set(CMAKE_CXX_FLAGS_RELEASE " -Wall -O3 -march=native")
ENDIF()
set(CMAKE_CXX_FLAGS_DEBUG " -Wall -pg")

set(NPP2_LIB "")

OPTION( INSTALL_LIBS        "Set to ON for explicit installation of libraries." OFF )


### Add neural core sources
include(${NPP2_SOURCE_DIR}/core/Sources.cmake)

### Add util sources 
include(${NPP2_SOURCE_DIR}/util/Sources.cmake)

### Add deep sources 
include(${NPP2_SOURCE_DIR}/deep/Sources.cmake)

### Add advanced sources 
include(${NPP2_SOURCE_DIR}/advanced/Sources.cmake)


# display status message for important variables
MESSAGE( STATUS )
MESSAGE( STATUS "--CLSquare options ----------------------------------------------------" )
MESSAGE( STATUS "INSTALL_LIBS          = ${INSTALL_LIBS}" )
MESSAGE( STATUS "Change a value with: cmake -D<VAR>=<VALUE>" )
MESSAGE( STATUS "-------------------------------------------------------------------------------" )
MESSAGE( STATUS )

# force some variables that could be defined in the command line to be written to cache
SET( INSTALL_LIBS "${INSTALL_LIBS}" CACHE BOOL "Set to ON to install libraries." FORCE )

# define subgroups for XCode and other IDEs
source_group( Core FILES ${core_headers} ${core_srcs} )
source_group( Util FILES ${util_headers} ${util_srcs} )
source_group( Deep FILES ${deep_headers} ${deep_srcs} )
source_group( Advanced FILES ${advanced_headers} ${advanced_srcs} )

# preprocess the dependencies
list(REMOVE_DUPLICATES NPP2_LIB)

# display status message for dependencies
MESSAGE( STATUS )
MESSAGE( STATUS "-------------------------------------------------------------------------------" )
MESSAGE( STATUS "linking with standard libs NPP2_LIB = ${NPP2_LIB}" )
MESSAGE( STATUS "-------------------------------------------------------------------------------" )
MESSAGE( STATUS )

ADD_LIBRARY(npp2 STATIC ${core_srcs} ${util_srcs} ${advanced_srcs} ${deep_srcs}) 

OPTION( NPP2_DOUBLE "Set to ON to compute in 64 bit, as N++2 always did, instead of 32 bit." OFF )
IF ( NPP2_DOUBLE )
  TARGET_COMPILE_DEFINITIONS(npp2 PUBLIC NPP2_DOUBLE)  # programs using the library must be compiled with the same definition
ENDIF()

OPTION( NPP2_AUTO_MATRIX "Lets convolution layers with many weights per kernel use a BLAS matrix product when they choose themselves (NPP_AUTO). Set to OFF when linking the slow reference BLAS: there the loops are faster." ON )
IF ( NOT NPP2_AUTO_MATRIX )
  TARGET_COMPILE_DEFINITIONS(npp2 PRIVATE NPP2_AUTO_LOOPS)
ENDIF()

INSTALL(FILES ${core_headers} ${util_headers} ${advanced_headers} ${deep_headers} DESTINATION include/NPP2)

INSTALL(TARGETS npp2 
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)


