CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(NPP2_DEMOS CXX)

add_executable(train_live train_live.cpp)
add_dependencies(train_live npp2)

include_directories(${NPP2_SOURCE_DIR}/core ${NPP2_SOURCE_DIR}/util ${NPP2_SOURCE_DIR}/advanced ${NPP2_SOURCE_DIR}/deep ${BLAS_INCLUDE_DIRS})

target_link_libraries(train_live npp2 ${NPP2_BLAS} pthread)

INSTALL(TARGETS train_live 
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
