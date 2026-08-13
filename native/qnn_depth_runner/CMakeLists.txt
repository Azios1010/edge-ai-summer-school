cmake_minimum_required(VERSION 3.16)
project(qnn_depth_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(QAIRT_ROOT "$ENV{QAIRT_ROOT}" CACHE PATH "QAIRT SDK root")
if(NOT QAIRT_ROOT)
    set(QAIRT_ROOT "/opt/qairt-2.45")
endif()

set(QNN_INCLUDE_DIR "${QAIRT_ROOT}/include/QNN")
if(NOT EXISTS "${QNN_INCLUDE_DIR}/QnnInterface.h")
    message(FATAL_ERROR "QnnInterface.h not found under ${QNN_INCLUDE_DIR}; set QAIRT_ROOT to QAIRT 2.45")
endif()
if(NOT EXISTS "${QNN_INCLUDE_DIR}/System/QnnSystemInterface.h")
    message(FATAL_ERROR "QnnSystemInterface.h not found under ${QNN_INCLUDE_DIR}/System")
endif()

add_executable(qnn_depth_runner main.cpp)
target_include_directories(qnn_depth_runner PRIVATE "${QNN_INCLUDE_DIR}")
target_compile_options(qnn_depth_runner PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
target_link_libraries(qnn_depth_runner PRIVATE dl)
