cmake_minimum_required(VERSION 3.16)
project(qnn_depth_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(QAIRT_ROOT "$ENV{QAIRT_ROOT}" CACHE PATH "QAIRT runtime root")
if(NOT QAIRT_ROOT)
    set(QAIRT_ROOT "/opt/qairt-2.45")
endif()

set(QNN_INCLUDE_DIR "$ENV{QNN_INCLUDE_DIR}" CACHE PATH
    "Directory containing QnnInterface.h plus the HTP/ and System/ subdirectories")

if(NOT QNN_INCLUDE_DIR)
    set(_qnn_include_candidates
        "${QAIRT_ROOT}/include/QNN"
        "${QAIRT_ROOT}/include"
        "/opt/qcom/qirp-sdk/include"
    )
    foreach(_candidate IN LISTS _qnn_include_candidates)
        if(EXISTS "${_candidate}/QnnInterface.h"
           AND EXISTS "${_candidate}/HTP/QnnHtpDevice.h"
           AND EXISTS "${_candidate}/System/QnnSystemInterface.h")
            set(QNN_INCLUDE_DIR "${_candidate}")
            break()
        endif()
    endforeach()
endif()

set(_required_qnn_headers
    QnnCommon.h
    QnnDevice.h
    QnnInterface.h
    QnnTypes.h
    HTP/QnnHtpDevice.h
    HTP/QnnHtpPerfInfrastructure.h
    System/QnnSystemInterface.h
)
foreach(_header IN LISTS _required_qnn_headers)
    if(NOT EXISTS "${QNN_INCLUDE_DIR}/${_header}")
        message(FATAL_ERROR
            "Required header ${_header} not found under '${QNN_INCLUDE_DIR}'. "
            "Set QNN_INCLUDE_DIR to the directory containing QnnInterface.h, HTP/, and System/.")
    endif()
endforeach()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/qnn_api_version.cpp"
     "#include <QnnInterface.h>\n"
     "static_assert(QNN_API_VERSION_MAJOR >= 0);\n")
execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -I${QNN_INCLUDE_DIR} -dM -E -x c++
            "${CMAKE_CURRENT_BINARY_DIR}/qnn_api_version.cpp"
    RESULT_VARIABLE _qnn_preprocess_status
    OUTPUT_VARIABLE _qnn_predefined_macros
    ERROR_VARIABLE _qnn_preprocess_error
)
if(NOT _qnn_preprocess_status EQUAL 0)
    message(FATAL_ERROR "Failed to preprocess QNN headers: ${_qnn_preprocess_error}")
endif()
string(REGEX MATCH "#define[ \t]+QNN_API_VERSION_MAJOR[ \t]+([0-9]+)"
       _qnn_api_major_match "${_qnn_predefined_macros}")
set(QNN_HEADER_API_MAJOR "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+QNN_API_VERSION_MINOR[ \t]+([0-9]+)"
       _qnn_api_minor_match "${_qnn_predefined_macros}")
set(QNN_HEADER_API_MINOR "${CMAKE_MATCH_1}")
set(QNN_EXPECTED_API_MAJOR "2" CACHE STRING "Expected QNN core API major for QAIRT runtime")
set(QNN_EXPECTED_API_MINOR "34" CACHE STRING "Expected QNN core API minor for QAIRT runtime")
if(NOT QNN_HEADER_API_MAJOR STREQUAL QNN_EXPECTED_API_MAJOR OR
   NOT QNN_HEADER_API_MINOR STREQUAL QNN_EXPECTED_API_MINOR)
    message(FATAL_ERROR
        "QNN header API ${QNN_HEADER_API_MAJOR}.${QNN_HEADER_API_MINOR} does not match "
        "QAIRT runtime API ${QNN_EXPECTED_API_MAJOR}.${QNN_EXPECTED_API_MINOR}. "
        "Use include/QNN from the matching QAIRT 2.45.0.260326 SDK.")
endif()

message(STATUS "QAIRT runtime root: ${QAIRT_ROOT}")
message(STATUS "QNN header root: ${QNN_INCLUDE_DIR} (API ${QNN_HEADER_API_MAJOR}.${QNN_HEADER_API_MINOR})")

add_executable(qnn_depth_runner main.cpp)
target_include_directories(qnn_depth_runner PRIVATE "${QNN_INCLUDE_DIR}")
target_compile_options(qnn_depth_runner PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
target_link_libraries(qnn_depth_runner PRIVATE dl)
