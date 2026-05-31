cmake_minimum_required(VERSION 3.21)

project(OrbbecUpperHost VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH "C:/Qt/6.9.3/msvc2022_64")
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets OpenGLWidgets)

qt_standard_project_setup()

set(ORBBEC_SDK_ROOT "E:/Orbbec/OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release")
set(K4A_WRAPPER_ROOT "E:/Orbbec/OrbbecSDK_K4A_Wrapper_v1.10.3_windows_202408091749")
set(ORBBEC_EXAMPLE_BIN "${ORBBEC_SDK_ROOT}/Example/bin")
file(GLOB ORBBEC_RUNTIME_DLLS "${ORBBEC_EXAMPLE_BIN}/*.dll")

qt_add_executable(OrbbecUpperHost
    src/main.cpp
    src/CloudFilter.cpp
    src/CloudFilter.h
    src/MainWindow.cpp
    src/MainWindow.h
    src/PcdLoader.cpp
    src/PcdLoader.h
    src/PointCloudTypes.h
    src/PointCloudView.cpp
    src/PointCloudView.h
    src/RealtimeCaptureWorker.cpp
    src/RealtimeCaptureWorker.h
)

target_include_directories(OrbbecUpperHost PRIVATE
    "${K4A_WRAPPER_ROOT}/include"
    "${ORBBEC_SDK_ROOT}/SDK/include"
)

target_link_libraries(OrbbecUpperHost PRIVATE
    Qt6::Widgets
    Qt6::OpenGLWidgets
    "${K4A_WRAPPER_ROOT}/lib/k4a.lib"
    "${ORBBEC_SDK_ROOT}/SDK/lib/OrbbecSDK.lib"
)

if(MSVC)
    target_compile_options(OrbbecUpperHost PRIVATE /W4 /permissive-)
else()
    target_compile_options(OrbbecUpperHost PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_custom_command(TARGET OrbbecUpperHost POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORBBEC_RUNTIME_DLLS}
        "$<TARGET_FILE_DIR:OrbbecUpperHost>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ORBBEC_EXAMPLE_BIN}/OrbbecSDKConfig_v1.0.xml"
        "$<TARGET_FILE_DIR:OrbbecUpperHost>/OrbbecSDKConfig_v1.0.xml"
    COMMAND_EXPAND_LISTS
)
