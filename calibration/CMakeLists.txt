cmake_minimum_required(VERSION 3.1.15)
set(CMAKE_CXX_STANDARD 11)
project(Sample-MultiCamCalib)

add_executable( MultiCamCalib
    MultiCamCalib.cpp
)

target_compile_definitions(MultiCamCalib PRIVATE
    MULTI_CAM_CALIB_DEPTH_W=512
    MULTI_CAM_CALIB_DEPTH_H=512
)
target_link_libraries(MultiCamCalib OrbbecSDK ${OpenCV_LIBS})

add_executable( MultiCamCalib640
    MultiCamCalib.cpp
)

target_compile_definitions(MultiCamCalib640 PRIVATE
    MULTI_CAM_CALIB_DEPTH_W=640
    MULTI_CAM_CALIB_DEPTH_H=576
)
target_link_libraries(MultiCamCalib640 OrbbecSDK ${OpenCV_LIBS})

if(MSVC)
    target_compile_options(MultiCamCalib PRIVATE /utf-8)
    target_compile_options(MultiCamCalib640 PRIVATE /utf-8)
endif()
