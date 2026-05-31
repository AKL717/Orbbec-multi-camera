cmake_minimum_required(VERSION 3.16)
project(pig_skeleton_l1_median LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PCL QUIET COMPONENTS common io filters search segmentation)

add_executable(pig_skeleton_l1_median
    src/main.cpp
)

add_executable(pig_body_measure
    src/body_measure.cpp
)

add_executable(pig_semantic_measure
    src/semantic_measure.cpp
)

add_executable(pig_reconstruction_pipeline
    src/pipeline.cpp
)

add_executable(pig_full_pipeline
    src/full_pipeline.cpp
)

add_executable(mesh_smooth_taubin
    src/mesh_smooth_taubin.cpp
)

add_executable(mesh_spike_removal
    src/mesh_spike_removal.cpp
)

add_executable(PigPartSegment
    "E:/Orbbec/OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release/Example/cpp/Sample-MultiDeviceSync/PigPartSegment.cpp"
)
if(PCL_FOUND)
    target_link_libraries(PigPartSegment PRIVATE ${PCL_LIBRARIES})
    target_include_directories(PigPartSegment PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(PigPartSegment PRIVATE ${PCL_DEFINITIONS})
endif()

if(PCL_FOUND)
    add_executable(pcl_pcd_inspect
        src/pcl_pcd_inspect.cpp
    )
    add_executable(mesh_to_pointcloud
        src/mesh_to_pointcloud.cpp
    )
    add_executable(stepwise_aux_points
        src/stepwise_aux_points.cpp
    )
    add_executable(IterativeSORFilter
        src/iterative_sor_filter.cpp
    )
    add_executable(PigClusterDenoise
        src/pig_cluster_denoise.cpp
    )
    add_executable(pcd_merge
        src/pcd_merge.cpp
    )
    add_executable(trunk_aux_points
        src/trunk_aux_points.cpp
    )
    add_executable(edge_flap_removal
        src/edge_flap_removal.cpp
    )
    target_link_libraries(pcl_pcd_inspect PRIVATE ${PCL_LIBRARIES})
    target_include_directories(pcl_pcd_inspect PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(pcl_pcd_inspect PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(mesh_to_pointcloud PRIVATE ${PCL_LIBRARIES})
    target_include_directories(mesh_to_pointcloud PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(mesh_to_pointcloud PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(stepwise_aux_points PRIVATE ${PCL_LIBRARIES})
    target_include_directories(stepwise_aux_points PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(stepwise_aux_points PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(IterativeSORFilter PRIVATE ${PCL_LIBRARIES})
    target_include_directories(IterativeSORFilter PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(IterativeSORFilter PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(PigClusterDenoise PRIVATE ${PCL_LIBRARIES})
    target_include_directories(PigClusterDenoise PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(PigClusterDenoise PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(pcd_merge PRIVATE ${PCL_LIBRARIES})
    target_include_directories(pcd_merge PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(pcd_merge PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(trunk_aux_points PRIVATE ${PCL_LIBRARIES})
    target_include_directories(trunk_aux_points PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(trunk_aux_points PRIVATE ${PCL_DEFINITIONS})
    target_link_libraries(edge_flap_removal PRIVATE ${PCL_LIBRARIES})
    target_include_directories(edge_flap_removal PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_definitions(edge_flap_removal PRIVATE ${PCL_DEFINITIONS})
endif()

if(MSVC)
    target_compile_options(pig_skeleton_l1_median PRIVATE /O2 /W4)
    target_compile_options(pig_body_measure PRIVATE /O2 /W4)
    target_compile_options(pig_semantic_measure PRIVATE /O2 /W4)
    target_compile_options(pig_reconstruction_pipeline PRIVATE /O2 /W4)
    target_compile_options(pig_full_pipeline PRIVATE /O2 /W4)
    target_compile_options(mesh_smooth_taubin PRIVATE /O2 /W4)
    target_compile_options(mesh_spike_removal PRIVATE /O2 /W4)
    target_compile_options(PigPartSegment PRIVATE /O2 /W4)
    if(PCL_FOUND)
        target_compile_options(pcl_pcd_inspect PRIVATE /O2 /W4)
        target_compile_options(mesh_to_pointcloud PRIVATE /O2 /W4)
        target_compile_options(stepwise_aux_points PRIVATE /O2 /W4)
        target_compile_options(IterativeSORFilter PRIVATE /O2 /W4)
        target_compile_options(PigClusterDenoise PRIVATE /O2 /W4)
        target_compile_options(pcd_merge PRIVATE /O2 /W4)
        target_compile_options(trunk_aux_points PRIVATE /O2 /W4)
        target_compile_options(edge_flap_removal PRIVATE /O2 /W4)
    endif()
else()
    target_compile_options(pig_skeleton_l1_median PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(pig_body_measure PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(pig_semantic_measure PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(pig_reconstruction_pipeline PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(pig_full_pipeline PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(mesh_smooth_taubin PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(mesh_spike_removal PRIVATE -O3 -Wall -Wextra -pedantic)
    target_compile_options(PigPartSegment PRIVATE -O3 -Wall -Wextra -pedantic)
    if(PCL_FOUND)
        target_compile_options(pcl_pcd_inspect PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(mesh_to_pointcloud PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(stepwise_aux_points PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(IterativeSORFilter PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(PigClusterDenoise PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(pcd_merge PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(trunk_aux_points PRIVATE -O3 -Wall -Wextra -pedantic)
        target_compile_options(edge_flap_removal PRIVATE -O3 -Wall -Wextra -pedantic)
    endif()
endif()
