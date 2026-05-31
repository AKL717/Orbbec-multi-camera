# Orbbec Multi-Camera

Multi-camera 3D reconstruction and measurement system for Orbbec/Femto Bolt depth cameras. The repository collects the source code used for calibration, synchronized capture, point-cloud filtering, ICP registration, and the v2.0 Qt upper-host GUI.

## Repository layout

```text
.
├── calibration/        # Multi-camera calibration and intrinsic/extrinsic tools
├── capture/            # Multi-device K4A/Orbbec synchronized capture programs
├── configs/            # Example rotated_new, picking_list, intrinsics, run scripts
├── filtering/          # Point-cloud crop/filter/denoise and pig point-cloud processing
├── registration_icp/   # Offline point-cloud generation and ICP registration pipeline
├── tools/              # USB topology and packaging helper scripts
└── upper_host_v2.0/    # Qt/OpenGL upper-host GUI, v2.0 only
```

## Main features

- Multi-camera calibration and camera extrinsic loading through `rotated_new.txt`.
- Orbbec/Femto Bolt synchronized RGB-D capture using K4A wrapper APIs.
- Crop, picking-list based filtering, sparse voxel filtering, edge trimming, and SOR denoising.
- Offline ICP registration and merged point-cloud generation.
- Qt/OpenGL upper-host GUI v2.0 for point-cloud preview, filter parameter setup, picking-list export, and offline ICP launch.

## Components

### `upper_host_v2.0`

Standalone Qt upper-host prototype. It provides:

- Real-time depth point-cloud preview.
- Offline `.pcd` loading.
- `rotated_new.txt` transform preview.
- Crop/filter parameter panel.
- Picking-list saving.
- Offline ICP launch entry.

Only v2.0 of the upper-host is included here, as requested.

### `capture`

Contains multi-camera capture sources, including:

- `MultiDeviceSyncK4A_ClockSync.cpp`: synchronized capture with clock sync and burst test.
- `MultiDeviceSyncK4A.cpp`: K4A-wrapper based multi-device capture.
- `MultiDeviceSyncK4A_Burst*.cpp`: burst-capture experiments.
- `Package-MultiDeviceSyncK4AClockSync.ps1`: release packaging helper.

### `calibration`

Contains calibration-related source files:

- `MultiCamCalib.cpp`: multi-camera extrinsic calibration.
- `DepthIntrinsicsCalib.cpp`: depth intrinsic calibration support.
- `AutoCalibration.cpp`, `Calibration.cpp`, `GetExtrinsics.cpp`, `GetRealParams.cpp`, `GetParamOneByOne.cpp`.

### `filtering`

Contains point-cloud preprocessing and pig point-cloud processing code:

- `PointCloudFilter.cpp`: crop, voxel, edge, and denoise pipeline.
- `DepthEdgeTrimOffline.cpp`: offline depth-edge trimming.
- `pig_skeleton_src/` and `pig_skeleton_scripts/`: additional PCL/Python processing experiments for pig point-cloud denoising, segmentation, skeletonization, and body measurement.

### `registration_icp`

Contains offline point-cloud registration sources:

- `K4AOfflineICPProcess.cpp`: offline ICP registration pipeline.
- `BurstK4AOfflineProcess.cpp`: burst capture post-processing.
- `PostProcess.cpp`: point-cloud generation and post-processing helper.

## Dependencies

The source code was developed on Windows with:

- C++17 / MSVC
- Qt 6 for the upper-host GUI
- OpenGL
- OpenCV
- PCL
- Orbbec SDK
- Orbbec K4A Wrapper

The full SDK, runtime DLLs, build directories, and captured data are intentionally not committed to this repository.

## Notes

- Example config files are placed under `configs/`.
- Paths in some source files may still reflect the original local development machine and may need adjustment before building on a new computer.
- This repository is a cleaned source-code snapshot for research and project documentation, not a full binary release package.

