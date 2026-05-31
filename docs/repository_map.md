# Repository map

This project is organized as a source snapshot of the multi-camera workflow.

## Workflow

1. Camera calibration
   - Estimate camera extrinsics.
   - Save transforms as `rotated_new.txt`.

2. Synchronized capture
   - Start multiple Orbbec/Femto Bolt cameras.
   - Save RGB/depth frames and calibration metadata.
   - Optionally run burst sync tests.

3. Filtering and crop setup
   - Use picking/crop thresholds from `picking_list.txt`.
   - Apply crop, sparse voxel filtering, edge trimming, and SOR denoising.

4. ICP registration
   - Convert per-camera RGB-D frames to point clouds.
   - Apply initial extrinsic transforms.
   - Run ICP refinement.
   - Export registered and merged point clouds.

5. Upper-host GUI
   - Preview point clouds.
   - Configure crop/filter parameters.
   - Save picking lists.
   - Launch offline ICP processing.

## Folder purpose

| Folder | Purpose |
|---|---|
| `calibration/` | Calibration and intrinsic/extrinsic tools |
| `capture/` | Multi-camera capture and clock-sync code |
| `configs/` | Example config files |
| `filtering/` | Point-cloud filtering and pig point-cloud processing |
| `registration_icp/` | Offline ICP and merged point-cloud generation |
| `tools/` | USB topology and packaging helper scripts |
| `upper_host_v2.0/` | Qt/OpenGL upper-host GUI source, v2.0 only |

