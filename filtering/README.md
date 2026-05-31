# Pig Skeleton Extraction

This is a small C++17 command-line tool for extracting a coarse skeleton from pig point clouds.

Input layout expected by default:

```text
E:\PTv3_300_4leg_4ear
  1\1.txt
  10\10.txt
  100\100.txt
```

Each point file can contain either `x y z` or `x y z r g b`; only the first three columns are used.

## Build

```powershell
cd E:\Orbbec\pig_skeleton_cpp
cmake -S . -B build
cmake --build build --config Release
```

## Run

Process the default dataset with the slice-based pig skeleton method and write skeletons beside each source file:

```powershell
.\build\Release\pig_skeleton_l1_median.exe --input E:\PTv3_300_4leg_4ear
```

Useful options:

```powershell
.\build\Release\pig_skeleton_l1_median.exe `
  --input E:\PTv3_300_4leg_4ear `
  --output E:\PTv3_300_4leg_4ear_skeletons `
  --method slice `
  --source-voxel 0.008 `
  --seed-voxel 0.04 `
  --iterations 30 `
  --radius-scale 2.5 `
  --max-seeds 1000
```

Outputs:

- `<id>_skeleton.txt`: extracted skeleton points.
- `<id>_joints22.txt`: 22 points sampled along the skeleton principal axis. This is a coarse helper file, not a semantic head/body/leg joint detector.

Notes:

- This implementation is dependency-free and intended as a practical baseline.
- `--method slice` is the default and is better for your complete pig body point clouds: it extracts a trunk centerline by slicing along the horizontal body axis, then adds coarse leg branches from low points.
- `--method l1` keeps the earlier L1-median contraction baseline, but it tends to leave points near the surface on this dataset.
- The paper's full method also needs skeleton branch segmentation and semantic joint ordering. This tool extracts the L1-median skeleton point set first; semantic pig joints can be added after checking the skeleton quality on your data.
