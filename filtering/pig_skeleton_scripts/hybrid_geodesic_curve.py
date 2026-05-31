from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from geodesic_mask_skeleton import extract_geodesic_skeleton, load_xyz, resample_polyline, save_xyz


def infer_trunk_count(skel: np.ndarray) -> int:
    if len(skel) < 20:
        return len(skel)
    step = np.linalg.norm(np.diff(skel, axis=0), axis=1)
    med = np.median(step[: max(8, min(len(step), 35))])
    z = skel[:, 2]
    for i in range(18, len(skel) - 1):
        if step[i] > max(med * 3.0, 0.10):
            return i + 1
        if z[i + 1] < np.percentile(z[: i + 1], 25) - 0.05 and step[i] > max(med * 1.8, 0.06):
            return i + 1
    return len(skel)


def normalized_resample(values: np.ndarray, count: int) -> np.ndarray:
    if len(values) == count:
        return values.copy()
    if len(values) == 1:
        return np.repeat(values, count, axis=0)
    x_old = np.linspace(0.0, 1.0, len(values))
    x_new = np.linspace(0.0, 1.0, count)
    if values.ndim == 1:
        return np.interp(x_new, x_old, values)
    cols = [np.interp(x_new, x_old, values[:, i]) for i in range(values.shape[1])]
    return np.column_stack(cols)


def make_hybrid(cloud: np.ndarray, curve_skel: np.ndarray) -> np.ndarray:
    trunk_n = infer_trunk_count(curve_skel)
    curve_trunk = curve_skel[:trunk_n]
    branches = curve_skel[trunk_n:]

    geo = extract_geodesic_skeleton(cloud, count=trunk_n)
    curve_z = normalized_resample(curve_trunk[:, 2], len(geo))
    hybrid_trunk = geo.copy()
    hybrid_trunk[:, 2] = curve_z

    # Light endpoint trim against over-dilated masks: keep XY endpoints from
    # geodesic, but blend the last two points toward the local curve tangent.
    if len(hybrid_trunk) >= 8:
        for idx in [0, 1, -2, -1]:
            w = 0.25 if abs(idx) == 1 else 0.15
            cidx = idx if idx >= 0 else len(curve_trunk) + idx
            if 0 <= cidx < len(curve_trunk):
                hybrid_trunk[idx, :2] = hybrid_trunk[idx, :2] * (1.0 - w) + curve_trunk[cidx, :2] * w

    if len(branches):
        return np.vstack([hybrid_trunk, branches])
    return hybrid_trunk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    ap.add_argument("--curve-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_skeletons_curve"))
    ap.add_argument("--output", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_skeletons_hybrid"))
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()

    ids = args.ids
    if ids is None:
        ids = sorted([p.name for p in args.cloud_root.iterdir() if p.is_dir() and p.name.isdigit()], key=int)
    args.output.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        cloud_path = args.cloud_root / sid / f"{sid}.txt"
        curve_path = args.curve_root / f"{sid}_skeleton.txt"
        if not cloud_path.exists() or not curve_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        curve = load_xyz(curve_path)
        hybrid = make_hybrid(cloud, curve)
        save_xyz(args.output / f"{sid}_skeleton.txt", hybrid)
        save_xyz(args.output / f"{sid}_joints22.txt", resample_polyline(hybrid, 22))
        print(sid, len(hybrid))


if __name__ == "__main__":
    main()
