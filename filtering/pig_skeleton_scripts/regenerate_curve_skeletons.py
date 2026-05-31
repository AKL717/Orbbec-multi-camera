from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    return pts[np.isfinite(pts).all(axis=1)]


def percentile(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def smooth_polyline(points: np.ndarray, passes: int = 3) -> np.ndarray:
    if len(points) < 5:
        return points
    out = points.copy()
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = out[:-2] * 0.25 + out[1:-1] * 0.50 + out[2:] * 0.25
        out = nxt
    return out


def resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = max(float(arc[-1]), 1e-9)
    targets = np.linspace(0.0, total, count)
    out = np.empty((count, 3), dtype=np.float64)
    for d, target in enumerate(targets):
        j = int(np.searchsorted(arc, target, side="right"))
        j = min(max(j, 1), len(points) - 1)
        t = (target - arc[j - 1]) / max(arc[j] - arc[j - 1], 1e-9)
        out[d] = points[j - 1] * (1.0 - t) + points[j] * t
    return out


def trunk_curve(points: np.ndarray, bins: int) -> np.ndarray:
    x01, x99 = np.percentile(points[:, 0], [1.0, 99.0])
    y05, y95 = np.percentile(points[:, 1], [5.0, 95.0])
    z02, z98 = np.percentile(points[:, 2], [2.0, 98.0])
    width = max(y95 - y05, 1e-6)
    height = max(z98 - z02, 1e-6)

    edges = np.linspace(x01, x99, bins + 1)
    curve: list[np.ndarray] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = points[(points[:, 0] >= lo) & (points[:, 0] <= hi)]
        if len(sl) < 40:
            continue
        y_mid = percentile(sl[:, 1], 50.0)
        band = sl[(np.abs(sl[:, 1] - y_mid) <= width * 0.24) & (sl[:, 2] >= z02 + height * 0.36)]
        if len(band) < 15:
            band = sl[sl[:, 2] >= np.percentile(sl[:, 2], 56.0)]
        if len(band) < 10:
            continue
        x = percentile(band[:, 0], 50.0)
        y = (percentile(band[:, 1], 15.0) + percentile(band[:, 1], 85.0)) * 0.5
        z = percentile(band[:, 2], 72.0)
        curve.append(np.array([x, y, z], dtype=np.float64))

    if len(curve) < 4:
        xs = np.linspace(x01, x99, max(4, bins // 2))
        center = np.median(points, axis=0)
        curve = [np.array([x, center[1], center[2]], dtype=np.float64) for x in xs]
    arr = np.vstack(curve)
    arr = arr[np.argsort(arr[:, 0])]
    arr = smooth_polyline(arr, passes=10)
    if len(arr) >= 8:
        xn = (arr[:, 0] - arr[:, 0].mean()) / max(arr[:, 0].ptp(), 1e-9)
        y_fit = np.polyval(np.polyfit(xn, arr[:, 1], deg=min(3, len(arr) - 1)), xn)
        z_fit = np.polyval(np.polyfit(xn, arr[:, 2], deg=min(4, len(arr) - 1)), xn)
        arr[:, 1] = arr[:, 1] * 0.25 + y_fit * 0.75
        arr[:, 2] = arr[:, 2] * 0.55 + z_fit * 0.45
        arr = smooth_polyline(arr, passes=4)
    return arr


def point_at_x(curve: np.ndarray, x: float) -> np.ndarray:
    idx = int(np.argmin(np.abs(curve[:, 0] - x)))
    return curve[idx]


def leg_branches(points: np.ndarray, curve: np.ndarray) -> list[np.ndarray]:
    z02, z98 = np.percentile(points[:, 2], [2.0, 98.0])
    height = max(z98 - z02, 1e-6)
    lower = points[points[:, 2] <= z02 + height * 0.28]
    if len(lower) < 40:
        return []

    x_mid = percentile(points[:, 0], 50.0)
    y_mid = percentile(points[:, 1], 50.0)
    branches: list[np.ndarray] = []
    for front in [False, True]:
        for left in [False, True]:
            mask = (lower[:, 0] >= x_mid) if front else (lower[:, 0] < x_mid)
            mask &= (lower[:, 1] >= y_mid) if left else (lower[:, 1] < y_mid)
            q = lower[mask]
            if len(q) < 12:
                continue
            foot = np.array([
                percentile(q[:, 0], 50.0),
                percentile(q[:, 1], 50.0),
                percentile(q[:, 2], 5.0),
            ])
            root = point_at_x(curve, foot[0]).copy()
            root[1] = foot[1] * 0.60 + root[1] * 0.40
            mid = root * 0.55 + foot * 0.45
            branches.append(np.vstack([root, mid, foot]))
    return branches


def extract_skeleton(points: np.ndarray, bins: int, joints: int) -> tuple[np.ndarray, np.ndarray]:
    curve = trunk_curve(points, bins)
    curve_dense = resample_polyline(curve, max(36, joints * 2))
    branches = leg_branches(points, curve_dense)
    skeleton_parts = [curve_dense]
    skeleton_parts.extend(branches)
    skeleton = np.vstack(skeleton_parts)
    joints22 = resample_polyline(curve_dense, joints)
    return skeleton, joints22


def project(points: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, w: int, h: int, margin: int) -> np.ndarray:
    a, b = axes
    mn = bounds[0, [a, b]]
    mx = bounds[1, [a, b]]
    span = np.maximum(mx - mn, 1e-9)
    scale = min((w - 2 * margin) / span[0], (h - 2 * margin) / span[1])
    ox = (w - span[0] * scale) * 0.5
    oy = (h - span[1] * scale) * 0.5
    xy = (points[:, [a, b]] - mn) * scale
    return np.column_stack([xy[:, 0] + ox, h - (xy[:, 1] + oy)]).astype(np.int32)


def draw_panel(cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, title: str) -> np.ndarray:
    w, h, margin = 620, 420, 34
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for x in range(margin, w - margin + 1, 76):
        cv2.line(img, (x, margin), (x, h - margin), (235, 235, 235), 1)
    for y in range(margin, h - margin + 1, 76):
        cv2.line(img, (margin, y), (w - margin, y), (235, 235, 235), 1)

    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 18000)).astype(np.int64)
    pc = project(cloud[idx], axes, bounds, w, h, margin)
    valid = (pc[:, 0] >= 0) & (pc[:, 0] < w) & (pc[:, 1] >= 0) & (pc[:, 1] < h)
    img[pc[valid, 1], pc[valid, 0]] = (170, 170, 170)

    trunk_count = min(44, len(skeleton))
    ps = project(skeleton[:trunk_count], axes, bounds, w, h, margin)
    for a, b in zip(ps[:-1], ps[1:]):
        cv2.line(img, tuple(a), tuple(b), (30, 30, 220), 2, cv2.LINE_AA)
    if len(skeleton) > trunk_count:
        pb = project(skeleton[trunk_count:], axes, bounds, w, h, margin)
        for i in range(0, len(pb) - 2, 3):
            cv2.line(img, tuple(pb[i]), tuple(pb[i + 1]), (0, 150, 230), 2, cv2.LINE_AA)
            cv2.line(img, tuple(pb[i + 1]), tuple(pb[i + 2]), (0, 150, 230), 2, cv2.LINE_AA)

    pj = project(joints, axes, bounds, w, h, margin)
    for p in pj:
        cv2.circle(img, tuple(p), 4, (255, 80, 20), -1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (w, 34), (250, 250, 250), -1)
    cv2.putText(img, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(img, "gray: cloud   red: curve skeleton   orange: leg branches   blue: 22 trunk samples",
                (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def make_visual(sample_id: str, cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, out: Path) -> None:
    allp = np.vstack([cloud, skeleton, joints])
    bounds = np.vstack([np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.07, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, skeleton, joints, (0, 1), bounds, f"{sample_id} top X-Y"),
        draw_panel(cloud, skeleton, joints, (0, 2), bounds, f"{sample_id} side X-Z"),
        draw_panel(cloud, skeleton, joints, (1, 2), bounds, f"{sample_id} front Y-Z"),
    ]
    gap = np.full((420, 12, 3), 245, dtype=np.uint8)
    canvas = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_pca_aligned"))
    parser.add_argument("--output", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_skeletons_curve_best_20260428"))
    parser.add_argument("--bins", type=int, default=56)
    parser.add_argument("--joints", type=int, default=22)
    parser.add_argument("--visual-limit", type=int, default=9999)
    args = parser.parse_args()

    sample_dirs = sorted(
        [p for p in args.input.iterdir() if p.is_dir() and p.name.isdigit() and (p / f"{p.name}.txt").exists()],
        key=lambda p: int(p.name),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output / "visualizations"
    made_visuals: list[Path] = []
    summary = args.output / "skeleton_summary.csv"
    with summary.open("w", encoding="utf-8") as f:
        f.write("id,status,cloud_points,skeleton_points,error\n")
        for idx, sample_dir in enumerate(sample_dirs, start=1):
            sample_id = sample_dir.name
            try:
                cloud = load_xyz(sample_dir / f"{sample_id}.txt")
                skeleton, joints = extract_skeleton(cloud, args.bins, args.joints)
                np.savetxt(args.output / f"{sample_id}_skeleton.txt", skeleton, fmt="%.8f")
                np.savetxt(args.output / f"{sample_id}_joints22.txt", joints, fmt="%.8f")
                if len(made_visuals) < args.visual_limit:
                    out_png = vis_dir / f"{sample_id}_curve_skeleton_views.png"
                    make_visual(sample_id, cloud, skeleton, joints, out_png)
                    made_visuals.append(out_png)
                f.write(f"{sample_id},ok,{len(cloud)},{len(skeleton)},\n")
                print(f"[{idx}/{len(sample_dirs)}] {sample_id} skeleton={len(skeleton)}")
            except Exception as exc:
                f.write(f'{sample_id},error,0,0,"{exc}"\n')
                print(f"[{idx}/{len(sample_dirs)}] {sample_id} ERROR: {exc}")

    thumbs = []
    for path in made_visuals[:36]:
        img = cv2.imread(str(path))
        if img is not None:
            thumbs.append(cv2.resize(img, (930, 210), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(str(vis_dir / "curve_skeleton_contact_sheet.png"), np.vstack(thumbs))
    print(f"Wrote skeletons: {args.output}")


if __name__ == "__main__":
    main()
