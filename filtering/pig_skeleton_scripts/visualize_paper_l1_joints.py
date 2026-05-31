from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    return pts


def append_head_extension(cloud: np.ndarray, joints: np.ndarray) -> np.ndarray:
    pts = joints[:10].copy()
    if len(pts) < 10 or len(cloud) < 100:
        return pts

    step = float(np.median(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))
    if step < 1e-6:
        return pts
    head_to_left = pts[0, 0] < pts[5, 0]
    head_x = float(np.percentile(cloud[:, 0], 1.0 if head_to_left else 99.0))
    neck_x = float(pts[5, 0])
    if abs(neck_x - head_x) <= step:
        return pts

    y_center = float(np.median(pts[:6, 1]))
    body_width = float(np.percentile(cloud[:, 1], 95.0) - np.percentile(cloud[:, 1], 5.0))
    y_band = max(0.055, min(0.18, body_width * 0.28))

    head_points: list[np.ndarray] = []
    bins = 8
    for i in range(bins):
        x0 = head_x + (neck_x - head_x) * i / bins
        x1 = head_x + (neck_x - head_x) * (i + 1) / bins
        lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
        mask = (cloud[:, 0] >= lo) & (cloud[:, 0] < hi) & (np.abs(cloud[:, 1] - y_center) <= y_band)
        cand = cloud[mask]
        if len(cand) < 25:
            continue

        z08 = float(np.percentile(cand[:, 2], 8.0))
        z82 = float(np.percentile(cand[:, 2], 82.0))
        t = i / max(bins - 1, 1)
        z_ratio = 0.34 + 0.12 * t
        z_center = z08 + (z82 - z08) * z_ratio
        head_points.append(np.array([
            float(np.median(cand[:, 0])),
            float(np.median(cand[:, 1])),
            z_center,
        ], dtype=np.float64))
    if not head_points:
        return pts
    head_arr = np.asarray(head_points, dtype=np.float64)
    bridge_target = pts[5]
    start = head_arr[-1]
    bridge = np.asarray([(1.0 - t) * start + t * bridge_target for t in (0.35, 0.70)], dtype=np.float64)
    return np.vstack([head_arr, bridge, pts[5:]])


def project(points: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, width: int, height: int, margin: int) -> np.ndarray:
    a, b = axes
    mn = bounds[0, [a, b]]
    mx = bounds[1, [a, b]]
    span = np.maximum(mx - mn, 1e-9)
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    ox = (width - span[0] * scale) * 0.5
    oy = (height - span[1] * scale) * 0.5
    xy = (points[:, [a, b]] - mn) * scale
    return np.column_stack([xy[:, 0] + ox, height - (xy[:, 1] + oy)]).astype(np.int32)


def draw_polyline(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)


def draw_score_box(img: np.ndarray, score: dict[str, str] | None, trunk_only: bool) -> None:
    if not score or not trunk_only:
        return
    worst = int(float(score.get("worst_segment", 0)))
    lines = [
        f"pose {float(score['pose_score']):.1f}",
        f"straight dev {float(score.get('mean_straight_dev', 0)):.1f} deg",
        f"Z-perp dev {float(score.get('mean_z_perp_dev', 0)):.1f} deg",
        f"worst seg {worst}-{worst + 1}: {float(score.get('worst_segment_score', 0)):.1f}",
    ]
    x0, y0 = 18, 48
    w, h = 250, 96
    cv2.rectangle(img, (x0 - 8, y0 - 22), (x0 + w, y0 + h), (255, 255, 255), -1)
    cv2.rectangle(img, (x0 - 8, y0 - 22), (x0 + w, y0 + h), (218, 218, 218), 1)
    for i, line in enumerate(lines):
        color = (20, 20, 20) if i == 0 else (65, 65, 65)
        cv2.putText(img, line, (x0, y0 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


def draw_panel(cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, title: str, trunk_only: bool = False, score: dict[str, str] | None = None) -> np.ndarray:
    width, height, margin = 720, 520, 36
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)

    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 18000)).astype(np.int64)
    pc = project(cloud[idx], axes, bounds, width, height, margin)
    valid = (pc[:, 0] >= 0) & (pc[:, 0] < width) & (pc[:, 1] >= 0) & (pc[:, 1] < height)
    img[pc[valid, 1], pc[valid, 0]] = (175, 175, 175)

    if len(skeleton):
        sk_idx = np.linspace(0, len(skeleton) - 1, min(len(skeleton), 900)).astype(np.int64)
        ps = project(skeleton[sk_idx], axes, bounds, width, height, margin)
        valid = (ps[:, 0] >= 0) & (ps[:, 0] < width) & (ps[:, 1] >= 0) & (ps[:, 1] < height)
        img[ps[valid, 1], ps[valid, 0]] = (210, 210, 210)

    pj = project(joints, axes, bounds, width, height, margin)
    trunk_count = len(pj) if trunk_only else len(pj)
    if trunk_count >= 2:
        draw_polyline(img, pj[:trunk_count], (20, 20, 220), 3)
    if not trunk_only:
        for start in (10, 13, 16, 19):
            if len(pj) >= start + 3:
                draw_polyline(img, pj[start:start + 3], (20, 150, 220), 3)

    for i, (x, y) in enumerate(pj[:trunk_count]):
        cv2.circle(img, (int(x), int(y)), 5, (255, 80, 20), -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (int(x) + 6, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 60, 180), 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    draw_score_box(img, score, trunk_only)
    legend = f"gray: cloud   red: body/head joints 1-{trunk_count}" if trunk_only else \
        "gray: cloud   light gray: L1 skeleton points   red: body/head joints   orange: leg joints"
    cv2.putText(img, legend,
                (18, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 55, 55), 1, cv2.LINE_AA)
    return img


def make_visual(sample_id: str, cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, out: Path, trunk_only: bool = False, score: dict[str, str] | None = None, head_extend: bool = False) -> None:
    if trunk_only:
        joints = append_head_extension(cloud, joints) if head_extend else joints[:10]
        skeleton = joints
    allp = np.vstack([cloud, skeleton, joints])
    bounds = np.vstack([np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, skeleton, joints, (0, 1), bounds, f"{sample_id} top X-Y", trunk_only, score),
        draw_panel(cloud, skeleton, joints, (0, 2), bounds, f"{sample_id} side X-Z", trunk_only, score),
        draw_panel(cloud, skeleton, joints, (1, 2), bounds, f"{sample_id} front Y-Z", trunk_only, score),
    ]
    gap = np.full((520, 12, 3), 245, np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack([panels[0], gap, panels[1], gap, panels[2]]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_pca_aligned"))
    parser.add_argument("--skeleton-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--trunk-only", action="store_true")
    parser.add_argument("--score-csv", type=Path)
    parser.add_argument("--head-extend", action="store_true")
    args = parser.parse_args()

    scores: dict[str, dict[str, str]] = {}
    if args.score_csv and args.score_csv.exists():
        with args.score_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                scores[row["id"]] = row

    if args.ids:
        ids = args.ids
    else:
        ids = sorted([p.stem.replace("_joints22", "") for p in args.skeleton_root.glob("*_joints22.txt")], key=lambda x: int(x))
    made = []
    for sample_id in ids:
        cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
        skel_path = args.skeleton_root / f"{sample_id}_skeleton.txt"
        joints_path = args.skeleton_root / f"{sample_id}_joints22.txt"
        if not cloud_path.exists() or not skel_path.exists() or not joints_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        skeleton = load_xyz(skel_path)
        joints = load_xyz(joints_path)
        suffix = "paper_l1_trunk10" if args.trunk_only else "paper_l1_joints"
        out = args.output / f"{sample_id}_{suffix}.png"
        make_visual(sample_id, cloud, skeleton, joints, out, args.trunk_only, scores.get(sample_id), args.head_extend)
        made.append(out)
        print(out)

    thumbs = []
    for path in made[:36]:
        img = cv2.imread(str(path))
        if img is not None:
            thumbs.append(cv2.resize(img, (900, 216), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(str(args.output / "paper_l1_contact_sheet.png"), np.vstack(thumbs))


if __name__ == "__main__":
    main()
