from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    return pts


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


def draw_polyline(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)


def draw_panel(cloud: np.ndarray, joints: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, title: str) -> np.ndarray:
    width, height, margin = 720, 520, 36
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)

    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 22000)).astype(np.int64)
    pc = project(cloud[idx], axes, bounds, width, height, margin)
    valid = (pc[:, 0] >= 0) & (pc[:, 0] < width) & (pc[:, 1] >= 0) & (pc[:, 1] < height)
    img[pc[valid, 1], pc[valid, 0]] = (170, 170, 170)

    pj = project(joints, axes, bounds, width, height, margin)
    if len(pj) >= 20:
        draw_polyline(img, pj[:20], (20, 20, 220), 4)
    for start in (20, 23, 26, 29):
        if len(pj) >= start + 3:
            draw_polyline(img, pj[start:start + 3], (0, 150, 220), 3)

    for i, (x, y) in enumerate(pj):
        color = (255, 80, 20) if i < 20 else (0, 165, 255)
        cv2.circle(img, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
        if i < 20:
            cv2.putText(img, str(i + 1), (int(x) + 6, int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 60, 180), 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "gray: full cloud   red: head+trunk joints 1-20   orange: legs",
                (18, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 55, 55), 1, cv2.LINE_AA)
    return img


def make_visual(sample_id: str, cloud: np.ndarray, joints: np.ndarray, out: Path) -> None:
    allp = np.vstack([cloud, joints])
    bounds = np.vstack([np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, joints, (0, 1), bounds, f"{sample_id} top X-Y"),
        draw_panel(cloud, joints, (0, 2), bounds, f"{sample_id} side X-Z"),
        draw_panel(cloud, joints, (1, 2), bounds, f"{sample_id} front Y-Z"),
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
    args = parser.parse_args()

    if args.ids:
        ids = args.ids
    else:
        ids = sorted([p.stem.replace("_joints32", "") for p in args.skeleton_root.glob("*_joints32.txt")], key=lambda x: int(x))

    made: list[Path] = []
    for sample_id in ids:
        cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
        joints_path = args.skeleton_root / f"{sample_id}_joints32.txt"
        if not cloud_path.exists() or not joints_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        joints = load_xyz(joints_path)
        out = args.output / f"{sample_id}_paper_std32.png"
        make_visual(sample_id, cloud, joints, out)
        made.append(out)
        print(out)

    thumbs = []
    for path in made[:36]:
        img = cv2.imread(str(path))
        if img is not None:
            thumbs.append(cv2.resize(img, (900, 216), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(str(args.output / "paper_std32_contact_sheet.png"), np.vstack(thumbs))


if __name__ == "__main__":
    main()
