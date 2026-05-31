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


def draw_panel(cloud: np.ndarray, skeleton: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, title: str) -> np.ndarray:
    width, height, margin = 720, 520, 36
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)

    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 22000)).astype(np.int64)
    pc = project(cloud[idx], axes, bounds, width, height, margin)
    valid = (pc[:, 0] >= 0) & (pc[:, 0] < width) & (pc[:, 1] >= 0) & (pc[:, 1] < height)
    img[pc[valid, 1], pc[valid, 0]] = (178, 178, 178)

    ps = project(skeleton, axes, bounds, width, height, margin)
    valid = (ps[:, 0] >= 0) & (ps[:, 0] < width) & (ps[:, 1] >= 0) & (ps[:, 1] < height)
    for x, y in ps[valid]:
        cv2.circle(img, (int(x), int(y)), 2, (20, 20, 230), -1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "gray: full cloud   red: raw density-weighted L1 skeleton points",
                (18, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 55, 55), 1, cv2.LINE_AA)
    return img


def make_visual(sample_id: str, cloud: np.ndarray, skeleton: np.ndarray, out: Path) -> None:
    allp = np.vstack([cloud, skeleton])
    bounds = np.vstack([np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, skeleton, (0, 1), bounds, f"{sample_id} top X-Y"),
        draw_panel(cloud, skeleton, (0, 2), bounds, f"{sample_id} side X-Z"),
        draw_panel(cloud, skeleton, (1, 2), bounds, f"{sample_id} front Y-Z"),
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

    ids = args.ids or sorted([p.stem.replace("_skeleton", "") for p in args.skeleton_root.glob("*_skeleton.txt")], key=lambda x: int(x))
    for sample_id in ids:
        cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
        skeleton_path = args.skeleton_root / f"{sample_id}_skeleton.txt"
        if not cloud_path.exists() or not skeleton_path.exists():
            continue
        make_visual(sample_id, load_xyz(cloud_path), load_xyz(skeleton_path), args.output / f"{sample_id}_raw_l1.png")
        print(args.output / f"{sample_id}_raw_l1.png")


if __name__ == "__main__":
    main()
