from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    data = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def project(points: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, width: int, height: int, margin: int) -> np.ndarray:
    a, b = axes
    mins = bounds[0, [a, b]]
    maxs = bounds[1, [a, b]]
    span = np.maximum(maxs - mins, 1e-9)
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    ox = (width - span[0] * scale) / 2
    oy = (height - span[1] * scale) / 2
    xy = (points[:, [a, b]] - mins) * scale
    return np.column_stack([xy[:, 0] + ox, height - (xy[:, 1] + oy)]).astype(np.int32)


def draw_panel(cloud: np.ndarray, trunk: np.ndarray, axes: tuple[int, int], title: str, bounds: np.ndarray) -> np.ndarray:
    width, height, margin = 720, 520, 36
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)
    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 20000)).astype(np.int64)
    pc = project(cloud[idx], axes, bounds, width, height, margin)
    valid = (pc[:, 0] >= 0) & (pc[:, 0] < width) & (pc[:, 1] >= 0) & (pc[:, 1] < height)
    img[pc[valid, 1], pc[valid, 0]] = (168, 168, 168)
    ps = project(trunk, axes, bounds, width, height, margin)
    for a, b in zip(ps[:-1], ps[1:]):
        cv2.line(img, tuple(a), tuple(b), (20, 20, 220), 2, cv2.LINE_AA)
    for x, y in ps:
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(img, (int(x), int(y)), 3, (20, 20, 220), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (width, 36), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    ap.add_argument("--skeleton-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    made = []
    for sid in args.ids:
        cloud = load_xyz(args.cloud_root / sid / f"{sid}.txt")
        trunk = load_xyz(args.skeleton_root / f"{sid}_skeleton.txt")
        allp = np.vstack([cloud, trunk])
        bounds = np.vstack([allp.min(0), allp.max(0)])
        pad = np.maximum((bounds[1] - bounds[0]) * 0.05, 1e-6)
        bounds[0] -= pad
        bounds[1] += pad
        panels = [
            draw_panel(cloud, trunk, (0, 1), f"{sid} top view", bounds),
            draw_panel(cloud, trunk, (0, 2), f"{sid} side view", bounds),
            draw_panel(cloud, trunk, (1, 2), f"{sid} front view", bounds),
        ]
        gap = np.full((520, 12, 3), 245, np.uint8)
        canvas = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
        out = args.output / f"{sid}_trunk_only.png"
        cv2.imwrite(str(out), canvas)
        made.append(out)
    thumbs = [cv2.resize(cv2.imread(str(p)), (900, 216), interpolation=cv2.INTER_AREA) for p in made]
    cv2.imwrite(str(args.output / "trunk_contact_sheet.png"), np.vstack(thumbs))
    print(args.output / "trunk_contact_sheet.png")


if __name__ == "__main__":
    main()
