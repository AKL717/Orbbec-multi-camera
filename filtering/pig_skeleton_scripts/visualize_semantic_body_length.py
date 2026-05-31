from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    data = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def load_keypoints(path: Path) -> tuple[list[str], np.ndarray]:
    labels: list[str] = []
    pts: list[list[float]] = []
    with path.open("r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            labels.append(parts[0])
            pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return labels, np.asarray(pts, dtype=np.float64)


def project(points: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, width: int, height: int, margin: int) -> np.ndarray:
    a, b = axes
    mins = bounds[0, [a, b]]
    maxs = bounds[1, [a, b]]
    span = np.maximum(maxs - mins, 1e-9)
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    ox = (width - span[0] * scale) / 2.0
    oy = (height - span[1] * scale) / 2.0
    xy = (points[:, [a, b]] - mins) * scale
    return np.column_stack([xy[:, 0] + ox, height - (xy[:, 1] + oy)]).astype(np.int32)


def draw_panel(
    cloud: np.ndarray,
    curve: np.ndarray,
    keys: np.ndarray,
    labels: list[str],
    skeleton: np.ndarray | None,
    axes: tuple[int, int],
    title: str,
    bounds: np.ndarray,
    width: int = 720,
    height: int = 520,
    margin: int = 36,
) -> np.ndarray:
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)

    if len(cloud):
        idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 22000)).astype(np.int64)
        pc = project(cloud[idx], axes, bounds, width, height, margin)
        valid = (pc[:, 0] >= 0) & (pc[:, 0] < width) & (pc[:, 1] >= 0) & (pc[:, 1] < height)
        img[pc[valid, 1], pc[valid, 0]] = (165, 165, 165)

    if skeleton is not None and len(skeleton) >= 2:
        ps = project(skeleton[: min(len(skeleton), 36)], axes, bounds, width, height, margin)
        for a, b in zip(ps[:-1], ps[1:]):
            cv2.line(img, tuple(a), tuple(b), (40, 150, 70), 2, cv2.LINE_AA)

    if len(curve) >= 2:
        pcv = project(curve, axes, bounds, width, height, margin)
        for a, b in zip(pcv[:-1], pcv[1:]):
            cv2.line(img, tuple(a), tuple(b), (20, 20, 220), 3, cv2.LINE_AA)

    if len(keys):
        pk = project(keys, axes, bounds, width, height, margin)
        for (x, y), label in zip(pk, labels):
            if 0 <= x < width and 0 <= y < height:
                cv2.circle(img, (int(x), int(y)), 5, (220, 80, 30), -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, label, (int(x) + 7, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 45, 20), 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    legend = "gray: cloud   red: body-length curve   blue: B1-B8"
    if skeleton is not None and len(skeleton) >= 2:
        legend = "gray: cloud   green: skeleton axis   red: body-length curve   blue: B1-B8"
    cv2.putText(
        img,
        legend,
        (18, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (55, 55, 55),
        1,
        cv2.LINE_AA,
    )
    return img


def make_visual(sample_id: str, cloud: np.ndarray, curve: np.ndarray, labels: list[str], keys: np.ndarray, skeleton: np.ndarray | None, length: str, out_path: Path) -> None:
    stacks = [cloud, curve, keys]
    if skeleton is not None and len(skeleton):
        stacks.append(skeleton[: min(len(skeleton), 36)])
    allp = np.vstack([p for p in stacks if len(p)])
    bounds = np.vstack([allp.min(axis=0), allp.max(axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad

    panels = [
        draw_panel(cloud, curve, keys, labels, skeleton, (0, 1), f"{sample_id} top X-Y  L={length}m", bounds),
        draw_panel(cloud, curve, keys, labels, skeleton, (0, 2), f"{sample_id} side X-Z  L={length}m", bounds),
        draw_panel(cloud, curve, keys, labels, skeleton, (1, 2), f"{sample_id} front Y-Z  L={length}m", bounds),
    ]
    gap = np.full((520, 12, 3), 245, np.uint8)
    canvas = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_semantic_pca_aligned"))
    parser.add_argument("--measure-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_semantic_body_measure_partpca_skeleton_corrected"))
    parser.add_argument("--skeleton-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_semantic_pca_skeletons_curve"))
    parser.add_argument("--output", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_semantic_body_measure_partpca_skeleton_corrected/visualizations_png"))
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--contact-count", type=int, default=36)
    parser.add_argument("--hide-skeleton", action="store_true")
    args = parser.parse_args()

    summary_path = args.measure_root / "semantic_body_length_measurements.csv"
    lengths: dict[str, str] = {}
    with summary_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "ok":
                lengths[row["id"]] = f"{float(row['semantic_body_length_m']):.4f}"

    if args.ids:
        ids = args.ids
    else:
        ids = sorted(lengths.keys(), key=lambda x: int(x))

    args.output.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    for sample_id in ids:
        cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
        curve_path = args.measure_root / sample_id / f"{sample_id}_semantic_body_length_curve.txt"
        key_path = args.measure_root / sample_id / f"{sample_id}_semantic_B1_B8.txt"
        skel_path = args.skeleton_root / f"{sample_id}_skeleton.txt"
        if not cloud_path.exists() or not curve_path.exists() or not key_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        curve = load_xyz(curve_path)
        labels, keys = load_keypoints(key_path)
        skeleton = None if args.hide_skeleton else (load_xyz(skel_path) if skel_path.exists() else None)
        out = args.output / f"{sample_id}_body_length_curve.png"
        make_visual(sample_id, cloud, curve, labels, keys, skeleton, lengths.get(sample_id, ""), out)
        made.append(out)
        print(out)

    thumbs = []
    for path in made[: max(args.contact_count, 0)]:
        img = cv2.imread(str(path))
        if img is None:
            continue
        thumbs.append(cv2.resize(img, (900, 216), interpolation=cv2.INTER_AREA))
    if thumbs:
        sheet = np.vstack(thumbs)
        cv2.imwrite(str(args.output / "body_length_curve_contact_sheet.png"), sheet)
        print(args.output / "body_length_curve_contact_sheet.png")


if __name__ == "__main__":
    main()
