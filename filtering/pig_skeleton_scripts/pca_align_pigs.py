from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def load_txt_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    data = np.loadtxt(str(path), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    xyz = data[:, :3]
    extra = data[:, 3:] if data.shape[1] > 3 else None
    return xyz, extra


def save_txt_cloud(path: Path, xyz: np.ndarray, extra: np.ndarray | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if extra is not None and len(extra) == len(xyz):
        data = np.hstack([xyz, extra])
        fmt = ["%.8f", "%.8f", "%.8f"] + ["%.0f"] * extra.shape[1]
        np.savetxt(str(path), data, fmt=fmt)
    else:
        np.savetxt(str(path), xyz, fmt="%.8f")


def robust_xy_pca(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Trim extreme points so ears/tail do not dominate the body-axis PCA.
    lo = np.percentile(xyz, 2, axis=0)
    hi = np.percentile(xyz, 98, axis=0)
    mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    pts = xyz[mask] if mask.sum() > 100 else xyz
    center = np.median(pts, axis=0)
    xy = pts[:, :2] - center[:2]
    cov = xy.T @ xy / max(len(xy), 1)
    vals, vecs = np.linalg.eigh(cov)
    u2 = vecs[:, np.argmax(vals)]
    u2 = u2 / max(np.linalg.norm(u2), 1e-12)
    v2 = np.array([-u2[1], u2[0]])
    u = np.array([u2[0], u2[1], 0.0])
    v = np.array([v2[0], v2[1], 0.0])
    return center, u, v


def endpoint_features(local: np.ndarray, high: bool) -> dict[str, float]:
    s = local[:, 0]
    q = 85 if high else 15
    mask = s >= np.percentile(s, q) if high else s <= np.percentile(s, q)
    sec = local[mask]
    if len(sec) == 0:
        sec = local
    z05, z50, z95, z98 = np.percentile(sec[:, 2], [5, 50, 95, 98])
    y05, y95 = np.percentile(sec[:, 1], [5, 95])
    # Ears/head normally create higher and richer vertical structure than tail/rump.
    # Width is a weak negative cue: head end is often narrower than rump.
    width = y95 - y05
    z_range = z95 - z05
    score = 1.6 * z98 + 1.2 * z_range - 0.15 * width + 0.25 * z50
    return {
        "score": float(score),
        "z98": float(z98),
        "z_range": float(z_range),
        "width": float(width),
        "count": float(len(sec)),
    }


def align_cloud(xyz: np.ndarray) -> tuple[np.ndarray, dict[str, float | str]]:
    center, u, v = robust_xy_pca(xyz)
    d = xyz - center
    z_floor = float(np.percentile(xyz[:, 2], 1))
    local = np.column_stack([d @ u, d @ v, xyz[:, 2] - z_floor])

    low = endpoint_features(local, high=False)
    high = endpoint_features(local, high=True)
    head_is_high = high["score"] >= low["score"]
    flipped = False
    if not head_is_high:
        # Rotate 180 degrees around Z. This keeps a right-handed local frame and
        # makes the estimated head side point toward +X.
        local[:, 0] *= -1.0
        local[:, 1] *= -1.0
        flipped = True

    # Recenter X/Y around the body midpoint and keep Z as height above bottom.
    local[:, 0] -= np.median(local[:, 0])
    local[:, 1] -= np.median(local[:, 1])

    report = {
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "center_z": float(center[2]),
        "axis_x": float(u[0]),
        "axis_y": float(u[1]),
        "z_floor": z_floor,
        "low_score": low["score"],
        "high_score": high["score"],
        "low_z98": low["z98"],
        "high_z98": high["z98"],
        "low_z_range": low["z_range"],
        "high_z_range": high["z_range"],
        "low_width": low["width"],
        "high_width": high["width"],
        "head_side_before_flip": "high_x" if head_is_high else "low_x",
        "flipped": "1" if flipped else "0",
    }
    return local, report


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


def draw_alignment(aligned: np.ndarray, sid: str, out_path: Path) -> None:
    w, h, m = 720, 520, 36
    bounds = np.vstack([aligned.min(0), aligned.max(0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad

    panels = []
    specs = [((0, 1), "top X-Y"), ((0, 2), "side X-Z"), ((1, 2), "front Y-Z")]
    for axes, title in specs:
        img = np.full((h, w, 3), 255, np.uint8)
        for x in range(m, w - m + 1, 80):
            cv2.line(img, (x, m), (x, h - m), (235, 235, 235), 1)
        for y in range(m, h - m + 1, 80):
            cv2.line(img, (m, y), (w - m, y), (235, 235, 235), 1)
        idx = np.linspace(0, len(aligned) - 1, min(len(aligned), 22000)).astype(np.int64)
        pts = project(aligned[idx], axes, bounds, w, h, m)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        img[pts[valid, 1], pts[valid, 0]] = (150, 150, 150)
        cv2.rectangle(img, (0, 0), (w, 38), (250, 250, 250), -1)
        cv2.putText(img, f"{sid} {title}", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
        if axes == (0, 1):
            p0 = project(np.array([[bounds[0, 0], 0, 0], [bounds[1, 0], 0, 0]]), axes, bounds, w, h, m)
            cv2.arrowedLine(img, tuple(p0[0]), tuple(p0[1]), (30, 30, 220), 2, cv2.LINE_AA, tipLength=0.04)
            cv2.putText(img, "+X head", (w - 130, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 220), 2, cv2.LINE_AA)
        if axes == (0, 2):
            p0 = project(np.array([[0, 0, bounds[0, 2]], [0, 0, bounds[1, 2]]]), axes, bounds, w, h, m)
            cv2.arrowedLine(img, tuple(p0[0]), tuple(p0[1]), (30, 130, 30), 2, cv2.LINE_AA, tipLength=0.04)
            cv2.putText(img, "+Z back/up", (w - 150, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 130, 30), 2, cv2.LINE_AA)
        panels.append(img)
    gap = np.full((h, 12, 3), 245, np.uint8)
    canvas = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    parser.add_argument("--output", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_pca_aligned"))
    parser.add_argument("--report-dir", type=Path, default=Path(r"E:/Orbbec/pig_skeleton_cpp/pca_alignment_report"))
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()

    ids = args.ids
    if ids is None:
        ids = sorted([p.name for p in args.input.iterdir() if p.is_dir() and p.name.isdigit()], key=int)

    rows = []
    vis_dir = args.report_dir / "images"
    for sid in ids:
        in_path = args.input / sid / f"{sid}.txt"
        if not in_path.exists():
            continue
        xyz, extra = load_txt_cloud(in_path)
        aligned, report = align_cloud(xyz)
        out_path = args.output / sid / f"{sid}.txt"
        save_txt_cloud(out_path, aligned, extra)
        draw_alignment(aligned, sid, vis_dir / f"{sid}_pca_aligned.png")
        rows.append({"id": sid, "output": str(out_path), **report})
        print(f"{sid}: flipped={report['flipped']} head={report['head_side_before_flip']} low={report['low_score']:.3f} high={report['high_score']:.3f}")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_dir / "alignment_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else ["id"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    sample_rows = rows[: min(24, len(rows))]
    thumbs = []
    for row in sample_rows:
        img = cv2.imread(str(vis_dir / f"{row['id']}_pca_aligned.png"))
        if img is not None:
            thumbs.append(cv2.resize(img, (900, 216), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(str(args.report_dir / "alignment_contact_sheet.png"), np.vstack(thumbs))

    print(f"Wrote aligned clouds: {args.output}")
    print(f"Wrote report: {csv_path}")


if __name__ == "__main__":
    main()
