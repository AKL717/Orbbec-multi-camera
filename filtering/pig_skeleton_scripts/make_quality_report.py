from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    data = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def pca_xy(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    xy = points[:, :2] - center[:2]
    cov = xy.T @ xy / max(len(points), 1)
    vals, vecs = np.linalg.eigh(cov)
    u2 = vecs[:, np.argmax(vals)]
    u2 = u2 / max(np.linalg.norm(u2), 1e-12)
    v2 = np.array([-u2[1], u2[0]])
    u = np.array([u2[0], u2[1], 0.0])
    v = np.array([v2[0], v2[1], 0.0])
    return center, u, v


def to_local(points: np.ndarray, center: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    d = points - center
    return np.column_stack([d @ u, d @ v, points[:, 2]])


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
    # Fallback: legs are usually the lower appended points.
    z_cut = np.percentile(z, 45)
    low_after = np.where((np.arange(len(z)) > 20) & (z < z_cut))[0]
    return int(low_after[0]) if len(low_after) else len(skel)


def angle_degrees(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    c = np.clip(float(a @ b / (na * nb)), -1.0, 1.0)
    return math.degrees(math.acos(c))


def score_skeleton(cloud: np.ndarray, skel: np.ndarray) -> dict[str, float]:
    center, u, v = pca_xy(cloud)
    local_cloud = to_local(cloud, center, u, v)
    local_skel = to_local(skel, center, u, v)
    trunk_n = infer_trunk_count(skel)
    trunk = local_skel[:trunk_n]
    branches = local_skel[trunk_n:]

    if len(trunk) < 5:
        return {
            "trunk_points": float(trunk_n),
            "center_score": 0.0,
            "smooth_score": 0.0,
            "coverage_score": 0.0,
            "branch_score": 0.0,
            "total_score": 0.0,
        }

    # Center score: for each trunk point, use a local longitudinal window and
    # compare the skeleton transverse/depth position to geometric section bounds.
    s_span = max(np.percentile(local_cloud[:, 0], 99) - np.percentile(local_cloud[:, 0], 1), 1e-6)
    z_span = max(np.percentile(local_cloud[:, 2], 97) - np.percentile(local_cloud[:, 2], 3), 1e-6)
    window = max(s_span / max(len(trunk), 1) * 2.0, 0.055)
    errors = []
    for p in trunk:
        mask = np.abs(local_cloud[:, 0] - p[0]) <= window
        sec = local_cloud[mask]
        if len(sec) < 40:
            continue
        t08, t92 = np.percentile(sec[:, 1], [8, 92])
        z08, z94 = np.percentile(sec[:, 2], [8, 94])
        t_mid = (t08 + t92) * 0.5
        z_mid = z08 + (z94 - z08) * 0.46
        t_err = abs(p[1] - t_mid) / max((t92 - t08) * 0.5, 1e-6)
        z_err = abs(p[2] - z_mid) / max((z94 - z08) * 0.5, 1e-6)
        errors.append(0.65 * t_err + 0.35 * z_err)
    center_error = float(np.median(errors)) if errors else 1.0
    center_score = float(np.clip(100.0 * (1.0 - center_error / 0.85), 0.0, 100.0))

    # Smooth score: penalize sharp turns on the trunk.
    angles = []
    for i in range(1, len(trunk) - 1):
        angles.append(angle_degrees(trunk[i] - trunk[i - 1], trunk[i + 1] - trunk[i]))
    mean_angle = float(np.mean(angles)) if angles else 0.0
    p95_angle = float(np.percentile(angles, 95)) if angles else 0.0
    smooth_penalty = mean_angle * 1.7 + max(0.0, p95_angle - 35.0) * 1.2
    smooth_score = float(np.clip(100.0 - smooth_penalty, 0.0, 100.0))

    # Coverage score: trunk endpoint span should cover most of the body span.
    trunk_span = max(float(np.max(trunk[:, 0]) - np.min(trunk[:, 0])), 1e-6)
    body_span = max(float(np.percentile(local_cloud[:, 0], 99) - np.percentile(local_cloud[:, 0], 1)), 1e-6)
    coverage = trunk_span / body_span
    coverage_score = float(np.clip(100.0 - abs(coverage - 0.88) / 0.35 * 100.0, 0.0, 100.0))

    # Branch score: appended branches should mostly point downward, with sane length.
    branch_score = 60.0
    if len(branches) >= 6:
        vertical_scores = []
        for i in range(0, len(branches), 6):
            seg = branches[i : i + 6]
            if len(seg) < 3:
                continue
            length = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
            dz = abs(float(seg[-1, 2] - seg[0, 2]))
            vertical_ratio = dz / max(length, 1e-6)
            sane_length = np.clip(length / max(z_span * 0.55, 1e-6), 0.0, 1.2)
            vertical_scores.append(np.clip(100.0 * vertical_ratio, 0.0, 100.0) * 0.75 + np.clip(100.0 * sane_length, 0.0, 100.0) * 0.25)
        if vertical_scores:
            branch_score = float(np.mean(vertical_scores))
    branch_score = float(np.clip(branch_score, 0.0, 100.0))

    total = 0.40 * center_score + 0.30 * smooth_score + 0.20 * coverage_score + 0.10 * branch_score
    return {
        "trunk_points": float(trunk_n),
        "center_score": center_score,
        "smooth_score": smooth_score,
        "coverage_score": coverage_score,
        "branch_score": branch_score,
        "total_score": float(np.clip(total, 0.0, 100.0)),
    }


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


def draw_panel(
    cloud: np.ndarray,
    skel: np.ndarray,
    trunk_n: int,
    axes: tuple[int, int],
    title: str,
    bounds: np.ndarray,
    score: float,
    width: int = 720,
    height: int = 520,
    margin: int = 36,
) -> np.ndarray:
    img = np.full((height, width, 3), 255, np.uint8)
    for x in range(margin, width - margin + 1, 80):
        cv2.line(img, (x, margin), (x, height - margin), (235, 235, 235), 1)
    for y in range(margin, height - margin + 1, 80):
        cv2.line(img, (margin, y), (width - margin, y), (235, 235, 235), 1)

    idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 20000)).astype(np.int64)
    p_cloud = project(cloud[idx], axes, bounds, width, height, margin)
    valid = (p_cloud[:, 0] >= 0) & (p_cloud[:, 0] < width) & (p_cloud[:, 1] >= 0) & (p_cloud[:, 1] < height)
    img[p_cloud[valid, 1], p_cloud[valid, 0]] = (168, 168, 168)

    p_skel = project(skel, axes, bounds, width, height, margin)
    trunk = p_skel[:trunk_n]
    for a, b in zip(trunk[:-1], trunk[1:]):
        cv2.line(img, tuple(a), tuple(b), (20, 20, 220), 2, cv2.LINE_AA)
    for i in range(trunk_n, len(p_skel), 6):
        seg = p_skel[i : i + 6]
        for a, b in zip(seg[:-1], seg[1:]):
            cv2.line(img, tuple(a), tuple(b), (20, 140, 220), 2, cv2.LINE_AA)

    for x, y in p_skel[:trunk_n]:
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(img, (int(x), int(y)), 3, (20, 20, 220), -1, cv2.LINE_AA)
    for x, y in p_skel[trunk_n:]:
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(img, (int(x), int(y)), 3, (20, 140, 220), -1, cv2.LINE_AA)

    color = (30, 130, 30) if score >= 80 else (40, 130, 210) if score >= 65 else (30, 30, 220)
    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, f"Q={score:.1f}", (width - 112, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2, cv2.LINE_AA)
    cv2.putText(
        img,
        "gray: cloud   red: trunk   orange: legs",
        (18, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    return img


def make_visual(cloud: np.ndarray, skel: np.ndarray, sample_id: str, scores: dict[str, float], out_path: Path) -> None:
    trunk_n = int(scores["trunk_points"])
    allp = np.vstack([cloud, skel])
    bounds = np.vstack([allp.min(axis=0), allp.max(axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.05, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, skel, trunk_n, (0, 1), f"{sample_id} - top view (X-Y)", bounds, scores["total_score"]),
        draw_panel(cloud, skel, trunk_n, (0, 2), f"{sample_id} - side view (X-Z)", bounds, scores["total_score"]),
        draw_panel(cloud, skel, trunk_n, (1, 2), f"{sample_id} - front view (Y-Z)", bounds, scores["total_score"]),
    ]
    gap = np.full((520, 12, 3), 245, np.uint8)
    canvas = np.hstack([panels[0], gap, panels[1], gap, panels[2]])

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 78), (255, 255, 255), -1)
    cv2.putText(
        canvas,
        (
            f"{sample_id}  Q={scores['total_score']:.1f}  "
            f"center={scores['center_score']:.1f}  smooth={scores['smooth_score']:.1f}  "
            f"coverage={scores['coverage_score']:.1f}  branch={scores['branch_score']:.1f}"
        ),
        (18, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    parser.add_argument("--skeleton-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_skeletons_curve"))
    parser.add_argument("--output", type=Path, default=Path(r"E:/Orbbec/pig_skeleton_cpp/quality_report_curve"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample_dir in sorted([p for p in args.cloud_root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name)):
        sample_id = sample_dir.name
        cloud_path = sample_dir / f"{sample_id}.txt"
        skel_path = args.skeleton_root / f"{sample_id}_skeleton.txt"
        if not cloud_path.exists() or not skel_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        skel = load_xyz(skel_path)
        scores = score_skeleton(cloud, skel)
        out_img = image_dir / f"{sample_id}_skeleton_quality.png"
        make_visual(cloud, skel, sample_id, scores, out_img)
        rows.append(
            {
                "id": sample_id,
                "image": str(out_img),
                **{k: f"{v:.3f}" for k, v in scores.items()},
            }
        )
        print(f"{sample_id}: Q={scores['total_score']:.1f}")

    rows.sort(key=lambda r: float(r["total_score"]))
    csv_path = args.output / "skeleton_quality_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["id", "image", "trunk_points", "center_score", "smooth_score", "coverage_score", "branch_score", "total_score"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Contact sheet of the lowest scoring samples.
    worst = rows[:24]
    thumbs = []
    for row in worst:
        img = cv2.imread(row["image"])
        if img is None:
            continue
        thumb = cv2.resize(img, (720, 173), interpolation=cv2.INTER_AREA)
        thumbs.append(thumb)
    if thumbs:
        sheet = np.vstack(thumbs)
        cv2.imwrite(str(args.output / "lowest_score_contact_sheet.png"), sheet)

    print(f"Wrote {len(rows)} rows to {csv_path}")
    print(f"Images: {image_dir}")


if __name__ == "__main__":
    main()
