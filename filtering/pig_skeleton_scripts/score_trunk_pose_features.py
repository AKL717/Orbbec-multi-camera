from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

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

    # The current 1-10 chain is ordered from head side to rear side. Rebuild the
    # head/neck section directly in the aligned X-Z side view. This keeps the
    # head curve monotonic in X and avoids loops from local projection sorting.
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


def angle_to_plane(v: np.ndarray, normal: np.ndarray) -> float:
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return 0.0
    s = abs(float(np.dot(v, normal))) / nv
    return math.degrees(math.asin(max(0.0, min(1.0, s))))


def trunk_features(joints: np.ndarray) -> dict[str, float]:
    pts = joints
    vecs = pts[1:] - pts[:-1]
    norms = np.linalg.norm(vecs, axis=1)
    valid = norms > 1e-12
    vecs = vecs[valid]
    norms = norms[valid]
    if len(vecs) == 0:
        return {
            "point_count": float(len(pts)),
            "E_theta_xoz": 0.0,
            "E_alpha_xoy": 0.0,
            "E_beta_yoz": 0.0,
            "top_bend_deg": 0.0,
            "side_bend_deg": 0.0,
            "head_drop_deg": 0.0,
            "arc_chord_ratio": 1.0,
        }

    # Paper-style weighted angle sums. Plane normals:
    # XOZ -> Y axis, XOY -> Z axis, YOZ -> X axis.
    weights = norms / max(float(np.sum(norms)), 1e-12)
    theta = np.array([angle_to_plane(v, np.array([0.0, 1.0, 0.0])) for v in vecs])
    alpha = np.array([angle_to_plane(v, np.array([0.0, 0.0, 1.0])) for v in vecs])
    beta = np.array([angle_to_plane(v, np.array([1.0, 0.0, 0.0])) for v in vecs])

    def bend_in_projection(cols: tuple[int, int]) -> float:
        p = pts[:, cols]
        steps = p[1:] - p[:-1]
        n = np.linalg.norm(steps, axis=1)
        ok = n > 1e-12
        steps = steps[ok]
        n = n[ok]
        if len(steps) < 2:
            return 0.0
        dirs = steps / n[:, None]
        dots = np.sum(dirs[1:] * dirs[:-1], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        return float(np.sum(np.degrees(np.arccos(dots))))

    main = pts[-1] - pts[0]
    arc = float(np.sum(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))
    chord = float(np.linalg.norm(main))
    head_vec = pts[-1] - pts[-3]
    head_drop = abs(math.degrees(math.atan2(float(head_vec[2]), max(abs(float(head_vec[0])), 1e-9))))

    out = {
        "point_count": float(len(pts)),
        "E_theta_xoz": float(np.sum(weights * theta)),
        "E_alpha_xoy": float(np.sum(weights * alpha)),
        "E_beta_yoz": float(np.sum(weights * beta)),
        "top_bend_deg": bend_in_projection((0, 1)),
        "side_bend_deg": bend_in_projection((0, 2)),
        "head_drop_deg": head_drop,
        "arc_chord_ratio": arc / max(chord, 1e-12),
    }
    chord_xy = np.array([pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]], dtype=np.float64)
    chord_xy_n = float(np.linalg.norm(chord_xy))
    if chord_xy_n < 1e-12:
        chord_xy = np.array([1.0, 0.0], dtype=np.float64)
    else:
        chord_xy /= chord_xy_n

    seg_scores: list[float] = []
    seg_straight_devs: list[float] = []
    seg_zdevs: list[float] = []
    for i, v in enumerate(pts[1:] - pts[:-1], start=1):
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            straight_dev = z_perp_dev = 90.0
        else:
            uz = float(v[2] / n)
            vxy = np.array([v[0], v[1]], dtype=np.float64)
            vxy_n = float(np.linalg.norm(vxy))
            if vxy_n < 1e-12:
                straight_dev = 90.0
            else:
                vxy /= vxy_n
                # Overall straightness: each segment should align with the whole
                # trunk/head chord in top view, regardless of whether that chord is X.
                straight_dev = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(vxy, chord_xy)))))))
            # Perpendicular to Z means the segment is horizontal, with little vertical component.
            z_perp_dev = math.degrees(math.asin(max(0.0, min(1.0, abs(uz)))))
        seg_score = 100.0 * math.exp(-(
            (straight_dev / 16.0) ** 2 +
            (z_perp_dev / 10.0) ** 2
        ) / 2.0)
        seg_scores.append(seg_score)
        seg_straight_devs.append(straight_dev)
        seg_zdevs.append(z_perp_dev)
        out[f"seg{i}_score"] = seg_score
        out[f"seg{i}_straight_dev"] = straight_dev
        out[f"seg{i}_z_perp_dev"] = z_perp_dev

    worst = int(np.argmin(np.array(seg_scores))) + 1 if seg_scores else 0
    out["segment_score"] = float(np.mean(seg_scores)) if seg_scores else 0.0
    out["worst_segment"] = float(worst)
    out["worst_segment_score"] = float(seg_scores[worst - 1]) if worst else 0.0
    out["mean_straight_dev"] = float(np.mean(seg_straight_devs)) if seg_straight_devs else 0.0
    out["mean_z_perp_dev"] = float(np.mean(seg_zdevs)) if seg_zdevs else 0.0
    return out


def robust_center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0) * 1.4826
    scale = np.maximum(mad, np.std(values, axis=0) * 0.25)
    scale = np.maximum(scale, 1e-6)
    return center, scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skeleton-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud-root", type=Path)
    parser.add_argument("--head-extend", action="store_true")
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()

    if args.ids:
        ids = args.ids
    else:
        ids = sorted([p.stem.replace("_joints22", "") for p in args.skeleton_root.glob("*_joints22.txt")],
                     key=lambda x: int(x))

    rows: list[dict[str, float | str]] = []
    for sample_id in ids:
        path = args.skeleton_root / f"{sample_id}_joints22.txt"
        if not path.exists():
            continue
        joints = load_xyz(path)
        if len(joints) < 10:
            continue
        pts = joints[:10]
        if args.head_extend:
            if not args.cloud_root:
                raise SystemExit("--head-extend requires --cloud-root")
            cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
            if cloud_path.exists():
                pts = append_head_extension(load_xyz(cloud_path), joints)
        feats = trunk_features(pts)
        rows.append({"id": sample_id, **feats})

    feature_names = [
        "E_theta_xoz",
        "E_alpha_xoy",
        "E_beta_yoz",
        "top_bend_deg",
        "side_bend_deg",
        "head_drop_deg",
        "arc_chord_ratio",
    ]
    mat = np.array([[float(r[n]) for n in feature_names] for r in rows], dtype=np.float64)
    center, scale = robust_center_scale(mat)
    z = (mat - center) / scale
    dist = np.sqrt(np.mean(z * z, axis=1))
    feature_score = 100.0 * np.exp(-0.22 * dist * dist)

    # Scores for the current inspection goal:
    # top_score = whole-chain straightness in top view, side_score = near-horizontal
    # trunk/head line, i.e. approximately perpendicular to Z.
    arc_ratio = mat[:, feature_names.index("arc_chord_ratio")]
    mean_straight_dev = np.array([float(r["mean_straight_dev"]) for r in rows], dtype=np.float64)
    mean_z_perp_dev = np.array([float(r["mean_z_perp_dev"]) for r in rows], dtype=np.float64)
    top_score = 100.0 * np.exp(-((np.maximum(mean_straight_dev - 3.0, 0.0) / 12.0) ** 2))
    side_score = 100.0 * np.exp(-((np.maximum(mean_z_perp_dev - 4.0, 0.0) / 10.0) ** 2))
    length_score = 100.0 * np.exp(-((np.maximum(arc_ratio - 1.01, 0.0) / 0.08) ** 2))
    segment_score = np.array([float(r["segment_score"]) for r in rows], dtype=np.float64)
    worst_segment_score = np.array([float(r["worst_segment_score"]) for r in rows], dtype=np.float64)
    score = 0.45 * segment_score + 0.20 * top_score + 0.20 * side_score + 0.15 * worst_segment_score

    for i, r in enumerate(rows):
        r["pose_score"] = round(float(score[i]), 2)
        r["top_score"] = round(float(top_score[i]), 2)
        r["side_score"] = round(float(side_score[i]), 2)
        r["feature_score"] = round(float(feature_score[i]), 2)
        r["length_score"] = round(float(length_score[i]), 2)
        r["segment_score"] = round(float(segment_score[i]), 2)
        r["feature_distance"] = round(float(dist[i]), 4)
        seg_n = int(float(r.get("point_count", 10))) - 1
        for n in [*feature_names, "point_count", "worst_segment", "worst_segment_score", "mean_straight_dev",
                  "mean_z_perp_dev", *[f"seg{k}_score" for k in range(1, seg_n + 1)],
                  *[f"seg{k}_straight_dev" for k in range(1, seg_n + 1)],
                  *[f"seg{k}_z_perp_dev" for k in range(1, seg_n + 1)]]:
            r[n] = round(float(r[n]), 6)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    max_segments = max((int(float(r.get("point_count", 10))) - 1 for r in rows), default=9)
    fields = ["id", "pose_score", "segment_score", "top_score", "side_score", "feature_score", "length_score",
              "feature_distance", "point_count", "worst_segment", "worst_segment_score", "mean_straight_dev",
              "mean_z_perp_dev", *feature_names,
              *[f"seg{k}_score" for k in range(1, max_segments + 1)],
              *[f"seg{k}_straight_dev" for k in range(1, max_segments + 1)],
              *[f"seg{k}_z_perp_dev" for k in range(1, max_segments + 1)]]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for r in sorted(rows, key=lambda x: int(str(x["id"])))[:40]:
        print(f'{r["id"]:>4} score={r["pose_score"]:>6} seg={r["segment_score"]:>6} top={r["top_score"]:>6} '
              f'side={r["side_score"]:>6} E=({r["E_theta_xoz"]:.2f},'
              f'{r["E_alpha_xoy"]:.2f},{r["E_beta_yoz"]:.2f}) '
              f'bend=({r["top_bend_deg"]:.1f},{r["side_bend_deg"]:.1f}) '
              f'head={r["head_drop_deg"]:.1f} worst={int(r["worst_segment"])}:{r["worst_segment_score"]:.1f}')


if __name__ == "__main__":
    main()
