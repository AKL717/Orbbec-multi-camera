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


def save_txt(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), arr, fmt="%.8f")


def find_cloud_file(root: Path, sid: str) -> Path | None:
    d = root / sid
    for ext in (".txt", ".xyz", ".pcd"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    hits = list(d.glob("*.txt")) + list(d.glob("*.xyz")) + list(d.glob("*.pcd"))
    return hits[0] if hits else None


def first_ids(root: Path, n: int) -> list[str]:
    ids = [p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(ids, key=lambda s: int(s))[:n]


def build_projection_mask(points2: np.ndarray, size: int = 360, close_px: int = 13) -> tuple[np.ndarray, np.ndarray, float]:
    mn = points2.min(axis=0)
    mx = points2.max(axis=0)
    span = mx - mn
    span[span < 1e-9] = 1.0
    scale = (size - 24) / float(np.max(span))
    extra = (size - 24) / scale - span
    mn = mn - extra * 0.5
    uv = ((points2 - mn) * scale + 12).round().astype(np.int32)
    uv = np.clip(uv, 0, size - 1)
    img = np.zeros((size, size), dtype=np.uint8)
    img[uv[:, 1], uv[:, 0]] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    img = cv2.dilate(img, k, iterations=1)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k, iterations=2)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(img)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return filled, mn, scale


def query_mask(mask: np.ndarray, mn: np.ndarray, scale: float, points2: np.ndarray) -> np.ndarray:
    size = mask.shape[0]
    uv = ((points2 - mn) * scale + 12).round().astype(np.int32)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < size) & (uv[:, 1] >= 0) & (uv[:, 1] < size)
    out = np.zeros(len(points2), dtype=bool)
    good = uv[ok]
    out[ok] = mask[good[:, 1], good[:, 0]] > 0
    return out


def approximate_inside(cloud: np.ndarray, grid: np.ndarray) -> np.ndarray:
    # Incomplete livestock scans do not form watertight surfaces. Intersecting
    # filled projections is a pragmatic substitute for the inside volume needed
    # by MorphoSkel3D's UDF/maximal-ball selection.
    top_m, top_min, top_s = build_projection_mask(cloud[:, [0, 1]], close_px=15)
    side_m, side_min, side_s = build_projection_mask(cloud[:, [0, 2]], close_px=17)
    front_m, front_min, front_s = build_projection_mask(cloud[:, [1, 2]], close_px=15)
    return (
        query_mask(top_m, top_min, top_s, grid[:, [0, 1]])
        & query_mask(side_m, side_min, side_s, grid[:, [0, 2]])
        & query_mask(front_m, front_min, front_s, grid[:, [1, 2]])
    )


def nearest_distance(query: np.ndarray, surface: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty(len(query), dtype=np.float64)
    surf = surface.astype(np.float64, copy=False)
    for i in range(0, len(query), chunk):
        q = query[i : i + chunk]
        best = np.full(len(q), np.inf, dtype=np.float64)
        # Surface chunks avoid a giant distance matrix.
        for j in range(0, len(surf), 4096):
            s = surf[j : j + 4096]
            d2 = np.sum((q[:, None, :] - s[None, :, :]) ** 2, axis=2)
            best = np.minimum(best, d2.min(axis=1))
        out[i : i + chunk] = np.sqrt(best)
    return out


def morpho_skeleton_light(cloud: np.ndarray, grid_n: int = 54, skel_points: int = 900) -> np.ndarray:
    mn = np.percentile(cloud, 1, axis=0)
    mx = np.percentile(cloud, 99, axis=0)
    pad = (mx - mn) * 0.04 + 1e-4
    mn -= pad
    mx += pad
    axes = [np.linspace(mn[i], mx[i], grid_n) for i in range(3)]
    xx, yy, zz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    grid = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    inside = approximate_inside(cloud, grid)
    vol = grid[inside]
    if len(vol) == 0:
        return np.empty((0, 4))

    rng = np.random.default_rng(12345)
    if len(cloud) > 9000:
        surface = cloud[rng.choice(len(cloud), 9000, replace=False)]
    else:
        surface = cloud
    udf = nearest_distance(vol, surface)

    idx = np.flatnonzero(inside)
    dense = np.full(grid_n**3, -np.inf, dtype=np.float64)
    dense[idx] = udf
    arr = dense.reshape(grid_n, grid_n, grid_n)
    dil = arr.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                src = arr[
                    max(0, -dx) : grid_n - max(0, dx),
                    max(0, -dy) : grid_n - max(0, dy),
                    max(0, -dz) : grid_n - max(0, dz),
                ]
                dst = dil[
                    max(0, dx) : grid_n - max(0, -dx),
                    max(0, dy) : grid_n - max(0, -dy),
                    max(0, dz) : grid_n - max(0, -dz),
                ]
                np.maximum(dst, src, out=dst)
    dil_flat = dil.ravel()[idx]
    diff = dil_flat - udf

    # MorphoSkel3D picks points where dilation barely changes the UDF, i.e.
    # local maximal balls. We add a mild radius preference to suppress surface
    # points with zero diff but tiny radius.
    radius_norm = (udf - np.percentile(udf, 10)) / max(np.percentile(udf, 95) - np.percentile(udf, 10), 1e-9)
    score = diff - 0.08 * radius_norm
    keep = min(skel_points, len(vol))
    chosen = np.argpartition(score, keep - 1)[:keep]
    skel = np.column_stack([vol[chosen], udf[chosen]])
    skel = skel[np.argsort(skel[:, 0])]
    return skel


def draw_polyline_from_points(skel_xyz: np.ndarray, k: int = 36) -> np.ndarray:
    if len(skel_xyz) == 0:
        return skel_xyz
    xs = np.linspace(np.percentile(skel_xyz[:, 0], 2), np.percentile(skel_xyz[:, 0], 98), k)
    out = []
    bw = max((xs[-1] - xs[0]) / max(k - 1, 1), 0.02)
    for x in xs:
        local = skel_xyz[np.abs(skel_xyz[:, 0] - x) <= bw]
        if len(local) == 0:
            continue
        # Radius-weighted mean gives the visible main tendency of maximal balls.
        w = np.maximum(local[:, 3], 1e-6)
        out.append(np.average(local[:, :3], axis=0, weights=w))
    if len(out) < 2:
        return skel_xyz[:, :3]
    line = np.asarray(out)
    for _ in range(2):
        prev = line.copy()
        line[1:-1] = prev[1:-1] * 0.5 + (prev[:-2] + prev[2:]) * 0.25
    return line


def fit_view(points: np.ndarray, w: int, h: int, axes: tuple[int, int]) -> tuple[float, np.ndarray]:
    p = points[:, axes]
    mn = p.min(axis=0)
    mx = p.max(axis=0)
    span = mx - mn
    span[span < 1e-9] = 1.0
    scale = min((w - 50) / span[0], (h - 50) / span[1])
    offset = np.array([25, 25], dtype=np.float64) - mn * scale
    return float(scale), offset


def to_img(points: np.ndarray, scale: float, offset: np.ndarray, axes: tuple[int, int], h: int) -> np.ndarray:
    p = points[:, axes] * scale + offset
    out = np.empty_like(p, dtype=np.int32)
    out[:, 0] = np.round(p[:, 0]).astype(np.int32)
    out[:, 1] = np.round(h - 1 - p[:, 1]).astype(np.int32)
    return out


def render(sid: str, cloud: np.ndarray, skel: np.ndarray, out: Path) -> None:
    w, h = 530, 350
    panels = []
    line = draw_polyline_from_points(skel)
    for title, axes in [("top X-Y", (0, 1)), ("side X-Z", (0, 2)), ("front Y-Z", (1, 2))]:
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        scale, offset = fit_view(cloud, w, h, axes)
        pix = to_img(cloud, scale, offset, axes, h)
        ok = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        pix = pix[ok]
        img[pix[:, 1], pix[:, 0]] = (185, 185, 185)
        for x in range(45, w, 70):
            cv2.line(img, (x, 0), (x, h), (235, 235, 235), 1)
        for y in range(45, h, 70):
            cv2.line(img, (0, y), (w, y), (235, 235, 235), 1)
        if len(skel):
            sp = to_img(skel[:, :3], scale, offset, axes, h)
            ok = (sp[:, 0] >= 0) & (sp[:, 0] < w) & (sp[:, 1] >= 0) & (sp[:, 1] < h)
            for p in sp[ok]:
                cv2.circle(img, tuple(p), 1, (255, 120, 20), -1, cv2.LINE_AA)
        if len(line) > 1:
            lp = to_img(line, scale, offset, axes, h)
            for a, b in zip(lp[:-1], lp[1:]):
                cv2.line(img, tuple(a), tuple(b), (0, 0, 230), 3, cv2.LINE_AA)
        cv2.putText(img, f"{sid} {title}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "gray: cloud  orange: MorphoSkel3D-light balls  red: radius-weighted trend", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 70, 70), 1, cv2.LINE_AA)
        panels.append(img)
    canvas = np.concatenate(panels, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--grid", type=int, default=54)
    ap.add_argument("--skel-points", type=int, default=900)
    args = ap.parse_args()
    for sid in first_ids(args.cloud_root, args.count):
        src = find_cloud_file(args.cloud_root, sid)
        if src is None:
            print(f"[skip] {sid}: no file")
            continue
        cloud = load_xyz(src)
        skel = morpho_skeleton_light(cloud, grid_n=args.grid, skel_points=args.skel_points)
        save_txt(args.output / "skeleton_points" / f"{sid}_morphoskel_light.txt", skel)
        render(sid, cloud, skel, args.output / "visualizations" / f"{sid}_morphoskel_light.png")
        print(f"[ok] {sid}: {len(skel)} skeleton balls")


if __name__ == "__main__":
    main()
