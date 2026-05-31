from __future__ import annotations

import argparse
import heapq
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    data = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def save_xyz(path: Path, pts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), pts, fmt="%.8f")


def pca_frame_xy(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = points.mean(axis=0)
    xy = points[:, :2] - c[:2]
    cov = xy.T @ xy / max(len(points), 1)
    vals, vecs = np.linalg.eigh(cov)
    u2 = vecs[:, np.argmax(vals)]
    u2 = u2 / max(np.linalg.norm(u2), 1e-12)
    v2 = np.array([-u2[1], u2[0]])
    return c, np.array([u2[0], u2[1], 0.0]), np.array([v2[0], v2[1], 0.0])


def to_local(points: np.ndarray, c: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    d = points - c
    return np.column_stack([d @ u, d @ v, points[:, 2]])


def to_world(local: np.ndarray, c: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return c + local[:, [0]] * u + local[:, [1]] * v + np.column_stack(
        [np.zeros(len(local)), np.zeros(len(local)), local[:, 2] - c[2]]
    )


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(np.uint8)
    best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == best).astype(np.uint8)


def endpoint_from_projection(mask: np.ndarray, coords: np.ndarray, high: bool) -> tuple[int, int]:
    ys, xs = np.where(mask > 0)
    values = coords[ys, xs]
    q = np.percentile(values, 97 if high else 3)
    keep = values >= q if high else values <= q
    ys = ys[keep]
    xs = xs[keep]
    if len(xs) == 0:
        idx = np.argmax(values) if high else np.argmin(values)
        return int(xs[idx]), int(ys[idx])
    # Use the widest cap center, not the densest point.
    cap = np.zeros_like(mask, np.uint8)
    cap[ys, xs] = 1
    dist = cv2.distanceTransform(cap, cv2.DIST_L2, 3)
    _, _, _, loc = cv2.minMaxLoc(dist)
    if dist[loc[1], loc[0]] > 0:
        return int(loc[0]), int(loc[1])
    return int(np.median(xs)), int(np.median(ys))


def dijkstra_center_path(mask: np.ndarray, dist: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    h, w = mask.shape
    sx, sy = start
    gx, gy = goal
    inf = 1e30
    cost = np.full((h, w), inf, np.float64)
    parent = np.full((h, w, 2), -1, np.int32)
    cost[sy, sx] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, sx, sy)]
    maxd = max(float(dist.max()), 1e-6)
    neigh = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    while pq:
        c, x, y = heapq.heappop(pq)
        if c != cost[y, x]:
            continue
        if x == gx and y == gy:
            break
        for dx, dy in neigh:
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= w or ny < 0 or ny >= h or mask[ny, nx] == 0:
                continue
            step = 1.4142 if dx and dy else 1.0
            center_bonus = dist[ny, nx] / maxd
            # Cost is low near the medial zone and high near boundaries.
            nc = c + step * (1.0 + 5.0 * (1.0 - center_bonus) ** 2)
            if nc < cost[ny, nx]:
                cost[ny, nx] = nc
                parent[ny, nx] = (x, y)
                heapq.heappush(pq, (nc, nx, ny))
    if parent[gy, gx, 0] < 0:
        return []
    path = [(gx, gy)]
    x, y = gx, gy
    while not (x == sx and y == sy):
        px, py = parent[y, x]
        if px < 0:
            break
        x, y = int(px), int(py)
        path.append((x, y))
    path.reverse()
    return path


def resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) <= 1:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    total = cum[-1]
    if total < 1e-9:
        return np.repeat(points[:1], count, axis=0)
    targets = np.linspace(0, total, count)
    out = []
    for t in targets:
        i = np.searchsorted(cum, t, side="right") - 1
        i = min(max(i, 0), len(points) - 2)
        a = (t - cum[i]) / max(seg[i], 1e-12)
        out.append(points[i] * (1 - a) + points[i + 1] * a)
    return np.asarray(out)


def smooth_xy(path: np.ndarray, rounds: int = 4) -> np.ndarray:
    p = path.copy()
    for _ in range(rounds):
        q = p.copy()
        for i in range(1, len(p) - 1):
            q[i, :2] = p[i, :2] * 0.50 + (p[i - 1, :2] + p[i + 1, :2]) * 0.25
        p = q
    return p


def estimate_z(local_cloud: np.ndarray, st: np.ndarray) -> np.ndarray:
    s_span = np.percentile(local_cloud[:, 0], 99) - np.percentile(local_cloud[:, 0], 1)
    window = max(s_span / max(len(st), 1) * 1.5, 0.045)
    z_out = []
    for s, t in st:
        ds = local_cloud[:, 0] - s
        dt = local_cloud[:, 1] - t
        mask = (np.abs(ds) <= window) & (np.abs(dt) <= window * 2.0)
        sec = local_cloud[mask]
        if len(sec) < 20:
            d2 = ds * ds + dt * dt
            sec = local_cloud[np.argsort(d2)[: min(200, len(local_cloud))]]
        # Ignore the bottom part of the section, which often contains legs or
        # floor-side sparsity; this script is only estimating the trunk/head path.
        z30, z94 = np.percentile(sec[:, 2], [30, 94])
        z_out.append(z30 + (z94 - z30) * 0.42)
    return np.asarray(z_out)


def extract_geodesic_skeleton(cloud: np.ndarray, res: float = 0.008, count: int = 34) -> np.ndarray:
    c, u, v = pca_frame_xy(cloud)
    local = to_local(cloud, c, u, v)
    s = local[:, 0]
    t = local[:, 1]
    pad = 0.12
    s_min, s_max = np.percentile(s, [0.5, 99.5])
    t_min, t_max = np.percentile(t, [0.5, 99.5])
    s_min -= pad
    s_max += pad
    t_min -= pad
    t_max += pad
    w = int(np.ceil((s_max - s_min) / res)) + 1
    h = int(np.ceil((t_max - t_min) / res)) + 1
    xs = np.clip(((s - s_min) / res).astype(np.int32), 0, w - 1)
    ys = np.clip(((t - t_min) / res).astype(np.int32), 0, h - 1)
    occ = np.zeros((h, w), np.uint8)
    occ[ys, xs] = 255
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.dilate(occ, k1, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2, iterations=2)
    mask = cv2.erode(mask, k1, iterations=1)
    mask = largest_component(mask)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    grid_s = s_min + np.arange(w)[None, :] * res
    grid_s = np.repeat(grid_s, h, axis=0)
    start = endpoint_from_projection(mask, grid_s, False)
    goal = endpoint_from_projection(mask, grid_s, True)
    pix_path = dijkstra_center_path(mask, dist, start, goal)
    if len(pix_path) < 5:
        raise RuntimeError("Failed to find geodesic center path")
    pix = np.asarray(pix_path, dtype=np.float64)
    st = np.column_stack([s_min + pix[:, 0] * res, t_min + pix[:, 1] * res])
    st = resample_polyline(st, count)
    st3 = np.column_stack([st, np.zeros(len(st))])
    st3 = smooth_xy(st3, 12)
    z = estimate_z(local, st3[:, :2])
    local_skel = np.column_stack([st3[:, 0], st3[:, 1], z])
    return to_world(local_skel, c, u, v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    ap.add_argument("--output", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear_skeletons_geodesic"))
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()
    ids = args.ids
    if ids is None:
        ids = sorted([p.name for p in args.cloud_root.iterdir() if p.is_dir() and p.name.isdigit()], key=int)
    args.output.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        cloud_path = args.cloud_root / sid / f"{sid}.txt"
        if not cloud_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        skel = extract_geodesic_skeleton(cloud)
        save_xyz(args.output / f"{sid}_skeleton.txt", skel)
        save_xyz(args.output / f"{sid}_joints22.txt", resample_polyline(skel, 22))
        print(sid, len(skel))


if __name__ == "__main__":
    main()
