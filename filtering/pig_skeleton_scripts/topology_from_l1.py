from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(str(path), usecols=(0, 1, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    return pts


def save_xyz(path: Path, pts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), pts, fmt="%.8f")


def build_mst(points: np.ndarray) -> list[list[tuple[int, float]]]:
    n = len(points)
    if n == 0:
        return []
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    used = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=np.int32)
    best[0] = 0.0
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for _ in range(n):
        candidates = np.where(~used)[0]
        if len(candidates) == 0:
            break
        u = int(candidates[np.argmin(best[candidates])])
        if not np.isfinite(best[u]):
            break
        used[u] = True
        if parent[u] >= 0:
            v = int(parent[u])
            w = float(dist[u, v])
            adj[u].append((v, w))
            adj[v].append((u, w))
        for v in np.where(~used)[0]:
            d = dist[u, v]
            if d < best[v]:
                best[v] = d
                parent[v] = u
    return adj


def path_between(adj: list[list[tuple[int, float]]], start: int, goal: int) -> list[int]:
    q: deque[int] = deque([start])
    prev = {start: -1}
    while q:
        u = q.popleft()
        if u == goal:
            break
        for v, _ in adj[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if goal not in prev:
        return [start, goal]
    out = []
    u = goal
    while u >= 0:
        out.append(u)
        u = prev[u]
    return out[::-1]


def resample_polyline(poly: np.ndarray, count: int) -> np.ndarray:
    if len(poly) == 0:
        return poly
    if len(poly) == 1:
        return np.repeat(poly, count, axis=0)
    seg = np.linalg.norm(poly[1:] - poly[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total < 1e-9:
        return np.repeat(poly[:1], count, axis=0)
    targets = np.linspace(0.0, total, count)
    out = []
    j = 1
    for t in targets:
        while j + 1 < len(arc) and arc[j] < t:
            j += 1
        a = (t - arc[j - 1]) / max(arc[j] - arc[j - 1], 1e-9)
        out.append(poly[j - 1] * (1.0 - a) + poly[j] * a)
    return np.asarray(out, dtype=np.float64)


def smooth_chain(chain: np.ndarray, repeats: int = 2) -> np.ndarray:
    out = chain.copy()
    for _ in range(repeats):
        prev = out.copy()
        for i in range(1, len(out) - 1):
            out[i] = prev[i] * 0.50 + (prev[i - 1] + prev[i + 1]) * 0.25
    return out


def choose_body_endpoint(skeleton: np.ndarray, cloud: np.ndarray, front: bool) -> int:
    xs = skeleton[:, 0]
    ys = skeleton[:, 1]
    zs = skeleton[:, 2]
    cx = cloud[:, 0]
    cy = cloud[:, 1]
    cz = cloud[:, 2]
    y_mid = float(np.median(cy))
    y_span = float(np.percentile(cy, 95) - np.percentile(cy, 5))
    z_low = float(np.percentile(cz, 18))
    z_mid = float(np.percentile(cz, 52))
    if front:
        mask = xs >= np.percentile(xs, 70)
        target_x = np.max(xs)
        x_term = (xs - np.min(xs)) / max(np.ptp(xs), 1e-9)
    else:
        mask = xs <= np.percentile(xs, 30)
        target_x = np.min(xs)
        x_term = (np.max(xs) - xs) / max(np.ptp(xs), 1e-9)

    center_penalty = np.abs(ys - y_mid) / max(y_span * 0.5, 1e-9)
    low_penalty = np.maximum(0.0, z_low - zs) / max(np.ptp(cz), 1e-9)
    z_penalty = np.abs(zs - z_mid) / max(np.ptp(cz), 1e-9)
    score = x_term * 2.0 - center_penalty * 0.45 - low_penalty * 3.0 - z_penalty * 0.25
    score = np.where(mask, score, score - 2.0)
    # If every filtered candidate is bad, keep the geometric extremum as backup.
    if np.max(score) < -1.5:
        return int(np.argmax(xs) if front else np.argmin(xs))
    return int(np.argmax(score))


def rebuild_head_by_pca(cloud: np.ndarray, body20: np.ndarray, head_count: int = 4) -> np.ndarray:
    out = body20.copy()
    x_cut = float(np.percentile(cloud[:, 0], 82))
    head_cloud = cloud[cloud[:, 0] >= x_cut]
    if len(head_cloud) < 80:
        return out
    neck = out[head_count]
    # Keep the part of the front cloud close enough to the current head/neck
    # corridor so ears and front-leg clutter do not dominate the PCA direction.
    y_mid = float(np.median(out[:8, 1]))
    y_band = max(float(np.percentile(cloud[:, 1], 95) - np.percentile(cloud[:, 1], 5)) * 0.32, 0.08)
    head_cloud = head_cloud[np.abs(head_cloud[:, 1] - y_mid) <= y_band]
    if len(head_cloud) < 30:
        return out

    center = np.median(head_cloud, axis=0)
    xz = head_cloud[:, [0, 2]]
    xz_center = np.mean(xz, axis=0)
    u, s, vh = np.linalg.svd(xz - xz_center, full_matrices=False)
    axis_xz = vh[0]
    axis = np.array([axis_xz[0], 0.0, axis_xz[1]], dtype=np.float64)
    axis /= max(np.linalg.norm(axis), 1e-9)
    if axis[0] < 0:
        axis = -axis

    proj = (head_cloud - center) @ axis
    front = center + axis * float(np.percentile(proj, 96))
    back = neck
    rebuilt = np.asarray([(1.0 - t) * front + t * back for t in np.linspace(0.0, 1.0, head_count + 1)], dtype=np.float64)
    # Preserve the y center from local head points; side-view direction comes
    # from PCA, top-view stays near the medial axis.
    rebuilt[:, 1] = np.linspace(float(np.median(head_cloud[:, 1])), neck[1], head_count + 1)
    out[:head_count + 1] = rebuilt
    return out


def head_chain_from_cloud(cloud: np.ndarray, neck: np.ndarray, count: int = 4) -> np.ndarray:
    x_hi = float(np.percentile(cloud[:, 0], 84))
    front = cloud[cloud[:, 0] >= x_hi]
    if len(front) < 40:
        return np.asarray([(1.0 - t) * neck + t * (neck + np.array([0.12, 0.0, 0.0])) for t in np.linspace(1.0, 0.25, count)])

    y_mid = float(neck[1])
    y_band = max(float(np.percentile(cloud[:, 1], 95) - np.percentile(cloud[:, 1], 5)) * 0.34, 0.08)
    front = front[np.abs(front[:, 1] - y_mid) <= y_band]
    if len(front) < 25:
        front = cloud[cloud[:, 0] >= x_hi]

    center = np.median(front, axis=0)
    target = np.array([
        float(np.percentile(front[:, 0], 94)),
        float(np.median(front[:, 1])),
        float(np.median(front[front[:, 0] >= np.percentile(front[:, 0], 75), 2])),
    ])
    vec = target - neck
    # If a low front-leg column dominates, the vector becomes almost vertical.
    # Clamp to the actual front-cloud centroid direction with a minimum X
    # component so the head branch follows the head's length direction.
    if abs(vec[0]) < 0.35 * max(np.linalg.norm(vec[[0, 2]]), 1e-9):
        vec = center - neck
    if vec[0] < 0:
        vec[0] = abs(vec[0])
    if abs(vec[0]) < 1e-6:
        vec[0] = max(float(np.percentile(cloud[:, 0], 98) - neck[0]), 0.08)
    target = neck + vec

    # Refine direction in X-Z only when PCA is not vertical.
    xz = front[:, [0, 2]]
    if len(xz) >= 20:
        _, _, vh = np.linalg.svd(xz - np.mean(xz, axis=0), full_matrices=False)
        axis_xz = vh[0]
        if axis_xz[0] < 0:
            axis_xz = -axis_xz
        if abs(axis_xz[0]) >= 0.35:
            axis = np.array([axis_xz[0], 0.0, axis_xz[1]], dtype=np.float64)
            axis /= max(np.linalg.norm(axis), 1e-9)
            proj = (front - center) @ axis
            target = center + axis * float(np.percentile(proj, 92))
            if target[0] <= neck[0]:
                target[0] = float(np.percentile(front[:, 0], 94))

    return np.asarray([(1.0 - t) * target + t * neck for t in np.linspace(0.0, 0.78, count)], dtype=np.float64)


def extract_topology(cloud: np.ndarray, skeleton: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    if len(skeleton) < 4:
        return skeleton, skeleton, []
    full_adj = build_mst(skeleton)
    edges = [(i, j) for i, nb in enumerate(full_adj) for j, _ in nb if i < j]

    # Build the trunk path from a body-height corridor only. This prevents
    # front/hind legs and low head fragments from becoming part of the main
    # head+torso path.
    z_floor = float(np.percentile(cloud[:, 2], 30))
    x_front_cut = float(np.percentile(cloud[:, 0], 84))
    y_mid = float(np.median(cloud[:, 1]))
    y_band = max(float(np.percentile(cloud[:, 1], 95) - np.percentile(cloud[:, 1], 5)) * 0.42, 0.10)
    trunk_mask = (
        (skeleton[:, 2] >= z_floor) &
        (skeleton[:, 0] <= x_front_cut) &
        (np.abs(skeleton[:, 1] - y_mid) <= y_band)
    )
    trunk_idx = np.where(trunk_mask)[0]
    if len(trunk_idx) < 8:
        trunk_idx = np.where((skeleton[:, 2] >= np.percentile(cloud[:, 2], 22)) & (skeleton[:, 0] <= x_front_cut))[0]
    if len(trunk_idx) < 4:
        trunk_idx = np.arange(len(skeleton))

    trunk_points = skeleton[trunk_idx]
    trunk_adj = build_mst(trunk_points)
    rump_local = int(np.argmin(trunk_points[:, 0]))
    neck_local = int(np.argmax(trunk_points[:, 0]))
    trunk_path_local = path_between(trunk_adj, rump_local, neck_local)
    trunk_main = trunk_points[trunk_path_local]
    trunk_main = smooth_chain(resample_polyline(trunk_main, max(22, min(42, len(trunk_path_local) * 2))), 3)
    trunk16 = resample_polyline(trunk_main[::-1], 16)  # neck -> rump
    head4 = head_chain_from_cloud(cloud, trunk16[0], 4)
    body20 = np.vstack([head4, trunk16])

    path = [int(trunk_idx[i]) for i in trunk_path_local]
    path_set = set(path)
    leg_chains: list[np.ndarray] = []
    for i in path:
        for j, _ in full_adj[i]:
            if j in path_set:
                continue
            branch = [i, j]
            prev, cur = i, j
            while True:
                nxts = [v for v, _ in full_adj[cur] if v != prev and v not in path_set]
                if len(nxts) != 1:
                    break
                prev, cur = cur, nxts[0]
                branch.append(cur)
            pts = skeleton[branch]
            root_x = skeleton[i, 0]
            # Branches attached to the first head/neck quarter are often ears,
            # snout fragments, or low-head points. They are not legs.
            if root_x >= np.percentile(body20[:, 0], 76):
                continue
            if len(pts) >= 2 and (pts[-1, 2] < np.percentile(cloud[:, 2], 35) or len(pts) >= 4):
                leg_chains.append(pts)

    # Keep the four most leg-like branches: low endpoint and enough vertical drop.
    def leg_score(pts: np.ndarray) -> float:
        return float((np.max(pts[:, 2]) - np.min(pts[:, 2])) + (np.percentile(cloud[:, 2], 50) - np.min(pts[:, 2])))

    leg_chains = sorted(leg_chains, key=leg_score, reverse=True)[:4]
    leg_pts = []
    for pts in leg_chains:
        # Order root -> foot for visualization.
        if pts[0, 2] < pts[-1, 2]:
            pts = pts[::-1]
        leg_pts.append(resample_polyline(pts, 3))
    while len(leg_pts) < 4:
        leg_pts.append(np.repeat(body20[[min(19, 4 + len(leg_pts) * 4)]], 3, axis=0))

    joints32 = np.vstack([body20] + leg_pts)
    return joints32, trunk_main, edges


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


def draw_panel(cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, axes: tuple[int, int], bounds: np.ndarray, title: str) -> np.ndarray:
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
    for x, y in ps:
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(img, (int(x), int(y)), 2, (210, 210, 210), -1, cv2.LINE_AA)
    pj = project(joints, axes, bounds, width, height, margin)
    draw_polyline(img, pj[:20], (20, 20, 220), 4)
    for start in (20, 23, 26, 29):
        draw_polyline(img, pj[start:start + 3], (0, 150, 220), 3)
    for i, (x, y) in enumerate(pj[:20]):
        cv2.circle(img, (int(x), int(y)), 5, (255, 80, 20), -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (int(x) + 6, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 60, 180), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (width, 38), (250, 250, 250), -1)
    cv2.putText(img, title, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "gray: cloud  light: raw L1  red: topology head+trunk  orange: branches",
                (18, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 55, 55), 1, cv2.LINE_AA)
    return img


def make_visual(sample_id: str, cloud: np.ndarray, skeleton: np.ndarray, joints: np.ndarray, out: Path) -> None:
    allp = np.vstack([cloud, skeleton, joints])
    bounds = np.vstack([np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)])
    pad = np.maximum((bounds[1] - bounds[0]) * 0.06, 1e-6)
    bounds[0] -= pad
    bounds[1] += pad
    panels = [
        draw_panel(cloud, skeleton, joints, (0, 1), bounds, f"{sample_id} top X-Y"),
        draw_panel(cloud, skeleton, joints, (0, 2), bounds, f"{sample_id} side X-Z"),
        draw_panel(cloud, skeleton, joints, (1, 2), bounds, f"{sample_id} front Y-Z"),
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
    joints_dir = args.output / "joints32"
    vis_dir = args.output / "visualizations"
    for sample_id in ids:
        cloud_path = args.cloud_root / sample_id / f"{sample_id}.txt"
        skeleton_path = args.skeleton_root / f"{sample_id}_skeleton.txt"
        if not cloud_path.exists() or not skeleton_path.exists():
            continue
        cloud = load_xyz(cloud_path)
        skeleton = load_xyz(skeleton_path)
        joints, main_path, _ = extract_topology(cloud, skeleton)
        save_xyz(joints_dir / f"{sample_id}_topology_joints32.txt", joints)
        make_visual(sample_id, cloud, main_path, joints, vis_dir / f"{sample_id}_topology.png")
        print(vis_dir / f"{sample_id}_topology.png")


if __name__ == "__main__":
    main()
