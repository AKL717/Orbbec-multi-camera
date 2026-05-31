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
    return pts[np.isfinite(pts).all(axis=1)]


def save_xyz(path: Path, pts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), pts, fmt="%.8f")


def percentile(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


class Grid2D:
    def __init__(self, pts2: np.ndarray, size: int = 620, margin: int = 24):
        self.size = size
        self.margin = margin
        self.minv = pts2.min(axis=0)
        self.maxv = pts2.max(axis=0)
        span = self.maxv - self.minv
        span[span < 1e-9] = 1.0
        self.scale = (size - 2 * margin) / float(np.max(span))
        extra = (size - 2 * margin) / self.scale - span
        self.minv = self.minv - extra * 0.5
        self.maxv = self.maxv + extra * 0.5

    def to_px(self, pts2: np.ndarray) -> np.ndarray:
        uv = (pts2 - self.minv) * self.scale + self.margin
        out = np.empty_like(uv, dtype=np.int32)
        out[:, 0] = np.clip(np.round(uv[:, 0]).astype(np.int32), 0, self.size - 1)
        out[:, 1] = np.clip(np.round(self.size - 1 - uv[:, 1]).astype(np.int32), 0, self.size - 1)
        return out

    def to_world(self, px: np.ndarray) -> np.ndarray:
        uv = np.empty((len(px), 2), dtype=np.float64)
        uv[:, 0] = px[:, 0]
        uv[:, 1] = self.size - 1 - px[:, 1]
        return (uv - self.margin) / self.scale + self.minv


def make_filled_shape(pts2: np.ndarray, size: int = 620) -> tuple[np.ndarray, Grid2D]:
    grid = Grid2D(pts2, size=size)
    px = grid.to_px(pts2)
    img = np.zeros((size, size), dtype=np.uint8)
    img[px[:, 1], px[:, 0]] = 255

    span = pts2.max(axis=0) - pts2.min(axis=0)
    pix_per_m = grid.scale
    # This is the raster counterpart of a concave hull tolerance. It closes
    # scan-line holes without turning the whole animal into a convex blob.
    k = int(np.clip(round(0.020 * pix_per_m), 5, 19))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    img = cv2.dilate(img, kernel, iterations=1)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(img)
    if contours:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        cv2.drawContours(filled, [contours[0]], -1, 255, thickness=cv2.FILLED)
    else:
        filled = img
    # Light opening removes isolated scan wisps before thinning.
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, small, iterations=1)
    return filled, grid


def skeletonize_shape(mask: np.ndarray) -> np.ndarray:
    thin = cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    return (thin > 0).astype(np.uint8)


NEI8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def skeleton_graph(skel: np.ndarray) -> tuple[np.ndarray, list[list[int]], dict[tuple[int, int], int]]:
    ys, xs = np.where(skel > 0)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(pts)}
    adj: list[list[int]] = [[] for _ in range(len(pts))]
    for i, (x, y) in enumerate(pts):
        for dx, dy in NEI8:
            j = index.get((int(x + dx), int(y + dy)))
            if j is not None:
                adj[i].append(j)
    return pts, adj, index


def farthest_path(adj: list[list[int]], src: int) -> tuple[int, dict[int, int], dict[int, int]]:
    q: deque[int] = deque([src])
    prev = {src: -1}
    dist = {src: 0}
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                dist[v] = dist[u] + 1
                q.append(v)
    dst = max(dist, key=dist.get)
    return dst, prev, dist


def path_between(adj: list[list[int]], src: int, dst: int) -> list[int]:
    q: deque[int] = deque([src])
    prev = {src: -1}
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if dst not in prev:
        return [src]
    out: list[int] = []
    u = dst
    while u >= 0:
        out.append(u)
        u = prev[u]
    return out[::-1]


def endpoints(adj: list[list[int]]) -> list[int]:
    return [i for i, n in enumerate(adj) if len(n) <= 1]


def largest_component(pts: np.ndarray, adj: list[list[int]]) -> tuple[np.ndarray, list[list[int]]]:
    seen = np.zeros(len(pts), dtype=bool)
    best: list[int] = []
    for i in range(len(pts)):
        if seen[i]:
            continue
        q = deque([i])
        seen[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    remap = {old: new for new, old in enumerate(best)}
    new_pts = pts[best]
    new_adj: list[list[int]] = [[] for _ in best]
    for old in best:
        new_adj[remap[old]] = [remap[v] for v in adj[old] if v in remap]
    return new_pts, new_adj


def resample_polyline(poly: np.ndarray, count: int) -> np.ndarray:
    if len(poly) == 0:
        return poly
    if len(poly) == 1:
        return np.repeat(poly, count, axis=0)
    d = np.linalg.norm(poly[1:] - poly[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(d)])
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
    return np.asarray(out)


def smooth(poly: np.ndarray, passes: int = 2) -> np.ndarray:
    out = poly.copy()
    for _ in range(passes):
        prev = out.copy()
        if len(out) > 2:
            out[1:-1] = prev[1:-1] * 0.50 + (prev[:-2] + prev[2:]) * 0.25
    return out


def extract_2d_skeleton_branch(pts2: np.ndarray, want_torso: bool = True) -> dict[str, object]:
    mask, grid = make_filled_shape(pts2)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    skel = skeletonize_shape(mask)
    pix, adj, _ = skeleton_graph(skel)
    if len(pix) == 0:
        return {"mask": mask, "skel": skel, "grid": grid, "torso2": np.empty((0, 2)), "legs2": []}
    pix, adj = largest_component(pix, adj)
    end = endpoints(adj)
    if len(end) < 2:
        world = grid.to_world(pix)
        return {"mask": mask, "skel": skel, "grid": grid, "torso2": world, "legs2": []}

    # In side view, low image y means anatomically high Z. A good torso endpoint
    # should sit on the upper half of the silhouette, while leg endpoints are low.
    world_end = grid.to_world(pix[end])
    z_med = float(np.median(pts2[:, 1]))
    high_end = [e for e, w in zip(end, world_end) if w[1] >= z_med]
    if len(high_end) < 2:
        high_end = end
    we = grid.to_world(pix[high_end])
    left = high_end[int(np.argmin(we[:, 0]))]
    right = high_end[int(np.argmax(we[:, 0]))]
    trunk_idx = path_between(adj, left, right)
    trunk_set = set(trunk_idx)
    torso2 = grid.to_world(pix[trunk_idx])
    if torso2[0, 0] > torso2[-1, 0]:
        torso2 = torso2[::-1]
        trunk_idx = trunk_idx[::-1]

    legs2 = []
    for e in end:
        if e in trunk_set:
            continue
        # Connect endpoint to nearest trunk node through the skeleton graph.
        best_path = None
        best_len = 10**9
        for t in trunk_idx[:: max(1, len(trunk_idx) // 40)]:
            p = path_between(adj, e, t)
            if p and p[-1] == t and len(p) < best_len:
                best_len = len(p)
                best_path = p
        if not best_path or len(best_path) < 8:
            continue
        branch = grid.to_world(pix[best_path])
        dz = abs(branch[-1, 1] - branch[0, 1])
        dx = abs(branch[-1, 0] - branch[0, 0])
        angle = np.degrees(np.arctan2(dz, max(dx, 1e-9)))
        if angle >= 30.0 and branch[:, 1].min() < z_med:
            legs2.append(branch)

    return {"mask": mask, "skel": skel, "grid": grid, "torso2": smooth(resample_polyline(torso2, 48), 2), "legs2": legs2}


def top_torso_from_above(cloud: np.ndarray) -> np.ndarray:
    z_cut = percentile(cloud[:, 2], 50)
    upper = cloud[cloud[:, 2] >= z_cut]
    if len(upper) < 100:
        upper = cloud
    pts2 = upper[:, [0, 1]]
    info = extract_2d_skeleton_branch(pts2)
    torso = np.asarray(info["torso2"], dtype=np.float64)
    if len(torso) == 0:
        return np.empty((0, 2))
    # Keep the medial top path in the lateral middle to avoid contour branches.
    y_mid = float(np.median(cloud[:, 1]))
    y_span = percentile(cloud[:, 1], 95) - percentile(cloud[:, 1], 5)
    if y_span > 1e-9:
        keep = np.abs(torso[:, 1] - y_mid) <= y_span * 0.55
        if np.count_nonzero(keep) >= 8:
            torso = torso[keep]
    torso = torso[np.argsort(torso[:, 0])]
    return smooth(resample_polyline(torso, 48), 2)


def combine_torso(left_xz: np.ndarray, right_xz: np.ndarray, top_xy: np.ndarray, count: int = 20) -> np.ndarray:
    sides = []
    for arr in (left_xz, right_xz):
        if len(arr) > 1:
            sides.append(arr[np.argsort(arr[:, 0])])
    if sides:
        x_min = max(float(s[0, 0]) for s in sides)
        x_max = min(float(s[-1, 0]) for s in sides)
        if x_max <= x_min:
            x_min = min(float(s[0, 0]) for s in sides)
            x_max = max(float(s[-1, 0]) for s in sides)
    elif len(top_xy) > 1:
        x_min, x_max = float(top_xy[0, 0]), float(top_xy[-1, 0])
    else:
        return np.empty((0, 3))

    xs = np.linspace(x_min, x_max, count)
    z_vals = []
    for x in xs:
        zs = []
        for s in sides:
            zs.append(float(np.interp(x, s[:, 0], s[:, 1])))
        z_vals.append(float(np.mean(zs)) if zs else 0.0)
    if len(top_xy) > 1:
        top = top_xy[np.argsort(top_xy[:, 0])]
        y_vals = np.interp(xs, top[:, 0], top[:, 1])
    else:
        y_vals = np.zeros_like(xs)
    torso = np.column_stack([xs, y_vals, z_vals])
    return smooth(torso, 2)


def slice_midline_from_cloud(cloud: np.ndarray, count: int = 24) -> np.ndarray:
    """Torso/head centreline from paper-style projected bands.

    The 2D skeleton supplies topology, but on noisy low-head pigs the thinned
    contour skeleton often sticks to the dorsal outline. For the actual torso
    branch position we follow the paper's view-fusion idea and compute a
    robust centre for each X band from the original projected point sets.
    """
    x0 = percentile(cloud[:, 0], 2)
    x1 = percentile(cloud[:, 0], 98)
    xs = np.linspace(x0, x1, count)
    bw = max((x1 - x0) / max(count - 1, 1) * 0.85, 0.025)
    global_y_span = percentile(cloud[:, 1], 95) - percentile(cloud[:, 1], 5)
    out = []
    last = None
    for x in xs:
        local = cloud[np.abs(cloud[:, 0] - x) <= bw]
        if len(local) < 40:
            local = cloud[np.abs(cloud[:, 0] - x) <= bw * 1.8]
        if len(local) < 20:
            if last is not None:
                out.append([x, last[1], last[2]])
            continue

        # Paper-style torso calculation should be based on the body cross
        # section, not all points in the X band. Split the band by height and
        # keep layers with enough lateral width; thin vertical leg layers are
        # removed, while a lowered head is retained when its local section is
        # genuinely wide/dense.
        z_min, z_max = float(local[:, 2].min()), float(local[:, 2].max())
        bins = np.linspace(z_min, z_max, 22)
        layer_stats: list[tuple[float, float, int, np.ndarray]] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            pts = local[(local[:, 2] >= lo) & (local[:, 2] < hi)]
            if len(pts) < 6:
                continue
            y_width = percentile(pts[:, 1], 90) - percentile(pts[:, 1], 10)
            layer_stats.append(((lo + hi) * 0.5, y_width, len(pts), pts))
        if layer_stats:
            max_width = max(s[1] for s in layer_stats)
            max_count = max(s[2] for s in layer_stats)
            width_thr = max(max_width * 0.34, global_y_span * 0.12, 0.035)
            kept = [
                pts for _, yw, n, pts in layer_stats
                if yw >= width_thr and n >= max(6, int(max_count * 0.18))
            ]
            body_local = np.vstack(kept) if kept else local
        else:
            body_local = local

        # After narrow leg layers are removed, the torso/head branch should be
        # near the middle of the projected silhouette, not at the median of
        # surface samples. This better matches the 2D skeleton/medial-axis
        # definition used by the paper.
        z_mid = (percentile(body_local[:, 2], 8) + percentile(body_local[:, 2], 92)) * 0.5
        y_mid = float(np.median(body_local[:, 1]))
        last = np.array([x, y_mid, z_mid], dtype=np.float64)
        out.append(last.tolist())

    if len(out) < 3:
        return np.empty((0, 3))
    mid = np.asarray(out, dtype=np.float64)
    mid = mid[np.argsort(mid[:, 0])]
    mid = resample_polyline(mid, count)
    return smooth(mid, 3)


def lift_leg_branch_to_cloud(cloud: np.ndarray, leg2: np.ndarray, side_is_right: bool, y_mid: float) -> np.ndarray:
    """Move a 2D side-view leg branch onto its local 3D leg point cloud.

    This follows the paper's leg-position idea: the side-view branch gives
    X/Z, then each skeleton point is moved along the lateral axis to the
    corresponding body side and slightly inward, instead of staying on a flat
    projection plane.
    """
    if len(leg2) == 0:
        return np.empty((0, 3))
    x_span = percentile(cloud[:, 0], 98) - percentile(cloud[:, 0], 2)
    z_span = percentile(cloud[:, 2], 98) - percentile(cloud[:, 2], 2)
    xb = max(x_span * 0.018, 0.018)
    zb = max(z_span * 0.025, 0.018)
    inward = 0.024
    out = []
    last_y = None
    side = cloud[cloud[:, 1] >= y_mid] if side_is_right else cloud[cloud[:, 1] < y_mid]
    if len(side) < 40:
        side = cloud
    for x, z in leg2:
        local = side[(np.abs(side[:, 0] - x) <= xb) & (np.abs(side[:, 2] - z) <= zb)]
        if len(local) < 10:
            local = side[(np.abs(side[:, 0] - x) <= xb * 2.0) & (np.abs(side[:, 2] - z) <= zb * 2.0)]
        if len(local) < 5:
            y = last_y if last_y is not None else (percentile(side[:, 1], 86) if side_is_right else percentile(side[:, 1], 14))
        else:
            if side_is_right:
                outer = percentile(local[:, 1], 92)
                inner = max(percentile(local[:, 1], 35), outer - inward)
                y = (outer + inner) * 0.5
            else:
                outer = percentile(local[:, 1], 8)
                inner = min(percentile(local[:, 1], 65), outer + inward)
                y = (outer + inner) * 0.5
            last_y = y
        out.append([x, y, z])
    leg = np.asarray(out, dtype=np.float64)
    return smooth(resample_polyline(leg, min(14, max(5, len(leg) // 3))), 1)


def extract_paper2d(cloud: np.ndarray) -> dict[str, np.ndarray | list[np.ndarray]]:
    y_mid = float(np.median(cloud[:, 1]))
    left = cloud[cloud[:, 1] <= y_mid]
    right = cloud[cloud[:, 1] > y_mid]
    if len(left) < 100 or len(right) < 100:
        left = cloud
        right = cloud

    left_info = extract_2d_skeleton_branch(left[:, [0, 2]])
    right_info = extract_2d_skeleton_branch(right[:, [0, 2]])
    top_xy = top_torso_from_above(cloud)
    # Use the DSE-like 2D skeleton for branch topology, but the trunk/head line
    # position comes from robust projected X-bands. This matches the paper's
    # spirit of calculating final torso points by combining side and top views,
    # and is much less sensitive to DSE selecting an upper contour branch.
    torso = slice_midline_from_cloud(cloud, count=24)
    if len(torso) == 0:
        torso = combine_torso(np.asarray(left_info["torso2"]), np.asarray(right_info["torso2"]), top_xy, count=20)

    # Reconstruct side-view leg branches by searching the corresponding local
    # 3D leg point band, instead of leaving the branch on a flat side plane.
    legs3: list[np.ndarray] = []
    for side_is_right, info in ((False, left_info), (True, right_info)):
        for leg2 in info["legs2"]:
            leg = lift_leg_branch_to_cloud(cloud, np.asarray(leg2), side_is_right, y_mid)
            if len(leg) >= 2:
                legs3.append(leg)

    return {"torso": torso, "top_xy": top_xy, "left_xz": np.asarray(left_info["torso2"]), "right_xz": np.asarray(right_info["torso2"]), "legs": legs3}


def fit_view(points: np.ndarray, dims: tuple[int, int], axes: tuple[int, int], pad: int = 30) -> tuple[float, np.ndarray]:
    wh = np.array([dims[0] - 2 * pad, dims[1] - 2 * pad], dtype=np.float64)
    p2 = points[:, axes]
    mn = p2.min(axis=0)
    mx = p2.max(axis=0)
    span = mx - mn
    span[span < 1e-9] = 1.0
    scale = float(np.min(wh / span))
    offset = np.array([pad, pad], dtype=np.float64) - mn * scale
    return scale, offset


def to_img(points: np.ndarray, scale: float, offset: np.ndarray, axes: tuple[int, int], h: int) -> np.ndarray:
    p = points[:, axes] * scale + offset
    out = np.empty_like(p, dtype=np.int32)
    out[:, 0] = np.round(p[:, 0]).astype(np.int32)
    out[:, 1] = np.round(h - 1 - p[:, 1]).astype(np.int32)
    return out


def draw_poly(img: np.ndarray, pts: np.ndarray, scale: float, offset: np.ndarray, axes: tuple[int, int], color: tuple[int, int, int], radius: int = 3) -> None:
    if len(pts) == 0:
        return
    pp = to_img(pts, scale, offset, axes, img.shape[0])
    for a, b in zip(pp[:-1], pp[1:]):
        cv2.line(img, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
    for i, p in enumerate(pp):
        cv2.circle(img, tuple(p), radius, (255, 90, 20), -1, cv2.LINE_AA)
        if radius >= 3 and i % max(1, len(pp) // 20) == 0:
            cv2.putText(img, str(i + 1), tuple(p + np.array([4, -4])), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)


def render(sample_id: str, cloud: np.ndarray, result: dict[str, object], out: Path) -> None:
    w, h = 560, 390
    views = [("top X-Y", (0, 1)), ("side X-Z", (0, 2)), ("front Y-Z", (1, 2))]
    panels = []
    torso = np.asarray(result["torso"])
    legs = result["legs"]
    for title, axes in views:
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        scale, offset = fit_view(cloud, (w, h), axes)
        pix = to_img(cloud, scale, offset, axes, h)
        keep = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        pix = pix[keep]
        img[pix[:, 1], pix[:, 0]] = (178, 178, 178)
        for x in range(40, w, 70):
            cv2.line(img, (x, 0), (x, h), (235, 235, 235), 1)
        for y in range(45, h, 70):
            cv2.line(img, (0, y), (w, y), (235, 235, 235), 1)
        draw_poly(img, torso, scale, offset, axes, (0, 0, 230), radius=3)
        for leg in legs:
            draw_poly(img, np.asarray(leg), scale, offset, axes, (0, 155, 220), radius=2)
        cv2.putText(img, f"{sample_id} {title}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "gray: cloud   red: 2D contour skeleton torso   orange: spatial-relation legs", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 70, 70), 1, cv2.LINE_AA)
        panels.append(img)
    canvas = np.concatenate(panels, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def find_cloud_file(root: Path, sid: str) -> Path | None:
    d = root / sid
    for ext in (".txt", ".xyz", ".pcd"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    hits = list(d.glob("*.txt")) + list(d.glob("*.xyz")) + list(d.glob("*.pcd"))
    return hits[0] if hits else None


def iter_ids(root: Path, ids: list[str] | None) -> list[str]:
    if ids:
        return ids
    out = []
    for p in root.iterdir():
        if p.is_dir() and p.name.isdigit():
            out.append(p.name)
    return sorted(out, key=lambda s: int(s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()

    ids = iter_ids(args.cloud_root, args.ids)
    for sid in ids:
        src = find_cloud_file(args.cloud_root, sid)
        if src is None:
            print(f"[skip] {sid}: no cloud file")
            continue
        cloud = load_xyz(src)
        if len(cloud) < 100:
            print(f"[skip] {sid}: too few points")
            continue
        result = extract_paper2d(cloud)
        out_img = args.output / "visualizations" / f"{sid}_paper2d_no_yolo.png"
        render(sid, cloud, result, out_img)
        save_xyz(args.output / "torso" / f"{sid}_torso20.txt", np.asarray(result["torso"]))
        print(f"[ok] {sid}: {out_img}")


if __name__ == "__main__":
    main()
