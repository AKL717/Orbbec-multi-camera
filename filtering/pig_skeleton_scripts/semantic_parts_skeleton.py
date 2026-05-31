from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


BODY_PARTS = ["tail", "ass", "middlepart", "frontpart", "head"]
TRUNK_PARTS = ["ass", "middlepart", "frontpart"]
EAR_PARTS = ["leftear", "rightear"]
LEG_PARTS = ["leftbehindleg", "rightbehindleg", "leftleg", "rightleg"]


def load_xyz(path: Path) -> np.ndarray:
    data = np.loadtxt(str(path), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    pts = data[:, :3]
    return pts[np.isfinite(pts).all(axis=1)]


def save_xyz(path: Path, pts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), pts, fmt="%.8f")


def robust_xy_pca(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return center, np.array([u2[0], u2[1], 0.0]), np.array([v2[0], v2[1], 0.0])


def transform_parts(full: np.ndarray, parts_raw: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    center, u, v = robust_xy_pca(full)
    z_floor = float(np.percentile(full[:, 2], 1))

    def tr(pts: np.ndarray) -> np.ndarray:
        d = pts - center
        return np.column_stack([d @ u, d @ v, pts[:, 2] - z_floor])

    full_aligned = tr(full)
    parts = {k: tr(p) for k, p in parts_raw.items() if len(p)}

    # Use semantic parts, not endpoint guessing, to orient +X to head.
    head = parts.get("head")
    ass = parts.get("ass")
    middle = parts.get("middlepart")
    ref_back = ass if ass is not None and len(ass) else middle
    if head is not None and ref_back is not None and len(head) and len(ref_back):
        if np.median(head[:, 0]) < np.median(ref_back[:, 0]):
            full_aligned[:, 0:2] *= -1.0
            for pts in parts.values():
                pts[:, 0:2] *= -1.0

    xy_med = np.median(full_aligned[:, :2], axis=0)
    full_aligned[:, :2] -= xy_med
    for pts in parts.values():
        pts[:, :2] -= xy_med
    return full_aligned, parts


def smooth(poly: np.ndarray, passes: int = 2) -> np.ndarray:
    out = poly.copy()
    for _ in range(passes):
        prev = out.copy()
        if len(out) > 2:
            out[1:-1] = prev[1:-1] * 0.5 + (prev[:-2] + prev[2:]) * 0.25
    return out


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


def principal_curve_centerline(parts: dict[str, np.ndarray], count: int = 28) -> np.ndarray:
    """Fit a smooth centroid-following curve to semantic body parts.

    This intentionally avoids global X slicing. Curved pigs violate the
    assumption that body cross sections are perpendicular to X, so the line is
    fitted as a principal curve: initialize from semantic tail/trunk/head
    anchors, repeatedly assign body points to the nearest ordered node, update
    each node to its local centroid, and smooth along the chain.
    """
    trunk_clouds = [parts[p] for p in TRUNK_PARTS if p in parts and len(parts[p])]
    if not trunk_clouds:
        trunk_clouds = [parts[p] for p in BODY_PARTS if p in parts and len(parts[p])]
    if not trunk_clouds:
        return np.empty((0, 3))

    trunk = np.vstack(trunk_clouds)
    head = parts.get("head", np.empty((0, 3)))
    tail = parts.get("tail", np.empty((0, 3)))
    body_clouds = [trunk]
    if len(head):
        body_clouds.append(head)
    if len(tail):
        body_clouds.append(tail)
    body = np.vstack(body_clouds)

    rng = np.random.default_rng(20260514)
    if len(body) > 26000:
        body_fit = body[rng.choice(len(body), 26000, replace=False)]
    else:
        body_fit = body

    def robust_anchor(pts: np.ndarray, q: float) -> np.ndarray:
        if len(pts) == 0:
            return np.empty(3)
        xq = np.percentile(pts[:, 0], q)
        band = pts[np.abs(pts[:, 0] - xq) <= max(np.ptp(pts[:, 0]) * 0.08, 0.025)]
        if len(band) < 10:
            band = pts
        return np.array([
            float(np.median(band[:, 0])),
            float(np.median(band[:, 1])),
            float((np.percentile(band[:, 2], 8) + np.percentile(band[:, 2], 92)) * 0.5),
        ])

    start = robust_anchor(tail, 15) if len(tail) else robust_anchor(trunk, 2)
    end = robust_anchor(head, 85) if len(head) else robust_anchor(trunk, 98)
    trunk_lo = robust_anchor(trunk, 2)
    trunk_hi = robust_anchor(trunk, 98)
    anchors = np.vstack([start, trunk_lo, trunk_hi, end])
    anchors = anchors[np.argsort(anchors[:, 0])]
    curve = resample_polyline(anchors, count)

    # Iterative centroid following. Distances are anisotropic: top-view
    # lateral alignment matters more for following the bent body; Z is kept
    # but slightly down-weighted so dorsal surface density does not dominate.
    scale = np.array([
        max(np.ptp(body_fit[:, 0]), 1e-6),
        max(np.ptp(body_fit[:, 1]), 1e-6),
        max(np.ptp(body_fit[:, 2]), 1e-6) * 1.6,
    ])
    for _ in range(18):
        d = ((body_fit[:, None, :] - curve[None, :, :]) / scale) ** 2
        labels = np.argmin(np.sum(d, axis=2), axis=1)
        new_curve = curve.copy()
        for i in range(1, count - 1):
            pts = body_fit[labels == i]
            if len(pts) < 20:
                # Expand to nearest points when assignment is sparse.
                dd = np.sum(((body_fit - curve[i]) / scale) ** 2, axis=1)
                pts = body_fit[np.argpartition(dd, min(220, len(dd) - 1))[: min(220, len(dd))]]
            w = np.ones(len(pts))
            # Prefer points near the semantic mid-surface in Z over sparse
            # dorsal/ventral outliers.
            z_mid = (np.percentile(pts[:, 2], 12) + np.percentile(pts[:, 2], 88)) * 0.5
            w *= 1.0 / (1.0 + np.abs(pts[:, 2] - z_mid) / max(np.ptp(pts[:, 2]), 1e-6))
            c = np.average(pts, axis=0, weights=w)
            c[2] = z_mid
            new_curve[i] = c
        new_curve[0] = start
        new_curve[-1] = end
        new_curve = smooth(new_curve, 2)
        new_curve[0] = start
        new_curve[-1] = end
        # Keep ordering mostly head-to-tail along the existing parameter, not
        # by global X slicing. Resampling removes node bunching.
        curve = resample_polyline(new_curve, count)
        curve[0] = start
        curve[-1] = end
    return smooth(curve, 2)


NEI8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


class Grid2:
    def __init__(self, pts: np.ndarray, size: int = 620, margin: int = 28):
        self.size = size
        self.margin = margin
        self.minv = pts.min(axis=0)
        self.maxv = pts.max(axis=0)
        span = self.maxv - self.minv
        span[span < 1e-9] = 1.0
        self.scale = (size - 2 * margin) / float(np.max(span))
        extra = (size - 2 * margin) / self.scale - span
        self.minv -= extra * 0.5

    def to_px(self, pts: np.ndarray) -> np.ndarray:
        uv = (pts - self.minv) * self.scale + self.margin
        out = np.round(uv).astype(np.int32)
        out[:, 0] = np.clip(out[:, 0], 0, self.size - 1)
        out[:, 1] = np.clip(self.size - 1 - out[:, 1], 0, self.size - 1)
        return out

    def to_world(self, px: np.ndarray) -> np.ndarray:
        uv = np.empty((len(px), 2), dtype=np.float64)
        uv[:, 0] = px[:, 0]
        uv[:, 1] = self.size - 1 - px[:, 1]
        return (uv - self.margin) / self.scale + self.minv


def graph_from_skeleton(skel: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    ys, xs = np.where(skel > 0)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    idx = {(int(x), int(y)): i for i, (x, y) in enumerate(pts)}
    adj: list[list[int]] = [[] for _ in range(len(pts))]
    for i, (x, y) in enumerate(pts):
        for dx, dy in NEI8:
            j = idx.get((int(x + dx), int(y + dy)))
            if j is not None:
                adj[i].append(j)
    return pts, adj


def nearest_node(nodes: np.ndarray, target: np.ndarray) -> int:
    d = np.sum((nodes - target[None, :]) ** 2, axis=1)
    return int(np.argmin(d))


def shortest_path(adj: list[list[int]], start: int, goal: int) -> list[int]:
    from collections import deque

    q: deque[int] = deque([start])
    prev = {start: -1}
    while q:
        u = q.popleft()
        if u == goal:
            break
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if goal not in prev:
        return []
    out = []
    u = goal
    while u >= 0:
        out.append(u)
        u = prev[u]
    return out[::-1]


def semantic_top_medial_centerline(parts: dict[str, np.ndarray], count: int = 28, return_ellipses: bool = False):
    trunk_clouds = [parts[p] for p in TRUNK_PARTS if p in parts and len(parts[p])]
    if not trunk_clouds:
        trunk_clouds = [parts[p] for p in BODY_PARTS if p in parts and len(parts[p])]
    if not trunk_clouds:
        return np.empty((0, 3))
    trunk = np.vstack(trunk_clouds)
    head = parts.get("head", np.empty((0, 3)))
    tail = parts.get("tail", np.empty((0, 3)))
    clouds = [trunk]
    if len(head):
        clouds.append(head)
    if len(tail):
        clouds.append(tail)
    body = np.vstack(clouds)

    xy = body[:, :2]
    grid = Grid2(xy)
    px = grid.to_px(xy)
    mask = np.zeros((grid.size, grid.size), dtype=np.uint8)
    mask[px[:, 1], px[:, 0]] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.dilate(mask, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    else:
        filled = mask
    skel = cv2.ximgproc.thinning(filled, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    nodes_px, adj = graph_from_skeleton(skel)
    if len(nodes_px) < 2:
        line = principal_curve_centerline(parts, count)
        return (line, np.empty((0, 3))) if return_ellipses else line

    nodes_xy = grid.to_world(nodes_px)

    def anchor(pts: np.ndarray, q: float) -> np.ndarray:
        if len(pts) == 0:
            pts = trunk
        xq = np.percentile(pts[:, 0], q)
        band = pts[np.abs(pts[:, 0] - xq) <= max(np.ptp(pts[:, 0]) * 0.12, 0.035)]
        if len(band) < 10:
            band = pts
        return np.array([np.median(band[:, 0]), np.median(band[:, 1])], dtype=np.float64)

    start_xy = anchor(tail, 12) if len(tail) else anchor(trunk, 2)
    end_xy = anchor(head, 88) if len(head) else anchor(trunk, 98)
    s = nearest_node(nodes_xy, start_xy)
    e = nearest_node(nodes_xy, end_xy)
    path = shortest_path(adj, s, e)
    if len(path) < 4:
        line = principal_curve_centerline(parts, count)
        return (line, np.empty((0, 3))) if return_ellipses else line
    path_xy = nodes_xy[path]
    # Ensure tail-to-head order.
    if np.linalg.norm(path_xy[0] - start_xy) > np.linalg.norm(path_xy[-1] - start_xy):
        path_xy = path_xy[::-1]
    path_xy = smooth(resample_polyline(path_xy, count), 2)

    return lift_medial_path_by_tangent_ellipse(path_xy, body, trunk, return_ellipses=return_ellipses)


def weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 1e-9)
    c = np.cumsum(w)
    return float(np.interp(q * c[-1], c, v))


def density_weights_2d(a: np.ndarray, b: np.ndarray, bins: int = 12) -> np.ndarray:
    if len(a) == 0:
        return np.empty(0)
    hist, xe, ye = np.histogram2d(a, b, bins=bins)
    xi = np.clip(np.searchsorted(xe, a, side="right") - 1, 0, hist.shape[0] - 1)
    yi = np.clip(np.searchsorted(ye, b, side="right") - 1, 0, hist.shape[1] - 1)
    dens = hist[xi, yi]
    # Dense scan bands, usually dorsal/one-sided surfaces, should not dominate
    # the ellipse centre. Inverse sqrt keeps the correction gentle.
    return 1.0 / np.sqrt(np.maximum(dens, 1.0))


def lift_medial_path_by_tangent_ellipse(path_xy: np.ndarray, body: np.ndarray, trunk: np.ndarray, return_ellipses: bool = False):
    """Lift top-view medial path with tangent-normal ellipse sections.

    For each point of the preliminary top-view skeleton, slice semantic body
    points by the local tangent direction, estimate a lateral-Z section, correct
    density imbalance, and repair missing belly by an ellipse-like height prior.
    """
    if len(path_xy) == 0:
        empty = np.empty((0, 3))
        return (empty, empty) if return_ellipses else empty
    body_xy = body[:, :2]
    trunk_xy = trunk[:, :2]
    diag = max(np.linalg.norm(np.ptp(trunk_xy, axis=0)), 1e-9)
    slab_half = max(diag * 0.032, 0.028)
    lateral_gate = max(np.percentile(trunk[:, 1], 95) - np.percentile(trunk[:, 1], 5), 0.08) * 0.70

    # Global robust aspect prior for an elliptical body section.
    y_width = max(np.percentile(trunk[:, 1], 92) - np.percentile(trunk[:, 1], 8), 1e-6)
    z_height = max(np.percentile(trunk[:, 2], 92) - np.percentile(trunk[:, 2], 8), 1e-6)
    aspect_h_over_w = float(np.clip(z_height / y_width, 0.55, 1.35))

    out = []
    ellipse_pts = []
    last_z = float((np.percentile(trunk[:, 2], 20) + np.percentile(trunk[:, 2], 80)) * 0.5)
    for i, p in enumerate(path_xy):
        if i == 0:
            t = path_xy[1] - path_xy[0]
        elif i == len(path_xy) - 1:
            t = path_xy[-1] - path_xy[-2]
        else:
            t = path_xy[i + 1] - path_xy[i - 1]
        nt = np.linalg.norm(t)
        if nt < 1e-9:
            t = np.array([1.0, 0.0])
        else:
            t = t / nt
        n = np.array([-t[1], t[0]])

        rel = body_xy - p[None, :]
        longitudinal = rel @ t
        lateral = rel @ n
        mask = (np.abs(longitudinal) <= slab_half) & (np.abs(lateral) <= lateral_gate)
        local = body[mask]
        local_lat = lateral[mask]
        if len(local) < 40:
            d = (longitudinal / max(slab_half, 1e-9)) ** 2 + (lateral / max(lateral_gate, 1e-9)) ** 2
            take = min(260, len(body))
            idx = np.argpartition(d, take - 1)[:take]
            local = body[idx]
            local_lat = lateral[idx]

        z = local[:, 2]
        w = density_weights_2d(local_lat, z, bins=13)

        left = weighted_quantile(local_lat, 0.08, w)
        right = weighted_quantile(local_lat, 0.92, w)
        lat_center = (left + right) * 0.5
        half_width = max((right - left) * 0.5, lateral_gate * 0.18)

        top = weighted_quantile(z, 0.90, w)
        bottom_visible = weighted_quantile(z, 0.10, w)
        visible_h = max(top - bottom_visible, 1e-6)
        expected_h = max(2.0 * half_width * aspect_h_over_w, visible_h)

        # Belly missing repair: if visible lower surface is too high or sparse,
        # extend the ellipse downward by the section aspect prior.
        lower_band = local[z <= np.percentile(z, 25)]
        upper_band = local[z >= np.percentile(z, 75)]
        lower_sparse = len(lower_band) < 0.45 * max(len(upper_band), 1)
        if lower_sparse or visible_h < expected_h * 0.78:
            bottom = top - expected_h
        else:
            bottom = bottom_visible
        z_center = (top + bottom) * 0.5

        # Keep head/tail from dropping wildly when local sections are tiny.
        if not np.isfinite(z_center):
            z_center = last_z
        z_center = 0.72 * z_center + 0.28 * last_z
        last_z = z_center
        xy_center = p + n * lat_center
        out.append([xy_center[0], xy_center[1], z_center])

        if return_ellipses:
            half_height = max((top - bottom) * 0.5, 1e-6)
            theta = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
            lat = lat_center + half_width * np.cos(theta)
            zz = z_center + half_height * np.sin(theta)
            xy = p[None, :] + lat[:, None] * n[None, :]
            ellipse_pts.extend(np.column_stack([xy, zz]).tolist())

    centerline = smooth(np.asarray(out), 2)
    ellipses = np.asarray(ellipse_pts, dtype=np.float64) if ellipse_pts else np.empty((0, 3))
    return (centerline, ellipses) if return_ellipses else centerline


def body_centerline(parts: dict[str, np.ndarray], count: int = 28) -> np.ndarray:
    return semantic_top_medial_centerline(parts, count=count)


def leg_centerline(pts: np.ndarray, count: int = 10) -> np.ndarray:
    if len(pts) < 10:
        return np.empty((0, 3))
    z_top = float(np.percentile(pts[:, 2], 96))
    z_bot = float(np.percentile(pts[:, 2], 2))
    zs = np.linspace(z_top, z_bot, count)
    bw = max((z_top - z_bot) / max(count - 1, 1) * 0.85, 0.018)
    out = []
    last = None
    for z in zs:
        local = pts[np.abs(pts[:, 2] - z) <= bw]
        if len(local) < 6:
            local = pts[np.abs(pts[:, 2] - z) <= bw * 1.8]
        if len(local) < 4:
            if last is not None:
                out.append([last[0], last[1], z])
            continue
        x = float(np.median(local[:, 0]))
        y = float(np.median(local[:, 1]))
        last = np.array([x, y, z])
        out.append(last.tolist())
    if len(out) < 2:
        return np.empty((0, 3))
    return smooth(np.asarray(out), 1)


def load_semantic_sample(root: Path, sid: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    sample = root / sid
    full = load_xyz(sample / f"{sid}.txt")
    ann = sample / "Annotations"
    parts = {}
    for name in BODY_PARTS + EAR_PARTS + LEG_PARTS:
        candidates = [ann / f"{name}_{sid}.txt", ann / f"{name}_1.txt"]
        candidates.extend(sorted(ann.glob(f"{name}_*.txt")))
        for p in candidates:
            if p.exists():
                parts[name] = load_xyz(p)
                break
    return full, parts


def write_colored_ply(path: Path, cloud: np.ndarray, body: np.ndarray, legs: dict[str, np.ndarray], ellipses: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if len(cloud):
        idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 35000)).astype(int)
        for p in cloud[idx]:
            rows.append((*p, 170, 170, 170))
    for p in body:
        rows.append((*p, 230, 0, 0))
    colors = {
        "leftbehindleg": (255, 160, 0),
        "rightbehindleg": (255, 210, 0),
        "leftleg": (0, 150, 255),
        "rightleg": (0, 210, 255),
    }
    for name, pts in legs.items():
        c = colors.get(name, (255, 120, 0))
        for p in pts:
            rows.append((*p, *c))
    if ellipses is not None and len(ellipses):
        for p in ellipses:
            rows.append((*p, 0, 210, 70))
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(rows)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for r in rows:
            f.write("%.8f %.8f %.8f %d %d %d\n" % r)


def fit_view(points: np.ndarray, w: int, h: int, axes: tuple[int, int]) -> tuple[float, np.ndarray]:
    p = points[:, axes]
    mn = p.min(axis=0)
    mx = p.max(axis=0)
    span = np.maximum(mx - mn, 1e-9)
    scale = min((w - 54) / span[0], (h - 54) / span[1])
    offset = np.array([27, 27], dtype=np.float64) - mn * scale
    return float(scale), offset


def to_img(points: np.ndarray, scale: float, offset: np.ndarray, axes: tuple[int, int], h: int) -> np.ndarray:
    p = points[:, axes] * scale + offset
    out = np.empty_like(p, dtype=np.int32)
    out[:, 0] = np.round(p[:, 0]).astype(np.int32)
    out[:, 1] = np.round(h - 1 - p[:, 1]).astype(np.int32)
    return out


def draw_chain(img: np.ndarray, pts: np.ndarray, scale: float, offset: np.ndarray, axes: tuple[int, int], color: tuple[int, int, int], label_every: int = 0) -> None:
    if len(pts) == 0:
        return
    pp = to_img(pts, scale, offset, axes, img.shape[0])
    for a, b in zip(pp[:-1], pp[1:]):
        cv2.line(img, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
    for i, p in enumerate(pp):
        cv2.circle(img, tuple(p), 3, (255, 40, 255) if color == (0, 0, 230) else color, -1, cv2.LINE_AA)
        if label_every and i % label_every == 0:
            cv2.putText(img, str(i + 1), tuple(p + np.array([4, -4])), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)


def render(sid: str, cloud: np.ndarray, body: np.ndarray, legs: dict[str, np.ndarray], out: Path, ellipses: np.ndarray | None = None) -> None:
    w, h = 560, 390
    panels = []
    specs = [("top X-Y", (0, 1)), ("side X-Z", (0, 2)), ("front Y-Z", (1, 2))]
    for title, axes in specs:
        img = np.full((h, w, 3), 255, np.uint8)
        scale, offset = fit_view(cloud, w, h, axes)
        idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 28000)).astype(int)
        pix = to_img(cloud[idx], scale, offset, axes, h)
        ok = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        pix = pix[ok]
        img[pix[:, 1], pix[:, 0]] = (180, 180, 180)
        for x in range(45, w, 70):
            cv2.line(img, (x, 0), (x, h), (235, 235, 235), 1)
        for y in range(45, h, 70):
            cv2.line(img, (0, y), (w, y), (235, 235, 235), 1)
        draw_chain(img, body, scale, offset, axes, (0, 0, 230), label_every=4)
        if ellipses is not None and len(ellipses):
            ep = to_img(ellipses, scale, offset, axes, h)
            ok_e = (ep[:, 0] >= 0) & (ep[:, 0] < w) & (ep[:, 1] >= 0) & (ep[:, 1] < h)
            ep = ep[ok_e]
            for p in ep:
                cv2.circle(img, tuple(p), 1, (0, 180, 40), -1, cv2.LINE_AA)
        leg_colors = {
            "leftbehindleg": (0, 165, 255),
            "rightbehindleg": (0, 210, 255),
            "leftleg": (255, 145, 0),
            "rightleg": (255, 200, 0),
        }
        for name, pts in legs.items():
            draw_chain(img, pts, scale, offset, axes, leg_colors.get(name, (0, 165, 255)))
        cv2.putText(img, f"{sid} {title}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "gray: cloud  green: ellipse sections  red: ellipse centers  colored: semantic legs", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (65, 65, 65), 1, cv2.LINE_AA)
        panels.append(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate(panels, axis=1))


def iter_ids(root: Path, count: int) -> list[str]:
    ids = [p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(ids, key=lambda s: int(s))[:count]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(r"E:/PTv3_300_4leg_4ear"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--count", type=int, default=10)
    args = ap.parse_args()

    for sid in iter_ids(args.root, args.count):
        full, raw_parts = load_semantic_sample(args.root, sid)
        aligned, parts = transform_parts(full, raw_parts)
        body, ellipses = semantic_top_medial_centerline(parts, count=28, return_ellipses=True)
        legs = {name: leg_centerline(parts[name], count=10) for name in LEG_PARTS if name in parts}
        save_xyz(args.output / "body_centerline" / f"{sid}_body28.txt", body)
        save_xyz(args.output / "ellipse_sections" / f"{sid}_ellipse_points.txt", ellipses)
        for name, pts in legs.items():
            save_xyz(args.output / "leg_centerlines" / f"{sid}_{name}.txt", pts)
        write_colored_ply(args.output / "ply" / f"{sid}_semantic_skeleton.ply", aligned, body, legs, ellipses)
        render(sid, aligned, body, legs, args.output / "visualizations" / f"{sid}_semantic_skeleton.png", ellipses)
        print(f"[ok] {sid}: body={len(body)} legs={','.join(f'{k}:{len(v)}' for k,v in legs.items())}")


if __name__ == "__main__":
    main()
