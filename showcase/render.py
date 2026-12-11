"""Point-cloud film renderer, copied from Solv3R's examples/render_video.py (Apache-2.0,
https://github.com/ubc-vision/solv3r, (c) the Solv3R authors) so V3R can render the same look:
point splats sized by local spacing, a z-buffer at twice the size, eye-dome lighting, camera frustums.
Only formatting was kept as is; V3R's own additions (rescue pins) live in showcase/film.py.
"""

# ruff: noqa
# fmt: off
import math

import numpy as np
import torch


def frame_scene(xyz, c2w, aerial=False):
    """Centre, up, the horizontal direction from the centre towards the cameras, and how far the cameras look down (deg).

    Up is the cameras' average up, or for aerial captures the normal of the dominant plane of the points (towards the
    cameras). Without cameras: the first camera's frame."""
    center = np.median(xyz, 0)
    if c2w is None:
        return center, np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.0
    look, cam_up = c2w[:, :3, 2].mean(0), -c2w[:, :3, 1].mean(0)
    look, cam_up = look / np.linalg.norm(look), cam_up / np.linalg.norm(cam_up)
    up = cam_up
    if aerial:
        sub = xyz[:: max(1, len(xyz) // 50000)]
        up = np.linalg.svd(sub - sub.mean(0), full_matrices=False)[2][-1]
        up = up if up @ (c2w[:, :3, 3].mean(0) - center) > 0 else -up
    back = -look - up * (-look @ up)
    if np.linalg.norm(back) < 0.3:                                  # straight down: stand behind the image's top edge
        back = -cam_up - up * (-cam_up @ up)
    return center, up, back / np.linalg.norm(back), math.degrees(math.asin(float(np.clip(-look @ up, -1, 1))))


def fit_distance(xyz, center, view, up, size, fov, yaws, fill=0.85, q=0.97):
    """Distance from the centre along `view` (rotated by each of `yaws` about up) at which the central q of the points
    stays within `fill` of the frame."""
    sub = xyz[:: max(1, len(xyz) // 50000)] - center
    tx = math.tan(math.radians(fov) / 2) * fill
    ty = tx * size[1] / size[0]
    need = 0.0
    for yaw in yaws:
        fwd = -rotate(view, up, yaw)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        p = sub @ np.stack([right, np.cross(fwd, right), fwd]).T
        need = max(need, float(np.quantile(np.maximum(np.abs(p[:, 0]) / tx, np.abs(p[:, 1]) / ty) - p[:, 2], q)))
    return need


def rotate(v, axis, deg):
    """Rodrigues rotation of v about a unit axis."""
    t = math.radians(deg)
    return v * math.cos(t) + np.cross(axis, v) * math.sin(t) + axis * (axis @ v) * (1 - math.cos(t))


def point_spacing(xyz, m=200000):
    """Distance between neighbouring points around each point: the median over the cloud (from a subset, rescaled for
    points on surfaces), adjusted by the point count of the surrounding voxel, within 0.5-8 times the median."""
    from scipy.spatial import cKDTree

    sub = xyz[np.random.default_rng(0).choice(len(xyz), min(m, len(xyz)), replace=False)]
    median = float(np.median(cKDTree(sub).query(sub, k=2)[0][:, 1])) * math.sqrt(len(sub) / len(xyz))
    cell = np.floor(xyz / (16 * median)).astype(np.int64)
    cell -= cell.min(0)
    key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
    _, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
    return np.clip(16 * median / np.sqrt(count[inverse]), 0.5 * median, 8 * median).astype(np.float32)


def render(xyz, rgb, spacing, eye, target, up, size, fov, point, edl, background, chunk=2 ** 23):
    """Point splats with a z-buffer at twice the size (the caller averages the frame down).  Each point covers a disc
    `point` times its local point spacing wide at its depth, so surfaces stay closed near and far, and eye-dome lighting
    darkens depth edges.  The points are splatted in chunks, so the memory does not grow with the size of the cloud."""
    W, H = size[0] * 2, size[1] * 2
    f = 0.5 * W / math.tan(math.radians(fov) / 2)
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = torch.tensor(np.stack([right, down, fwd]), dtype=torch.float32, device=xyz.device)
    p = (xyz - torch.tensor(eye, dtype=torch.float32, device=xyz.device)) @ R.T
    keep = p[:, 2] > 1e-3
    p, col, spacing = p[keep], rgb[keep], spacing[keep]
    best = torch.full((H * W,), 2 ** 62, dtype=torch.long, device=xyz.device)
    zmax = p[:, 2].max() if len(p) else 1.0
    radius = (0.5 * point * f * spacing / p[:, 2]).round().clamp(1, 12).long()    # splat radius in render pixels
    for r in radius.unique().tolist():
        du, dv = torch.meshgrid(torch.arange(-r, r + 1, device=xyz.device), torch.arange(-r, r + 1, device=xyz.device), indexing="ij")
        disc = (du ** 2 + dv ** 2) <= r * r + 1
        du, dv = du[disc], dv[disc]
        ids = torch.nonzero(radius == r).squeeze(1)
        for s in range(0, len(ids), max(1, chunk // len(du))):
            sub = ids[s:s + max(1, chunk // len(du))]
            q = p[sub]
            u = (f * q[:, 0] / q[:, 2] + W / 2).round().long()
            v = (f * q[:, 1] / q[:, 2] + H / 2).round().long()
            uu, vv = (u[:, None] + du).reshape(-1), (v[:, None] + dv).reshape(-1)
            idx = sub.repeat_interleave(len(du))
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            pix, idx = (vv * W + uu)[ok], idx[ok]
            key = (p[idx, 2] / zmax * (2 ** 29 - 1)).long() * 2 ** 32 + idx   # nearest point wins, ties by index
            best.scatter_reduce_(0, pix, key, "amin")
    hit = best < 2 ** 62
    img = torch.tensor(background, dtype=torch.float32, device=xyz.device).repeat(H * W, 1)
    img[hit] = col[best[hit] % 2 ** 32].float()
    if edl > 0:                                                    # eye-dome lighting on the log depth
        logz = torch.full((H * W,), math.log2(float(zmax) * 8), device=xyz.device)
        logz[hit] = torch.log2(p[best[hit] % 2 ** 32, 2])
        logz = logz.reshape(H, W)
        response = sum((logz - torch.roll(logz, sh, dims=(0, 1))).clamp(0, 1) for sh in ((0, 2), (0, -2), (2, 0), (-2, 0)))
        img[hit] *= torch.exp(-2.5 * edl * response.reshape(-1)[hit])[:, None]
    return img.reshape(H, W, 3).round().clamp(0, 255).byte().cpu().numpy(), (R.cpu().numpy(), f)


def draw_cameras(draw, c2w, aspect, eye, R, f, wh, scale, near, path):
    """Frustums (apex at the camera, image rectangle `scale` ahead) of up to 40 evenly spaced cameras, and for a video
    the path through all of them with 20 frustums along it."""
    def project(X):
        q = (np.asarray(X) - eye) @ R.T
        return q[..., 2] > near, np.stack([f * q[..., 0] / q[..., 2] + wh[0] / 2, f * q[..., 1] / q[..., 2] + wh[1] / 2], -1)

    if path:
        ok, uv = project(c2w[:, :3, 3])
        for k in range(len(c2w) - 1):
            if ok[k] and ok[k + 1]:
                draw.line([tuple(uv[k]), tuple(uv[k + 1])], fill=(200, 135, 80), width=2)
    w, h = 0.5 * scale, 0.5 * scale / aspect
    corners = np.array([[-w, -h, scale], [w, -h, scale], [w, h, scale], [-w, h, scale]])
    for k in np.unique(np.linspace(0, len(c2w) - 1, min(len(c2w), 20 if path else 40)).round().astype(int)):
        ok, uv = project(np.vstack([c2w[k, :3, 3], c2w[k, :3, 3] + corners @ c2w[k, :3, :3].T]))
        if ok.all():
            pts = [tuple(x) for x in uv]
            for c in pts[1:]:
                draw.line([pts[0], c], fill=(240, 160, 90), width=4)
            draw.line(pts[1:] + [pts[1]], fill=(240, 160, 90), width=4)
