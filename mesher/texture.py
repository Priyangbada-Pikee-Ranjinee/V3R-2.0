"""Colour a mesh from full-resolution frames: per-face best view, occlusion-checked.

For every face and every camera: back-face and frustum cull, reject the view when the face is
hidden (its camera depth disagrees with the observed depth map), score the rest by how squarely
the camera sees the face times the depth confidence, keep the best view, and sample the colour
at the face's three projected corners in that full-resolution image. Per-face colours are then
averaged onto the vertices. NumPy only, vectorised over faces (no GL context needed).
After V3RSEMG texture_project.py (Waechter et al., "Let There Be Color!", ECCV 2014).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_EPS = 1e-9


@dataclass(frozen=True)
class View:
    """One camera: full-res image, camera-to-world, full-res intrinsics, and its depth/conf maps."""

    image: NDArray[np.uint8]
    c2w: NDArray[np.float64]
    K: NDArray[np.float64]
    depth: NDArray[np.float32]
    conf: NDArray[np.float32]


@dataclass(frozen=True)
class TextureInfo:
    """How well the views covered the mesh."""

    faces: int
    views: int
    unassigned: int
    mean_incidence: float


def project_colors(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
    views: list[View],
    max_angle_deg: float,
    depth_tolerance: float,
) -> tuple[NDArray[np.uint8], TextureInfo]:
    """Return per-vertex colours (V,3) and coverage info for the mesh seen by the views."""
    corners = vertices[faces]
    centroids = corners.mean(axis=1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + _EPS
    cos_limit = float(np.cos(np.deg2rad(max_angle_deg)))
    best_score = np.full(len(faces), -1.0)
    best_view = np.full(len(faces), -1, dtype=np.int64)
    best_incidence = np.zeros(len(faces))
    for index, view in enumerate(views):
        score, incidence = _view_scores(centroids, normals, view, cos_limit, depth_tolerance)
        better = score > best_score
        best_score[better], best_view[better], best_incidence[better] = score[better], index, incidence[better]
    face_colors = np.full((len(faces), 3), 128.0)
    for index, view in enumerate(views):
        chosen = np.nonzero(best_view == index)[0]
        if len(chosen):
            face_colors[chosen] = _sample_corners(corners[chosen], view)
    vertex_colors = _faces_to_vertices(len(vertices), faces, face_colors)
    assigned = best_view >= 0
    info = TextureInfo(
        len(faces),
        len(views),
        int((~assigned).sum()),
        float(best_incidence[assigned].mean()) if assigned.any() else 0.0,
    )
    return vertex_colors, info


def _view_scores(
    centroids: NDArray, normals: NDArray, view: View, cos_limit: float, tolerance: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return each face's score in this view (-1 where unusable) and its incidence cosine."""
    height, width = view.image.shape[:2]
    u, v, z = _project(centroids, view.c2w, view.K)
    visible = (z > _EPS) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    to_camera = view.c2w[:3, 3][None] - centroids
    to_camera /= np.linalg.norm(to_camera, axis=1, keepdims=True) + _EPS
    incidence = np.einsum("ij,ij->i", normals, to_camera)
    visible &= np.abs(incidence) >= cos_limit
    depth_h, depth_w = view.depth.shape
    du = np.clip(np.round(u * depth_w / width).astype(np.int64), 0, depth_w - 1)
    dv = np.clip(np.round(v * depth_h / height).astype(np.int64), 0, depth_h - 1)
    observed = view.depth[dv, du]
    visible &= np.isfinite(observed) & (observed > 0) & (np.abs(z - observed) <= tolerance * np.maximum(observed, _EPS))
    confidence = view.conf[dv, du].astype(np.float64)
    score = np.where(visible, np.abs(incidence) * np.maximum(confidence, _EPS), -1.0)
    return score, np.abs(incidence)


def _project(points: NDArray, c2w: NDArray, intrinsics: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return pixel u, v and camera z-depth of world points."""
    camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
    z = camera[..., 2]
    safe = np.where(np.abs(z) > _EPS, z, _EPS)
    u = intrinsics[0, 0] * camera[..., 0] / safe + intrinsics[0, 2]
    v = intrinsics[1, 1] * camera[..., 1] / safe + intrinsics[1, 2]
    return u, v, z


def _sample_corners(corners: NDArray, view: View) -> NDArray[np.float64]:
    """Return the mean colour at the three projected corners (and the centroid) of each face."""
    height, width = view.image.shape[:2]
    samples = np.concatenate([corners, corners.mean(axis=1, keepdims=True)], axis=1)
    u, v, _ = _project(samples, view.c2w, view.K)
    ui = np.clip(np.round(u).astype(np.int64), 0, width - 1)
    vi = np.clip(np.round(v).astype(np.int64), 0, height - 1)
    return view.image[vi, ui].astype(np.float64).mean(axis=1)


def _faces_to_vertices(count: int, faces: NDArray, face_colors: NDArray) -> NDArray[np.uint8]:
    """Average the colours of the faces around each vertex."""
    total = np.zeros((count, 3))
    hits = np.zeros(count)
    for corner in range(3):
        np.add.at(total, faces[:, corner], face_colors)
        np.add.at(hits, faces[:, corner], 1.0)
    hits[hits == 0] = 1.0
    return np.clip(np.round(total / hits[:, None]), 0, 255).astype(np.uint8)
