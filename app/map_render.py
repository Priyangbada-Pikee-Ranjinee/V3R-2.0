"""Draw the live top-down rescue map as an image: coloured points, flight path, target pins.

Pure numpy + OpenCV (no Tk), so it is fast for 100k points and testable without a screen.
X points right, Y points up (the worker's level frame seen from above).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

# BGR colours per rescue category (same hues as the Blender pins).
CATEGORY_BGR = {
    "human": (20, 20, 255),
    "animal": (0, 165, 255),
    "tree": (50, 190, 25),
    "vehicle": (255, 115, 40),
    "boat": (230, 215, 0),
    "building": (200, 190, 185),
    "hazard": (230, 60, 200),
    "other": (60, 230, 230),
}
_BACKGROUND = (22, 11, 6)  # BGR of #060b16
_GRID = (74, 44, 28)
_TEXT = (198, 160, 138)
_MARGIN = 0.08
_NICE_STEPS = (1, 2, 5)


@dataclass(frozen=True)
class MapTransform:
    """World (x, y) -> pixel mapping of one rendered map."""

    scale: float
    x0: float
    y0: float
    height: int

    def to_pixel(self, x: float, y: float) -> tuple[int, int]:
        """Return the pixel of a world point."""
        return int(round((x - self.x0) * self.scale)), int(round(self.height - (y - self.y0) * self.scale))

    def to_world(self, px: int, py: int) -> tuple[float, float]:
        """Return the world point under a pixel."""
        return px / self.scale + self.x0, (self.height - py) / self.scale + self.y0


@dataclass(frozen=True)
class View:
    """A user zoom/pan: world point at the image centre and zoom relative to fit-all (1 = fit)."""

    cx: float
    cy: float
    zoom: float


@dataclass(frozen=True)
class Overlay:
    """Rescue extras drawn on the map: base point, range circle, scale picks, obstacle mask."""

    base: tuple[float, float] = (0.0, 0.0)
    range_units: float = 0.0  # radius in map units; 0 = no circle
    picks: tuple[tuple[float, float], ...] = ()
    obstacles: NDArray[np.bool_] | None = None  # (rows, cols), row 0 = lowest y
    obstacle_origin: tuple[float, float] = (0.0, 0.0)
    obstacle_cell: float = 0.0


@dataclass(frozen=True)
class Pin:
    """One target pin to draw."""

    target_id: int
    category: str
    x: float
    y: float


def fit(points: NDArray[np.float32], extra: list[tuple[float, float]], width: int, height: int) -> MapTransform:
    """Return the transform that fits all points and extra (x, y) positions into the image."""
    xs = np.concatenate([points[:, 0], [p[0] for p in extra]]) if len(points) or extra else np.array([0.0, 1.0])
    ys = np.concatenate([points[:, 1], [p[1] for p in extra]]) if len(points) or extra else np.array([0.0, 1.0])
    span_x, span_y = max(float(np.ptp(xs)), 1e-6), max(float(np.ptp(ys)), 1e-6)
    scale = min(width / span_x, height / span_y) * (1.0 - 2 * _MARGIN)
    x0 = float(xs.min()) - (width / scale - span_x) / 2
    y0 = float(ys.min()) - (height / scale - span_y) / 2
    return MapTransform(scale, x0, y0, height)


def zoomed(base: MapTransform, view: View, width: int, height: int) -> MapTransform:
    """Return the transform that shows view.cx/cy at the centre at view.zoom times the fit-all scale."""
    scale = base.scale * view.zoom
    return MapTransform(scale, view.cx - width / (2 * scale), view.cy - height / (2 * scale), height)


def render(
    points: NDArray[np.float32],
    colors: NDArray[np.uint8],
    path: NDArray[np.float32],
    pins: list[Pin],
    size: tuple[int, int],
    selected: int | None = None,
    units: str = "m",
    view: View | None = None,
    overlay: Overlay | None = None,
) -> tuple[NDArray[np.uint8], MapTransform]:
    """Return the BGR map image and its transform."""
    width, height = size
    image = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    transform = fit(points, [(p.x, p.y) for p in pins] + [tuple(c[:2]) for c in path], width, height)
    if view is not None:
        transform = zoomed(transform, view, width, height)
    if not len(points) and not pins:
        _centred_text(image, "Waiting for the first 3D window...")
        return image, transform
    step = _grid(image, transform)
    if len(points):
        _splat(image, points, colors, transform)
    if overlay is not None and overlay.obstacles is not None:
        _obstacles(image, overlay, transform)
    if len(path) > 1:
        line = np.array([transform.to_pixel(float(c[0]), float(c[1])) for c in path], np.int32)
        cv2.polylines(image, [line], False, (140, 90, 30), 6, cv2.LINE_AA)
        cv2.polylines(image, [line], False, (248, 189, 56), 2, cv2.LINE_AA)
        cv2.circle(image, tuple(line[-1]), 6, (248, 189, 56), -1, cv2.LINE_AA)
    if overlay is not None:
        _rescue_marks(image, overlay, transform)
    for pin in pins:
        _draw_pin(image, transform.to_pixel(pin.x, pin.y), pin, pin.target_id == selected)
    _scale_bar(image, transform, step, units)
    return image, transform


def _obstacles(image: NDArray[np.uint8], overlay: Overlay, transform: MapTransform) -> None:
    """Tint obstacle cells (buildings, walls, trees, rubble from the mesh) dark red."""
    mask = overlay.obstacles
    assert mask is not None
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return
    tint = image.copy()
    cell = overlay.obstacle_cell
    for row, col in zip(rows, cols, strict=True):
        x0, y0 = overlay.obstacle_origin[0] + col * cell, overlay.obstacle_origin[1] + row * cell
        p0, p1 = transform.to_pixel(x0, y0 + cell), transform.to_pixel(x0 + cell, y0)
        cv2.rectangle(tint, p0, p1, (40, 40, 150), -1)
    cv2.addWeighted(tint, 0.45, image, 0.55, 0, dst=image)


def _rescue_marks(image: NDArray[np.uint8], overlay: Overlay, transform: MapTransform) -> None:
    """Draw the rescue base (white cross), the range circle and the scale picks."""
    base = transform.to_pixel(*overlay.base)
    if overlay.range_units > 0:
        radius = int(round(overlay.range_units * transform.scale))
        cv2.circle(image, base, radius, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(image, base, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)
    cv2.putText(image, "BASE", (base[0] + 10, base[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    pixels = [transform.to_pixel(*p) for p in overlay.picks]
    for pixel in pixels:
        cv2.circle(image, pixel, 6, (0, 255, 255), 2, cv2.LINE_AA)
    if len(pixels) == 2:
        cv2.line(image, pixels[0], pixels[1], (0, 255, 255), 2, cv2.LINE_AA)


def _splat(image: NDArray[np.uint8], points: NDArray, colors: NDArray, transform: MapTransform) -> None:
    """Draw points as 2x2 pixel dots so the map looks solid rather than sparse."""
    height, width = image.shape[:2]
    px = ((points[:, 0] - transform.x0) * transform.scale).astype(int)
    py = (height - (points[:, 1] - transform.y0) * transform.scale).astype(int)
    bgr = colors[:, ::-1]
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = px + dx, py + dy
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        image[y[inside], x[inside]] = bgr[inside]


def _nice_step(span: float) -> float:
    """Return a 1/2/5 x 10^n grid step giving roughly 6 lines across span."""
    raw = span / 6.0
    power = 10 ** np.floor(np.log10(max(raw, 1e-9)))
    return float(next((n * power for n in _NICE_STEPS if n * power >= raw), 10 * power))


def _grid(image: NDArray[np.uint8], transform: MapTransform) -> float:
    """Draw grid lines every nice step and return the step in world units."""
    height, width = image.shape[:2]
    step = _nice_step(width / transform.scale)
    x_world, _ = transform.to_world(0, 0)
    for k in range(int(np.floor(x_world / step)), int(np.ceil((x_world + width / transform.scale) / step)) + 1):
        x = transform.to_pixel(k * step, 0)[0]
        cv2.line(image, (x, 0), (x, height), _GRID, 1)
    _, y_world = transform.to_world(0, height)
    for k in range(int(np.floor(y_world / step)), int(np.ceil((y_world + height / transform.scale) / step)) + 1):
        y = transform.to_pixel(0, k * step)[1]
        cv2.line(image, (0, y), (width, y), _GRID, 1)
    return step


def _scale_bar(image: NDArray[np.uint8], transform: MapTransform, step: float, units: str) -> None:
    """Draw a scale bar of one grid step in the bottom-left corner."""
    height = image.shape[0]
    length = int(round(step * transform.scale))
    x0, y0 = 16, height - 18
    cv2.rectangle(image, (x0 - 6, y0 - 22), (x0 + length + 70, y0 + 8), _BACKGROUND, -1)
    cv2.line(image, (x0, y0), (x0 + length, y0), (235, 237, 230), 3)
    for x in (x0, x0 + length):
        cv2.line(image, (x, y0 - 6), (x, y0 + 4), (235, 237, 230), 2)
    text = f"{step:g} {'m' if units == 'm' else 'units'}"
    cv2.putText(image, text, (x0 + length + 8, y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 237, 230), 1, cv2.LINE_AA)


def _centred_text(image: NDArray[np.uint8], text: str) -> None:
    """Write a message in the middle of an empty map."""
    height, width = image.shape[:2]
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
    cv2.putText(
        image, text, ((width - w) // 2, (height + h) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _TEXT, 1, cv2.LINE_AA
    )


def _draw_pin(image: NDArray[np.uint8], centre: tuple[int, int], pin: Pin, selected: bool) -> None:
    """Draw a glowing pin with an id badge; the selected pin gets a white ring."""
    colour = CATEGORY_BGR.get(pin.category, (200, 200, 200))
    glow = image.copy()
    cv2.circle(glow, centre, 22 if selected else 16, colour, -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, image, 0.65, 0, dst=image)
    if selected:
        cv2.circle(image, centre, 17, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(image, centre, 9, colour, -1, cv2.LINE_AA)
    cv2.circle(image, centre, 9, (255, 255, 255), 2, cv2.LINE_AA)
    text = f"{pin.category[0].upper()}{pin.target_id}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x, y = centre[0] + 13, centre[1] - 13
    cv2.rectangle(image, (x - 3, y - h - 4), (x + w + 3, y + 4), colour, -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def nearest_pin(pins: list[Pin], transform: MapTransform, px: int, py: int, radius_px: int = 15) -> int | None:
    """Return the id of the pin under a click, or None."""
    best, best_distance = None, float(radius_px)
    for pin in pins:
        cx, cy = transform.to_pixel(pin.x, pin.y)
        distance = float(np.hypot(cx - px, cy - py))
        if distance <= best_distance:
            best, best_distance = pin.target_id, distance
    return best
