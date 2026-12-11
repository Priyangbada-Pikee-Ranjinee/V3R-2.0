"""Interactive live map widget: mouse-wheel zoom at the cursor, drag to pan, click a pin to select.

Draws with app.map_render into a Tk label. The widget never changes its own size from the image
it shows, so the layout around it stays still.
"""

from __future__ import annotations

import base64
import tkinter as tk
from collections.abc import Callable

import cv2

from app.map_render import MapTransform, Overlay, Pin, View, nearest_pin, render
from app.state import LiveRun

_ZOOM_STEP = 1.25
_MIN_ZOOM, _MAX_ZOOM = 1.0, 60.0
_DRAG_START_PX = 4


class MapView:
    """The live top-down map and its zoom/pan/selection state."""

    def __init__(
        self,
        parent: tk.Misc,
        on_pick: Callable[[int], None],
        on_point: Callable[[str, float, float], None] | None = None,
    ) -> None:
        """Create the map; on_pick(target_id) on a pin click; on_point(kind, x, y) for base/scale clicks.

        Right-click sends on_point("base", x, y). After point_mode("scale"), the next left clicks
        send on_point("scale", x, y) instead of selecting pins.
        """
        self.label = tk.Label(parent, bg="#0f1419", cursor="fleur", bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        self.on_pick, self.on_point = on_pick, on_point
        self.overlay: Overlay | None = None
        self.keep: Callable[[Pin], bool] | None = None  # e.g. the range filter
        self.mode = ""
        self.view: View | None = None
        self.transform: MapTransform | None = None
        self.hidden: set[str] = set()
        self.dirty = True
        self._drag: tuple[int, int, float, float] | None = None
        self._pins: list[Pin] = []
        self._moved = False
        self.label.bind("<Configure>", lambda _e: self.mark())
        self.label.bind("<ButtonPress-1>", self._press)
        self.label.bind("<B1-Motion>", self._motion)
        self.label.bind("<ButtonRelease-1>", self._release)
        self.label.bind("<Button-3>", lambda e: self._point("base", e.x, e.y))
        self.label.bind("<MouseWheel>", lambda e: self.zoom_at(_ZOOM_STEP if e.delta > 0 else 1 / _ZOOM_STEP, e.x, e.y))
        self.label.bind("<Button-4>", lambda e: self.zoom_at(_ZOOM_STEP, e.x, e.y))
        self.label.bind("<Button-5>", lambda e: self.zoom_at(1 / _ZOOM_STEP, e.x, e.y))

    def mark(self) -> None:
        """Ask for a redraw at the next opportunity."""
        self.dirty = True

    def pins(self, live: LiveRun) -> list[Pin]:
        """Return the pins of visible categories."""
        return [p for p in live.pins() if p.category not in self.hidden and (self.keep is None or self.keep(p))]

    def draw(self, live: LiveRun, selected: int | None) -> None:
        """Render the map at the label's current size."""
        width, height = max(self.label.winfo_width(), 200), max(self.label.winfo_height(), 150)
        points, colors, path = live.arrays()
        self._pins = self.pins(live)
        image, self.transform = render(
            points, colors, path, self._pins, (width, height), selected, live.units or "m", self.view, self.overlay
        )
        ok, png = cv2.imencode(".png", image)
        if ok:
            self._photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"), format="png")
            self.label.config(image=self._photo)
        self.dirty = False

    def zoom_at(self, factor: float, px: int, py: int) -> None:
        """Zoom by factor keeping the world point under pixel (px, py) in place."""
        if self.transform is None:
            return
        base_zoom = self.view.zoom if self.view else 1.0
        zoom = min(max(base_zoom * factor, _MIN_ZOOM), _MAX_ZOOM)
        if zoom == _MIN_ZOOM:
            self.fit()
            return
        wx, wy = self.transform.to_world(px, py)
        width, height = self.label.winfo_width(), self.label.winfo_height()
        real = zoom / base_zoom
        cx_old, cy_old = self.transform.to_world(width // 2, height // 2)
        self.view = View(wx + (cx_old - wx) / real, wy + (cy_old - wy) / real, zoom)
        self.mark()

    def zoom_centre(self, factor: float) -> None:
        """Zoom in or out around the middle of the map (for the + / - buttons)."""
        self.zoom_at(factor, self.label.winfo_width() // 2, self.label.winfo_height() // 2)

    def fit(self) -> None:
        """Show the whole map again."""
        self.view = None
        self.mark()

    def focus(self, x: float, y: float, zoom: float = 6.0) -> None:
        """Centre the map on a world point at a close zoom."""
        self.view = View(x, y, max(zoom, self.view.zoom if self.view else 1.0))
        self.mark()

    def _press(self, event: tk.Event) -> None:
        if self.transform is None:
            return
        cx, cy = self.transform.to_world(self.label.winfo_width() // 2, self.label.winfo_height() // 2)
        self._drag, self._moved = (event.x, event.y, cx, cy), False

    def _motion(self, event: tk.Event) -> None:
        if self._drag is None or self.transform is None:
            return
        x0, y0, cx, cy = self._drag
        if abs(event.x - x0) + abs(event.y - y0) < _DRAG_START_PX and not self._moved:
            return
        self._moved = True
        scale = self.transform.scale
        zoom = self.view.zoom if self.view else 1.0
        self.view = View(cx - (event.x - x0) / scale, cy + (event.y - y0) / scale, zoom)
        self.mark()

    def point_mode(self, mode: str) -> None:
        """Make the next left clicks report map points ('scale', 'base') instead of picking pins."""
        self.mode = mode
        self.label.config(cursor="crosshair" if mode else "fleur")

    def _point(self, kind: str, px: int, py: int) -> None:
        if self.transform is not None and self.on_point is not None:
            self.on_point(kind, *self.transform.to_world(px, py))

    def _release(self, event: tk.Event) -> None:
        if not self._moved and self.mode:
            self._point(self.mode, event.x, event.y)
        elif not self._moved and self.transform is not None:
            tid = nearest_pin(self._pins, self.transform, event.x, event.y)
            if tid is not None:
                self.on_pick(tid)
        self._drag = None
