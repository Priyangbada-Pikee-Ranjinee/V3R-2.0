"""V3R 2.0 look: deep-navy surfaces with a luminous-blue accent, ttk styles and a few custom widgets.

Pure Tk/ttk (no extra packages), so it runs on any Python with tkinter.
"""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable
from tkinter import ttk
from typing import Any

BG = "#060b16"
PANEL = "#0a1222"
CARD = "#0e1930"
LINE = "#1c2c4a"
RAISED = "#15243f"  # neutral buttons
RAISED_HOVER = "#1e335a"
TEXT = "#e8f0ff"
MUTED = "#8aa0c6"
ACCENT = "#3b82f6"  # luminous blue
ACCENT_HOVER = "#60a5fa"
ACCENT_DEEP = "#1d4ed8"
GLOW = "#38bdf8"
GOOD = "#22c55e"
BAD = "#ef4444"
WARN = "#f59e0b"
INFO = "#38bdf8"
CATEGORY_HEX = {
    "human": "#ff3b30",
    "animal": "#ffa500",
    "tree": "#34c759",
    "vehicle": "#3a8dff",
    "boat": "#19d3da",
    "building": "#b9bec8",
    "hazard": "#c83ce6",
    "other": "#e6e63c",
}
STATE_COLOURS = {
    "idle": MUTED,
    "starting": INFO,
    "loading_model": INFO,
    "anchoring": WARN,
    "mapping": GOOD,
    "stopping": WARN,
    "meshing": INFO,
    "done": GOOD,
    "failed": BAD,
}
FONT = "Segoe UI"
_FONT_CHOICES = ("Segoe UI Variable Text", "Segoe UI", "Inter", "Roboto", "DejaVu Sans", "Helvetica", "Arial")


def apply(root: tk.Tk) -> None:
    """Style the whole window (ttk widgets use the 'clam' engine so colours apply on Windows too)."""
    global FONT
    available = set(tkfont.families(root))
    FONT = next((name for name in _FONT_CHOICES if name in available), "TkDefaultFont")
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        ".",
        background=PANEL,
        foreground=TEXT,
        fieldbackground=CARD,
        bordercolor=LINE,
        font=(FONT, 10),
        troughcolor=CARD,
        lightcolor=LINE,
        darkcolor=LINE,
    )
    style.configure("TEntry", fieldbackground=CARD, foreground=TEXT, insertcolor=TEXT, padding=6)
    style.configure("TSpinbox", fieldbackground=CARD, foreground=TEXT, arrowcolor=TEXT, padding=5)
    style.configure(
        "Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=28, borderwidth=0, font=(FONT, 10)
    )
    style.configure("Treeview.Heading", background=PANEL, foreground=MUTED, relief="flat", font=(FONT, 9, "bold"))
    style.map("Treeview", background=[("selected", ACCENT_DEEP)], foreground=[("selected", "#ffffff")])
    style.map("Treeview.Heading", background=[("active", CARD)])
    style.configure("TNotebook", background=CARD, borderwidth=0, tabmargins=(8, 6, 8, 0))
    style.configure(
        "TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(12, 5), borderwidth=0, font=(FONT, 9, "bold")
    )
    style.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#ffffff")])
    style.configure("Vertical.TScrollbar", background=CARD, arrowcolor=MUTED, bordercolor=PANEL)


def label(
    parent: tk.Misc,
    text: str = "",
    size: int = 10,
    colour: str = TEXT,
    bold: bool = False,
    bg: str = PANEL,
    **kwargs: Any,
) -> tk.Label:
    """Return a themed text label."""
    weight = "bold" if bold else "normal"
    kwargs.setdefault("anchor", "w")
    return tk.Label(parent, text=text, fg=colour, bg=bg, font=(FONT, size, weight), **kwargs)


def card(parent: tk.Misc, step: str, title: str) -> tk.Frame:
    """Return a rounded-looking card with a numbered header; pack children into the returned body."""
    outer = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE)
    outer.pack(fill="x", pady=(0, 8))
    tk.Frame(outer, bg=ACCENT, height=2).pack(fill="x")  # luminous top edge
    head = tk.Frame(outer, bg=CARD)
    head.pack(fill="x", padx=12, pady=(8, 3))
    if step:
        tk.Label(head, text=step, bg=ACCENT, fg="white", font=(FONT, 9, "bold"), width=2).pack(side="left")
    label(head, title, 11, TEXT, True, bg=CARD).pack(side="left", padx=(8 if step else 0, 0))
    body = tk.Frame(outer, bg=CARD)
    body.pack(fill="x", padx=12, pady=(0, 10))
    return body


class FlatButton(tk.Button):
    """A flat button with a hover colour."""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
        colour: str = CARD,
        hover: str = LINE,
        size: int = 10,
        bold: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create the button; colour/hover are background hex colours."""
        super().__init__(
            parent,
            text=text,
            command=command,
            bg=colour,
            fg=TEXT,
            activebackground=hover,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=(FONT, size, "bold" if bold else "normal"),
            **kwargs,
        )  # type: ignore[arg-type]
        self.colour, self.hover = colour, hover
        self.bind("<Enter>", lambda _e: self.configure(bg=self.hover))
        self.bind("<Leave>", lambda _e: self.configure(bg=self.colour))

    def recolour(self, colour: str, hover: str) -> None:
        """Change the button's colours (e.g. green START -> red STOP)."""
        self.colour, self.hover = colour, hover
        self.configure(bg=colour, activebackground=hover)


class Segmented(tk.Frame):
    """A row of toggle buttons bound to a StringVar (looks like an iOS segmented control)."""

    def __init__(self, parent: tk.Misc, variable: tk.StringVar, options: list[tuple[str, str]]) -> None:
        """options: (value, label) pairs."""
        super().__init__(parent, bg=LINE, padx=2, pady=2)
        self.variable = variable
        self.buttons: dict[str, tk.Button] = {}
        for value, text in options:
            button = tk.Button(
                self,
                text=text,
                relief="flat",
                bd=0,
                cursor="hand2",
                font=(FONT, 9, "bold"),
                command=self._chooser(value),
                padx=10,
                pady=5,
            )
            button.pack(side="left", fill="x", expand=True, padx=1)
            self.buttons[value] = button
        variable.trace_add("write", lambda *_a: self._refresh())
        self._refresh()

    def _chooser(self, value: str) -> Callable[[], None]:
        """Return the click handler that selects value."""
        return lambda: self.variable.set(value)

    def _refresh(self) -> None:
        for value, button in self.buttons.items():
            chosen = value == self.variable.get()
            button.configure(
                bg=ACCENT if chosen else CARD,
                fg="white" if chosen else MUTED,
                activebackground=ACCENT if chosen else LINE,
            )


class StatTile(tk.Frame):
    """A big number with a small caption."""

    def __init__(self, parent: tk.Misc, caption: str, colour: str = TEXT) -> None:
        """Create the tile showing 0."""
        super().__init__(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE, padx=12, pady=7)
        tk.Frame(self, bg=colour if colour != TEXT else ACCENT, height=2, width=26).pack(anchor="w", pady=(0, 4))
        self.value = label(self, "0", 18, colour, True, bg=CARD)
        self.value.pack(anchor="w")
        label(self, caption.upper(), 8, MUTED, True, bg=CARD).pack(anchor="w")

    def set(self, value: object) -> None:
        """Show a new value."""
        self.value.configure(text=str(value))


class StatusPill(tk.Frame):
    """A coloured dot + state text; the dot pulses while the run is active."""

    def __init__(self, parent: tk.Misc) -> None:
        """Create the pill in the idle state."""
        super().__init__(parent, bg=CARD, padx=12, pady=6, highlightthickness=1, highlightbackground=LINE)
        self.dot = tk.Frame(self, bg=MUTED, width=11, height=11)
        self.dot.pack(side="left")
        self.text = label(self, "IDLE", 10, TEXT, True, bg=CARD)
        self.text.pack(side="left", padx=(6, 0))
        self.state, self._bright = "idle", True
        self.after(500, self._pulse)

    def set(self, state: str) -> None:
        """Show a new state."""
        self.state = state
        self.text.configure(text=state.replace("_", " ").upper())
        self.dot.configure(bg=STATE_COLOURS.get(state, MUTED))

    def _pulse(self) -> None:
        active = self.state in ("starting", "loading_model", "anchoring", "mapping", "meshing", "stopping")
        self._bright = not self._bright if active else True
        self.dot.configure(bg=STATE_COLOURS.get(self.state, MUTED) if self._bright else CARD)
        self.after(500, self._pulse)
