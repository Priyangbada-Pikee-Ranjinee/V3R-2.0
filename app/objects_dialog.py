"""The "What to find" window: tick words, add your own, set sensitivity, rebuild the detector."""

from __future__ import annotations

import subprocess
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, ttk

from app import theme
from app.objects import CATEGORIES, ObjectList, export_python, rebuild_command
from app.runner import _NO_WINDOW
from app.theme import BG, CARD, MUTED, FlatButton, label

_ON, _OFF = "[x]", "[ ]"


class ObjectsDialog:
    """A modal-ish window that edits models/objects.json and can rebuild models/yolo_rescue.onnx."""

    def __init__(self, root: tk.Tk, repo: Path, on_done: Callable[[str], None]) -> None:
        """Open the window; on_done(status_text) is called after saving or rebuilding."""
        self.repo, self.on_done = repo, on_done
        self.path = repo / "models" / "objects.json"
        self.items = ObjectList.load(self.path)
        self.window = tk.Toplevel(root, bg=BG)
        self.window.title("V3R - What to find")
        self.window.geometry("520x560")
        self.window.transient(root)
        body = tk.Frame(self.window, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        label(body, "Tick what the AI should look for (double-click a row to tick / untick)", 9, MUTED, bg=BG).pack(
            fill="x"
        )
        self.table = ttk.Treeview(body, columns=("on", "word", "category"), show="headings", height=12)
        for key, title, width in (("on", "", 40), ("word", "OBJECT", 260), ("category", "PIN COLOUR / GROUP", 150)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="w" if key == "word" else "center")
        for category, colour in theme.CATEGORY_HEX.items():
            self.table.tag_configure(category, foreground=colour)
        self.table.pack(fill="both", expand=True, pady=(4, 8))
        self.table.bind("<Double-1>", self._toggle)
        self._fill()
        self._build_add(body)
        self._build_sensitivity(body)
        buttons = tk.Frame(body, bg=BG)
        buttons.pack(fill="x", pady=(8, 0))
        FlatButton(buttons, "Save", self.save, pady=6).pack(side="left", fill="x", expand=True)
        self.rebuild_button = FlatButton(buttons, "Save + rebuild detector", self.rebuild, "#2563eb", "#3b82f6", pady=6)
        self.rebuild_button.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.note = label(body, "New words need 'rebuild' (1-2 minutes, no training).", 8, MUTED, bg=BG)
        self.note.pack(fill="x", pady=(6, 0))

    def _build_add(self, body: tk.Frame) -> None:
        row = tk.Frame(body, bg=CARD)
        row.pack(fill="x")
        label(row, " Add:", 9, MUTED, bg=CARD).pack(side="left")
        self.word_var = tk.StringVar()
        entry = ttk.Entry(row, textvariable=self.word_var, width=22)
        entry.pack(side="left", padx=4, pady=4)
        entry.bind("<Return>", lambda _e: self.add())
        self.category_var = tk.StringVar(value="other")
        ttk.Combobox(row, textvariable=self.category_var, values=CATEGORIES, width=10, state="readonly").pack(
            side="left", padx=4
        )
        FlatButton(row, "Add", self.add, padx=10, pady=2).pack(side="left", padx=4)

    def _build_sensitivity(self, body: tk.Frame) -> None:
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(8, 0))
        label(row, "Sensitivity:", 9, MUTED, bg=BG).pack(side="left")
        label(row, "find more", 8, MUTED, bg=BG).pack(side="left", padx=(8, 2))
        self.conf_var = tk.DoubleVar(value=self.items.confidence)
        ttk.Scale(row, from_=0.05, to=0.80, variable=self.conf_var, orient="horizontal", length=200).pack(side="left")
        label(row, "fewer, surer", 8, MUTED, bg=BG).pack(side="left", padx=(2, 0))
        self.conf_label = label(row, "", 9, theme.TEXT, bg=BG)
        self.conf_label.pack(side="left", padx=(8, 0))
        self.conf_var.trace_add("write", lambda *_a: self._show_conf())
        self._show_conf()

    def _show_conf(self) -> None:
        self.conf_label.config(text=f"{self.conf_var.get():.0%}")

    def _fill(self) -> None:
        self.table.delete(*self.table.get_children())
        for index, item in enumerate(self.items.objects):
            values = (_ON if item.on else _OFF, item.word, item.category)
            self.table.insert("", "end", iid=str(index), values=values, tags=(item.category,))

    def _toggle(self, _event: object) -> None:
        for iid in self.table.selection():
            item = self.items.objects[int(iid)]
            item.on = not item.on
            self.table.set(iid, "on", _ON if item.on else _OFF)

    def add(self) -> None:
        """Add the typed word with the chosen group."""
        try:
            self.items.add(self.word_var.get(), self.category_var.get())
        except ValueError as exc:
            messagebox.showwarning("V3R", str(exc), parent=self.window)
            return
        self.word_var.set("")
        self._fill()
        self.table.see(str(len(self.items.objects) - 1))

    def save(self) -> None:
        """Save the list and the sensitivity."""
        self.items.confidence = round(float(self.conf_var.get()), 2)
        self.items.save(self.path)
        self.on_done(f"Saved {len(self.items.ticked())} objects, sensitivity {self.items.confidence:.0%}")

    def rebuild(self) -> None:
        """Save, then bake the ticked words into the detector in the background."""
        self.save()
        if not export_python(self.repo).is_file():
            messagebox.showerror("V3R", "The export tools are missing. Run 1_SETUP.bat once.", parent=self.window)
            return
        self.rebuild_button.config(text="Rebuilding ... (1-2 min)", state="disabled")
        command = rebuild_command(self.repo, self.path)
        result: list[subprocess.CompletedProcess[str]] = []

        def work() -> None:
            result.append(
                subprocess.run(command, cwd=self.repo, capture_output=True, text=True, creationflags=_NO_WINDOW)
            )

        def check() -> None:
            if not result:
                self.window.after(500, check)
                return
            done = result[0]
            self.rebuild_button.config(text="Save + rebuild detector", state="normal")
            if done.returncode == 0:
                self.on_done(f"Detector rebuilt with {len(self.items.ticked())} objects - press START")
                self.window.destroy()
            else:
                messagebox.showerror("V3R", (done.stderr or done.stdout)[-800:], parent=self.window)

        threading.Thread(target=work, name="v3r-rebuild", daemon=True).start()
        self.window.after(500, check)
