"""Window planning: which keyframes go into the next Deja View call.

Each window = the reference frames (tail of the last accepted window) + the oldest pending new
keyframes. A live stream drops the oldest pending keyframes beyond the backlog limit (counted);
a file instead pauses reading (backlog_full). This module does NOT run models or read video.
"""

from __future__ import annotations

from worker.records import KeyframeRecord, WindowPlan

_MIN_VIEWS = 3


class WindowPlanner:
    """Holds pending keyframes and the reference tail; hands out one window plan at a time."""

    def __init__(self, frames: int, overlap: int, max_backlog: int, is_live: bool) -> None:
        """Create a planner for windows of `frames` views sharing `overlap` frames."""
        self.frames, self.overlap = frames, overlap
        self.max_backlog, self.is_live = max_backlog, is_live
        self.pending: list[KeyframeRecord] = []
        self.reference: tuple[KeyframeRecord, ...] = ()
        self._next_id = 0
        self.dropped = 0

    def add(self, record: KeyframeRecord) -> list[KeyframeRecord]:
        """Queue a new keyframe; return keyframes dropped because a live backlog overflowed."""
        self.pending.append(record)
        if not self.is_live or len(self.pending) <= self.max_backlog:
            return []
        dropped = self.pending[: len(self.pending) - self.max_backlog]
        self.pending = self.pending[len(dropped) :]
        self.dropped += len(dropped)
        return dropped

    def backlog_full(self) -> bool:
        """Return True when a file source should stop reading until a window finishes."""
        return not self.is_live and len(self.pending) >= self.max_backlog

    def next_plan(self, final: bool) -> WindowPlan | None:
        """Return the next window, or None when there are not enough keyframes yet.

        With final=True (end of source) a short last window is allowed if it has at least one
        new frame and three views in total.
        """
        need = self.frames - len(self.reference)
        if len(self.pending) < need:
            if not final or not self.pending or len(self.reference) + len(self.pending) < _MIN_VIEWS:
                return None
            need = len(self.pending)
        new, self.pending = self.pending[:need], self.pending[need:]
        plan = WindowPlan(self._next_id, self.reference + tuple(new), len(self.reference))
        self._next_id += 1
        return plan

    def accepted(self, plan: WindowPlan) -> None:
        """Make the tail of an accepted window the reference for the next one."""
        self.reference = plan.frames[-self.overlap :]
