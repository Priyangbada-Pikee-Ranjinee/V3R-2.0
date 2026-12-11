"""Fuse repeated 3D sightings of the same rescue target into one stable target id.

A person seen in five keyframes should be one marker, not five. A sighting joins the nearest
existing target of the same category within the merge radius (horizontal distance), otherwise
it starts a new target. This module does NOT detect, localize or publish; it is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Sighting:
    """One detection placed in the output frame."""

    category: str
    label: str
    confidence: float
    x: float
    y: float
    z: float
    extent: float
    t_s: float
    frame_index: int
    snapshot: str


@dataclass(frozen=True)
class Target:
    """A fused rescue target: confidence-weighted mean position over all its sightings."""

    target_id: int
    category: str
    label: str
    confidence: float
    x: float
    y: float
    z: float
    extent: float
    sightings: int
    first_t_s: float
    last_t_s: float
    snapshot: str
    weight: float


class TargetTracker:
    """Holds every target seen so far and merges new sightings into them."""

    def __init__(self, merge_radius: float) -> None:
        """Create an empty tracker that merges same-category sightings within merge_radius."""
        if merge_radius < 0.0:
            raise ValueError(f"merge_radius must be >= 0, got {merge_radius}")
        self.merge_radius = merge_radius
        self._targets: dict[int, Target] = {}
        self._next_id = 1

    def targets(self) -> list[Target]:
        """Return all targets ordered by id."""
        return [self._targets[key] for key in sorted(self._targets)]

    def add(self, sighting: Sighting) -> Target:
        """Return the target this sighting created or updated."""
        match = self._nearest(sighting)
        if match is None:
            target = Target(
                self._next_id,
                sighting.category,
                sighting.label,
                sighting.confidence,
                sighting.x,
                sighting.y,
                sighting.z,
                sighting.extent,
                1,
                sighting.t_s,
                sighting.t_s,
                sighting.snapshot,
                sighting.confidence,
            )
            self._next_id += 1
        else:
            target = _merge(match, sighting)
        self._targets[target.target_id] = target
        return target

    def _nearest(self, sighting: Sighting) -> Target | None:
        """Return the closest same-category target within the merge radius, or None."""
        best: Target | None = None
        best_distance = self.merge_radius
        for target in self._targets.values():
            if target.category != sighting.category:
                continue
            distance = float(np.hypot(target.x - sighting.x, target.y - sighting.y))
            if distance <= best_distance:
                best, best_distance = target, distance
        return best


def _merge(target: Target, sighting: Sighting) -> Target:
    """Return target updated with one more sighting (confidence-weighted running mean)."""
    weight = max(sighting.confidence, 1e-6)
    total = target.weight + weight
    stronger = sighting.confidence > target.confidence
    return replace(
        target,
        x=(target.x * target.weight + sighting.x * weight) / total,
        y=(target.y * target.weight + sighting.y * weight) / total,
        z=(target.z * target.weight + sighting.z * weight) / total,
        extent=(target.extent * target.weight + sighting.extent * weight) / total,
        confidence=max(target.confidence, sighting.confidence),
        label=sighting.label if stronger else target.label,
        snapshot=sighting.snapshot if stronger else target.snapshot,
        sightings=target.sightings + 1,
        first_t_s=min(target.first_t_s, sighting.t_s),
        last_t_s=max(target.last_t_s, sighting.t_s),
        weight=total,
    )
