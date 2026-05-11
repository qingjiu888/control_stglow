"""
Strongly-typed data structures for IntentionInferencer 
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Tuple

import numpy as np  

# --------------------------------------------------
# Global frame metadata 
# --------------------------------------------------
FRAME_WIDTH: int = 1920
FRAME_HEIGHT: int = 1080
FRAME_SIZE: Tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT)

# --------------------------------------------------
# Enumerations
# --------------------------------------------------
class ObjCat(IntEnum):
    """Categories for detected objects."""
    IGNORED          = 0
    PEDESTRIAN       = 1
    PEOPLE           = 2
    BICYCLE          = 3
    CAR              = 4
    VAN              = 5
    TRUCK            = 6
    TRICYCLE         = 7
    AWNING_TRICYCLE  = 8
    BUS              = 9
    MOTOR            = 10
    OTHERS           = 11


class RegionCat(IntEnum):
    """Semantic region masks inside a frame."""
    GREEN_BELT      = 1
    SIDEWALK        = 2
    MOTORWAY        = 3
    ZEBRA_CROSSING  = 4
    OTHERS          = 5

# --------------------------------------------------
# Core dataclasses
# --------------------------------------------------
@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box (top-left origin)."""
    x: float  # top‑left X
    y: float  # top‑left Y
    w: float  # width
    h: float  # height

    # Convenience helpers
    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass(frozen=True)
class TrajectoryPoint:
    """One detection/track at a particular frame."""
    frame_id: int
    bbox: BBox
    cat: ObjCat


@dataclass(frozen=True)
class RegionMask:
    """
    Binary mask with a semantic label.
    `mask` is expected to be np.uint8 / bool with shape (H, W).
    """
    mask: np.ndarray
    cat: RegionCat


# --------------------------------------------------
# Type aliases for readability
# --------------------------------------------------
Trajectory = List[TrajectoryPoint]         # list of points for one object
Trajectories = List[Trajectory]            # list over many objects in the frame
RegionMasks = List[RegionMask]

# When there's collisions, return index pairs:
CrossingPair = Tuple[int, int]  # (idx_a, idx_b)

__all__ = [
    "FRAME_WIDTH", "FRAME_HEIGHT", "FRAME_SIZE",
    "ObjCat", "RegionCat",
    "BBox", "TrajectoryPoint", "RegionMask",
    "Trajectory", "Trajectories", "RegionMasks",
    "CrossingPair",
]
