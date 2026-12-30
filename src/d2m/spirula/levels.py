"""The qualities Spirula is offered in."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SpirulaQuality = Literal["fast", "standard", "best", "maximum"]


@dataclass(frozen=True)
class Level:
    image_size: int  # side of the fisheye photos it trains on
    quality: str     # Spirula's own --quality: how many splats, and the length of a full run
    speed: str       # Spirula's own --speed: which share of the full run
    steps: int       # what the two add up to
    max_splats: int
    train_s: int     # on a GeForce RTX 3050 Laptop (6 GB): "best" measured in full, the others from short runs


LEVELS: dict[str, Level] = {
    "fast": Level(1920, "medium", "fast", 3_750, 1_000_000, 500),
    "standard": Level(2560, "medium", "balanced", 7_500, 1_000_000, 1_300),
    "best": Level(2560, "medium", "quality", 30_000, 2_000_000, 6_000),
    # Every pixel of the recording. Hours on a laptop: at 5 faces a photo, a step costs over twice that of "best".
    "maximum": Level(3840, "high", "quality", 50_000, 3_000_000, 24_000),
}
