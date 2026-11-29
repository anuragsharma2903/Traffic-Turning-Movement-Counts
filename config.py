"""Load and validate the YAML site configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

Point = Tuple[float, float]


@dataclass
class Approach:
    name: str
    bearing: float              # compass bearing of the arm from junction centre
    polygon: List[Point]


@dataclass
class DetectorCfg:
    weights: str = "yolov8s.pt"
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.5
    half: bool = True
    device: Optional[str] = None
    classes: Dict[int, str] = field(default_factory=lambda: {
        1: "bicycle", 2: "car", 3: "two_wheeler", 5: "bus", 7: "truck"})


@dataclass
class TrackerCfg:
    max_age: int = 15
    n_init: int = 3
    max_cosine_distance: float = 0.3
    nn_budget: int = 100
    embedder: str = "mobilenet"


@dataclass
class CountingCfg:
    frame_stride: int = 2
    min_track_points: int = 3
    interval_minutes: int = 15
    anchor: str = "bottom_center"
    allow_u_turns: bool = True


@dataclass
class SiteConfig:
    site_name: str
    approaches: List[Approach]
    detector: DetectorCfg
    tracker: TrackerCfg
    counting: CountingCfg


def load_config(path: str) -> SiteConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    approaches = []
    for name, a in raw["approaches"].items():
        poly = [tuple(map(float, p)) for p in a["polygon"]]
        if len(poly) < 3:
            raise ValueError(f"Approach {name}: polygon needs >= 3 points")
        approaches.append(Approach(name=str(name), bearing=float(a["bearing"]), polygon=poly))
    if len(approaches) < 2:
        raise ValueError("Need at least 2 approaches to count movements")

    det_raw = dict(raw.get("detector", {}))
    if "classes" in det_raw:
        det_raw["classes"] = {int(k): str(v) for k, v in det_raw["classes"].items()}

    return SiteConfig(
        site_name=raw.get("site_name", "site"),
        approaches=approaches,
        detector=DetectorCfg(**det_raw),
        tracker=TrackerCfg(**raw.get("tracker", {})),
        counting=CountingCfg(**raw.get("counting", {})),
    )
