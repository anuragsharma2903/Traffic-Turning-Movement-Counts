"""End-to-end pipeline: video -> detections -> tracks -> movements -> TMC table."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from .config import SiteConfig
from .movements import MovementCounter
from .report import events_to_frame, movement_matrix, tmc_table
from .zones import ZoneMap, anchor_point

ZONE_COLORS = [(255, 128, 0), (0, 200, 0), (0, 0, 255), (200, 0, 200), (0, 200, 200), (128, 128, 0)]


@dataclass
class RunStats:
    video: str
    video_fps: float
    total_frames: int
    processed_frames: int
    video_duration_s: float
    wall_time_s: float
    realtime_factor: float          # video seconds processed per wall-clock second
    vehicles_counted: int
    rejected: dict


def _draw(frame, cfg: SiteConfig, tracks, counter: MovementCounter) -> np.ndarray:
    vis = frame.copy()
    for i, a in enumerate(cfg.approaches):
        pts = np.array(a.polygon, dtype=np.int32)
        color = ZONE_COLORS[i % len(ZONE_COLORS)]
        cv2.polylines(vis, [pts], True, color, 2)
        cv2.putText(vis, a.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    for tid, (l, t, r, b), cls in tracks:
        cv2.rectangle(vis, (int(l), int(t)), (int(r), int(b)), (0, 255, 255), 2)
        st = counter.active.get(tid)
        path = "->".join(st.zones) if st else ""
        cv2.putText(vis, f"{tid} {cls or ''} {path}", (int(l), int(t) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(vis, f"Counted: {len(counter.events)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return vis


def run(video_path: str, cfg: SiteConfig, out_dir: str,
        video_start: Optional[datetime] = None,
        save_video: bool = False, max_seconds: Optional[float] = None) -> RunStats:
    # Heavy imports here so the rest of the package works without torch.
    from .detector import VehicleDetector
    from .tracker import VehicleTracker

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stride = max(1, cfg.counting.frame_stride)
    detector = VehicleDetector(cfg.detector)
    import torch
    # DeepSORT's embedder only supports CUDA acceleration (not Apple MPS)
    use_gpu = torch.cuda.is_available() and cfg.detector.device not in ("cpu", "mps")
    tracker = VehicleTracker(cfg.tracker, use_gpu=use_gpu)
    zones = ZoneMap(cfg.approaches)
    counter = MovementCounter(
        cfg.approaches, fps=fps,
        max_age=cfg.tracker.max_age * stride,      # tracker ages in processed frames
        min_track_points=cfg.counting.min_track_points,
        allow_u_turns=cfg.counting.allow_u_turns,
    )

    writer = None
    if save_video:
        writer = cv2.VideoWriter(os.path.join(out_dir, "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))

    frame_idx, processed = -1, 0
    max_frames = int(max_seconds * fps) if max_seconds else None
    t0 = time.perf_counter()
    while True:
        frame_idx += 1
        if max_frames is not None and frame_idx >= max_frames:
            break
        if frame_idx % stride != 0:
            # grab() advances the stream without the cost of converting the frame
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        processed += 1

        dets = detector.detect(frame)
        tracks = tracker.update(dets, frame)
        obs = [(tid, zones.zone_of(anchor_point(box, cfg.counting.anchor)), cls)
               for tid, box, cls in tracks]
        counter.update(frame_idx, obs)

        if writer is not None:
            writer.write(_draw(frame, cfg, tracks, counter))
        if processed % 500 == 0:
            el = time.perf_counter() - t0
            print(f"  frame {frame_idx}/{total}  counted={len(counter.events)}  "
                  f"speed={processed / el:.1f} proc-fps  ({frame_idx / fps / el:.1f}x realtime)")

    counter.flush()
    wall = time.perf_counter() - t0
    cap.release()
    if writer is not None:
        writer.release()

    events = events_to_frame(counter.events)
    tmc = tmc_table(events, cfg.counting.interval_minutes, video_start)
    events.to_csv(os.path.join(out_dir, "events.csv"), index=False)
    tmc.to_csv(os.path.join(out_dir, "tmc_counts.csv"), index=False)
    movement_matrix(tmc).to_csv(os.path.join(out_dir, "movement_matrix.csv"))

    duration = frame_idx / fps
    stats = RunStats(
        video=video_path, video_fps=fps, total_frames=total, processed_frames=processed,
        video_duration_s=round(duration, 1), wall_time_s=round(wall, 1),
        realtime_factor=round(duration / wall, 2) if wall else 0.0,
        vehicles_counted=len(counter.events), rejected=dict(counter.rejected),
    )
    with open(os.path.join(out_dir, "run_stats.json"), "w") as f:
        json.dump(stats.__dict__, f, indent=2)
    return stats
