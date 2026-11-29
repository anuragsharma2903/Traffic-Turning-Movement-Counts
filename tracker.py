"""DeepSORT multi-object tracker wrapper (deep-sort-realtime package).

DeepSORT = SORT (Kalman filter + Hungarian matching on IoU) + an appearance
embedding (a small CNN) so that a vehicle briefly hidden behind a bus keeps
its ID when it re-appears.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import TrackerCfg
from .detector import Detection

# track_id, (l, t, r, b), class_name
TrackOut = Tuple[int, Tuple[float, float, float, float], Optional[str]]


class VehicleTracker:
    def __init__(self, cfg: TrackerCfg, use_gpu: bool = True):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.tracker = DeepSort(
            max_age=cfg.max_age,
            n_init=cfg.n_init,
            max_cosine_distance=cfg.max_cosine_distance,
            nn_budget=cfg.nn_budget,
            embedder=cfg.embedder,
            half=use_gpu,
            embedder_gpu=use_gpu,
        )
        self._accelerate_embedder()

    def _accelerate_embedder(self) -> None:
        """deep-sort-realtime only puts its embedder on CUDA, runs it without
        torch.no_grad(), and in mini-batches of 16. With ~100 vehicles in view
        that made re-ID ~17x slower than YOLO itself. Here we move the model
        to the best available device (CUDA / Apple MPS / CPU) and embed all
        crops of a frame in a single no-grad batch."""
        import torch
        emb = getattr(self.tracker, "embedder", None)
        if emb is None or not hasattr(emb, "preprocess"):
            return
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        emb.model.float().to(device).eval()

        def predict(np_images):
            if not np_images:
                return []
            batch = torch.cat([emb.preprocess(im) for im in np_images], dim=0).float().to(device)
            with torch.no_grad():
                out = emb.model(batch)
            return list(out.cpu().numpy())

        emb.predict = predict

    def update(self, detections: List[Detection], frame: np.ndarray) -> List[TrackOut]:
        tracks = self.tracker.update_tracks(detections, frame=frame)
        out: List[TrackOut] = []
        for t in tracks:
            # Only confirmed tracks that were matched to a detection THIS frame;
            # Kalman-predicted ("coasting") boxes are not used for zone tests.
            if not t.is_confirmed() or t.time_since_update > 0:
                continue
            l, tp, r, b = t.to_ltrb()
            out.append((int(t.track_id), (l, tp, r, b), t.get_det_class()))
        return out
