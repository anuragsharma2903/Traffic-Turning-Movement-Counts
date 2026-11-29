"""YOLOv8 vehicle detector (Ultralytics)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .config import DetectorCfg

# (left, top, width, height), confidence, class_name   <- DeepSORT input format
Detection = Tuple[List[float], float, str]


class VehicleDetector:
    def __init__(self, cfg: DetectorCfg):
        from ultralytics import YOLO   # imported lazily so tests don't need torch
        self.cfg = cfg
        self.model = YOLO(cfg.weights)
        self.class_ids = list(cfg.classes.keys())

    def detect(self, frame: np.ndarray) -> List[Detection]:
        res = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=self.class_ids,     # only vehicle classes -> less NMS work
            half=self.cfg.half,
            device=self.cfg.device,
            verbose=False,
        )[0]
        dets: List[Detection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            dets.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         float(c), self.cfg.classes.get(int(k), "other")))
        return dets
