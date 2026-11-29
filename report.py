"""Aggregate movement events into a standard TMC table (15-minute bins)."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

from .movements import MovementEvent


def events_to_frame(events: List[MovementEvent]) -> pd.DataFrame:
    cols = ["track_id", "entry", "exit", "turn", "vehicle_class", "frame", "time_s"]
    if not events:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([asdict(e) for e in events])[cols]


def tmc_table(events: pd.DataFrame, interval_minutes: int = 15,
              video_start: Optional[datetime] = None) -> pd.DataFrame:
    """Long-format TMC: one row per (interval, entry, exit, turn, class)."""
    cols = ["interval_start", "entry", "exit", "turn", "vehicle_class", "count"]
    if events.empty:
        return pd.DataFrame(columns=cols)
    df = events.copy()
    bin_s = interval_minutes * 60
    df["interval_idx"] = (df["time_s"] // bin_s).astype(int)
    if video_start is not None:
        df["interval_start"] = df["interval_idx"].apply(
            lambda i: (video_start + timedelta(seconds=int(i) * bin_s)).strftime("%Y-%m-%d %H:%M"))
    else:
        df["interval_start"] = df["interval_idx"].apply(
            lambda i: f"{(i * interval_minutes) // 60:02d}:{(i * interval_minutes) % 60:02d}")
    out = (df.groupby(["interval_start", "entry", "exit", "turn", "vehicle_class"])
             .size().reset_index(name="count"))
    return out[cols]


def movement_matrix(tmc: pd.DataFrame) -> pd.DataFrame:
    """Origin-destination style summary: rows = entry arm, columns = exit arm."""
    if tmc.empty:
        return pd.DataFrame()
    return tmc.pivot_table(index="entry", columns="exit", values="count",
                           aggfunc="sum", fill_value=0)
