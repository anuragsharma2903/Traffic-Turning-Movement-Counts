"""Compare automated counts with manual enumerator counts.

Both inputs are long-format CSVs with at least:
    interval_start, entry, exit, count
(vehicle_class is optional; if present in both, you can evaluate per class.)

Metrics (computed per (interval, movement) cell, then summarised):
  * agreement      = 1 - sum|auto - manual| / sum(manual)
                     (i.e. 1 - Weighted Absolute Percentage Error). This is the
                     headline "% agreement" number: it penalises both over- and
                     under-counting, and big movements weigh more than tiny ones.
  * total_ratio    = sum(auto) / sum(manual)  (net bias: >1 over-counts)
  * cell_accuracy  = mean over cells of min(a, m) / max(a, m)
  * MAE, RMSE      per cell
  * GEH statistic  traffic-engineering fit test; GEH < 5 is considered a good
                   match for hourly flows.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd


def _aggregate(df: pd.DataFrame, keys: List[str]) -> pd.Series:
    return df.groupby(keys)["count"].sum()


def compare(auto: pd.DataFrame, manual: pd.DataFrame,
            by_class: bool = False) -> pd.DataFrame:
    keys = ["interval_start", "entry", "exit"] + (["vehicle_class"] if by_class else [])
    a = _aggregate(auto, keys).rename("auto")
    m = _aggregate(manual, keys).rename("manual")
    # outer join: movements that one side saw and the other didn't count as 0
    cmp_ = pd.concat([a, m], axis=1).fillna(0).reset_index()
    cmp_["abs_err"] = (cmp_["auto"] - cmp_["manual"]).abs()
    return cmp_


def geh(auto_hourly: np.ndarray, manual_hourly: np.ndarray) -> np.ndarray:
    a, m = auto_hourly.astype(float), manual_hourly.astype(float)
    denom = (a + m) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.sqrt(np.where(denom > 0, (a - m) ** 2 / denom, 0.0))
    return g


def summarise(cmp_: pd.DataFrame, interval_minutes: int = 15) -> dict:
    total_manual = cmp_["manual"].sum()
    total_auto = cmp_["auto"].sum()
    abs_err = cmp_["abs_err"].sum()
    nz = cmp_[(cmp_["auto"] > 0) | (cmp_["manual"] > 0)]
    cell_acc = (np.minimum(nz["auto"], nz["manual"]) / np.maximum(nz["auto"], nz["manual"])).mean()

    # GEH is defined on hourly flows: scale interval counts to veh/h
    scale = 60.0 / interval_minutes
    g = geh(cmp_["auto"].values * scale, cmp_["manual"].values * scale)

    return {
        "cells": int(len(cmp_)),
        "total_manual": int(total_manual),
        "total_auto": int(total_auto),
        "agreement_pct": round(100 * (1 - abs_err / total_manual), 2) if total_manual else None,
        "total_ratio": round(total_auto / total_manual, 3) if total_manual else None,
        "cell_accuracy_pct": round(100 * float(cell_acc), 2) if len(nz) else None,
        "mae": round(float(cmp_["abs_err"].mean()), 2),
        "rmse": round(float(np.sqrt(((cmp_["auto"] - cmp_["manual"]) ** 2).mean())), 2),
        "geh_lt5_pct": round(100 * float((g < 5).mean()), 2),
    }


def per_movement(cmp_: pd.DataFrame) -> pd.DataFrame:
    g = cmp_.groupby(["entry", "exit"])[["auto", "manual", "abs_err"]].sum()
    g["agreement_pct"] = np.where(g["manual"] > 0, 100 * (1 - g["abs_err"] / g["manual"]), np.nan)
    return g.round(2).reset_index()


def load_counts(path: str, interval_col: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if interval_col and interval_col != "interval_start":
        df = df.rename(columns={interval_col: "interval_start"})
    required = {"interval_start", "entry", "exit", "count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df["interval_start"] = df["interval_start"].astype(str)
    df["entry"] = df["entry"].astype(str)
    df["exit"] = df["exit"].astype(str)
    return df
