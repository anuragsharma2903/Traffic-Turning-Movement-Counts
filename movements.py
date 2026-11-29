"""Turn tracked trajectories into turning movements.

A *turning movement* is the pair (entry approach, exit approach), e.g. S->E.
We also label it Left / Through / Right / U-turn from the arms' bearings.

Life-cycle of one track:
  1. Every processed frame, the tracker gives (track_id, box, class).
  2. We reduce the box to an anchor point and look up which approach zone,
     if any, contains it. The ordered list of *distinct* zones visited is kept.
  3. When the track disappears (lost for longer than `max_age` frames) or the
     video ends, the track is *finalised*: first zone = entry, last zone = exit.
  4. If entry != exit (or a U-turn is allowed) the movement is counted at the
     time the vehicle was last seen.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .config import Approach


def classify_turn(entry_bearing: float, exit_bearing: float) -> str:
    """Geometric turn type.

    A vehicle entering from an arm at bearing B travels in heading B+180.
    It leaves along the exit arm at heading E. The change of heading
    (E - (B+180)) mod 360 tells us the turn:
        ~0   -> Through,  ~90 -> Right,  ~270 -> Left,  ~180 -> U-turn
    This is independent of the side of the road you drive on (India is
    left-hand traffic, but a right turn is still a right turn).
    """
    delta = (exit_bearing - (entry_bearing + 180.0)) % 360.0
    if delta < 45 or delta >= 315:
        return "T"
    if 45 <= delta < 135:
        return "R"
    if 225 <= delta < 315:
        return "L"
    return "U"


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    zones: List[str] = field(default_factory=list)   # distinct zones in order
    classes: Counter = field(default_factory=Counter)
    n_points: int = 0

    def update(self, frame_idx: int, zone: Optional[str], cls: Optional[str]) -> None:
        self.last_frame = frame_idx
        self.n_points += 1
        if cls:
            self.classes[cls] += 1
        if zone and (not self.zones or self.zones[-1] != zone):
            self.zones.append(zone)

    @property
    def vehicle_class(self) -> str:
        # Majority vote: the detector may flicker between car/truck frame to frame.
        return self.classes.most_common(1)[0][0] if self.classes else "unknown"


@dataclass
class MovementEvent:
    track_id: int
    entry: str
    exit: str
    turn: str
    vehicle_class: str
    frame: int              # frame at which the vehicle was last seen
    time_s: float           # seconds from start of video


class MovementCounter:
    def __init__(self, approaches: List[Approach], fps: float,
                 max_age: int, min_track_points: int = 3,
                 allow_u_turns: bool = True):
        self.bearing: Dict[str, float] = {a.name: a.bearing for a in approaches}
        self.fps = fps
        self.max_age = max_age          # in *original* frames
        self.min_track_points = min_track_points
        self.allow_u_turns = allow_u_turns
        self.active: Dict[int, TrackState] = {}
        self.events: List[MovementEvent] = []
        self.rejected: Counter = Counter()   # diagnostics: why tracks weren't counted

    # ------------------------------------------------------------------ update
    def update(self, frame_idx: int,
               observations: List[Tuple[int, Optional[str], Optional[str]]]) -> None:
        """observations: list of (track_id, zone_or_None, class_name)."""
        for tid, zone, cls in observations:
            st = self.active.get(tid)
            if st is None:
                st = TrackState(track_id=tid, first_frame=frame_idx, last_frame=frame_idx)
                self.active[tid] = st
            st.update(frame_idx, zone, cls)

        # finalise tracks that have been gone for too long
        stale = [tid for tid, st in self.active.items()
                 if frame_idx - st.last_frame > self.max_age]
        for tid in stale:
            self._finalise(self.active.pop(tid))

    def flush(self) -> None:
        """Call at end of video: finalise everything still open."""
        for tid in list(self.active):
            self._finalise(self.active.pop(tid))

    # --------------------------------------------------------------- finalise
    def _finalise(self, st: TrackState) -> None:
        if st.n_points < self.min_track_points:
            self.rejected["too_short"] += 1
            return
        if len(st.zones) == 0:
            self.rejected["no_zone"] += 1
            return
        if len(st.zones) == 1:
            # Seen in only one arm: either parked/waiting at video end, or the
            # track broke (ID switch). Not counted - reported as diagnostics.
            self.rejected["single_zone"] += 1
            return
        entry, exit_ = st.zones[0], st.zones[-1]
        if entry == exit_ and not self.allow_u_turns:
            self.rejected["u_turn_disabled"] += 1
            return
        turn = "U" if entry == exit_ else classify_turn(self.bearing[entry], self.bearing[exit_])
        self.events.append(MovementEvent(
            track_id=st.track_id, entry=entry, exit=exit_, turn=turn,
            vehicle_class=st.vehicle_class, frame=st.last_frame,
            time_s=st.last_frame / self.fps if self.fps else 0.0,
        ))
