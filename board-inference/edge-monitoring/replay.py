"""Offline exercise: translate class presence into events, then replay a duplicate."""
import sqlite3
from dataclasses import dataclass
from itertools import groupby
from contextlib import closing


@dataclass(frozen=True)
class Transition:
    frame: int
    kind: str


def transitions(samples, enter_after=2, leave_after=5):
    """Accept consecutive booleans for a single camera and a single class."""
    if min(enter_after, leave_after) < 1:
        raise ValueError("Thresholds must be positive")
    inside = False
    offset = 0
    for detected, streak in groupby(samples):
        if type(detected) is not bool:
            raise TypeError("Each frame must supply a boolean")
        length = sum(1 for _ in streak)
        threshold = enter_after if detected else leave_after
        if detected != inside and length >= threshold:
            inside = detected
            yield Transition(offset + threshold, "enter" if inside else "leave")
        offset += length


def replay(events):
    """Count only newly inserted events using stable IDs for this sample run."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE history (id TEXT PRIMARY KEY, kind TEXT NOT NULL)")
        for event in events:
            key = f"demo:cam1:person:{event.frame}:{event.kind}"
            db.execute("INSERT INTO history VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                       (key, event.kind))
        return db.execute("SELECT COUNT(*) FROM history").fetchone()[0]


if __name__ == "__main__":
    frames = [True, True, False, True] + [False] * 5
    changes = list(transitions(frames))
    print(changes)
    print("Stored after replay:", replay(changes + changes))
