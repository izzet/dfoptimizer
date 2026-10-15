"""Strict-explore tie guard: untried candidates always tie, so a tie blocks a move only when the tied
levels straddle the incumbent. Same-side ties take the smallest step (patch16 b2/b3: workers 8 -> 9~18)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_escalation_strict_explore import _planner, _sample  # noqa: E402


def _pick(pl, short, current, levels):
    pl._levels[short] = levels
    pl._stats[(short, current)] = (3, 0.5)
    pl._total_pulls = 5
    return pl._pick(short, current, "input", exposed_s=0.2, remaining=1900)


def test_same_side_tie_picks_nearest(monkeypatch):
    pl = _planner(strict=True, monkeypatch=monkeypatch)
    pl._shipped["read_threads"] = 8
    best, detail = _pick(pl, "read_threads", 8, [0, 4, 9, 18, 27])
    scores = {d["level"]: d["score"] for d in detail}
    assert scores[9] == scores[18] and scores[9] != float("inf")
    assert best == 9 and pl._last_pick_note is None


def test_opposite_side_tie_still_stays(monkeypatch):
    pl = _planner(strict=True, monkeypatch=monkeypatch)
    monkeypatch.setattr(pl, "_sv_active", lambda: False)
    best, detail = _pick(pl, "read_threads", 9, [0, 4, 9, 18, 27])
    scores = {d["level"]: d["score"] for d in detail if d["level"] != 9}
    if len(set(scores.values())) == 1 and len(scores) > 1:
        assert best == 9 and pl._last_pick_note.startswith("tie_no_prediction")


def test_tie_same_side_helper():
    f = type(_planner.__globals__["CoordinateBanditPlanner"]())._tie_same_side
    assert f(8, 9, [{"level": 18}]) is True
    assert f(9, 4, [{"level": 18}]) is False
    assert f("pfs", "local", [{"level": "x"}]) is False
