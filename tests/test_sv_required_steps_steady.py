"""Per-step sizing must use the steady-only sample the verdict uses, and block-mean spread for L > 1 (compound qual)."""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("LIVEFLOW_WORKLOAD", "stormer")
os.environ.setdefault("LIVEFLOW_PRESET", "liveflow-v1")
os.environ.setdefault("DFOPTIMIZER_ALGO", "cbandit")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfoptimizer.planner.cbandit_planner import CoordinateBanditPlanner  # noqa: E402
from dfoptimizer.runtime.knob import knob, knob_def_from_dict  # noqa: E402


def _planner():
    pl = CoordinateBanditPlanner()
    resp = {"direction": "increase", "step_mode": "add", "step": 2, "min_persistence": 1,
            "cooldown_windows": 1, "apply_when": "window_boundary"}
    pl.register_knobs({"stormer.num_workers": knob_def_from_dict(
        "stormer.num_workers", knob(default=4, range=(4, 48), type=int, responds_to={"dataloader_prefetch": resp}),
        "stormer.make_loader")}, {"stormer.num_workers": 4})
    pl._rate_mode = True
    return pl


def _feed(pl, wall, epoch_head_s=3.0, per_epoch=47, per_window=22):
    """Epochs of `per_epoch` steps whose first step is an `epoch_head_s` stall; windows of `per_window` steps."""
    steps = []
    for e in range(len(wall) // per_epoch):
        seg = np.array(wall[e * per_epoch:(e + 1) * per_epoch], dtype=float)
        seg[0] = epoch_head_s
        steps.append(seg)
    x = np.concatenate(steps)
    for w, i in enumerate(range(0, len(x), per_window), start=1):
        chunk = x[i:i + per_window]
        us = ",".join(str(int(v * 1e6)) for v in chunk)
        ser = "v1;first=%d;n=%d;b=1;wall=%s" % (i + 1, len(chunk), us)
        pl._sv_ingest(w, {"step_series": ser, "planner_history_ready": 1.0, "verification_epoch_index": 3.0,
                          "liveflow_v1_attribution": 1.0})
    return x


def test_epoch_head_steps_do_not_inflate_the_requirement():
    rng = np.random.default_rng(0)
    wall = 0.5 + 0.03 * rng.standard_normal(47 * 8)
    pl = _planner()
    _feed(pl, wall)
    got = pl._sv_required_steps("num_workers", 0.1, 2000.0)
    assert got is not None
    need, why = got
    assert why["reachable"] is True and need < 400, (need, why)


def test_requirement_does_not_grow_with_a_detected_period():
    rng = np.random.default_rng(1)
    base = 0.5 + 0.03 * rng.standard_normal(47 * 12)
    pl = _planner()
    _feed(pl, base)
    need, why = pl._sv_required_steps("num_workers", 0.1, 5000.0)
    # block-mean spread of a stationary series is far below the per-step spread x block length product
    assert need < 800 and why["reachable"], (need, why)
