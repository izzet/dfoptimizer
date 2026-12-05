"""v4.0.15 keep-on-mechanism verification (USER 2026-10-21): wall unresolved after the required samples + target exposure fell
significantly + wall not significantly worse -> keep (reason confirmed_mechanism; non-terminal: verification continues, revert paths live). Revert/worse paths and a resolved wall are unchanged;
LIVEFLOW_VERIFY_MECHANISM=0 restores v4.0.14."""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("LIVEFLOW_WORKLOAD", "stormer")
os.environ.setdefault("LIVEFLOW_PRESET", "liveflow-v1")
os.environ.setdefault("DFOPTIMIZER_ALGO", "cbandit")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfoptimizer.planner import step_verify as sv  # noqa: E402
from dfoptimizer.planner.cbandit_planner import CoordinateBanditPlanner  # noqa: E402
from dfoptimizer.runtime.knob import knob, knob_def_from_dict  # noqa: E402

WIN = 50


def _ci(lo, hi, nb=100, na=200, Lb=1, La=1):
    return {"est": (lo + hi) / 2, "lo": lo, "hi": hi, "n_before": nb, "n_after": na, "L_before": Lb, "L_after": La}


def test_pure_rule():
    wall = _ci(-0.05, 0.12)                                  # unresolved
    exp = _ci(-0.30, -0.20)                                  # fell, significant
    assert sv.mechanism_confirmed(wall, exp, 200, 50, 3)
    assert not sv.mechanism_confirmed(_ci(0.01, 0.2), exp, 200, 50, 3)          # wall significantly worse: revert path, not ours
    assert not sv.mechanism_confirmed(_ci(-0.3, -0.1), exp, 200, 50, 3)         # wall resolved better: ordinary confirm
    assert not sv.mechanism_confirmed(wall, _ci(-0.30, 0.01), 200, 50, 3)       # exposure fall not significant
    assert not sv.mechanism_confirmed(wall, _ci(0.1, 0.3), 200, 50, 3)          # exposure rose
    assert not sv.mechanism_confirmed(wall, exp, 40, 50, 3)                     # required samples not reached
    assert not sv.mechanism_confirmed(_ci(-0.05, 0.12, na=4, La=3), exp, 200, 50, 3)   # wall samples insufficient (2L)
    assert not sv.mechanism_confirmed(wall, None, 200, 50, 3) and not sv.mechanism_confirmed(None, exp, 200, 50, 3)


def _planner():
    pl = CoordinateBanditPlanner()
    resp = {"direction": "increase", "step_mode": "add", "step": 2, "min_persistence": 1,
            "cooldown_windows": 1, "apply_when": "window_boundary"}
    pl.register_knobs({"stormer.num_workers": knob_def_from_dict("stormer.num_workers", knob(
        default=4, range=(4, 48), type=int, responds_to={"p": resp}), "stormer.make_loader")}, {"stormer.num_workers": 4})
    pl._rate_mode = True
    return pl


def _run(wall_shift=0.0, exp_drop=0.25, post_windows=8, noise=0.25, seed=3, control_steps=WIN, late_wall_shift=None, late_windows=0, ret_planner=False):
    rng = np.random.default_rng(seed)
    pl = _planner()
    pl._control_steps = control_steps
    w, step = 0, 0
    for k in range(4 + post_windows + late_windows):
        post = k >= 4
        shift = wall_shift if k < 4 + post_windows or late_wall_shift is None else late_wall_shift
        wall = 0.8 + shift * post + noise * rng.standard_normal(WIN)
        stor = 0.3 - exp_drop * post + 0.03 * rng.standard_normal(WIN)
        ser = "v1;first=%d;n=%d;b=1;wall=%s;storage=%s" % (
            step + 1, WIN, ",".join(str(int(max(v, 0) * 1e6)) for v in wall), ",".join(str(int(max(v, 0) * 1e6)) for v in stor))
        w += 1
        pl._sv_ingest(w, {"step_series": ser, "planner_history_ready": 1.0, "verification_epoch_index": 1.0,
                          "liveflow_v1_attribution": 1.0, "epoch_nunique": 1.0, "step_min": float(step + 1),
                          "step_max": float(step + WIN), "step_nunique": float(WIN)})
        step += WIN
    change = 4 * WIN
    pl._physical_latest_cfg = {"num_workers": 12}
    pl._physical_changes = [("num_workers", 12, change)]
    v = pl._sv_verdict("num_workers", 4, 12, change, w, 0.2)
    return (v, pl._sv_last["num_workers"], pl) if ret_planner else (v, pl._sv_last["num_workers"])


import contextlib


@contextlib.contextmanager
def _rule(value):
    """Set LIVEFLOW_VERIFY_MECHANISM for one test and RESTORE the caller's value (a bare pop leaked the default into later modules)."""
    old = os.environ.get("LIVEFLOW_VERIFY_MECHANISM")
    if value is None:
        os.environ.pop("LIVEFLOW_VERIFY_MECHANISM", None)
    else:
        os.environ["LIVEFLOW_VERIFY_MECHANISM"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("LIVEFLOW_VERIFY_MECHANISM", None)
        else:
            os.environ["LIVEFLOW_VERIFY_MECHANISM"] = old


def test_exposure_fell_wall_unresolved_is_kept():
    with _rule("1"):
        v, rec = _run()
    assert rec["step_ci"]["lo"] <= 0.0 <= rec["step_ci"]["hi"], rec["step_ci"]          # the scenario really is unresolved
    assert v == "keep" and rec["reason"] == "confirmed_mechanism", (v, rec["reason"], rec["step_ci"], rec["exposure_ci"])


def test_kept_move_stops_blocking_but_is_still_verified_and_can_revert():
    with _rule("1"):
        v, rec, pl = _run(ret_planner=True)
        assert v == "keep" and pl._sv_mechanism_confirmed("num_workers", ("x", 1, 1, 0.0, 12))    # does not block other knobs
        # same move, wall later resolves significantly worse (20 more post windows): the ordinary revert path still fires
        v2, rec2 = _run(late_wall_shift=1.5, late_windows=20, noise=0.08)
    assert v2 == "revert", (v2, rec2["reason"], rec2["step_ci"])


def test_v4014_behaviour_with_the_rule_off():
    with _rule("0"):
        v, rec = _run()
    assert v == "collect", (v, rec["reason"])


def test_exposure_not_fallen_keeps_collecting():
    with _rule("1"):
        v, rec = _run(exp_drop=0.0)
    assert v != "confirm", (v, rec["reason"])


def test_wall_significantly_worse_still_reverts():
    with _rule("1"):
        v, rec = _run(wall_shift=0.5, noise=0.15)
    assert v == "revert", (v, rec["reason"], rec["step_ci"])


def test_too_few_post_samples_collects():
    with _rule("1"):
        v, rec = _run(post_windows=1, control_steps=3 * WIN)      # the planner's unit is one control window of post steps; here 3
    assert v == "collect", (v, rec["reason"], rec["n_post"])


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f()
            print("ok", n)
    print("ALL OK (keep-on-mechanism)")
