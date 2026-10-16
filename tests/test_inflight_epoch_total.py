"""F1: a change applied by other nodes is an in-flight move here too. F2: whole-epoch, head-inclusive evidence
reverts a move whose steady body looks neutral but whose every epoch is slower (compound qual3)."""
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

EPOCH, WIN = 44, 22


def _planner():
    pl = CoordinateBanditPlanner()
    resp = {"direction": "increase", "step_mode": "add", "step": 2, "min_persistence": 1,
            "cooldown_windows": 1, "apply_when": "window_boundary"}
    pl.register_knobs(
        {"stormer.num_workers": knob_def_from_dict("stormer.num_workers", knob(
            default=4, range=(4, 48), type=int, responds_to={"p": resp}), "stormer.make_loader"),
         "stormer.prefetch_factor": knob_def_from_dict("stormer.prefetch_factor", knob(
             default=2, range=(2, 27), type=int, responds_to={"p": resp}), "stormer.make_loader")},
        {"stormer.num_workers": 4, "stormer.prefetch_factor": 2})
    pl._rate_mode = True
    return pl


def _feed_epochs(pl, heads, body=0.1, noise=0.005, seed=0):
    """One epoch per entry of `heads` (seconds of the epoch's first step); epoch index 1.. ; 2 windows each."""
    rng = np.random.default_rng(seed)
    w = 0
    for e, head in enumerate(heads, start=1):
        wall = body + noise * rng.standard_normal(EPOCH)
        wall[0] = head
        for k in range(EPOCH // WIN):
            w += 1
            chunk = wall[k * WIN:(k + 1) * WIN]
            first = (e - 1) * EPOCH + k * WIN + 1
            ser = "v1;first=%d;n=%d;b=1;wall=%s" % (first, len(chunk), ",".join(str(int(v * 1e6)) for v in chunk))
            pl._sv_ingest(w, {"step_series": ser, "planner_history_ready": 1.0, "verification_epoch_index": float(e),
                              "liveflow_v1_attribution": 1.0, "epoch_nunique": 1.0, "step_min": float(k * WIN + 1),
                              "step_max": float((k + 1) * WIN), "step_nunique": float(WIN)})
    return w


def test_epoch_head_harm_reverts_when_steady_body_is_neutral():
    pl = _planner()
    heads = [1.0] * 5 + [9.0] * 5                      # apply after epoch 5; heads 9x after
    last = _feed_epochs(pl, heads)
    change = 5 * EPOCH + 10                            # applied mid epoch 6; epoch 6 is excluded as the apply epoch
    pl._physical_latest_cfg = {"num_workers": 12, "prefetch_factor": 2}
    pl._physical_changes = [("num_workers", 12, change)]
    v = pl._sv_verdict("num_workers", 4, 12, change, last, 0.05)
    rec = pl._sv_last["num_workers"]
    assert v == "revert" and rec["reason"] == "epoch_total_worse", (v, rec)
    assert rec["epoch_ci"]["lo"] > 0.0


def test_stable_heads_do_not_trigger_epoch_revert():
    pl = _planner()
    last = _feed_epochs(pl, [1.0] * 10)
    change = 5 * EPOCH + 10
    pl._physical_latest_cfg = {"num_workers": 12, "prefetch_factor": 2}
    pl._physical_changes = [("num_workers", 12, change)]
    pl._sv_verdict("num_workers", 4, 12, change, last, 0.05)
    assert pl._sv_last["num_workers"]["reason"] != "epoch_total_worse"


def _vec_metrics(nw, applied_step, completed):
    return {"liveflow_v1_attribution": 1.0, "physical_num_workers": nw, "physical_prefetch_factor": 2,
            "physical_applied_step": applied_step, "completed_steps": completed, "step_nunique": 22}


def test_external_change_is_registered_as_inflight_move():
    pl = _planner()
    _feed_epochs(pl, [1.0] * 3)
    assert pl._observed_cfg(100, _vec_metrics(4, 0, 200)) is not None      # first vector: no change
    assert pl._inflight_move() is None
    pl._observed_cfg(101, _vec_metrics(12, 150, 250))                      # another node's plan applied
    assert pl._move_from["num_workers"][0] == 4 and pl._move_from["num_workers"][4] == 12
    assert pl._inflight_move() == "num_workers"


def test_own_move_and_own_revert_are_not_double_registered():
    pl = _planner()
    _feed_epochs(pl, [1.0] * 3)
    pl._observed_cfg(100, _vec_metrics(4, 0, 200))
    pl._move_from["num_workers"] = (4, 0.2, 99, 0.5, 12)                   # this planner proposed 4 -> 12
    pl._observed_cfg(101, _vec_metrics(12, 150, 250))
    assert pl._move_from["num_workers"] == (4, 0.2, 99, 0.5, 12)
    pl._move_from.pop("num_workers")
    pl._expected_revert["num_workers"] = 4                                  # its own revert lands
    pl._observed_cfg(102, _vec_metrics(4, 300, 350))
    assert "num_workers" not in pl._move_from


def test_external_move_is_not_reverted_as_futile():
    pl = _planner()
    last = _feed_epochs(pl, [1.0] * 4)
    pl._physical_latest_cfg = {"num_workers": 12, "prefetch_factor": 2}
    change = 2 * EPOCH + 10
    pl._physical_changes = [("num_workers", 12, change)]
    pl._move_from["num_workers"] = (4, 1e-6, last, 0.1, 12, "external")
    # steady wall unchanged and no targeted exposure series: an external move is only judged on measured
    # worsening, never on the borrowed delta's futility
    assert pl._unconfirmed_move(last, 10000) is None
    assert "num_workers" in pl._move_from


def test_pooled_segments_join_identical_configurations_across_a_reverted_trial():
    pl = _planner()
    _feed_epochs(pl, [1.0] * 12)
    # W 4->12 at 100; PF 2->7 trial at 200, reverted at 260; then bucket-like move of num_workers at 330
    pl._physical_latest_cfg = {"num_workers": 20, "prefetch_factor": 2}
    pl._physical_changes = [("num_workers", 12, 100), ("prefetch_factor", 7, 200), ("prefetch_factor", 2, 260),
                            ("num_workers", 20, 330)]
    pl._physical_change_old = {("num_workers", 100): 4, ("prefetch_factor", 200): 2, ("prefetch_factor", 260): 7,
                               ("num_workers", 330): 12}
    pre, post = pl._sv_move_intervals(330)
    # before the 12->20 move the configuration (12, 2) held on (100,200] and again on (260,330]
    assert [tuple(x) for x in pre] == [(100, 200), (260, 330)], pre
    assert [tuple(x) for x in post] == [(330, float("inf"))], post
    # the old single-neighbour cut would have used only (260, 330]


def test_mechanism_confirmed_move_keeps_blocking_without_epoch_evidence():
    pl = _planner()
    _feed_epochs(pl, [1.0] * 3)                      # the run carries epoch identity
    pl._sv_last["num_workers"] = {"to": 12, "verdict": "collect", "exposure_ci": {"hi": -0.1, "lo": -0.3},
                                  "epoch_ci": None}
    entry = (4, 0.2, 1, 0.5, 12)
    assert pl._sv_mechanism_confirmed("num_workers", entry) is False
    pl._sv_last["num_workers"]["epoch_ci"] = {"lo": -0.5, "hi": 0.4, "est": -0.05}
    assert pl._sv_mechanism_confirmed("num_workers", entry) is True
    pl._sv_last["num_workers"]["epoch_ci"] = {"lo": 0.2, "hi": 0.9, "est": 0.5}
    assert pl._sv_mechanism_confirmed("num_workers", entry) is False
