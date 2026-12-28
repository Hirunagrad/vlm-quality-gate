"""Checks of the dashboard rules. Run:  python dashboard/test_insights.py  (or pytest dashboard)."""
import pandas as pd

import insights as ins


def runs(*rows):
    cols = ["id", "run_number", "commit_sha", "scenario", "model_version", "mmd_p_value", "similarity_score",
            "word_overlap_error", "chair_i", "chair_s", "deployment_status", "created_at"]
    data = []
    for i, (scen, p, cs, status) in enumerate(rows, 1):
        rouge = None if cs is None else 0.52
        data.append([i, 16 + i, "07464c8", scen, "blip", p, rouge, None if rouge is None else 1 - rouge,
                     None if cs is None else cs * 0.8, cs, status, pd.Timestamp("2026-12-28") + pd.Timedelta(minutes=i)])
    return ins.prepare(pd.DataFrame(data, columns=cols))


REAL = runs(("normal", 0.90, 0.06, "PASSED"), ("new_xray_batch", 0.0, None, "BLOCKED_DRIFT"),
            ("broken_preprocessing", 0.91, 0.36, "BLOCKED_CAPTIONS"))


def test_release_status_uses_normal_runs_only():
    rel = ins.release_status(REAL)
    assert rel["tone"] == "good" and rel["latest"]["run"] == "#17" and rel["blocked_in_a_row"] == 0


def test_gate_health_caught_both_faults():
    assert [h["state"] for h in ins.gate_health(REAL)] == ["caught", "caught"]


def test_missed_fault_is_critical():
    df = runs(("normal", 0.9, 0.06, "PASSED"), ("broken_preprocessing", 0.9, 0.10, "PASSED"))
    h = {x["scenario"]: x for x in ins.gate_health(df)}
    assert h["broken_preprocessing"]["state"] == "missed" and h["new_xray_batch"]["state"] == "not run"
    assert ins.advice(df.iloc[-1], df)["tone"] == "critical"
    assert ins.watch_list(df)[0][0] == "critical"


def test_blocked_normal_run_gives_steps_and_compare_link():
    df = runs(("normal", 0.9, 0.06, "PASSED"), ("normal", 0.9, 0.30, "BLOCKED_CAPTIONS"))
    df.loc[1, "commit_sha"] = "abc1234"
    a = ins.advice(df.iloc[-1], df, "owner/repo")
    assert "15 of 50" in a["headline"]
    assert any("compare/07464c8...abc1234" in s for s in a["steps"])
    assert ins.release_status(df)["tone"] == "critical"


def test_blocked_in_a_row_is_watched():
    df = runs(("normal", 0.9, 0.06, "PASSED"), ("normal", 0.01, None, "BLOCKED_DRIFT"),
              ("normal", 0.9, 0.30, "BLOCKED_CAPTIONS"))
    assert ins.release_status(df)["blocked_in_a_row"] == 2
    assert any("2 normal runs in a row" in t for _, t in ins.watch_list(df))


def test_near_limit_warning():
    df = runs(("normal", 0.07, 0.18, "PASSED"))
    notes = ins.advice(df.iloc[-1], df)["notes"]
    assert len(notes) == 2


def test_what_if():
    same = ins.what_if(REAL, ins.ALPHA, ins.CHAIR_S_LIMIT)
    assert not same["changed"].any()            # the gate's own limits give the stored decisions
    strict = ins.what_if(REAL, 0.05, 0.05)
    assert list(strict["what_if"]) == ["BLOCKED_CAPTIONS", "BLOCKED_DRIFT", "BLOCKED_CAPTIONS"]
    loose = ins.what_if(REAL, 0.05, 0.40)
    assert list(loose["what_if"]) == ["PASSED", "BLOCKED_DRIFT", "PASSED"]


def test_compare_directions():
    rows = {r["measure"]: r for r in ins.compare(REAL.iloc[0], REAL.iloc[2])}
    assert rows["CHAIR-s (Stage 2)"]["change"] == "+30 pp" and rows["CHAIR-s (Stage 2)"]["better"] is False
    assert rows["MMD p-value (Stage 1)"]["better"] is True
    empty = {r["measure"]: r for r in ins.compare(REAL.iloc[0], REAL.iloc[1])}
    assert empty["CHAIR-s (Stage 2)"]["b"] == "" and empty["CHAIR-s (Stage 2)"]["better"] is None


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} checks passed")
