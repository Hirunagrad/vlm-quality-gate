"""Rules that turn the stored gate runs into decisions and next steps for developers.

This file has no Streamlit code, so the rules can be tested on their own (see test_insights.py).
The limits are the same as in the gate: Stage 1 blocks when the MMD p-value is below ALPHA,
Stage 2 blocks when CHAIR-s (share of golden-set captions with an invented object) is above CHAIR_S_LIMIT.
"""
import math

import pandas as pd

ALPHA = 0.05
CHAIR_S_LIMIT = 0.20
GOLDEN_SET_SIZE = 50
NEAR_P = 2 * ALPHA            # a passed p-value below this is "close to the limit"
NEAR_CHAIR = 0.05             # a passed CHAIR-s within 5 percentage points of the limit is "close"

# tone: good / serious / critical / neutral (status colours in the dashboard, always shown with icon + label)
DECISIONS = {
    "PASSED": {"label": "Passed", "long": "Passed: release approved", "tone": "good", "shape": "circle"},
    "BLOCKED_DRIFT": {"label": "Blocked at Stage 1", "long": "Blocked at Stage 1: the images changed",
                      "tone": "serious", "shape": "triangle-down"},
    "BLOCKED_CAPTIONS": {"label": "Blocked at Stage 2", "long": "Blocked at Stage 2: invented objects",
                         "tone": "critical", "shape": "square"},
    "DETECTOR_FAILED": {"label": "Error", "long": "Error: the drift detector failed its self-test",
                        "tone": "neutral", "shape": "cross"},
}
# Manual test scenarios of the workflow and the decision the gate must give for them.
TEST_SCENARIOS = {
    "new_xray_batch": {"label": "Test: new X-ray batch", "expected": "BLOCKED_DRIFT", "stage": "Stage 1"},
    "broken_preprocessing": {"label": "Test: faulty preprocessing", "expected": "BLOCKED_CAPTIONS",
                             "stage": "Stage 2"},
}


def info(status):
    return DECISIONS.get(status, {"label": str(status), "long": str(status), "tone": "neutral", "shape": "diamond"})


def is_test(scenario):
    return scenario in TEST_SCENARIOS


def scenario_label(scenario):
    if scenario in TEST_SCENARIOS:
        return TEST_SCENARIOS[scenario]["label"]
    return "Normal run" if scenario in (None, "", "normal") else str(scenario)


def missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def fmt_p(p):
    if missing(p):
        return "not measured"
    return "< 0.01" if p < 0.01 else f"{p:.2f}"


def fmt_pct(v):
    return "not measured" if missing(v) else f"{v * 100:.0f} %"


def flagged(chair_s):
    return None if missing(chair_s) else int(round(chair_s * GOLDEN_SET_SIZE))


def run_name(r):
    return f"run {r['run']}"


def prepare(df):
    """Add the columns the dashboard needs. Rows must be in the order they were stored (by id)."""
    df = df.sort_values("id").reset_index(drop=True).copy()
    for c in ["mmd_p_value", "similarity_score", "word_overlap_error", "chair_i", "chair_s"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["run"] = [f"#{int(n)}" if pd.notna(n) else f"row {i}" for n, i in zip(df["run_number"], df["id"])]
    df["is_test"] = df["scenario"].map(is_test)
    df["scenario_label"] = df["scenario"].map(scenario_label)
    df["decision_label"] = df["deployment_status"].map(lambda s: info(s)["label"])
    df["tone"] = df["deployment_status"].map(lambda s: info(s)["tone"])
    df["p_text"] = df["mmd_p_value"].map(fmt_p)
    df["chair_s_text"] = df["chair_s"].map(fmt_pct)
    return df


def last_where(df, mask):
    sub = df[mask]
    return None if sub.empty else sub.iloc[-1]


def release_status(df):
    """State of the release, judged on normal runs only (test scenarios never decide a release)."""
    normal = df[~df["is_test"]]
    if normal.empty:
        return {"tone": "neutral", "title": "No normal run yet",
                "text": "Push a commit to run the gate on the current model version.", "latest": None,
                "released": None, "blocked_in_a_row": 0}
    latest = normal.iloc[-1]
    released = last_where(normal, normal["deployment_status"] == "PASSED")
    in_a_row = 0
    for s in reversed(list(normal["deployment_status"])):
        if s == "PASSED":
            break
        in_a_row += 1
    if latest["deployment_status"] == "PASSED":
        title, tone = f"Release approved: {run_name(latest)} passed both checks", "good"
        text = "The release job ran for this version. No action is needed."
    elif latest["deployment_status"] == "DETECTOR_FAILED":
        title, tone = f"Gate error in {run_name(latest)}: fix the pipeline first", "neutral"
        text = "The drift detector failed its self-test, so no decision was made."
    else:
        title, tone = f"Do not release: {run_name(latest)} was {info(latest['deployment_status'])['label'].lower()}", \
            info(latest["deployment_status"])["tone"]
        text = advice(latest, df)["headline"]
    return {"tone": tone, "title": title, "text": text, "latest": latest, "released": released,
            "blocked_in_a_row": in_a_row}


def gate_health(df):
    """Did the gate catch each simulated fault the last time it was tested?"""
    out = []
    for key, t in TEST_SCENARIOS.items():
        last = last_where(df, df["scenario"] == key)
        if last is None:
            out.append({"scenario": key, "label": t["label"], "state": "not run", "tone": "neutral",
                        "text": f"Not tested yet: start the scenario {key} from the Actions page.", "run": None})
        elif last["deployment_status"] == t["expected"]:
            out.append({"scenario": key, "label": t["label"], "state": "caught", "tone": "good",
                        "text": f"Caught at {t['stage']} in {run_name(last)}, as expected.", "run": last})
        else:
            out.append({"scenario": key, "label": t["label"], "state": "missed", "tone": "critical",
                        "text": f"Missed in {run_name(last)}: the result was {info(last['deployment_status'])['label']}, "
                                f"expected {info(t['expected'])['label']}. Check the gate before trusting releases.",
                        "run": last})
    return out


def last_passed_before(df, run):
    earlier = df[(df["id"] < run["id"]) & (df["deployment_status"] == "PASSED") & (~df["is_test"])]
    return None if earlier.empty else earlier.iloc[-1]


def advice(run, df, repo=None):
    """Headline and numbered next steps for one run."""
    s, sc = run["deployment_status"], run["scenario"]
    p, cs = run["mmd_p_value"], run["chair_s"]
    ref = last_passed_before(df, run)
    k = flagged(cs)
    steps, notes = [], []

    if is_test(sc):
        t = TEST_SCENARIOS[sc]
        if s == t["expected"]:
            return {"tone": "good", "headline": f"Expected result: the gate caught the simulated fault "
                    f"({t['label'][6:]}) at {t['stage']}.",
                    "steps": ["No action is needed. This was a manual test of the gate, not a model version to release.",
                              "Run the test scenarios again after every change to the gate code or its limits."],
                    "notes": []}
        return {"tone": "critical", "headline": f"The gate missed a simulated fault: {t['label'][6:]} should be "
                f"blocked at {t['stage']}, but the result was {info(s)['label']}.",
                "steps": ["Do not trust new releases until this is fixed.",
                          "Open the job log of this run and check the step of " + t["stage"] + ".",
                          "Check recent changes to the gate code, the limits and the golden set.",
                          "Start the scenario again from the Actions page after the fix."],
                "notes": []}

    if s == "PASSED":
        headline = "Release approved: both checks passed and the release job ran."
        steps.append(f"Stage 1: p = {fmt_p(p)}, above alpha = {ALPHA}: the images match the reference batch.")
        steps.append(f"Stage 2: CHAIR-s {fmt_pct(cs)} ({k} of {GOLDEN_SET_SIZE} captions), "
                     f"{(CHAIR_S_LIMIT - cs) * 100:.0f} percentage points below the limit."
                     if not missing(cs) else "Stage 2: no CHAIR-s stored.")
        steps.append("No action is needed. Keep the golden set and the reference batch unchanged, "
                     "so that the next runs stay comparable.")
        if not missing(p) and p < NEAR_P:
            notes.append(("serious", f"Stage 1 is close to its limit (p = {fmt_p(p)}). Look at where the images come from."))
        if not missing(cs) and CHAIR_S_LIMIT - cs <= NEAR_CHAIR:
            notes.append(("serious", f"Stage 2 is close to its limit (CHAIR-s {fmt_pct(cs)}). "
                                     "Read the flagged captions before the next change."))
        return {"tone": "good", "headline": headline, "steps": steps, "notes": notes}

    if s == "BLOCKED_DRIFT":
        headline = (f"Do not release: the new images differ from the images the model was tested on "
                    f"(p {fmt_p(p) if fmt_p(p).startswith('<') else '= ' + fmt_p(p)}, alpha = {ALPHA}).")
        steps = ["The release job was skipped, so nothing was released. Stage 2 did not run.",
                 "Find out what changed in the input: a new camera, client, file format or preprocessing step.",
                 "Look at a sample of the new images next to the reference photos.",
                 "If the change is a mistake, fix the data pipeline and run the gate again.",
                 "If the new images are expected, test the model on them first: add some of them, with human "
                 "captions, to the golden set and update the reference batch before the next release."]
        return {"tone": "serious", "headline": headline, "steps": steps, "notes": notes}

    if s == "BLOCKED_CAPTIONS":
        headline = (f"Do not release: {k} of {GOLDEN_SET_SIZE} golden-set captions name an object that is not in "
                    f"the photo (CHAIR-s {fmt_pct(cs)}, limit {CHAIR_S_LIMIT * 100:.0f} %).")
        steps.append("The release job was skipped, so nothing was released.")
        if ref is not None:
            change = f"CHAIR-s rose from {fmt_pct(ref['chair_s'])} to {fmt_pct(cs)}"
            if not missing(ref["similarity_score"]) and not missing(run["similarity_score"]):
                change += f", ROUGE-L went from {ref['similarity_score']:.4f} to {run['similarity_score']:.4f}"
            steps.append(f"Compare with the last passed {run_name(ref)} (commit {ref['commit_sha']}): {change}.")
            if repo and ref["commit_sha"] and run["commit_sha"] and ref["commit_sha"] != run["commit_sha"]:
                steps.append(f"Read the code changes between the two commits: "
                             f"https://github.com/{repo}/compare/{ref['commit_sha']}...{run['commit_sha']}")
        steps.append("Check what touches the images or the model: image preprocessing, model weights and "
                     "the settings of caption generation.")
        steps.append("Download the gate output of the run (Actions page, artifact gate-output) and read the "
                     "captions that name an invented object.")
        steps.append("Fix the cause and push again: the gate runs on every push.")
        return {"tone": "critical", "headline": headline, "steps": steps, "notes": notes}

    if s == "DETECTOR_FAILED":
        return {"tone": "neutral", "headline": "The gate itself failed: the drift detector did not pass its self-test, "
                "so the pipeline is red and no decision was made.",
                "steps": ["Open the job log of this run and read the step Stage 1.",
                          "Check that the reference, clean and X-ray data were downloaded.",
                          "Run the gate again; if it fails again, fix the detector before any release."],
                "notes": []}

    return {"tone": "neutral", "headline": f"Unknown decision {s}.", "steps": ["Open the job log of this run."],
            "notes": []}


def watch_list(df):
    """Points across all runs that a developer should know about, most important first."""
    items = []
    for h in gate_health(df):
        if h["state"] == "missed":
            items.append(("critical", f"{h['label']}: {h['text']}"))
    rel = release_status(df)
    if rel["blocked_in_a_row"] >= 2:
        first = df[~df["is_test"]].iloc[-rel["blocked_in_a_row"]]
        items.append(("critical", f"Releases have been blocked for {rel['blocked_in_a_row']} normal runs in a row, "
                                  f"since {run_name(first)}."))
    s2 = df[(~df["is_test"]) & df["chair_s"].notna()]
    if len(s2) >= 3 and s2["chair_s"].iloc[-1] > s2["chair_s"].iloc[-2] > s2["chair_s"].iloc[-3]:
        items.append(("serious", f"CHAIR-s rose in each of the last three normal runs "
                                 f"({', '.join(fmt_pct(v) for v in s2['chair_s'].iloc[-3:])})."))
    if rel["latest"] is not None and rel["latest"]["deployment_status"] == "PASSED":
        for tone, text in advice(rel["latest"], df)["notes"]:
            items.append((tone, text))
    for h in gate_health(df):
        if h["state"] == "not run":
            items.append(("neutral", f"{h['label']}: {h['text']}"))
    tests = df[df["is_test"]]
    if not tests.empty and pd.notna(df["created_at"].max()):
        age = (df["created_at"].max() - tests["created_at"].max()).days
        if age > 30:
            items.append(("neutral", f"The test scenarios last ran {age} days before the newest run. "
                                     "Run them again to check that the gate still catches faults."))
    if not items:
        items.append(("good", "Nothing to watch: the latest normal run passed with room to spare, "
                              "and the gate caught every simulated fault."))
    return items


def what_if(df, alpha, limit):
    """Decision each run would get with other limits. Stage 2 is unknown for runs where it did not run."""
    out = []
    for _, r in df.iterrows():
        p, cs, now = r["mmd_p_value"], r["chair_s"], r["deployment_status"]
        if now == "DETECTOR_FAILED" or missing(p):
            new = now
        elif p < alpha:
            new = "BLOCKED_DRIFT"
        elif missing(cs):
            new = "UNKNOWN"
        elif cs > limit:
            new = "BLOCKED_CAPTIONS"
        else:
            new = "PASSED"
        out.append(new)
    res = df.copy()
    res["what_if"] = out
    res["what_if_label"] = [("Stage 2 would run (result unknown)" if x == "UNKNOWN" else info(x)["label"]) for x in out]
    res["changed"] = res["what_if"] != res["deployment_status"]
    return res


MEASURES = [  # column, name, format, rule, direction of "better" (+1 higher is better, -1 lower is better, 0 record)
    ("mmd_p_value", "MMD p-value (Stage 1)", "p", f"below {ALPHA} blocks", +1),
    ("chair_s", "CHAIR-s (Stage 2)", "pct", f"above {CHAIR_S_LIMIT * 100:.0f} % blocks", -1),
    ("chair_i", "CHAIR-i", "pct", "record only", -1),
    ("similarity_score", "ROUGE-L", "f4", "record only", +1),
    ("word_overlap_error", "Word-overlap error H", "f4", "record only", -1),
]


def fmt_value(v, kind):
    if missing(v):
        return ""
    return {"p": fmt_p, "pct": fmt_pct}.get(kind, lambda x: f"{x:.4f}")(v)


def compare(a, b):
    """Rows of a side-by-side comparison of two runs; 'better' is True, False or None per measure."""
    rows = []
    for col, name, kind, rule, sign in MEASURES:
        va, vb = a[col], b[col]
        if missing(va) or missing(vb):
            change, better = "", None
        else:
            d = float(vb - va)
            if abs(d) < 1e-9:
                change, better = "no change", None
            else:
                change = f"{d * 100:+.0f} pp" if kind == "pct" else f"{d:+.2f}" if kind == "p" else f"{d:+.4f}"
                better = bool(d * sign > 0)
        rows.append({"measure": name, "a": fmt_value(va, kind), "b": fmt_value(vb, kind), "change": change,
                     "better": better, "rule": rule})
    return rows
