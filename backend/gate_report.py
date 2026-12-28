"""Reports the decision of a gate stage without failing the pipeline.

The colour of a CI run shows the health of the software, not the gate decision:
  * the job ends with exit code 0 when every step ran correctly, also when the gate blocks a release;
  * the job ends with exit code 1 only for a real error (missing data, crash, database error,
    or a drift detector that fails its self-test).
The decision itself is written as a step output (read by the workflow, which skips the release
job when the decision is not PASSED), to the run summary on GitHub and to gate_output/.
"""
import json
import os

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "gate_output")


def report(stage, decision, reason, metrics=None):
    """stage: 'stage1' or 'stage2'; decision: CONTINUE, PASSED, BLOCKED_DRIFT or BLOCKED_CAPTIONS."""
    metrics = metrics or {}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"decision_{stage}.json"), "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "decision": decision, "reason": reason, **metrics}, f, indent=2)

    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"decision={decision}\n")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        title = {"stage1": "Stage 1: data check", "stage2": "Stage 2: model check"}[stage]
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"### {title}: **{decision}**\n\n{reason}\n\n")
            if metrics:
                f.write("| Measure | Value |\n| --- | --- |\n")
                for k, v in metrics.items():
                    f.write(f"| {k} | {v} |\n")
                f.write("\n")
    print(f"\nGATE DECISION ({stage}): {decision}")
