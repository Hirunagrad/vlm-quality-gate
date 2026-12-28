"""Developer dashboard of the VLM quality gate.

Reads the table evaluations from the metric store (PostgreSQL) and shows the history of all gate
runs: the decision of each run, the Stage 1 p-value against alpha = 0.05 and the Stage 2 CHAIR-s
against the 20 % limit. Connection: DATABASE_URL from the environment or from Streamlit secrets.

Run locally:  pip install -r dashboard/requirements.txt  then  streamlit run dashboard/app.py
"""
import os

import altair as alt
import pandas as pd
import psycopg2
import streamlit as st

ALPHA = 0.05
CHAIR_S_LIMIT = 0.20
DECISIONS = ["PASSED", "BLOCKED_DRIFT", "BLOCKED_CAPTIONS", "DETECTOR_FAILED"]
COLOURS = ["#1a7f37", "#bc4c00", "#cf222e", "#6e7781"]      # passed, blocked at Stage 1, at Stage 2, error
SHAPES = ["circle", "triangle-down", "square", "cross"]
LABELS = {"PASSED": "Passed (released)", "BLOCKED_DRIFT": "Blocked: Stage 1, drift",
          "BLOCKED_CAPTIONS": "Blocked: Stage 2, captions", "DETECTOR_FAILED": "Error: self-test failed"}

st.set_page_config(page_title="VLM Quality Gate: run history", layout="wide")


def database_url():
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return url
    try:
        return st.secrets["DATABASE_URL"]
    except Exception:
        return None


@st.cache_data(ttl=60)
def load_runs(url):
    conn = psycopg2.connect(url) if url else psycopg2.connect(
        dbname="vlm_metrics", user="root", password=os.environ.get("DB_PASSWORD", "1234"),
        host="localhost", port="5433")
    with conn, conn.cursor() as cur:
        cur.execute("""SELECT id, run_number, commit_sha, scenario, model_version, mmd_p_value, similarity_score,
                              word_overlap_error, chair_i, chair_s, deployment_status, created_at
                       FROM evaluations ORDER BY id""")
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    for c in ["mmd_p_value", "similarity_score", "word_overlap_error", "chair_i", "chair_s"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["run"] = [f"#{int(n)}" if pd.notna(n) else f"row {i}" for n, i in zip(df["run_number"], df["id"])]
    df["decision"] = df["deployment_status"].map(LABELS).fillna(df["deployment_status"])
    return df


st.title("VLM Quality Gate: run history")
st.caption("Every run of the gate, passed or blocked, as stored in the metric store (PostgreSQL). "
           "Stage 1 blocks when the MMD p-value is below 0.05; Stage 2 blocks when more than 20 % "
           "of the golden-set captions name an invented object.")

try:
    df = load_runs(database_url())
except Exception as e:
    st.error(f"Cannot read the metric store: {e}")
    st.stop()
if df.empty:
    st.info("No runs stored yet. Push a commit or start the workflow to create the first row.")
    st.stop()

scenarios = sorted(df["scenario"].dropna().unique())
chosen = st.multiselect("Scenarios", scenarios, default=scenarios)
view = df[df["scenario"].isin(chosen)]

last = df.iloc[-1]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Runs stored", len(df))
c2.metric("Passed", int((df["deployment_status"] == "PASSED").sum()))
c3.metric("Blocked at Stage 1", int((df["deployment_status"] == "BLOCKED_DRIFT").sum()))
c4.metric("Blocked at Stage 2", int((df["deployment_status"] == "BLOCKED_CAPTIONS").sum()))
STAGE = {"BLOCKED_DRIFT": " (Stage 1)", "BLOCKED_CAPTIONS": " (Stage 2)"}
SHORT = {"PASSED": "Passed", "BLOCKED_DRIFT": "Blocked", "BLOCKED_CAPTIONS": "Blocked", "DETECTOR_FAILED": "Error"}
c5.metric(f"Latest run {last['run']}{STAGE.get(last['deployment_status'], '')}",
          SHORT.get(last["deployment_status"], str(last["deployment_status"])))

order = list(view["run"])
present = [d for d in DECISIONS if d in set(view["deployment_status"])] or DECISIONS
colour = alt.Color("decision:N", title="Decision",
                   scale=alt.Scale(domain=[LABELS[d] for d in present], range=[COLOURS[DECISIONS.index(d)] for d in present]),
                   legend=alt.Legend(orient="bottom", direction="horizontal", columns=2, labelLimit=0, symbolSize=150,
                                     labelFontSize=13, titleFontSize=13, titleColor="#24292f", labelColor="#24292f"))
# Shape and colour share one legend, so the legend shows the same marker as the chart.
shape = alt.Shape("decision:N", title="Decision", scale=alt.Scale(domain=[LABELS[d] for d in present],
                                                                  range=[SHAPES[DECISIONS.index(d)] for d in present]))
tip = ["run", "scenario", "decision", alt.Tooltip("mmd_p_value", format=".4f", title="MMD p-value"),
       alt.Tooltip("chair_s", format=".0%", title="CHAIR-s"), alt.Tooltip("created_at", title="time (UTC)"),
       "commit_sha"]
x = alt.X("run:N", sort=order, title="Gate run", axis=alt.Axis(labelAngle=0))


def chart(field, title, limit, limit_text, fmt, y_max):
    base = alt.Chart(view).encode(x=x)
    pts = base.mark_point(size=190, filled=True, stroke="white", strokeWidth=1.5, opacity=1).encode(
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=[0, y_max]), axis=alt.Axis(format=fmt)),
        color=colour, shape=shape, tooltip=tip)
    rule = alt.Chart(pd.DataFrame({"y": [limit]})).mark_rule(strokeDash=[6, 4], color="#57606a").encode(y="y:Q")
    text = alt.Chart(pd.DataFrame({"y": [limit], "t": [limit_text]})).mark_text(
        align="left", dx=4, dy=-8, color="#57606a", fontSize=12).encode(y="y:Q", text="t:N", x=alt.value(0))
    return (pts + rule + text).properties(height=320).configure_axis(
        gridColor="#eaeef2", labelColor="#57606a", titleColor="#24292f").configure_view(stroke=None)


left, right = st.columns(2)
with left:
    st.subheader("Stage 1: data check")
    st.altair_chart(chart("mmd_p_value", "MMD p-value", ALPHA, "alpha = 0.05: below means drift", ".2f", 1.0),
                    width='stretch')
with right:
    st.subheader("Stage 2: model check")
    has_s2 = view.dropna(subset=["chair_s"])
    if has_s2.empty:
        st.info("No run reached Stage 2 yet.")
    else:
        st.altair_chart(chart("chair_s", "CHAIR-s", CHAIR_S_LIMIT,
                              "limit 20 %: above blocks the release", ".0%", 0.5), width='stretch')
    st.caption("Runs blocked at Stage 1 have no CHAIR-s, because Stage 2 is skipped for them.")

st.subheader("All runs")
view = view.assign(mmd_p_value=[("< 0.01" if v == 0 else f"{v:.2f}") if pd.notna(v) else "" for v in view["mmd_p_value"]],
                   chair_s=[f"{v:.0%}" if pd.notna(v) else "" for v in view["chair_s"]],
                   similarity_score=[f"{v:.4f}" if pd.notna(v) else "" for v in view["similarity_score"]])
columns = ["run", "created_at", "commit_sha", "scenario", "deployment_status", "mmd_p_value", "chair_s",
           "similarity_score", "model_version"]
versions = view["model_version"].dropna().unique()
if len(versions) == 1:  # one model version: name it once instead of in every row
    st.caption(f"Model version in all runs: {versions[0]}")
    columns.remove("model_version")
table = view.sort_values("id", ascending=False)[columns]
st.dataframe(table.rename(columns={
    "created_at": "time (UTC)", "commit_sha": "commit", "deployment_status": "decision",
    "mmd_p_value": "MMD p-value", "chair_s": "CHAIR-s", "similarity_score": "ROUGE-L",
    "model_version": "model version"}), hide_index=True, width='stretch')
