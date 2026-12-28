"""Developer dashboard of the VLM quality gate.

Reads the table evaluations from the metric store (PostgreSQL) and helps developers decide what to do:
the release status, whether the gate still catches simulated faults, the next steps for the latest run,
the history of both checks, the details of each run, a comparison of two runs and a what-if view of the limits.
Connection: DATABASE_URL from the environment or from Streamlit secrets (local database otherwise).

Run locally:  pip install -r dashboard/requirements.txt  then  streamlit run dashboard/app.py
"""
import html
import os
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import psycopg2
import streamlit as st

import insights as ins

st.set_page_config(page_title="VLM Quality Gate", page_icon=":material/verified:", layout="wide")

# ---------- colours: status palette (always shown with an icon and a label), inks and chart chrome ----------
TONE = {"good": "#0aac23", "serious": "#f18a59", "critical": "#dc3c3d", "warning": "#fbb315", "neutral": "#8c8c8c"}
TINT = {"good": "#eef9f0", "serious": "#fef4ee", "critical": "#fdf0f0", "warning": "#fff8e6", "neutral": "#f4f4f4"}
EDGE = {"good": "#c3e9cb", "serious": "#f9d6c4", "critical": "#f4c6c6", "warning": "#f6dfa4", "neutral": "#e2e2e2"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD_TEXT, BAD_TEXT = "#006c10", "#b42318"
ORDER = ["PASSED", "BLOCKED_DRIFT", "BLOCKED_CAPTIONS", "DETECTOR_FAILED"]


def repo_name():
    for key in ("GITHUB_REPO", "GITHUB_REPOSITORY"):
        if os.environ.get(key):
            return os.environ[key]
        try:
            return st.secrets[key]
        except Exception:
            pass
    return "Hirunagrad/vlm-quality-gate"


REPO = repo_name()


def database_url():
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return url
    try:
        return st.secrets["DATABASE_URL"]
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner="Reading the metric store ...")
def load_runs(url):
    conn = psycopg2.connect(url) if url else psycopg2.connect(
        dbname="vlm_metrics", user=os.environ.get("DB_USER", "root"), password=os.environ.get("DB_PASSWORD", "1234"),
        host=os.environ.get("DB_HOST", "localhost"), port=os.environ.get("DB_PORT", "5433"))
    with conn, conn.cursor() as cur:
        cur.execute("""SELECT id, run_number, commit_sha, scenario, model_version, mmd_p_value, similarity_score,
                              word_overlap_error, chair_i, chair_s, deployment_status, created_at
                       FROM evaluations ORDER BY id""")
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    conn.close()
    return pd.DataFrame(rows, columns=cols), datetime.now(timezone.utc)


# ---------- small HTML helpers ----------
ICON_PATHS = {
    "good": '<path d="M7 12.5l3.2 3.2L17 9" fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>',
    "critical": '<path d="M8.5 8.5l7 7M15.5 8.5l-7 7" stroke="white" stroke-width="2.4" stroke-linecap="round"/>',
    "serious": '<path d="M12 7v6.5" stroke="white" stroke-width="2.4" stroke-linecap="round"/><circle cx="12" cy="17" r="1.4" fill="white"/>',
    "warning": '<path d="M12 7v6.5" stroke="#0b0b0b" stroke-width="2.4" stroke-linecap="round"/><circle cx="12" cy="17" r="1.4" fill="#0b0b0b"/>',
    "neutral": '<circle cx="12" cy="8" r="1.4" fill="white"/><path d="M12 11v6" stroke="white" stroke-width="2.4" stroke-linecap="round"/>',
}


def icon(tone, size=22):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" aria-hidden="true" style="flex:none">'
            f'<circle cx="12" cy="12" r="12" fill="{TONE[tone]}"/>{ICON_PATHS[tone]}</svg>')


def esc(x):
    return html.escape(str(x))


def commit_link(sha):
    if not sha:
        return ""
    return f'<a href="https://github.com/{REPO}/commit/{esc(sha)}" target="_blank">{esc(sha)}</a>'


def when(ts):
    return "" if pd.isna(ts) else pd.Timestamp(ts).strftime("%d %b %Y, %H:%M UTC")


def chip(r):
    t = r["tone"]
    return (f'<div class="vqg-chip" title="{esc(r["scenario_label"])} | {esc(r["decision_label"])} | {esc(when(r["created_at"]))}">'
            f'{icon(t, 16)}<span class="vqg-chip-run">{esc(r["run"])}</span>'
            f'<span class="vqg-chip-txt">{esc(r["decision_label"])}</span>'
            f'{"<span class=vqg-test>test</span>" if r["is_test"] else ""}</div>')


st.markdown(f"""
<style>
.block-container {{padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1320px;}}
.vqg-head {{display:flex; justify-content:space-between; align-items:flex-end; gap:16px; margin-bottom:14px;}}
.vqg-head h1 {{font-size:1.9rem; font-weight:700; color:{INK}; margin:0; padding:0; letter-spacing:-0.01em;}}
.vqg-sub {{color:{INK2}; font-size:0.98rem; margin-top:2px;}}
.vqg-src {{color:{INK2}; font-size:0.85rem; text-align:right; line-height:1.5;}}
.vqg-card {{border:1px solid rgba(11,11,11,0.10); border-radius:14px; padding:18px 20px; background:#fff; height:100%;}}
.vqg-kicker {{font-size:0.76rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:{INK2};}}
.vqg-hero {{display:flex; gap:14px; align-items:flex-start;}}
.vqg-title {{font-size:1.32rem; font-weight:700; color:{INK}; margin:3px 0 4px; line-height:1.3;}}
.vqg-body {{color:#333; font-size:0.97rem; line-height:1.5;}}
.vqg-meta {{color:{INK2}; font-size:0.86rem; margin-top:10px; line-height:1.6;}}
.vqg-meta a, .vqg-src a {{color:#0969da; text-decoration:none;}}
.vqg-row {{display:flex; gap:10px; align-items:flex-start; margin-top:10px; font-size:0.93rem; color:#333; line-height:1.45;}}
.vqg-row b {{color:{INK};}}
.vqg-steps {{margin:8px 0 0 0; padding-left:1.3rem; color:#333; font-size:0.95rem; line-height:1.55;}}
.vqg-steps li {{margin-bottom:4px;}}
.vqg-chips {{display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 6px;}}
.vqg-chip {{display:flex; align-items:center; gap:6px; border:1px solid rgba(11,11,11,0.10); border-radius:999px;
            padding:4px 11px 4px 5px; background:#fff; font-size:0.86rem; color:{INK};}}
.vqg-chip-run {{font-weight:700;}}
.vqg-chip-txt {{color:{INK2};}}
.vqg-test {{font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:{INK2};
            border:1px solid {AXIS}; border-radius:6px; padding:0 5px;}}
.vqg-table {{width:100%; border-collapse:collapse; font-size:0.93rem;}}
.vqg-table th {{text-align:left; color:{INK2}; font-weight:600; border-bottom:1px solid {AXIS}; padding:7px 10px;}}
.vqg-table td {{border-bottom:1px solid {GRID}; padding:7px 10px; color:{INK}; font-variant-numeric:tabular-nums;}}
.vqg-table td.vqg-better {{color:{GOOD_TEXT}; font-weight:600;}}
.vqg-table td.vqg-worse {{color:{BAD_TEXT}; font-weight:600;}}
.vqg-table th, .vqg-table td {{border-left:none !important; border-right:none !important; border-top:none !important;}}
div[data-testid="stMetric"] {{border:1px solid rgba(11,11,11,0.10); border-radius:14px; padding:12px 16px; background:#fff;}}
div[data-testid="stMetricLabel"] p {{font-size:0.86rem; color:{INK2}; white-space:normal !important; overflow:visible !important; text-overflow:clip !important;}}
[data-testid="stMetricLabel"] .stMarkdownEllipsis, [data-testid="stMetricLabel"] p {{white-space:normal !important; overflow:visible !important; text-overflow:clip !important;}}
div[data-testid="stMetricValue"] {{font-size:1.85rem; font-weight:700; color:{INK};}}
button[data-baseweb="tab"] p {{font-size:0.98rem; font-weight:600;}}
</style>
""", unsafe_allow_html=True)

# ---------- data ----------
url = database_url()
source = "permanent database (DATABASE_URL)" if url else "local database"
try:
    raw, loaded_at = load_runs(url)
except Exception as e:
    st.error(f"Cannot read the metric store ({source}): {e}")
    st.info("Set DATABASE_URL in the Streamlit secrets, or start the local database (docker compose up -d).")
    st.stop()
if raw.empty:
    st.info("No runs stored yet. Push a commit or start the workflow on the Actions page to create the first row.")
    st.stop()
df = ins.prepare(raw)

# ---------- sidebar: source, refresh, rules, links ----------
with st.sidebar:
    st.markdown("### :material/verified: VLM Quality Gate")
    st.caption(f"Source: {source}  \nLoaded {loaded_at.strftime('%H:%M:%S UTC')}, {len(df)} runs")
    if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    auto = st.toggle("Check for new runs every minute", value=False)
    st.divider()
    st.markdown("**Rules of the gate**")
    st.markdown(f"- **Stage 1, data check:** blocks when the MMD p-value is below {ins.ALPHA}.\n"
                f"- **Stage 2, model check:** blocks when more than {ins.CHAIR_S_LIMIT * 100:.0f} % of the "
                f"{ins.GOLDEN_SET_SIZE} golden-set captions name an invented object (CHAIR-s).\n"
                "- **ROUGE-L** is stored as a record only.\n"
                "- A blocked run is a result, not an error: the pipeline stays green and only the release job is skipped.")
    st.divider()
    st.markdown("**Links**")
    st.markdown(f"- [Repository](https://github.com/{REPO})\n"
                f"- [Workflow runs](https://github.com/{REPO}/actions/workflows/quality_gate.yml)\n"
                f"- [Start a test scenario](https://github.com/{REPO}/actions/workflows/quality_gate.yml) "
                "(Run workflow, choose a scenario)")

if auto:
    @st.fragment(run_every="60s")
    def watch_for_new_runs():
        try:
            conn = psycopg2.connect(url) if url else None
            if conn is not None:
                with conn, conn.cursor() as cur:
                    cur.execute("SELECT max(id) FROM evaluations")
                    newest = cur.fetchone()[0]
                conn.close()
                if newest is not None and newest != int(df["id"].max()):
                    st.cache_data.clear()
                    st.rerun(scope="app")
        except Exception:
            pass
    watch_for_new_runs()

# ---------- header ----------
st.markdown(f"""
<div class="vqg-head">
  <div><h1>VLM Quality Gate</h1>
       <div class="vqg-sub">Release decisions of the CI/CD gate for the caption model, and what to do next</div></div>
  <div class="vqg-src">{len(df)} runs stored, newest {esc(when(df['created_at'].max()))}<br>
       Model version: {esc(', '.join(df['model_version'].dropna().unique()[:2]))}</div>
</div>""", unsafe_allow_html=True)

# ---------- 1. release status and gate health (all runs, not filtered) ----------
rel = ins.release_status(df)
health = ins.gate_health(df)
c_rel, c_health = st.columns([1.75, 1], gap="medium")
with c_rel:
    lat, relz = rel["latest"], rel["released"]
    meta = []
    if lat is not None:
        meta.append(f"Latest normal run: <b>{esc(lat['run'])}</b>, commit {commit_link(lat['commit_sha'])}, "
                    f"{esc(when(lat['created_at']))}")
    if relz is not None:
        meta.append(f"Last released version: <b>{esc(relz['run'])}</b>, commit {commit_link(relz['commit_sha'])}, "
                    f"{esc(when(relz['created_at']))}")
    elif lat is not None:
        meta.append("No normal run has passed yet, so nothing has been released.")
    st.markdown(f"""
<div class="vqg-card" style="background:{TINT[rel['tone']]}; border-color:{EDGE[rel['tone']]};">
  <div class="vqg-kicker">Release status</div>
  <div class="vqg-hero" style="margin-top:6px">{icon(rel['tone'], 38)}
    <div><div class="vqg-title">{esc(rel['title'])}</div>
         <div class="vqg-body">{esc(rel['text'])}</div>
         <div class="vqg-meta">{'<br>'.join(meta)}</div></div></div>
</div>""", unsafe_allow_html=True)
with c_health:
    rows = "".join(f'<div class="vqg-row">{icon(h["tone"], 20)}<div><b>{esc(h["label"])}</b><br>{esc(h["text"])}</div></div>'
                   for h in health)
    st.markdown(f"""
<div class="vqg-card">
  <div class="vqg-kicker">Gate health: simulated faults</div>
  {rows}
</div>""", unsafe_allow_html=True)

st.write("")

# ---------- 2. key figures (all runs) ----------
normal = df[~df["is_test"]]
s2_normal = normal.dropna(subset=["chair_s"])
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Runs stored", len(df), help="All runs of the gate, normal runs and test scenarios.")
pass_rate = (normal["deployment_status"] == "PASSED").mean() if len(normal) else float("nan")
k2.metric("Normal runs passed", f"{(normal['deployment_status'] == 'PASSED').sum()} of {len(normal)}",
          help="Test scenarios are left out: they are meant to be blocked.")
k3.metric("Blocked at Stage 1", int((df["deployment_status"] == "BLOCKED_DRIFT").sum()),
          help="The images differed from the reference batch (drift).")
k4.metric("Blocked at Stage 2", int((df["deployment_status"] == "BLOCKED_CAPTIONS").sum()),
          help="Too many golden-set captions named an invented object.")
if len(s2_normal):
    last_cs = s2_normal["chair_s"].iloc[-1]
    delta = (f"{(last_cs - s2_normal['chair_s'].iloc[-2]) * 100:+.0f} pp"
             if len(s2_normal) >= 2 else None)
    k5.metric("Latest CHAIR-s", ins.fmt_pct(last_cs), delta=delta, delta_color="inverse",
              help=f"Latest normal run; the change is against the normal run before it. Share of golden-set captions with an invented object. Limit {ins.CHAIR_S_LIMIT * 100:.0f} %.")
else:
    k5.metric("Latest CHAIR-s", "none yet")

# ---------- 3. what to do now (latest run of any kind) ----------
latest_any = df.iloc[-1]
adv = ins.advice(latest_any, df, REPO)
watch = ins.watch_list(df)
c_do, c_watch = st.columns([1.75, 1], gap="medium")
with c_do:
    steps = "".join(f"<li>{esc(s)}</li>" for s in adv["steps"])
    st.markdown(f"""
<div class="vqg-card">
  <div class="vqg-kicker">What to do now: latest run {esc(latest_any['run'])}</div>
  <div class="vqg-hero" style="margin-top:8px">{icon(adv['tone'], 24)}
     <div class="vqg-body"><b>{esc(adv['headline'])}</b>
     <div class="vqg-meta" style="margin-top:2px">{esc(latest_any['scenario_label'])} · commit {commit_link(latest_any['commit_sha'])} · {esc(when(latest_any['created_at']))}</div></div></div>
  <ol class="vqg-steps">{steps}</ol>
</div>""", unsafe_allow_html=True)
with c_watch:
    rows = "".join(f'<div class="vqg-row">{icon(t, 20)}<div>{esc(x)}</div></div>' for t, x in watch)
    st.markdown(f"""<div class="vqg-card"><div class="vqg-kicker">Watch list</div>{rows}</div>""",
                unsafe_allow_html=True)

st.write("")
st.markdown("#### Run history")

# ---------- 4. one filter row for everything below ----------
f1, f2, f3, f4 = st.columns([1.3, 1.2, 2.3, 0.8], gap="small")
dmin, dmax = df["created_at"].min().date(), df["created_at"].max().date()
with f1:
    period = st.date_input("Period", value=(dmin, dmax), min_value=dmin, max_value=dmax, format="DD.MM.YYYY")
with f2:
    kind = st.segmented_control("Run type", ["All", "Normal", "Tests"], default="All")
with f3:
    labels_present = [ins.info(s)["label"] for s in ORDER if s in set(df["deployment_status"])] + \
                     sorted({ins.info(s)["label"] for s in df["deployment_status"] if s not in ORDER})
    chosen = st.pills("Decision", labels_present, default=labels_present, selection_mode="multi")
with f4:
    last_n = st.slider("Newest runs shown", min_value=1, max_value=len(df), value=min(len(df), 30))

view = df.copy()
if isinstance(period, (tuple, list)) and len(period) == 2:
    view = view[(view["created_at"].dt.date >= period[0]) & (view["created_at"].dt.date <= period[1])]
if kind == "Normal":
    view = view[~view["is_test"]]
elif kind == "Tests":
    view = view[view["is_test"]]
view = view[view["decision_label"].isin(chosen or [])].tail(last_n)

if view.empty:
    st.info("No run matches the filters. Widen the period or choose more decisions.")
    st.stop()

# ---------- charts ----------
present = [s for s in ORDER if s in set(df["deployment_status"])] + \
          sorted({s for s in df["deployment_status"] if s not in ORDER})
DOMAIN = [ins.info(s)["label"] for s in present]
COLOR = alt.Color("decision_label:N", title=None, scale=alt.Scale(domain=DOMAIN, range=[TONE[ins.info(s)["tone"]] for s in present]),
                  legend=alt.Legend(orient="top", direction="horizontal", symbolSize=130, labelFontSize=13,
                                    labelColor=INK2, symbolStrokeWidth=0, labelLimit=0))
SHAPE = alt.Shape("decision_label:N", title=None, scale=alt.Scale(domain=DOMAIN, range=[ins.info(s)["shape"] for s in present]))
TIP = [alt.Tooltip("run:N", title="Run"), alt.Tooltip("scenario_label:N", title="Scenario"),
       alt.Tooltip("decision_label:N", title="Decision"), alt.Tooltip("p_text:N", title="MMD p-value"),
       alt.Tooltip("chair_s_text:N", title="CHAIR-s"), alt.Tooltip("commit_sha:N", title="Commit"),
       alt.Tooltip("time:N", title="Time (UTC)")]


def stage_chart(data, field, title, fmt, top, lines, height=270):
    """Points per run (colour + shape = decision) with dashed limit lines that end in their name and number."""
    data = data.assign(time=data["created_at"].dt.strftime("%Y-%m-%d %H:%M"))
    order = list(data["run"])
    x = alt.X("run:N", sort=order, title=None,
              axis=alt.Axis(labelAngle=0, labelColor=INK2, labelFontSize=12, domainColor=AXIS, tickColor=AXIS,
                            labelOverlap=True))
    y = alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=[0, top], nice=False, padding=10),
              axis=alt.Axis(format=fmt, grid=True, gridColor=GRID, domain=False, ticks=False, tickCount=5,
                            labelColor=INK2, titleColor=INK2, labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal"))
    layers = []
    for value, label, dash in lines:
        ref = pd.DataFrame({"y": [value], "label": [label]})
        layers.append(alt.Chart(ref).mark_rule(strokeDash=dash, strokeWidth=1.5, color=INK2).encode(y="y:Q"))
        layers.append(alt.Chart(ref).mark_text(align="right", baseline="bottom", dx=-2, dy=-4, fontSize=12,
                                               color=INK2).encode(y="y:Q", text="label:N",
                                                                  x=alt.value(alt.expr("width"))))
    pts = alt.Chart(data).mark_point(filled=True, size=170, opacity=1, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=COLOR, shape=SHAPE, tooltip=TIP)
    skipped = data[data[field].isna()]
    if len(skipped) and len(data) <= 12:
        layers.append(alt.Chart(skipped.assign(y0=0.0)).mark_text(baseline="bottom", dy=-6, fontSize=11, color=INK2)
                      .encode(x=x, y=alt.Y("y0:Q"), text=alt.value("skipped")))
    return alt.layer(pts, *layers).properties(height=height, background="white").configure_view(stroke=None)


def show_chart(c):
    st.altair_chart(c, width="stretch", theme=None)


tab_over, tab_run, tab_cmp, tab_lim, tab_all = st.tabs(
    [":material/monitoring: Overview", ":material/search: Run details", ":material/compare_arrows: Compare runs",
     ":material/tune: Limits explorer", ":material/table_rows: All runs"])

with tab_over:
    st.markdown('<div class="vqg-chips">' + "".join(chip(r) for _, r in view.iloc[::-1].head(40).iterrows()) +
                "</div>", unsafe_allow_html=True)
    st.caption("Newest run first. Test runs simulate a fault on purpose and should be blocked.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Stage 1: data check**  \nMMD p-value of the tested batch; below the limit means drift")
        show_chart(stage_chart(view, "mmd_p_value", "MMD p-value", ".2f", 1.0, [(ins.ALPHA, f"limit {ins.ALPHA}", [6, 4])]))
    with b:
        st.markdown("**Stage 2: model check**  \nShare of the 50 golden-set captions that name an invented object")
        show_chart(stage_chart(view, "chair_s", "CHAIR-s", ".0%", 0.5,
                               [(ins.CHAIR_S_LIMIT, f"limit {ins.CHAIR_S_LIMIT * 100:.0f} %", [6, 4])]))
    st.caption("\"skipped\": Stage 2 does not run when Stage 1 blocks the release.")

with tab_run:
    names = list(view["run"].iloc[::-1])
    pick = st.selectbox("Run", names, index=0,
                        format_func=lambda n: f"{n}  ·  {view.set_index('run').loc[n, 'scenario_label']}  ·  "
                                              f"{view.set_index('run').loc[n, 'decision_label']}")
    r = view.set_index("run").loc[pick]
    r = r.copy(); r["run"] = pick
    ad = ins.advice(r, df, REPO)
    st.markdown(f"""
<div class="vqg-card" style="background:{TINT[ad['tone']]}; border-color:{EDGE[ad['tone']]};">
  <div class="vqg-hero">{icon(ad['tone'], 30)}
    <div><div class="vqg-title" style="font-size:1.12rem">{esc(r['run'])}: {esc(ins.info(r['deployment_status'])['long'])}</div>
         <div class="vqg-body">{esc(ad['headline'])}</div>
         <div class="vqg-meta">{esc(r['scenario_label'])} · commit {commit_link(r['commit_sha'])} · {esc(when(r['created_at']))}
         · model {esc(r['model_version'])}</div></div></div>
</div>""", unsafe_allow_html=True)
    st.write("")
    ref = ins.last_passed_before(df, r)
    m = st.columns(5)
    def delta(col, pct=False):
        if ref is None or ins.missing(r[col]) or ins.missing(ref[col]):
            return None
        d = r[col] - ref[col]
        return f"{d * 100:+.0f} pp" if pct else f"{d:+.4f}"
    m[0].metric("MMD p-value", r["p_text"], help=f"Stage 1 blocks below {ins.ALPHA}.")
    m[1].metric("CHAIR-s", r["chair_s_text"], delta=delta("chair_s", True), delta_color="inverse",
                help=f"Stage 2 blocks above {ins.CHAIR_S_LIMIT * 100:.0f} %.")
    m[2].metric("CHAIR-i", ins.fmt_pct(r["chair_i"]), delta=delta("chair_i", True), delta_color="inverse",
                help="Share of invented objects among all objects named. Record only.")
    m[3].metric("ROUGE-L", "not measured" if ins.missing(r["similarity_score"]) else f"{r['similarity_score']:.4f}",
                delta=delta("similarity_score"), help="Word overlap with the human captions. Record only.")
    m[4].metric("Error H", "not measured" if ins.missing(r["word_overlap_error"]) else f"{r['word_overlap_error']:.4f}",
                delta=delta("word_overlap_error"), delta_color="inverse", help="Word-overlap error H = 1 - ROUGE-L. Record only.")
    if ref is not None and ref["id"] != r["id"]:
        st.caption(f"Changes are against the last passed normal run before it, {ref['run']} (commit {ref['commit_sha']}).")
    st.markdown("**Next steps**")
    st.markdown("<ol class='vqg-steps'>" + "".join(f"<li>{esc(s)}</li>" for s in ad["steps"]) + "</ol>",
                unsafe_allow_html=True)

with tab_cmp:
    runs = list(df["run"])
    passed = list(df[(df["deployment_status"] == "PASSED") & (~df["is_test"])]["run"])
    default_a = passed[-1] if passed else runs[0]
    default_b = runs[-1] if runs[-1] != default_a else runs[max(0, len(runs) - 2)]
    ca, cb = st.columns(2)
    run_a = ca.selectbox("Run A (for example the last passed run)", runs, index=runs.index(default_a))
    run_b = cb.selectbox("Run B (for example a blocked run)", runs, index=runs.index(default_b))
    A, B = df[df["run"] == run_a].iloc[0], df[df["run"] == run_b].iloc[0]
    head = (f"<tr><th>Measure</th><th>{esc(run_a)}<br><span style='font-weight:400'>{esc(A['scenario_label'])}, "
            f"{esc(A['decision_label'])}</span></th><th>{esc(run_b)}<br><span style='font-weight:400'>"
            f"{esc(B['scenario_label'])}, {esc(B['decision_label'])}</span></th><th>Change A to B</th><th>Rule</th></tr>")
    body = ""
    for row in ins.compare(A, B):
        cls = "" if row["better"] is None else ("vqg-better" if row["better"] else "vqg-worse")
        word = "" if row["better"] is None else (" better" if row["better"] else " worse")
        body += (f"<tr><td>{esc(row['measure'])}</td><td>{esc(row['a'])}</td><td>{esc(row['b'])}</td>"
                 f"<td class='{cls}'>{esc(row['change'])}{word}</td><td style='color:{INK2}'>{esc(row['rule'])}</td></tr>")
    body += (f"<tr><td>Commit</td><td>{commit_link(A['commit_sha'])}</td><td>{commit_link(B['commit_sha'])}</td>"
             f"<td colspan=2>" + (f"<a href='https://github.com/{REPO}/compare/{esc(A['commit_sha'])}...{esc(B['commit_sha'])}' "
                                  f"target='_blank'>See the code changes</a>" if A["commit_sha"] and B["commit_sha"] and
                                  A["commit_sha"] != B["commit_sha"] else "same commit") + "</td></tr>")
    st.markdown(f"<div class='vqg-card'><table class='vqg-table'>{head}{body}</table></div>", unsafe_allow_html=True)
    st.caption("Empty cells: the stage did not run. \"Better\" and \"worse\" follow the direction of each measure "
               "(a higher p-value is better, a lower CHAIR-s is better).")

with tab_lim:
    st.markdown("Try other limits and see which runs would get another decision. "
                f"**This changes nothing in the gate**, which uses alpha = {ins.ALPHA} and "
                f"CHAIR-s {ins.CHAIR_S_LIMIT * 100:.0f} %.")
    l1, l2 = st.columns(2)
    alpha_w = l1.slider("Stage 1 limit (alpha)", 0.01, 0.20, ins.ALPHA, 0.01)
    limit_w = l2.slider("Stage 2 limit (CHAIR-s, %)", 5, 50, int(round(ins.CHAIR_S_LIMIT * 100)), 1, format="%d %%") / 100
    wi = ins.what_if(view, alpha_w, limit_w)
    blocked_now = wi["deployment_status"].isin(["BLOCKED_DRIFT", "BLOCKED_CAPTIONS"]).sum()
    blocked_wi = wi["what_if"].isin(["BLOCKED_DRIFT", "BLOCKED_CAPTIONS"]).sum()
    w1, w2, w3 = st.columns(3)
    w1.metric("Blocked now", int(blocked_now))
    w2.metric("Blocked with these limits", int(blocked_wi), delta=int(blocked_wi - blocked_now) or None,
              delta_color="off")
    w3.metric("Runs with another decision", int(wi["changed"].sum()))
    a, b = st.columns(2, gap="large")
    with a:
        lines = [(ins.ALPHA, f"gate {ins.ALPHA}", [6, 4])]
        if abs(alpha_w - ins.ALPHA) > 1e-9:
            lines.append((alpha_w, f"what-if {alpha_w:.2f}", [2, 3]))
        show_chart(stage_chart(view, "mmd_p_value", "MMD p-value", ".2f", 1.0, lines, height=240))
    with b:
        lines = [(ins.CHAIR_S_LIMIT, f"gate {ins.CHAIR_S_LIMIT * 100:.0f} %", [6, 4])]
        if abs(limit_w - ins.CHAIR_S_LIMIT) > 1e-9:
            lines.append((limit_w, f"what-if {limit_w * 100:.0f} %", [2, 3]))
        show_chart(stage_chart(view, "chair_s", "CHAIR-s", ".0%", 0.5, lines, height=240))
    changed = wi[wi["changed"]]
    if changed.empty:
        st.success("No run would get another decision with these limits.", icon=":material/check_circle:")
    else:
        st.dataframe(changed[["run", "scenario_label", "p_text", "chair_s_text", "decision_label", "what_if_label"]]
                     .rename(columns={"run": "Run", "scenario_label": "Scenario", "p_text": "MMD p-value",
                                      "chair_s_text": "CHAIR-s", "decision_label": "Decision now",
                                      "what_if_label": "Decision with these limits"}),
                     hide_index=True, width="stretch")
    st.caption("With 100 permutations the smallest p-value the gate can measure is below 0.01. "
               "Runs blocked at Stage 1 have no CHAIR-s, so their Stage 2 result with looser limits is unknown.")

with tab_all:
    table = view.iloc[::-1].assign(
        time=view.iloc[::-1]["created_at"].dt.strftime("%Y-%m-%d %H:%M"),
        commit_url=[f"https://github.com/{REPO}/commit/{s}" if s else None for s in view.iloc[::-1]["commit_sha"]],
        chair_s_pct=view.iloc[::-1]["chair_s"] * 100,
        chair_i_pct=view.iloc[::-1]["chair_i"] * 100,
        decision_icon=[{"good": "✅ ", "serious": "🟠 ", "critical": "⛔ "}.get(t, "⚪ ") + d
                       for t, d in zip(view.iloc[::-1]["tone"], view.iloc[::-1]["decision_label"])])
    st.dataframe(
        table[["run", "time", "commit_url", "scenario_label", "decision_icon", "p_text", "chair_s_pct", "chair_i_pct",
               "similarity_score", "word_overlap_error"]],
        hide_index=True, width="stretch",
        column_config={
            "run": st.column_config.TextColumn("Run", width="small"),
            "time": st.column_config.TextColumn("Time (UTC)"),
            "commit_url": st.column_config.LinkColumn("Commit", display_text=r"commit/([0-9a-f]{7})"),
            "scenario_label": st.column_config.TextColumn("Scenario"),
            "decision_icon": st.column_config.TextColumn("Decision"),
            "p_text": st.column_config.TextColumn("MMD p-value"),
            "chair_s_pct": st.column_config.ProgressColumn("CHAIR-s", min_value=0, max_value=100, format="%.0f %%"),
            "chair_i_pct": st.column_config.NumberColumn("CHAIR-i", format="%.1f %%"),
            "similarity_score": st.column_config.NumberColumn("ROUGE-L", format="%.4f"),
            "word_overlap_error": st.column_config.NumberColumn("H", format="%.4f"),
        })
    st.download_button("Download these runs as CSV", icon=":material/download:",
                       data=view.drop(columns=["tone"]).to_csv(index=False).encode("utf-8"),
                       file_name="gate_runs.csv", mime="text/csv")
