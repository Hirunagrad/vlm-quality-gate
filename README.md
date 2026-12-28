# VLM Quality Gate

A shift-left MLOps quality gate for a vision-language model (BLIP), built for the master thesis
*Evaluating Object Hallucination in Vision Language Models Using MLOps Frameworks* (TSI, 2026).

The gate runs in GitHub Actions and makes two checks before a model is released:

| Check | Question | Data | Blocks when |
|---|---|---|---|
| Stage 1: data check (`drift_detector.py`) | Are the new images like the images the model was tested on? | CLIP ViT-B/32 embeddings, MMD test (Alibi Detect), no captions needed | drift found (p < 0.05) |
| Stage 2: model check (`eval_engine.py`, `chair.py`) | Does this model version still caption well? | 50 golden-set COCO photos with human captions and object labels | more than 20 % of captions name an object that is not in the photo (CHAIR-s > 0.20) |
| Stage 3: metric store (`db_connector.py`, `schema.sql`) | | database `vlm_metrics` in the PostgreSQL DBMS, table `evaluations` | never |

ROUGE-L and the word-overlap error H = 1 − ROUGE-L are still computed and stored. Version 1 of the gate
blocked on H > 0.80; the experiments showed that ROUGE-L does not notice invented objects, so version 2
lets the CHAIR-style object check decide.

## Run it in GitHub Actions

The workflow `.github/workflows/quality_gate.yml` runs on every push and pull request to `main`.
To see how the gate reacts to problems, open **Actions → VLM Quality Gate → Run workflow** and pick a scenario:

| Scenario | What it simulates | Gate decision | Release job |
|---|---|---|---|
| `normal` | clean golden set, detector self-test | `PASSED` | runs |
| `new_xray_batch` | a new client sends chest X-rays instead of photos | `BLOCKED_DRIFT` (Stage 1) | skipped |
| `broken_preprocessing` | a faulty code change blurs every image before BLIP | `BLOCKED_CAPTIONS` (Stage 2) | skipped |

**Pipeline status and gate decision are kept apart.** A run is green when every step worked, also
when the gate blocks a release: the decision is a job output, shown in the run summary, and the
`Release model` job runs only when the decision is `PASSED`. A red run always means a real error
(missing data, a crash, a database error, or a drift detector that fails its self-test).
Every run, passed or blocked, writes one row to the metric store, prints the newest rows and uploads
its output as a file.

## Permanent metric store

Set the repository secret `DATABASE_URL` (Settings → Secrets and variables → Actions) to the
connection string of a PostgreSQL server, for example a free Neon or Supabase database. The gate then
writes every run to that database, so the history of all runs is kept. Without the secret, the
workflow falls back to a temporary PostgreSQL container that GitHub deletes when the job ends.

## Developer dashboard

`dashboard/app.py` reads the metric store and helps developers decide what to do:

| Part | What it shows |
|---|---|
| Release status | can the current version be released, and which run was released last (normal runs only) |
| Gate health | did the gate catch the two simulated faults (`new_xray_batch`, `broken_preprocessing`) the last time they ran |
| What to do now | the decision of the latest run and numbered next steps (for a blocked run: what to check, with a link to the code changes since the last passed run) |
| Watch list | releases blocked several times in a row, CHAIR-s rising, values close to a limit, missed faults |
| Overview | one chip per run, the Stage 1 p-value against alpha = 0.05 and the Stage 2 CHAIR-s against the 20 % limit |
| Run details | all measures of one run, with the change against the last passed run |
| Compare runs | two runs side by side, with "better" or "worse" for each measure |
| Limits explorer | which runs would get another decision with other limits (changes nothing in the gate) |
| All runs | the full table, with links to the commits and a CSV download |

Filters (period, run type, decision, number of runs) apply to the parts under "Run history".
The rules behind the advice are in `dashboard/insights.py` and are checked by `python dashboard/test_insights.py`.

```
pip install -r dashboard/requirements.txt
set DATABASE_URL=postgresql://...       (or use the local docker-compose database)
streamlit run dashboard/app.py
```

It can also run for free on Streamlit Community Cloud: choose this repository, the main file
`dashboard/app.py`, and add `DATABASE_URL` under the app's Secrets.

## Run it locally (Windows, Python 3.12)

```
docker compose up -d           # PostgreSQL 15 on port 5433
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python init_db.py              # creates the table evaluations (keeps existing rows)
python download_data.py        # 100 COCO photos, captions, object labels and 100 X-rays
python drift_detector.py       # Stage 1
python eval_engine.py          # Stage 2
```

Set `GATE_SCENARIO=new_xray_batch` or `GATE_SCENARIO=broken_preprocessing` to try the other scenarios,
or run `python drift_detector.py --new-images <folder>` to check your own batch of new images.
Database settings can be changed with `DATABASE_URL`, or with `DB_HOST`, `DB_PORT`, `DB_NAME`,
`DB_USER` and `DB_PASSWORD`.

## Experiments

`experiments.py` runs experiments E1–E5 of the thesis (repeatability, image damage, X-ray mixtures,
captions under damage, baselines) and writes CSV files to `backend/results/`. `make_figures.py` draws the charts.

## Licence

The code of this repository is released under the MIT licence (see `LICENSE`). The libraries it uses
keep their own licences; note that Alibi Detect uses the Business Source License 1.1, which is free
for research and other non-production use.
