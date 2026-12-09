# VLM Quality Gate

A shift-left MLOps quality gate for a vision-language model (BLIP), built for the master thesis
*Evaluating Object Hallucination in Vision Language Models Using MLOps Frameworks* (TSI, 2026).

The gate runs in GitHub Actions and makes two checks before a model is released:

| Check | Question | Data | Blocks when |
|---|---|---|---|
| Stage 1: data check (`drift_detector.py`) | Are the new images like the images the model was tested on? | CLIP ViT-B/32 embeddings, MMD test (Alibi Detect), no captions needed | drift found (p < 0.05) |
| Stage 2: model check (`eval_engine.py`, `chair.py`) | Does this model version still caption well? | 50 golden-set COCO photos with human captions and object labels | more than 20 % of captions name an object that is not in the photo (CHAIR-s > 0.20) |
| Stage 3: metric store (`db_connector.py`, `schema.sql`) | | PostgreSQL 15, table `evaluations` | never |

ROUGE-L and the word-overlap error H = 1 − ROUGE-L are still computed and stored. Version 1 of the gate
blocked on H > 0.80; the experiments showed that ROUGE-L does not notice invented objects, so version 2
lets the CHAIR-style object check decide.

## Run it in GitHub Actions

The workflow `.github/workflows/quality_gate.yml` runs on every push and pull request to `main`.
To see how the gate reacts to problems, open **Actions → VLM Quality Gate → Run workflow** and pick a scenario:

| Scenario | What it simulates | Expected result |
|---|---|---|
| `normal` | clean golden set, detector self-test | ✓ passes |
| `new_xray_batch` | a new client sends chest X-rays instead of photos | ✗ blocked by Stage 1 |
| `broken_preprocessing` | a faulty code change blurs every image before BLIP | ✗ blocked by Stage 2 |

Every run, passed or blocked, prints the stored table and uploads the captions as a file.

## Run it locally (Windows, Python 3.12)

```
docker compose up -d           # PostgreSQL 15 on port 5433
docker exec -i metric_store_db psql -U root -d vlm_metrics < backend/schema.sql
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download_data.py        # 100 COCO photos, captions, object labels and 100 X-rays
python drift_detector.py       # Stage 1
python eval_engine.py          # Stage 2
```

Set `GATE_SCENARIO=new_xray_batch` or `GATE_SCENARIO=broken_preprocessing` to try the other scenarios,
or run `python drift_detector.py --new-images <folder>` to check your own batch of new images.
Database settings can be changed with the environment variables `DB_HOST`, `DB_PORT`, `DB_NAME`,
`DB_USER` and `DB_PASSWORD`.

## Experiments

`experiments.py` runs experiments E1–E5 of the thesis (repeatability, image damage, X-ray mixtures,
captions under damage, baselines) and writes CSV files to `backend/results/`. `make_figures.py` draws the charts.
