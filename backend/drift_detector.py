"""Stage 1 of the quality gate: the data check (CLIP embeddings + MMD test). Gate version 2.

Two modes, chosen by the environment variable GATE_SCENARIO (or --new-images DIR):

  self-test (GATE_SCENARIO = normal or broken_preprocessing)
      Reference = first 50 COCO photos (golden set images). Checks that 50 other COCO photos pass
      and that 50 chest X-rays are flagged. Any other outcome means the detector does not work.

  new data (GATE_SCENARIO = new_xray_batch, or --new-images DIR)
      Reference = first 50 COCO photos. The new batch is tested; if drift is found the decision
      BLOCKED_DRIFT is reported, Stage 2 is skipped and the release job does not run.

Exit code 1 is used only for real errors: missing data, or a detector that fails its self-test.
"""
import argparse
import json
import os
import sys

from alibi_detect.cd import MMDDrift
from db_connector import log_run
from gate_report import report
from feature_extractor import SemanticFeatureExtractor

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "data")
COCO_DIR = os.path.join(DATA_DIR, "coco_val100")
OOD_DIR = os.path.join(DATA_DIR, "ood_medmnist100")
STATE_FILE = os.path.join(HERE, "gate_output", "drift_result.json")
MODEL_VERSION = "blip-image-captioning-base-production"
ALPHA = 0.05
SAMPLE_SIZE = 50


def save_state(**kw):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(kw, f, indent=2)


def fmt_p(p):
    return "< 0.01" if p == 0 else f"= {p:.2f}"   # 100 permutations: p is known to about 0.01


def test_batch(cd, emb, label):
    pred = cd.predict(emb)["data"]
    drift, p = bool(pred["is_drift"]), float(pred["p_val"])
    p_txt = fmt_p(p)
    print(f"{label:<28} drift = {drift} (p {p_txt})")
    return drift, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-images", help="folder with a sample of new images to check (new data mode)")
    args = ap.parse_args()
    scenario = os.environ.get("GATE_SCENARIO", "normal")
    new_dir = args.new_images or (OOD_DIR if scenario == "new_xray_batch" else None)

    print("=" * 60)
    print("STAGE 1: data check (CLIP ViT-B/32 embeddings + MMD test, alpha = 0.05)")
    print(f"Scenario: {scenario} | mode: {'new data' if new_dir else 'self-test'}")
    print("=" * 60)

    extractor = SemanticFeatureExtractor()
    coco = extractor.extract_features(COCO_DIR, max_samples=SAMPLE_SIZE * 2)
    if len(coco) < SAMPLE_SIZE * 2:
        print(f"ERROR: expected {SAMPLE_SIZE * 2} images in {COCO_DIR}, found {len(coco)}")
        sys.exit(1)
    reference = coco[:SAMPLE_SIZE]
    cd = MMDDrift(reference, backend="pytorch", p_val=ALPHA)

    if new_dir:
        new = extractor.extract_features(new_dir, max_samples=SAMPLE_SIZE)
        drift, p = test_batch(cd, new, f"New batch ({os.path.basename(new_dir)})")
        save_state(mode="new data", new_images=new_dir, drift=drift, p_value=p)
        metrics = {"new batch": os.path.basename(new_dir), "MMD p-value": fmt_p(p), "alpha": ALPHA}
        if drift:
            log_run(MODEL_VERSION, scenario, "BLOCKED_DRIFT", mmd_p_value=p)
            print("\n🚨 RELEASE BLOCKED: the new images differ from the images the model was tested on.")
            print("   Next step: caption a small sample of the new images by hand and test the model on them.")
            report("stage1", "BLOCKED_DRIFT",
                   "The new images differ from the images the model was tested on (p < alpha). "
                   "Stage 2 and the release are skipped.", metrics)
            sys.exit(0)
        print("\n✅ DATA CHECK PASSED: the new images are like the tested images.")
        report("stage1", "CONTINUE", "No drift in the new images: the model check runs next.", metrics)
        sys.exit(0)

    drift_clean, p_clean = test_batch(cd, coco[SAMPLE_SIZE:SAMPLE_SIZE * 2], "Clean COCO batch")
    xray = extractor.extract_features(OOD_DIR, max_samples=SAMPLE_SIZE)
    drift_xray, p_xray = test_batch(cd, xray, "Chest X-ray batch")
    save_state(mode="self-test", drift_clean=drift_clean, p_value=p_clean, drift_xray=drift_xray, p_xray=p_xray)

    if not drift_clean and drift_xray:
        print("\n✅ DATA CHECK VERIFIED: clean data accepted, X-ray shift intercepted.")
        report("stage1", "CONTINUE", "Self-test passed: the clean batch is accepted and the X-ray batch "
               "is flagged. The model check runs next.",
               {"clean batch p-value": fmt_p(p_clean), "X-ray batch p-value": fmt_p(p_xray), "alpha": ALPHA})
        sys.exit(0)
    log_run(MODEL_VERSION, scenario, "DETECTOR_FAILED", mmd_p_value=p_clean)
    print("\n🚨 QUALITY GATE FAILED: the drift detector did not pass its self-test.")
    sys.exit(1)


if __name__ == "__main__":
    main()
