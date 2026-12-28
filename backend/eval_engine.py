"""Stage 2 of the quality gate: the model check on the golden set. Gate version 2.

BLIP captions the 50 golden-set photos (the same 50 COCO photos as experiment E4). Two scores are
computed on the same captions:
  - ROUGE-L against the human captions and the word-overlap error H = 1 - ROUGE-L. Recorded only.
    (Gate version 1 blocked when H > 0.80; the experiments showed that this rule misses invented objects.)
  - CHAIR-i and CHAIR-s (chair.py). This decides: the release is blocked when CHAIR-s > 0.20, that is,
    when more than one caption in five names an object that is not in the photo.

The decision (PASSED or BLOCKED_CAPTIONS) is reported as a step output; the release job runs only
after PASSED. The script ends with exit code 0 in both cases: exit code 1 means a real error.

GATE_SCENARIO = broken_preprocessing simulates a faulty new code version that blurs every image
(Gaussian blur, radius 6 px) before it reaches the model.
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

from chair import chair_scores, ground_truth_objects, load_instances
from db_connector import log_run
from gate_report import report

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "data")
COCO_DIR = os.path.join(DATA_DIR, "coco_val100")
ANNOTATIONS_FILE = os.path.join(DATA_DIR, "annotations", "captions_val100.json")
INSTANCES_FILE = os.path.join(DATA_DIR, "annotations", "instances_val100.json")
OUT_DIR = os.path.join(HERE, "gate_output")
STATE_FILE = os.path.join(OUT_DIR, "drift_result.json")

MODEL_NAME = "Salesforce/blip-image-captioning-base"
MODEL_VERSION = "blip-image-captioning-base-production"
GOLDEN_SIZE = 50          # golden-set photos captioned on every run
SEED = 42                 # same selection as experiment E4
CHAIR_S_LIMIT = 0.20      # gate version 2 rule
H_LIMIT_V1 = 0.80         # gate version 1 rule, reported for comparison only
BROKEN_BLUR_RADIUS = 6.0


def load_ground_truth():
    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    by_id = {}
    for ann in data["annotations"]:
        by_id.setdefault(ann["image_id"], []).append(ann["caption"])
    captions = {img["file_name"]: by_id.get(img["id"], []) for img in data["images"]}
    ids = {img["file_name"]: img["id"] for img in data["images"]}
    return captions, ids


def golden_set():
    """The 50 golden-set photos: same rule as experiment E4 (seed 42, second half of a permutation)."""
    files = sorted(f for f in os.listdir(COCO_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    idx = np.random.default_rng(SEED).permutation(len(files))[len(files) // 2:len(files) // 2 + GOLDEN_SIZE]
    return [files[i] for i in idx]


def load_captioner():
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor
    print(f"Loading VLM ({MODEL_NAME})...")
    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).eval()

    def caption(img):
        inputs = processor(img, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50)
        return processor.decode(out[0], skip_special_tokens=True)
    return caption


def rouge_l(predictions, references):
    import evaluate
    return float(evaluate.load("rouge").compute(predictions=predictions, references=references)["rougeL"])


def read_drift_p_value():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f).get("p_value")
    except (OSError, ValueError):
        return None


def main():
    scenario = os.environ.get("GATE_SCENARIO", "normal")
    print("\n" + "=" * 60)
    print("STAGE 2: model check on the golden set (BLIP + ROUGE-L + CHAIR)")
    print(f"Scenario: {scenario}")
    if scenario == "broken_preprocessing":
        print(f"Simulated faulty code version: every image is blurred (radius {BROKEN_BLUR_RADIUS:g} px) "
              "before captioning")
    print("=" * 60)

    human, ids = load_ground_truth()
    instances = load_instances(INSTANCES_FILE)
    caption = load_captioner()
    files = golden_set()

    preds, refs, truths, rows = [], [], [], []
    for k, fname in enumerate(files, 1):
        img = Image.open(os.path.join(COCO_DIR, fname)).convert("RGB")
        if scenario == "broken_preprocessing":
            img = img.filter(ImageFilter.GaussianBlur(radius=BROKEN_BLUR_RADIUS))
        cap = caption(img)
        preds.append(cap)
        refs.append(human.get(fname, []))
        truths.append(ground_truth_objects(ids.get(fname), human.get(fname, []), instances))
        print(f"  [{k:2d}/{len(files)}] {fname}: {cap}")

    sim = rouge_l(preds, refs)
    h = max(0.0, 1.0 - sim)
    chair_i, chair_s, invented = chair_scores(preds, truths)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "golden_set_captions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "caption", "invented_objects", "true_objects"])
        for fname, cap, bad, truth in zip(files, preds, invented, truths):
            w.writerow([fname, cap, ";".join(bad), ";".join(sorted(truth))])

    print("\nCaptions with an invented object:")
    for fname, cap, bad in zip(files, preds, invented):
        if bad:
            print(f"  {fname}: '{cap}' -> invented: {', '.join(bad)}")
    n_bad = sum(bool(b) for b in invented)

    v1_blocks = h > H_LIMIT_V1
    v2_blocks = chair_s > CHAIR_S_LIMIT
    print("\nScores on the golden set:")
    print(f"  ROUGE-L (recorded only):        {sim:.4f}")
    print(f"  Word-overlap error H:           {h:.4f}  -> version 1 rule (H > {H_LIMIT_V1:.2f}) would "
          f"{'BLOCK' if v1_blocks else 'PASS'}")
    print(f"  CHAIR-i (invented mentions):    {chair_i:.4f}")
    print(f"  CHAIR-s (captions with one):    {chair_s:.4f}  ({n_bad} of {len(files)} captions)")
    print(f"  Decision rule (version 2):      block if CHAIR-s > {CHAIR_S_LIMIT:.2f}")

    status = "BLOCKED_CAPTIONS" if v2_blocks else "PASSED"
    log_run(MODEL_VERSION, scenario, status, mmd_p_value=read_drift_p_value(), similarity_score=sim,
            word_overlap_error=h, chair_i=chair_i, chair_s=chair_s)

    metrics = {"ROUGE-L (recorded only)": f"{sim:.4f}", "word-overlap error H": f"{h:.4f}",
               "CHAIR-i": f"{chair_i:.4f}", "CHAIR-s": f"{chair_s:.4f} ({n_bad} of {len(files)} captions)",
               "limit": f"CHAIR-s > {CHAIR_S_LIMIT:.2f} blocks"}
    if v2_blocks:
        print(f"\n❌ RELEASE BLOCKED: {chair_s:.0%} of captions name objects that are not in the photo "
              f"(limit {CHAIR_S_LIMIT:.0%}).")
        report("stage2", "BLOCKED_CAPTIONS", f"{chair_s:.0%} of the golden-set captions name an object that is "
               f"not in the photo (limit {CHAIR_S_LIMIT:.0%}). The release is skipped.", metrics)
        sys.exit(0)
    print(f"\n✅ QUALITY GATE PASSED: {chair_s:.0%} of captions contain an invented object "
          f"(limit {CHAIR_S_LIMIT:.0%}).")
    report("stage2", "PASSED", f"{chair_s:.0%} of the golden-set captions contain an invented object "
           f"(limit {CHAIR_S_LIMIT:.0%}). The release job runs.", metrics)
    sys.exit(0)


if __name__ == "__main__":
    main()
