"""
Extended experiments for the master thesis
"Evaluating Object Hallucination in Vision Language Models Using MLOps Frameworks".

Runs on top of the existing quality-gate code (same CLIP model, same Alibi-Detect
MMD settings, same BLIP model, same ROUGE-L proxy) and writes every result to
backend/results/ as CSV/JSON/NPZ so the thesis figures can be drawn from real data.

  E1  Repeatability: 30 random clean-vs-clean splits (false alarms) and
      30 clean-vs-X-ray runs (detections).
  E2  Subtle shifts: COCO test images with blur, Gaussian noise, darkening and
      JPEG compression at 3 severity levels, 10 random splits each.
  E3  Partial shifts: test batches with 0, 5, 10, 20, 30, 50 and 100 % X-rays
      mixed into clean COCO images, 20 repeats each.
  E4  Caption quality under shift: BLIP captions for clean and corrupted COCO
      images, scored with ROUGE-L (hallucination rate = 1 - ROUGE-L) and with a
      CHAIR-style object hallucination count based on the 80 COCO categories.
  E5  Baselines: the same E1-E3 batches tested with a feature-wise KS test on
      the CLIP embeddings and with MMD on raw pixels.

Usage (from the backend folder, after `python download_data.py`):
    python experiments.py              # full run (about 30-60 min on a laptop CPU)
    python experiments.py --quick      # 3 repeats per setting, BLIP on 10 images (smoke test)
    python experiments.py --skip-blip  # E1-E3 and E5 only (no captioning)
"""
import argparse
import csv
import io
import json
import os
import platform
import random
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
COCO_DIR = os.path.join(DATA_DIR, "coco_val100")
OOD_DIR = os.path.join(DATA_DIR, "ood_medmnist100")
ANN_DIR = os.path.join(DATA_DIR, "annotations")
CAPTIONS_FILE = os.path.join(ANN_DIR, "captions_val100.json")
INSTANCES_FILE = os.path.join(ANN_DIR, "instances_val100.json")
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

OUT = os.path.join(HERE, "results")
CACHE = os.path.join(OUT, "cache")
SAMPLES = os.path.join(OUT, "samples")

CLIP_NAME = "openai/clip-vit-base-patch32"
BLIP_NAME = "Salesforce/blip-image-captioning-base"
ALPHA = 0.05          # same significance level as drift_detector.py
N_REF = 50            # same reference size as drift_detector.py
N_TEST = 50           # same test size as drift_detector.py
SEED = 42

# severity levels 1-3 for each corruption
CORRUPTIONS = {
    "blur": [1.5, 3.0, 6.0],        # Gaussian blur radius in pixels
    "noise": [0.04, 0.08, 0.16],    # std of additive Gaussian noise (pixel range 0-1)
    "dark": [0.70, 0.45, 0.20],     # brightness factor (1.0 = unchanged)
    "jpeg": [30, 12, 5],            # JPEG quality (lower = stronger artefacts)
}
MIX_FRACTIONS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]


# ----------------------------------------------------------------------------- helpers
def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))


def load_rgb(path):
    return Image.open(path).convert("RGB")


def corrupt(img, kind, value, seed):
    """Deterministic corruption of a PIL image."""
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=value))
    if kind == "noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, value, arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255).round().astype(np.uint8))
    if kind == "dark":
        return ImageEnhance.Brightness(img).enhance(value)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(value))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


def pixel_features(img):
    """Raw-pixel baseline: 32x32 grayscale, scaled to 0-1 (1024 values)."""
    return np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel() / 255.0


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    log(f"saved {os.path.relpath(path, HERE)} ({len(rows)} rows)")


# ----------------------------------------------------------------------------- models
class ClipEmbedder:
    """Same model and feature as feature_extractor.py (pooled CLS output of CLIPVisionModel)."""

    def __init__(self):
        import torch
        from transformers import CLIPProcessor, CLIPVisionModel
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"loading {CLIP_NAME} on {self.device}")
        self.processor = CLIPProcessor.from_pretrained(CLIP_NAME)
        self.model = CLIPVisionModel.from_pretrained(CLIP_NAME).to(self.device).eval()

    def __call__(self, images, batch=16):
        out = []
        for i in range(0, len(images), batch):
            inputs = self.processor(images=images[i:i + batch], return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self.model(**inputs).pooler_output.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


class BlipCaptioner:
    """Same model and generation settings as eval_engine.py."""

    def __init__(self):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"loading {BLIP_NAME} on {self.device}")
        self.processor = BlipProcessor.from_pretrained(BLIP_NAME)
        self.model = BlipForConditionalGeneration.from_pretrained(BLIP_NAME).to(self.device).eval()

    def __call__(self, img):
        inputs = self.processor(img, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=50)
        return self.processor.decode(out[0], skip_special_tokens=True)


class DryRunEmbedder:
    """Stand-in for CLIP used only by --dry-run (tests the code path without model downloads)."""

    def __init__(self):
        self.proj = np.random.default_rng(0).normal(size=(3 * 16 * 16, 768)).astype(np.float32) / 30

    def __call__(self, images, batch=16):
        feats = [np.asarray(im.resize((16, 16)), dtype=np.float32).ravel() / 255.0 for im in images]
        return np.stack(feats) @ self.proj


class DryRunCaptioner:
    def __init__(self, refs):
        self.refs = refs
        self.rng = random.Random(0)

    def __call__(self, img):
        return self.rng.choice(["a man riding a horse next to a dog", "a bathroom with a toilet and a sink",
                                "a plate of food on a table", "a black and white photo of a person"])


# ----------------------------------------------------------------------------- drift tests
def mmd_test(ref, test, n_perm):
    from alibi_detect.cd import MMDDrift
    cd = MMDDrift(ref, backend="pytorch", p_val=ALPHA, n_permutations=n_perm)
    d = cd.predict(test, return_p_val=True, return_distance=True)["data"]
    return float(d["p_val"]), float(d["distance"]), int(d["is_drift"])


def ks_test(ref, test):
    from alibi_detect.cd import KSDrift
    cd = KSDrift(ref, p_val=ALPHA, correction="bonferroni")
    d = cd.predict(test, drift_type="batch", return_p_val=True)["data"]
    return float(np.min(d["p_val"])), float(np.max(d["distance"])), int(d["is_drift"])


def run_detectors(feats_clip_ref, feats_clip_test, feats_pix_ref, feats_pix_test, n_perm, baselines):
    rows = []
    t0 = time.perf_counter()
    p, dist, drift = mmd_test(feats_clip_ref, feats_clip_test, n_perm)
    rows.append(dict(detector="clip_mmd", p_value=p, statistic=dist, drift=drift,
                     seconds=round(time.perf_counter() - t0, 3)))
    if baselines:
        t0 = time.perf_counter()
        p, dist, drift = ks_test(feats_clip_ref, feats_clip_test)
        rows.append(dict(detector="clip_ks", p_value=p, statistic=dist, drift=drift,
                         seconds=round(time.perf_counter() - t0, 3)))
        t0 = time.perf_counter()
        p, dist, drift = mmd_test(feats_pix_ref, feats_pix_test, n_perm)
        rows.append(dict(detector="pixel_mmd", p_value=p, statistic=dist, drift=drift,
                         seconds=round(time.perf_counter() - t0, 3)))
    return rows


# ----------------------------------------------------------------------------- CHAIR-style objects
# 80 COCO categories with common caption words (singular forms; plurals handled by the tokenizer).
COCO_SYNONYMS = {
    "person": "person, people, man, men, woman, women, boy, girl, child, children, kid, player, guy, lady, baby, "
              "skier, surfer, skateboarder, snowboarder, rider, batter, catcher, pitcher, crowd, tourist, officer, "
              "worker, chef",
    "bicycle": "bicycle, bike, cycle", "car": "car, taxi, suv, sedan", "motorcycle": "motorcycle, motorbike, scooter",
    "airplane": "airplane, plane, jet, aircraft, airliner", "bus": "bus", "train": "train, locomotive, railcar",
    "truck": "truck, pickup, lorry", "boat": "boat, ship, kayak, canoe, sailboat, yacht",
    "traffic light": "traffic light, stoplight", "fire hydrant": "fire hydrant, hydrant", "stop sign": "stop sign",
    "parking meter": "parking meter", "bench": "bench", "bird": "bird, pigeon, seagull, duck, goose, parrot",
    "cat": "cat, kitten, kitty", "dog": "dog, puppy, pup", "horse": "horse, pony", "sheep": "sheep, lamb",
    "cow": "cow, cattle, bull, calf", "elephant": "elephant", "bear": "bear", "zebra": "zebra", "giraffe": "giraffe",
    "backpack": "backpack", "umbrella": "umbrella, parasol", "handbag": "handbag, purse", "tie": "tie, necktie",
    "suitcase": "suitcase, luggage", "frisbee": "frisbee", "skis": "skis, ski", "snowboard": "snowboard",
    "sports ball": "ball, football, soccer ball, basketball, tennis ball", "kite": "kite",
    "baseball bat": "baseball bat, bat", "baseball glove": "baseball glove, glove, mitt", "skateboard": "skateboard",
    "surfboard": "surfboard", "tennis racket": "tennis racket, racket, racquet", "bottle": "bottle",
    "wine glass": "wine glass", "cup": "cup, mug", "fork": "fork", "knife": "knife", "spoon": "spoon", "bowl": "bowl",
    "banana": "banana", "apple": "apple", "sandwich": "sandwich, burger, hamburger", "orange": "orange",
    "broccoli": "broccoli", "carrot": "carrot", "hot dog": "hot dog, hotdog", "pizza": "pizza",
    "donut": "donut, doughnut", "cake": "cake, cupcake", "chair": "chair, stool", "couch": "couch, sofa",
    "potted plant": "potted plant, houseplant", "bed": "bed", "dining table": "dining table, table, desk",
    "toilet": "toilet", "tv": "tv, television", "laptop": "laptop, computer", "mouse": "mouse", "remote": "remote",
    "keyboard": "keyboard", "cell phone": "cell phone, phone, cellphone, smartphone", "microwave": "microwave",
    "oven": "oven, stove", "toaster": "toaster", "sink": "sink", "refrigerator": "refrigerator, fridge",
    "book": "book", "clock": "clock", "vase": "vase", "scissors": "scissors", "teddy bear": "teddy bear, teddy",
    "hair drier": "hair drier, hair dryer", "toothbrush": "toothbrush",
}


def _build_lexicon():
    lex = {}
    for cat, words in COCO_SYNONYMS.items():
        for ph in [cat] + [w.strip() for w in words.split(",")]:
            lex[ph] = cat
    return lex


LEXICON = _build_lexicon()
MULTI = sorted([k for k in LEXICON if " " in k], key=len, reverse=True)


def _singular(w):
    if w in ("skis", "scissors", "glass", "bus", "grass"):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w == "men":
        return "man"
    if w == "women":
        return "woman"
    if w == "children":
        return "child"
    if w == "people":
        return "people"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def coco_objects(text):
    """Set of COCO categories mentioned in a caption."""
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    found = set()
    for ph in MULTI:
        if f" {ph} " in t or f" {ph}s " in t:
            found.add(LEXICON[ph])
            t = t.replace(f" {ph}s ", " ").replace(f" {ph} ", " ")
    for w in t.split():
        s = _singular(w)
        if s in LEXICON:
            found.add(LEXICON[s])
    return found


# ----------------------------------------------------------------------------- annotations
def load_captions():
    with open(CAPTIONS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    by_id = {}
    for ann in data["annotations"]:
        by_id.setdefault(ann["image_id"], []).append(ann["caption"])
    return {img["file_name"]: by_id.get(img["id"], []) for img in data["images"]}, \
           {img["file_name"]: img["id"] for img in data["images"]}


def ensure_instances(image_ids):
    """Object annotations for the 100 COCO images (needed for the CHAIR-style metric).
    Downloads the COCO annotation archive once (~241 MB), keeps only the 100 images, deletes the archive."""
    if os.path.exists(INSTANCES_FILE):
        with open(INSTANCES_FILE, encoding="utf-8") as f:
            return json.load(f)
    zpath = os.path.join(DATA_DIR, "annotations_trainval2017.zip")
    try:
        if not os.path.exists(zpath):
            log("downloading COCO annotation archive for object labels (~241 MB, one time only)")
            urllib.request.urlretrieve(COCO_ANN_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            with z.open("annotations/instances_val2017.json") as f:
                data = json.load(f)
        cats = {c["id"]: c["name"] for c in data["categories"]}
        wanted = set(image_ids)
        objs = {}
        for a in data["annotations"]:
            if a["image_id"] in wanted:
                objs.setdefault(str(a["image_id"]), set()).add(cats[a["category_id"]])
        objs = {k: sorted(v) for k, v in objs.items()}
        with open(INSTANCES_FILE, "w", encoding="utf-8") as f:
            json.dump(objs, f, indent=1)
        del data
        os.remove(zpath)
        return objs
    except Exception as e:  # network or memory problem: fall back to captions only
        log(f"WARNING: object annotations unavailable ({e}); CHAIR ground truth will use human captions only")
        return {}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few repeats, small BLIP sample (smoke test)")
    ap.add_argument("--skip-blip", action="store_true", help="skip E4 captioning")
    ap.add_argument("--no-baselines", action="store_true", help="skip E5 baselines")
    ap.add_argument("--permutations", type=int, default=100, help="MMD permutations (Alibi default 100)")
    ap.add_argument("--blip-images", type=int, default=50, help="COCO test images captioned per condition in E4")
    ap.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    r_e1, r_e2, r_e3 = (3, 2, 2) if args.quick else (30, 10, 20)
    blip_n = 10 if args.quick else args.blip_images
    baselines = not args.no_baselines
    for d in (OUT, CACHE, SAMPLES):
        os.makedirs(d, exist_ok=True)

    for folder in (COCO_DIR, OOD_DIR):
        if not os.path.isdir(folder) or len(list_images(folder)) < 100:
            sys.exit(f"Missing data in {folder}. Run `python download_data.py` first.")

    timings = {}
    t_all = time.perf_counter()
    coco_files = list_images(COCO_DIR)[:100]
    ood_files = list_images(OOD_DIR)[:100]
    log(f"{len(coco_files)} COCO images, {len(ood_files)} MedMNIST X-ray images")

    # ---------------- load images once
    coco_imgs = [load_rgb(os.path.join(COCO_DIR, f)) for f in coco_files]
    ood_imgs = [load_rgb(os.path.join(OOD_DIR, f)) for f in ood_files]

    # ---------------- embeddings (cached)
    embed = DryRunEmbedder() if args.dry_run else None

    def get_clip(name, images):
        nonlocal embed
        path = os.path.join(CACHE, f"clip_{name}.npy")
        if os.path.exists(path) and not args.dry_run:
            return np.load(path)
        if embed is None:
            embed = ClipEmbedder()
        t0 = time.perf_counter()
        feats = embed(images)
        timings.setdefault("clip_seconds_per_image", []).append((time.perf_counter() - t0) / len(images))
        np.save(path, feats)
        return feats

    t0 = time.perf_counter()
    clip = {"clean": get_clip("coco_clean", coco_imgs), "xray": get_clip("xray", ood_imgs)}
    pix = {"clean": np.stack([pixel_features(im) for im in coco_imgs]),
           "xray": np.stack([pixel_features(im) for im in ood_imgs])}
    # BLIP (E4) captions the same 50 test images under every condition; keep only those in memory
    blip_idx = np.random.default_rng(SEED).permutation(len(coco_files))[N_REF:N_REF + blip_n]
    corrupted_cache = {}
    for kind, values in CORRUPTIONS.items():
        for lvl, v in enumerate(values, 1):
            key = f"{kind}{lvl}"
            imgs = [corrupt(im, kind, v, seed=SEED + i) for i, im in enumerate(coco_imgs)]
            if not args.skip_blip:
                corrupted_cache[key] = {int(i): imgs[i] for i in blip_idx}
            clip[key] = get_clip(f"coco_{key}", imgs)
            pix[key] = np.stack([pixel_features(im) for im in imgs])
            log(f"embedded {key}")
    timings["embedding_total_seconds"] = round(time.perf_counter() - t0, 1)
    log(f"CLIP feature size: {clip['clean'].shape[1]}")

    np.savez_compressed(os.path.join(OUT, "embeddings.npz"),
                        **{k: v.astype(np.float16) for k, v in clip.items()},
                        coco_files=np.array(coco_files), xray_files=np.array(ood_files))

    # ---------------- sample images for thesis figures
    for i in range(8):
        coco_imgs[i].copy().resize((256, 256)).save(os.path.join(SAMPLES, f"coco_{i}.jpg"), quality=92)
        ood_imgs[i].resize((256, 256), Image.NEAREST).save(os.path.join(SAMPLES, f"xray_{i}.png"))
    demo = coco_imgs[0]
    demo.save(os.path.join(SAMPLES, "demo_clean.jpg"), quality=95)
    for kind, values in CORRUPTIONS.items():
        for lvl, v in enumerate(values, 1):
            corrupt(demo, kind, v, seed=SEED).save(os.path.join(SAMPLES, f"demo_{kind}{lvl}.jpg"), quality=95)

    rng = np.random.default_rng(SEED)
    n = len(coco_files)

    # ---------------- E1 repeatability
    t0 = time.perf_counter()
    rows = []
    for r in range(r_e1):
        perm = rng.permutation(n)
        ref, test = perm[:N_REF], perm[N_REF:N_REF + N_TEST]
        for res in run_detectors(clip["clean"][ref], clip["clean"][test], pix["clean"][ref], pix["clean"][test],
                                 args.permutations, baselines):
            rows.append(dict(experiment="E1", condition="clean_vs_clean", repeat=r, **res))
        xr = rng.choice(len(ood_files), N_TEST, replace=False)
        for res in run_detectors(clip["clean"][ref], clip["xray"][xr], pix["clean"][ref], pix["xray"][xr],
                                 args.permutations, baselines):
            rows.append(dict(experiment="E1", condition="clean_vs_xray", repeat=r, **res))
        log(f"E1 repeat {r + 1}/{r_e1}")
    write_csv(os.path.join(OUT, "e1_repeatability.csv"), rows)
    timings["E1_seconds"] = round(time.perf_counter() - t0, 1)

    # ---------------- E2 corruptions
    t0 = time.perf_counter()
    rows = []
    for r in range(r_e2):
        perm = rng.permutation(n)
        ref, test = perm[:N_REF], perm[N_REF:N_REF + N_TEST]
        for kind, values in CORRUPTIONS.items():
            for lvl, v in enumerate(values, 1):
                key = f"{kind}{lvl}"
                for res in run_detectors(clip["clean"][ref], clip[key][test], pix["clean"][ref], pix[key][test],
                                         args.permutations, baselines):
                    rows.append(dict(experiment="E2", corruption=kind, level=lvl, parameter=v, repeat=r, **res))
        log(f"E2 repeat {r + 1}/{r_e2}")
    write_csv(os.path.join(OUT, "e2_corruptions.csv"), rows)
    timings["E2_seconds"] = round(time.perf_counter() - t0, 1)

    # ---------------- E3 partial shifts
    t0 = time.perf_counter()
    rows = []
    for frac in MIX_FRACTIONS:
        for r in range(r_e3):
            perm = rng.permutation(n)
            ref, pool = perm[:N_REF], perm[N_REF:N_REF + N_TEST]
            k = int(round(frac * N_TEST))
            xr = rng.choice(len(ood_files), k, replace=False)
            cl = rng.choice(pool, N_TEST - k, replace=False)
            t_clip = np.concatenate([clip["clean"][cl], clip["xray"][xr]])
            t_pix = np.concatenate([pix["clean"][cl], pix["xray"][xr]])
            for res in run_detectors(clip["clean"][ref], t_clip, pix["clean"][ref], t_pix, args.permutations, baselines):
                rows.append(dict(experiment="E3", xray_fraction=frac, xray_images=k, repeat=r, **res))
        log(f"E3 fraction {frac:.2f} done")
    write_csv(os.path.join(OUT, "e3_mixtures.csv"), rows)
    timings["E3_seconds"] = round(time.perf_counter() - t0, 1)

    # ---------------- E4 captions
    if not args.skip_blip:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        refs, ids = load_captions()
        instances = {} if args.dry_run else ensure_instances(list(ids.values()))
        cap = DryRunCaptioner(refs) if args.dry_run else BlipCaptioner()
        test_idx = blip_idx
        conditions = [("clean", 0, None)] + [(k, l, v) for k, vals in CORRUPTIONS.items() for l, v in enumerate(vals, 1)]
        rows, summary = [], []
        t0 = time.perf_counter()
        for kind, lvl, v in conditions:
            key = "clean" if kind == "clean" else f"{kind}{lvl}"
            scores, n_mention, n_halluc, n_caps_h = [], 0, 0, 0
            for i in test_idx:
                fname = coco_files[i]
                img = coco_imgs[i] if key == "clean" else corrupted_cache[key][int(i)]
                tc = time.perf_counter()
                caption = cap(img)
                secs = time.perf_counter() - tc
                human = refs.get(fname, [])
                rl = scorer.score_multi(human, caption)["rougeL"].fmeasure if human else float("nan")
                truth = set(instances.get(str(ids.get(fname)), []))
                for h in human:
                    truth |= coco_objects(h)
                mentioned = coco_objects(caption)
                halluc = sorted(mentioned - truth)
                n_mention += len(mentioned)
                n_halluc += len(halluc)
                n_caps_h += int(bool(halluc))
                scores.append(rl)
                rows.append(dict(image=fname, condition=key, corruption=kind, level=lvl, caption=caption,
                                 rouge_l=round(rl, 4), hallucination_rate=round(max(0.0, 1 - rl), 4),
                                 objects_mentioned=";".join(sorted(mentioned)), hallucinated_objects=";".join(halluc),
                                 ground_truth_objects=";".join(sorted(truth)), seconds=round(secs, 3),
                                 human_caption_1=human[0] if human else ""))
            m = float(np.nanmean(scores))
            summary.append(dict(condition=key, corruption=kind, level=lvl, parameter=v, images=len(test_idx),
                                rouge_l_mean=round(m, 4), hallucination_rate=round(max(0.0, 1 - m), 4),
                                chair_i=round(n_halluc / n_mention, 4) if n_mention else 0.0,
                                chair_s=round(n_caps_h / len(test_idx), 4), object_mentions=n_mention))
            log(f"E4 {key}: ROUGE-L {m:.4f}, CHAIR-i {summary[-1]['chair_i']:.3f}, CHAIR-s {summary[-1]['chair_s']:.3f}")
        # X-ray captions: no human reference exists, kept as qualitative examples
        for i in range(10):
            rows.append(dict(image=ood_files[i], condition="xray", corruption="xray", level=0, caption=cap(ood_imgs[i]),
                             rouge_l="", hallucination_rate="", objects_mentioned="", hallucinated_objects="",
                             ground_truth_objects="", seconds="", human_caption_1=""))
        write_csv(os.path.join(OUT, "e4_captions.csv"), rows)
        write_csv(os.path.join(OUT, "e4_summary.csv"), summary)
        timings["E4_seconds"] = round(time.perf_counter() - t0, 1)

    # ---------------- run information
    info = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), total_seconds=round(time.perf_counter() - t_all, 1),
                quick=args.quick, dry_run=args.dry_run, permutations=args.permutations, alpha=ALPHA,
                n_ref=N_REF, n_test=N_TEST, repeats=dict(E1=r_e1, E2=r_e2, E3=r_e3), blip_images=blip_n,
                corruptions=CORRUPTIONS, mix_fractions=MIX_FRACTIONS, clip_feature_size=int(clip["clean"].shape[1]),
                python=sys.version.split()[0], platform=platform.platform(), processor=platform.processor())
    try:
        import alibi_detect, torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__, alibi_detect=alibi_detect.__version__,
                    cpu_threads=torch.get_num_threads())
    except Exception:
        pass
    if "clip_seconds_per_image" in timings:
        timings["clip_seconds_per_image"] = round(float(np.mean(timings["clip_seconds_per_image"])), 4)
    info["timings"] = timings
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log(f"ALL DONE in {info['total_seconds'] / 60:.1f} min. Results are in {OUT}")


if __name__ == "__main__":
    main()
