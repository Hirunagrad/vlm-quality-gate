"""CHAIR-style object hallucination check for the quality gate (Stage 2, gate version 2).

The lexicon and matching rules are the same as in experiments.py (experiment E4), so the gate and the
experiments measure invented objects in exactly the same way.
CHAIR-i = invented object mentions / all object mentions
CHAIR-s = captions with at least one invented object / all captions
"""
import json
import os
import re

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


def load_instances(path):
    """Object labels per COCO image id (written by download_data.py). Empty dict if the file is missing."""
    if not os.path.exists(path):
        print(f"WARNING: {path} not found; ground truth will use human captions only")
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ground_truth_objects(image_id, human_captions, instances):
    """Objects that are really in the photo: COCO object labels plus objects named in the human captions."""
    truth = set(instances.get(str(image_id), []))
    for h in human_captions:
        truth |= coco_objects(h)
    return truth


def chair_scores(captions, truths):
    """captions: list of generated captions; truths: list of sets of true objects (same order).
    Returns (chair_i, chair_s, per-caption list of invented objects)."""
    mentions, invented, caps_with_invented, per_caption = 0, 0, 0, []
    for cap, truth in zip(captions, truths):
        named = coco_objects(cap)
        bad = sorted(named - truth)
        mentions += len(named)
        invented += len(bad)
        caps_with_invented += int(bool(bad))
        per_caption.append(bad)
    chair_i = invented / mentions if mentions else 0.0
    chair_s = caps_with_invented / len(captions) if captions else 0.0
    return chair_i, chair_s, per_caption
