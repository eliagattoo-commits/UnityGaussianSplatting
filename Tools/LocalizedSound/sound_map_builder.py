#!/usr/bin/env python3
"""
Localized sound map builder for SHARP Gaussian-splat memories.

For every .ply memory in StreamingAssets this tool:
  1. Rebuilds the original photo from the splat (SHARP .ply files store the
     camera intrinsics + image size, so every gaussian maps back to a pixel).
  2. Finds things in the photo that make sound (river, sea, birds, trees,
     people, city, wind ...). Either automatically with the OWLv2 open-vocabulary
     detector (--detect, needs `pip install torch transformers pillow numpy`)
     or from hand-made boxes in manual_boxes.json.
  3. Lifts each 2D box into 3D by collecting the gaussians that project inside
     it, and writes <memory>.sounds.json next to the memories in
     StreamingAssets/SoundMaps. Unity's LocalizedSoundController reads those
     files and spawns 3D AudioSources at the points.

Positions are written in the splat's local (PLY) coordinates, exactly what the
GaussianSplatRenderer uses, so Unity only applies the renderer's transform.

Usage (from the repo root):
  python3 Tools/LocalizedSound/sound_map_builder.py                  # manual boxes
  python3 Tools/LocalizedSound/sound_map_builder.py --detect         # auto-detect all
  python3 Tools/LocalizedSound/sound_map_builder.py --detect --only IMG_5039.ply
  python3 Tools/LocalizedSound/sound_map_builder.py --preview        # also save debug images
"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.normpath(os.path.join(HERE, "..", "..", "projects", "GaussianExample-URP"))

# --------------------------------------------------------------------------
# Sound categories (32 total). "kind" decides how a box becomes 3D:
#   point  -> one emitter at the object (birds, monkey, people, lamp)
#   region -> a wide source spread over several emitters (sea, river, forest)
# --------------------------------------------------------------------------
CATEGORIES = {
    "water_stream":     {"kind": "region", "volume": 0.8},
    "sea_waves":        {"kind": "region", "volume": 0.9},
    "birds":            {"kind": "region", "volume": 0.7},
    "bird":             {"kind": "point",  "volume": 0.7},
    "wind":             {"kind": "region", "volume": 0.45},
    "cicadas":          {"kind": "region", "volume": 0.45},
    "people_chatter":   {"kind": "point",  "volume": 0.5},
    "city_ambience":    {"kind": "region", "volume": 0.45},
    "monkey":           {"kind": "point",  "volume": 0.8},
    "dog":              {"kind": "point",  "volume": 0.8},
    "plastic_rustle":   {"kind": "point",  "volume": 0.4},
    "lamp_hum":         {"kind": "point",  "volume": 0.25},
    "power_hum":        {"kind": "point",  "volume": 0.3},
    "fire":             {"kind": "point",  "volume": 0.8},
    "footsteps":        {"kind": "point",  "volume": 0.6},
    "room":             {"kind": "region", "volume": 0.3},
    "traffic":          {"kind": "region", "volume": 0.5},
    "rain":             {"kind": "region", "volume": 0.65},
    "thunder":          {"kind": "region", "volume": 0.75},
    "waterfall":        {"kind": "region", "volume": 0.85},
    "lake_lapping":     {"kind": "region", "volume": 0.6},
    "fountain":         {"kind": "point",  "volume": 0.7},
    "leaves_rustle":    {"kind": "region", "volume": 0.5},
    "crickets_night":   {"kind": "region", "volume": 0.45},
    "cafe_restaurant":  {"kind": "region", "volume": 0.55},
    "market_crowd":     {"kind": "region", "volume": 0.6},
    "children_playing": {"kind": "point",  "volume": 0.6},
    "church_bells":     {"kind": "point",  "volume": 0.65},
    "train":            {"kind": "region", "volume": 0.7},
    "harbor_boats":     {"kind": "region", "volume": 0.65},
    "cat":              {"kind": "point",  "volume": 0.7},
    "kitchen_clock":    {"kind": "point",  "volume": 0.4},
}

# OWLv2 text prompts -> sound category, with a per-prompt score threshold.
PROMPTS = [
    ("a river", "water_stream", 0.18), ("a stream of water", "water_stream", 0.18),
    ("a mountain creek or brook", "water_stream", 0.18),
    ("a waterfall", "waterfall", 0.18), ("cascading water", "waterfall", 0.20),
    ("a calm lake or pond", "lake_lapping", 0.20), ("lake shore", "lake_lapping", 0.20),
    ("a water fountain", "fountain", 0.22), ("a stone fountain", "fountain", 0.22),
    ("the sea", "sea_waves", 0.20), ("ocean waves", "sea_waves", 0.18), ("a sandy beach", "sea_waves", 0.22),
    ("a bird", "bird", 0.25), ("a seagull", "bird", 0.25), ("a pigeon", "bird", 0.26),
    ("trees", "birds", 0.22), ("a forest", "birds", 0.20),
    ("tree leaves and foliage", "leaves_rustle", 0.24), ("green bushes or canopy", "leaves_rustle", 0.24),
    ("mountains", "wind", 0.22), ("mountain ridge", "wind", 0.22),
    ("dry grass field", "cicadas", 0.25), ("tall meadow grass", "cicadas", 0.26),
    ("a group of people", "people_chatter", 0.22), ("people talking", "people_chatter", 0.22),
    ("people sitting at cafe tables", "cafe_restaurant", 0.22), ("a coffee shop or restaurant", "cafe_restaurant", 0.22),
    ("outdoor market stalls", "market_crowd", 0.22), ("a busy street market", "market_crowd", 0.22),
    ("children playing", "children_playing", 0.24), ("a playground", "children_playing", 0.24),
    ("people walking on gravel or stone path", "footsteps", 0.24), ("hikers walking", "footsteps", 0.24),
    ("city buildings", "city_ambience", 0.22), ("town houses", "city_ambience", 0.23),
    ("a church bell tower", "church_bells", 0.24), ("a cathedral or church", "church_bells", 0.25),
    ("cars on a road", "traffic", 0.24), ("traffic on a street", "traffic", 0.24),
    ("a train or railway track", "train", 0.24), ("a locomotive or tram", "train", 0.24),
    ("boats in a harbor or marina", "harbor_boats", 0.22), ("sailboats or fishing boats", "harbor_boats", 0.23),
    ("a monkey", "monkey", 0.25), ("a dog", "dog", 0.27), ("a cat", "cat", 0.27),
    ("a plastic bag", "plastic_rustle", 0.26),
    ("a lamp", "lamp_hum", 0.27), ("a bedside lamp", "lamp_hum", 0.26),
    ("power lines or utility poles", "power_hum", 0.25),
    ("a wall clock or pendulum clock", "kitchen_clock", 0.26),
    ("a campfire or fireplace", "fire", 0.26),
    ("wet rainy street or rain puddles", "rain", 0.24), ("dark storm thunderclouds", "thunder", 0.26),
]

_OWLV2_CACHE = None
_CLIP_CACHE = None

CLIP_SETTINGS = [
    ("an indoor room or home interior", "indoor"),
    ("a cafe, coffee shop, or restaurant", "cafe"),
    ("a forest, woods, or dense trees", "forest"),
    ("high rocky alpine mountains", "alpine"),
    ("a coastal beach and ocean waves", "beach"),
    ("a boat harbor, marina, or port", "harbor"),
    ("a city street, town square, or urban neighborhood", "urban"),
    ("a grassy meadow, countryside, or hillside", "meadow"),
    ("a calm lake or mountain pond", "lake"),
]
CLIP_TIMES = [
    ("a bright daytime scene", "day"),
    ("a dark nighttime or evening scene", "night"),
]
CLIP_WEATHER = [
    ("clear dry weather", "clear"),
    ("rainy wet weather with rain or wet ground", "rainy"),
    ("windy overcast stormy sky", "stormy"),
]

# ---------------------------------------------------------------- PLY / SHARP
def read_sharp_ply(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("no end_header in " + path)
            header += line
        lines = header.decode("ascii", "replace").split("\n")
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
        props = [l.split()[2] for l in lines if l.startswith("property float") and not l.endswith("extrinsic") and not l.endswith("intrinsic") and not l.endswith("disparity")]
        stride = len(props)
        v = np.frombuffer(f.read(n * stride * 4), dtype="<f4").reshape(n, stride)
        if "element intrinsic" not in header.decode("ascii", "replace"):
            raise ValueError(path + " is not a SHARP splat (no intrinsic element); cannot map pixels to 3D")
        f.read(64)  # extrinsic (identity for SHARP)
        K = np.frombuffer(f.read(36), "<f4").reshape(3, 3).astype(np.float64)
        size = np.frombuffer(f.read(8), "<u4")
    col = {p: i for i, p in enumerate(props)}
    xyz = v[:, [col["x"], col["y"], col["z"]]].astype(np.float64)
    rgb = np.clip(0.5 + 0.28209479 * v[:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]], 0, 1)
    opacity = 1.0 / (1.0 + np.exp(-v[:, col["opacity"]]))
    return xyz, rgb, opacity, K, int(size[0]), int(size[1])

def project(xyz, K, W, H):
    z = xyz[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (K[0, 0] * xyz[:, 0] / z + K[0, 2]) / W
        v = (K[1, 1] * xyz[:, 1] / z + K[1, 2]) / H
    return u, v  # normalised 0..1 image coords

def render_photo(xyz, rgb, opacity, K, W, H, long_side=1024):
    s = long_side / max(W, H); w, h = int(W * s), int(H * s)
    u, v = project(xyz, K, W, H)
    m = (xyz[:, 2] > 0) & (opacity > 0.2) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    idx = np.where(m)[0]; idx = idx[np.argsort(-xyz[idx, 2])]  # far first, near overwrites
    img = np.zeros((h, w, 3), np.uint8)
    img[(v[idx] * h).astype(int), (u[idx] * w).astype(int)] = (rgb[idx] * 255).astype(np.uint8)
    return img

# ------------------------------------------------------------- 2D box -> 3D
def visible_surface(xyz, opacity, K, W, H, long_side=512):
    """Index of the nearest opaque gaussian for every pixel (a z-buffer), so
    that a box only 'sees' what is visible in the photo, not what is hidden."""
    s = long_side / max(W, H); w, h = int(W * s), int(H * s)
    u, v = project(xyz, K, W, H)
    m = (xyz[:, 2] > 0) & (opacity > 0.3) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    idx = np.where(m)[0]; idx = idx[np.argsort(-xyz[idx, 2])]
    zbuf = np.full((h, w), -1, np.int64)
    zbuf[(v[idx] * h).astype(int), (u[idx] * w).astype(int)] = idx  # near overwrites far
    return zbuf

def lift_box(xyz, zbuf, box, kind):
    """box = [x0,y0,x1,y1] normalised. Returns list of 3D emitter points + radius."""
    h, w = zbuf.shape
    x0, y0, x1, y1 = box
    patch = zbuf[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1), int(x0 * w):max(int(x1 * w), int(x0 * w) + 1)]
    ids = patch[patch >= 0].ravel()
    if len(ids) < 10:
        return [], 0.0
    pts = xyz[ids]; z = pts[:, 2]
    if kind == "point":
        # A box around an object also contains background; the object is the
        # nearest dense depth layer.
        zref = np.percentile(z, 25)
        layer = pts[np.abs(z - zref) < 0.15 * zref + 0.05]
        if len(layer) < 5:
            layer = pts
        c = np.median(layer, axis=0)
        r = float(np.percentile(np.linalg.norm(layer - c, axis=1), 80))
        return [c.tolist()], max(r, 0.1)
    # region: the thing that fills most of the box is the dominant depth layer
    # (people standing in front of the sea are a smaller layer and get dropped).
    lz = np.log(z)
    hist, edges = np.histogram(lz, bins=24)
    k = int(np.argmax(np.convolve(hist, [1, 2, 1], mode="same")))
    lo, hi = edges[max(k - 2, 0)], edges[min(k + 3, len(edges) - 1)]
    keep = pts[(lz >= lo) & (lz <= hi)]
    if len(keep) < 10:
        keep = pts
    # spread emitters across the horizontal angle the region covers
    ang = np.arctan2(keep[:, 0], keep[:, 2])
    span = float(np.percentile(ang, 95) - np.percentile(ang, 5))
    n = int(np.clip(round(span / 0.35), 1, 4))
    edges = np.percentile(ang, np.linspace(5, 95, n + 1))
    emitters = []
    for i in range(n):
        sel = keep[(ang >= edges[i]) & (ang <= edges[i + 1])]
        if len(sel) >= 5:
            emitters.append(np.median(sel, axis=0).tolist())
    dist = float(np.median(np.linalg.norm(keep, axis=1)))
    r = max(dist * span / (2 * max(n, 1)), 0.2)
    return emitters, float(r)

# ------------------------------------------------------------- detection
def detect_owlv2(img, model_id="google/owlv2-base-patch16-ensemble", max_per_category=3):
    import torch
    from PIL import Image
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    global _OWLV2_CACHE
    if _OWLV2_CACHE is None:
        _OWLV2_CACHE = (
            Owlv2Processor.from_pretrained(model_id),
            Owlv2ForObjectDetection.from_pretrained(model_id).eval(),
        )
    processor, model = _OWLV2_CACHE
    pil = Image.fromarray(img)
    texts = [[p for p, _, _ in PROMPTS]]
    with torch.no_grad():
        out = model(**processor(text=texts, images=pil, return_tensors="pt"))
    # OWLv2 pads to a square; target size = padded square
    side = max(pil.size)
    res = processor.post_process_object_detection(out, threshold=0.1, target_sizes=torch.tensor([[side, side]]))[0]
    dets = []
    for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
        prompt, cat, thr = PROMPTS[label]
        if score < thr:
            continue
        x0, y0, x1, y1 = box
        b = [max(0, x0 / pil.width), max(0, y0 / pil.height), min(1, x1 / pil.width), min(1, y1 / pil.height)]
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        dets.append({"label": cat, "prompt": prompt, "score": round(score, 3), "box": [round(x, 4) for x in b]})
    # simple per-category NMS
    dets.sort(key=lambda d: -d["score"]); kept = []
    for d in dets:
        same = [k for k in kept if k["label"] == d["label"]]
        if len(same) >= max_per_category or any(iou(d["box"], k["box"]) > 0.4 for k in same):
            continue
        kept.append(d)
    return kept


def classify_scene_clip(img, model_id="openai/clip-vit-base-patch32"):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    global _CLIP_CACHE
    if _CLIP_CACHE is None:
        _CLIP_CACHE = (
            CLIPProcessor.from_pretrained(model_id),
            CLIPModel.from_pretrained(model_id).eval(),
        )
    processor, model = _CLIP_CACHE
    pil = Image.fromarray(img)

    def _scores(choices):
        texts = [t for t, _ in choices]
        inputs = processor(text=texts, images=pil, return_tensors="pt", padding=True)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1)[0].tolist()
        return {tag: round(float(p), 3) for (_, tag), p in zip(choices, probs)}

    sp = _scores(CLIP_SETTINGS)
    tp = _scores(CLIP_TIMES)
    wp = _scores(CLIP_WEATHER)
    top_setting = max(sp, key=sp.get)
    return {"setting": top_setting, "setting_probs": sp, "time_probs": tp, "weather_probs": wp}


def enrich_with_scene_context(dets, scene):
    sp = scene["setting_probs"]
    tp = scene["time_probs"]
    wp = scene["weather_probs"]
    top_setting = scene["setting"]

    # Remove glaring outdoor false positives inside confident indoor scenes
    if sp.get("indoor", 0) >= 0.55 or sp.get("cafe", 0) >= 0.55:
        indoor_blocked = {"sea_waves", "waterfall", "lake_lapping", "cicadas", "wind"}
        dets = [d for d in dets if d["label"] not in indoor_blocked or d.get("score", 0) >= 0.45]

    # Flavor enrichment from scene setting
    for d in dets:
        if d["label"] == "birds" and sp.get("alpine", 0) >= 0.30:
            d["flavor"] = "alpine"
        elif d["label"] == "wind" and sp.get("beach", 0) >= 0.30:
            d["flavor"] = "coastal"
        elif d["label"] == "city_ambience" and sp.get("beach", 0) >= 0.30:
            d["flavor"] = "seaside"
        elif d["label"] == "sea_waves" and sp.get("harbor", 0) >= 0.30:
            d["flavor"] = "harbour"

    def has(lbl):
        return any(d["label"] == lbl for d in dets)

    if sp.get("indoor", 0) >= 0.40 and not has("room"):
        dets.append({"label": "room", "box": [0.1, 0.2, 0.9, 0.8], "score": sp["indoor"], "note": "CLIP indoor room tone"})
    if sp.get("cafe", 0) >= 0.38 and not has("cafe_restaurant"):
        dets.append({"label": "cafe_restaurant", "box": [0.15, 0.25, 0.85, 0.75], "score": sp["cafe"], "note": "CLIP cafe/restaurant"})
    if tp.get("night", 0) >= 0.68 and sp.get("indoor", 0) < 0.35 and not has("crickets_night"):
        dets.append({"label": "crickets_night", "box": [0.1, 0.4, 0.9, 0.85], "score": tp["night"], "note": "CLIP night ambience"})
    if wp.get("rainy", 0) >= 0.65 and sp.get("indoor", 0) < 0.35 and sp.get("cafe", 0) < 0.35 and not has("rain"):
        dets.append({"label": "rain", "box": [0.05, 0.1, 0.95, 0.8], "score": wp["rainy"], "note": "CLIP rainy weather"})
    if sp.get("harbor", 0) >= 0.40 and not has("harbor_boats"):
        dets.append({"label": "harbor_boats", "box": [0.1, 0.45, 0.9, 0.75], "score": sp["harbor"], "note": "CLIP harbor ambience"})
    if sp.get("forest", 0) >= 0.40:
        if not has("birds"):
            dets.append({"label": "birds", "box": [0.05, 0.05, 0.95, 0.45], "score": sp["forest"], "note": "CLIP forest birds"})
        if not has("leaves_rustle"):
            dets.append({"label": "leaves_rustle", "box": [0.05, 0.05, 0.95, 0.5], "score": sp["forest"], "note": "CLIP forest canopy"})

    if not dets:
        fallback_map = {
            "indoor": ("room", [0.1, 0.2, 0.9, 0.8]),
            "cafe": ("cafe_restaurant", [0.15, 0.25, 0.85, 0.75]),
            "forest": ("birds", [0.1, 0.1, 0.9, 0.5]),
            "alpine": ("wind", [0.1, 0.1, 0.9, 0.5]),
            "beach": ("sea_waves", [0.1, 0.4, 0.9, 0.8]),
            "harbor": ("harbor_boats", [0.1, 0.4, 0.9, 0.8]),
            "urban": ("city_ambience", [0.1, 0.2, 0.9, 0.75]),
            "meadow": ("wind", [0.1, 0.3, 0.9, 0.8]),
            "lake": ("lake_lapping", [0.1, 0.45, 0.9, 0.85]),
        }
        lbl, box = fallback_map.get(top_setting, ("room", [0.1, 0.2, 0.9, 0.8]))
        dets.append({"label": lbl, "box": box, "score": sp.get(top_setting, 0.5), "note": f"CLIP fallback ({top_setting})"})

    return dets

def compress_distance(p, knee, max_d):
    """Keep near emitters where they are; pull far ones (horizon, mountains)
    in along their viewing ray with a soft log curve that never exceeds max_d."""
    p = np.asarray(p, dtype=np.float64); d = float(np.linalg.norm(p))
    if d <= knee:
        return p.tolist()
    nd = knee + (max_d - knee) * (1 - np.exp(-np.log(d / knee) / 1.5))
    return (p * (nd / d)).tolist()

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0

def write_text_asset_meta(path):
    import hashlib
    meta_path = path + ".meta"
    if os.path.exists(meta_path):
        return
    guid = hashlib.md5(("soundmap/" + os.path.basename(path)).encode()).hexdigest()
    with open(meta_path, "w") as mf:
        mf.write(f"fileFormatVersion: 2\nguid: {guid}\nTextScriptImporter:\n  externalObjects: {{}}\n  userData: \n  assetBundleName: \n  assetBundleVariant: \n")


# ------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=DEFAULT_PROJECT, help="Unity project folder")
    ap.add_argument("--detect", action="store_true", help="run OWLv2 + CLIP auto-detection (default)")
    ap.add_argument("--manual", action="store_true", help="use manual_boxes.json instead of auto-detection")
    ap.add_argument("--missing-only", action="store_true", help="only generate SoundMaps for .ply files without a .sounds.json")
    ap.add_argument("--only", nargs="*", help="only these .ply file names")
    ap.add_argument("--manual-file", dest="manual_file", default=os.path.join(HERE, "manual_boxes.json"))
    ap.add_argument("--knee", type=float, default=4.0, help="emitters nearer than this keep their true distance (splat units)")
    ap.add_argument("--max-distance", type=float, default=10.0, help="far emitters are pulled in smoothly so they never exceed this")
    ap.add_argument("--preview", action="store_true", help="save annotated preview images to Tools/LocalizedSound/previews")
    a = ap.parse_args()

    use_manual = a.manual and not a.detect
    sa = os.path.join(a.project, "Assets", "StreamingAssets")
    out_dir = os.path.join(sa, "SoundMaps"); os.makedirs(out_dir, exist_ok=True)
    manual = {}
    if use_manual and os.path.exists(a.manual_file):
        manual = json.load(open(a.manual_file))
    plys = sorted(glob.glob(os.path.join(sa, "*.ply")))
    if a.only:
        plys = [p for p in plys if os.path.basename(p) in a.only]
    for p in plys:
        name = os.path.basename(p)
        out_json = os.path.join(out_dir, os.path.splitext(name)[0] + ".sounds.json")
        if a.missing_only and os.path.exists(out_json):
            continue
        try:
            xyz, rgb, opacity, K, W, H = read_sharp_ply(p)
        except ValueError as e:
            print("skip", name, "-", e); continue
        img = render_photo(xyz, rgb, opacity, K, W, H)
        zbuf = visible_surface(xyz, opacity, K, W, H)
        if not use_manual:
            dets = detect_owlv2(img)
            scene = classify_scene_clip(img)
            dets = enrich_with_scene_context(dets, scene)
            source = f"owlv2+clip ({scene['setting']})"
        else:
            dets = manual.get(name, []); source = "manual"
            if not dets:
                print("no manual boxes for", name, "(run without --manual)"); continue
        sources = []
        for d in dets:
            cat = CATEGORIES.get(d["label"], {"kind": "point", "volume": 0.6})
            kind = d.get("kind", cat["kind"])
            emitters, radius = lift_box(xyz, zbuf, d["box"], kind)
            if not emitters:
                continue
            # Horizon/sky content can sit very far away; pull it in along its
            # viewing ray so the direction is kept but it stays audible.
            true_dist = round(float(np.median([np.linalg.norm(e) for e in emitters])), 2)
            emitters = [compress_distance(e, a.knee, a.max_distance) for e in emitters]
            radius = min(radius, a.max_distance / 3)
            sources.append({
                "label": d["label"], "flavor": d.get("flavor", ""), "kind": kind,
                "volume": d.get("volume", cat["volume"]),
                "radius": round(radius, 3),
                "emitters": [{"x": round(e[0], 4), "y": round(e[1], 4), "z": round(e[2], 4)} for e in emitters],
                "box": d["box"], "score": d.get("score", 1.0), "photoDistance": true_dist,
                "note": d.get("note", d.get("prompt", "")),
            })
        doc = {"memory": name, "detector": source, "coordinateSpace": "splat-local (PLY)", "sources": sources}
        with open(out_json, "w") as f:
            json.dump(doc, f, indent=2)
        write_text_asset_meta(out_json)
        print(f"{name}: {len(sources)} sound sources ({source}) ->", ", ".join(s["label"] + (f"[{s['flavor']}]" if s["flavor"] else "") for s in sources))
        if a.preview:
            save_preview(img, xyz, K, W, H, sources, os.path.join(HERE, "previews", os.path.splitext(name)[0] + ".jpg"))

def save_preview(img, xyz, K, W, H, sources, path):
    from PIL import Image, ImageDraw
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.fromarray(img); d = ImageDraw.Draw(im); w, h = im.size
    for s in sources:
        x0, y0, x1, y1 = s["box"]
        d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=(255, 220, 0), width=3)
        d.text((x0 * w + 4, y0 * h + 4), s["label"], fill=(255, 220, 0))
        for e in s["emitters"]:
            e = (e["x"], e["y"], e["z"])
            u = K[0, 0] * e[0] / e[2] + K[0, 2]; v = K[1, 1] * e[1] / e[2] + K[1, 2]
            cx, cy = u / W * w, v / H * h
            d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(255, 40, 40), outline=(255, 255, 255))
            d.text((cx + 9, cy - 6), f"z={e[2]:.1f}", fill=(255, 255, 255))
    im.save(path, quality=88)

if __name__ == "__main__":
    main()
