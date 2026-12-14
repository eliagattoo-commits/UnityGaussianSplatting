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
# Sound categories. "kind" decides how a box becomes 3D:
#   point  -> one emitter at the object (birds, monkey, people, lamp)
#   region -> a wide source spread over several emitters (sea, river, forest)
# --------------------------------------------------------------------------
CATEGORIES = {
    "water_stream":   {"kind": "region", "volume": 0.8},
    "sea_waves":      {"kind": "region", "volume": 0.9},
    "birds":          {"kind": "region", "volume": 0.7},
    "bird":           {"kind": "point",  "volume": 0.7},
    "wind":           {"kind": "region", "volume": 0.45},
    "cicadas":        {"kind": "region", "volume": 0.45},
    "people_chatter": {"kind": "point",  "volume": 0.5},
    "city_ambience":  {"kind": "region", "volume": 0.45},
    "monkey":         {"kind": "point",  "volume": 0.8},
    "dog":            {"kind": "point",  "volume": 0.8},
    "plastic_rustle": {"kind": "point",  "volume": 0.4},
    "lamp_hum":       {"kind": "point",  "volume": 0.25},
    "power_hum":      {"kind": "point",  "volume": 0.3},
    "fire":           {"kind": "point",  "volume": 0.8},
    "footsteps":      {"kind": "point",  "volume": 0.6},
    "room":           {"kind": "region", "volume": 0.3},
    "traffic":        {"kind": "region", "volume": 0.5},
}

# OWLv2 text prompts -> sound category, with a per-prompt score threshold.
PROMPTS = [
    ("a river", "water_stream", 0.18), ("a stream of water", "water_stream", 0.18),
    ("a lake", "water_stream", 0.20), ("a waterfall", "water_stream", 0.18),
    ("the sea", "sea_waves", 0.20), ("ocean waves", "sea_waves", 0.18),
    ("a bird", "bird", 0.25), ("a seagull", "bird", 0.25),
    ("trees", "birds", 0.22), ("a forest", "birds", 0.20),
    ("mountains", "wind", 0.22),
    ("dry grass field", "cicadas", 0.25),
    ("a group of people in the distance", "people_chatter", 0.22),
    ("city buildings", "city_ambience", 0.22),
    ("a monkey", "monkey", 0.25), ("a dog", "dog", 0.28),
    ("a plastic bag", "plastic_rustle", 0.25),
    ("a lamp", "lamp_hum", 0.28), ("power lines", "power_hum", 0.25),
    ("a campfire", "fire", 0.28), ("cars on a road", "traffic", 0.25),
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
    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).eval()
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

# ------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=DEFAULT_PROJECT, help="Unity project folder")
    ap.add_argument("--detect", action="store_true", help="run OWLv2 detection instead of manual_boxes.json")
    ap.add_argument("--only", nargs="*", help="only these .ply file names")
    ap.add_argument("--manual", default=os.path.join(HERE, "manual_boxes.json"))
    ap.add_argument("--knee", type=float, default=4.0, help="emitters nearer than this keep their true distance (splat units)")
    ap.add_argument("--max-distance", type=float, default=10.0, help="far emitters are pulled in smoothly so they never exceed this")
    ap.add_argument("--preview", action="store_true", help="save annotated preview images to Tools/LocalizedSound/previews")
    a = ap.parse_args()

    sa = os.path.join(a.project, "Assets", "StreamingAssets")
    out_dir = os.path.join(sa, "SoundMaps"); os.makedirs(out_dir, exist_ok=True)
    manual = {}
    if not a.detect and os.path.exists(a.manual):
        manual = json.load(open(a.manual))
    plys = sorted(glob.glob(os.path.join(sa, "*.ply")))
    if a.only:
        plys = [p for p in plys if os.path.basename(p) in a.only]
    for p in plys:
        name = os.path.basename(p)
        try:
            xyz, rgb, opacity, K, W, H = read_sharp_ply(p)
        except ValueError as e:
            print("skip", name, "-", e); continue
        img = render_photo(xyz, rgb, opacity, K, W, H)
        zbuf = visible_surface(xyz, opacity, K, W, H)
        if a.detect:
            dets = detect_owlv2(img); source = "owlv2"
        else:
            dets = manual.get(name, []); source = "manual"
            if not dets:
                print("no manual boxes for", name, "(run with --detect)"); continue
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
        with open(os.path.join(out_dir, os.path.splitext(name)[0] + ".sounds.json"), "w") as f:
            json.dump(doc, f, indent=2)
        print(f"{name}: {len(sources)} sound sources ({source})", ", ".join(s["label"] for s in sources))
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
