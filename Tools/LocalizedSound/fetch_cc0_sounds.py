#!/usr/bin/env python3
"""
Download open-licensed (CC0 / Public Domain) real field recordings from Internet Archive
(collection:radio-aporee-maps and Freesound CC0 mirror identifier:soundica-*),
normalize/loop/slice them into Assets/Resources-ready Vorbis .ogg packs under
Tools/LocalizedSound/packs/cc0/, and fall back to the procedural synth pack for any
group where no clean field recording is found.

Usage:
  python3 Tools/LocalizedSound/fetch_cc0_sounds.py
  python3 Tools/LocalizedSound/fetch_cc0_sounds.py --only rain thunder cat
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import numpy as np
import requests
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in os.sys.path:
    os.sys.path.insert(0, HERE)

from synth_soundscape import (  # noqa: E402
    CAT_TRIM,
    FOLDER_META,
    LEVEL,
    META,
    N,
    SR,
    _get_ffmpeg,
    fade,
    loopify,
    peak,
    stable_guid,
    to_rms,
    write_ogg,
)

IA_SEARCH = "https://archive.org/advancedsearch.php"
IA_META = "https://archive.org/metadata"
IA_DL = "https://archive.org/download"
USER_AGENT = (
    "GlimpseOfAMemory-SoundBuilder/1.0 "
    "(https://github.com/eliagattoo-commits/UnityGaussianSplatting)"
)
MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024
MIN_DOWNLOAD_BYTES = 8 * 1024
MAX_DOWNLOAD_SECONDS = 35.0

# Search specifications: category -> {group: {"terms": [...], "max_clips": int}}
SEARCH_SPECS = {
    "water_stream": {
        "beds": {"terms": ["stream", "river", "brook", "creek"], "max_clips": 2},
        "shots": {"terms": ["stream", "water splash", "brook"], "max_clips": 4},
    },
    "sea_waves": {
        "beds": {"terms": ["ocean", "waves", "sea", "surf"], "max_clips": 2},
        "beds_rough": {"terms": ["storm sea", "rough waves", "rocks waves"], "max_clips": 1},
        "beds_harbour": {"terms": ["harbor", "harbour", "marina"], "max_clips": 1},
        "shots": {"terms": ["seagull", "waves"], "max_clips": 4},
        "shots_harbour": {"terms": ["foghorn", "ship horn", "seagull"], "max_clips": 3},
    },
    "birds": {
        "beds": {"terms": ["birds", "birdsong", "dawn chorus", "forest birds"], "max_clips": 2},
        "beds_alpine": {"terms": ["alpine", "mountain birds", "raven"], "max_clips": 1},
        "shots": {"terms": ["blackbird", "robin", "crow", "bird"], "max_clips": 6},
    },
    "bird": {
        "shots": {"terms": ["bird", "blackbird", "sparrow", "chirp"], "max_clips": 4},
    },
    "wind": {
        "beds": {"terms": ["wind", "wind trees", "mountain wind"], "max_clips": 2},
        "beds_coastal": {"terms": ["coastal wind", "sea wind"], "max_clips": 1},
        "shots": {"terms": ["wind gust", "wind"], "max_clips": 3},
    },
    "cicadas": {
        "beds": {"terms": ["cicadas", "cicada"], "max_clips": 2},
        "shots": {"terms": ["cicada", "grasshopper"], "max_clips": 4},
    },
    "people_chatter": {
        "shots": {"terms": ["crowd", "laughter", "chatter"], "max_clips": 3},
    },
    "footsteps": {
        "shots": {"terms": ["footsteps", "walking gravel", "walking"], "max_clips": 4},
    },
    "city_ambience": {
        "beds": {"terms": ["city", "street", "urban", "town square"], "max_clips": 2},
        "beds_seaside": {"terms": ["promenade", "seaside town", "harbor town"], "max_clips": 1},
        "shots": {"terms": ["car horn", "car passing", "church bell"], "max_clips": 4},
    },
    "traffic": {
        "beds": {"terms": ["traffic", "highway", "road"], "max_clips": 1},
        "shots": {"terms": ["car", "traffic", "scooter", "motorcycle"], "max_clips": 4},
    },
    "monkey": {
        "shots": {"terms": ["monkey", "macaque", "ape"], "max_clips": 4},
    },
    "dog": {
        "shots": {"terms": ["dog", "bark", "barking"], "max_clips": 4},
    },
    "plastic_rustle": {
        "shots": {"terms": ["plastic", "crinkle", "bag"], "max_clips": 3},
    },
    "lamp_hum": {
        "beds": {"terms": ["hum", "fluorescent", "buzz", "electric"], "max_clips": 1},
    },
    "power_hum": {
        "beds": {"terms": ["transformer", "power line", "hum"], "max_clips": 1},
    },
    "fire": {
        "beds": {"terms": ["fire", "campfire", "fireplace"], "max_clips": 2},
        "shots": {"terms": ["fire", "crackle", "campfire"], "max_clips": 4},
    },
    "room": {
        "beds": {"terms": ["room", "indoor", "quiet", "interior"], "max_clips": 1},
    },
    "rain": {
        "beds": {"terms": ["rain", "rainstorm", "drizzle"], "max_clips": 2},
        "shots": {"terms": ["rain", "drip", "puddle"], "max_clips": 4},
    },
    "thunder": {
        "shots": {"terms": ["thunder", "thunderstorm", "lightning"], "max_clips": 4},
    },
    "waterfall": {
        "beds": {"terms": ["waterfall", "cascade"], "max_clips": 2},
        "shots": {"terms": ["waterfall", "cascade"], "max_clips": 3},
    },
    "lake_lapping": {
        "beds": {"terms": ["lake", "pond", "shore"], "max_clips": 2},
        "shots": {"terms": ["lake", "water lapping"], "max_clips": 4},
    },
    "fountain": {
        "beds": {"terms": ["fountain", "water fountain"], "max_clips": 2},
        "shots": {"terms": ["fountain"], "max_clips": 3},
    },
    "leaves_rustle": {
        "beds": {"terms": ["leaves", "foliage", "forest"], "max_clips": 2},
        "shots": {"terms": ["leaves", "rustling"], "max_clips": 4},
    },
    "crickets_night": {
        "beds": {"terms": ["crickets", "night", "cricket"], "max_clips": 2},
        "shots": {"terms": ["cricket", "owl"], "max_clips": 4},
    },
    "cafe_restaurant": {
        "beds": {"terms": ["cafe", "coffee shop", "restaurant"], "max_clips": 2},
        "shots": {"terms": ["cafe", "coffee", "cup"], "max_clips": 4},
    },
    "market_crowd": {
        "beds": {"terms": ["market", "crowd", "bazaar"], "max_clips": 2},
        "shots": {"terms": ["market", "crowd"], "max_clips": 3},
    },
    "children_playing": {
        "beds": {"terms": ["children", "playground", "kids"], "max_clips": 2},
        "shots": {"terms": ["children", "laugh", "kids"], "max_clips": 4},
    },
    "church_bells": {
        "beds": {"terms": ["church bell", "bells", "carillon"], "max_clips": 1},
        "shots": {"terms": ["bell", "church bell", "chime"], "max_clips": 4},
    },
    "train": {
        "beds": {"terms": ["train", "railway", "railroad"], "max_clips": 1},
        "shots": {"terms": ["train", "locomotive", "train horn"], "max_clips": 4},
    },
    "harbor_boats": {
        "beds": {"terms": ["harbor", "harbour", "marina", "port"], "max_clips": 2},
        "shots": {"terms": ["boat", "ship", "foghorn"], "max_clips": 4},
    },
    "cat": {
        "shots": {"terms": ["cat", "meow", "purr"], "max_clips": 5},
    },
    "kitchen_clock": {
        "beds": {"terms": ["clock", "ticking", "pendulum"], "max_clips": 1},
        "shots": {"terms": ["clock", "tick"], "max_clips": 4},
    },
}


def ia_get(session, url, params=None, retries=3):
    for attempt in range(retries):
        try:
            time.sleep(0.22)
            r = session.get(url, params=params, timeout=25)
            if r.status_code in (429, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def is_open_license(license_url):
    u = (license_url or "").lower()
    if any(bad in u for bad in ("nc", "nd", "noncommercial", "noderivs")):
        return False
    return ("zero" in u) or ("publicdomain" in u)


def search_ia_items(session, term, prefer_soundica=False, rows=8):
    clean = re.sub(r"[^a-zA-Z0-9 ]+", " ", term).strip()
    words = [w for w in clean.split() if w]
    if not words:
        return []
    title_expr = " AND ".join(words)
    q = (
        f"mediatype:audio AND (licenseurl:*zero* OR licenseurl:*publicdomain*) "
        f"AND (identifier:soundica-* OR collection:radio-aporee-maps) "
        f"AND title:({title_expr})"
    )
    data = ia_get(session, IA_SEARCH, {
        "q": q,
        "fl[]": ["identifier", "title", "licenseurl", "creator"],
        "rows": rows,
        "output": "json",
    })
    docs = data.get("response", {}).get("docs", [])
    out = []
    for d in docs:
        ident = d.get("identifier", "")
        lic_url = d.get("licenseurl", "")
        if not ident or not is_open_license(lic_url):
            continue
        is_soundica = ident.startswith("soundica-")
        score = 0 if (prefer_soundica and is_soundica) or ((not prefer_soundica) and (not is_soundica)) else 1
        out.append({
            "priority": score,
            "identifier": ident,
            "title": d.get("title", ident),
            "creator": d.get("creator", "Unknown") or "Unknown",
            "license_url": lic_url,
            "license": "CC0" if "zero" in lic_url.lower() else "Public Domain",
        })
    out.sort(key=lambda c: c["priority"])
    return out


def pick_best_audio_file(session, item):
    meta = ia_get(session, f"{IA_META}/{item['identifier']}")
    files = meta.get("files", [])
    preferred = []
    for f in files:
        name = f.get("name", "")
        low = name.lower()
        ext = os.path.splitext(low)[1]
        if ext not in (".ogg", ".oga", ".wav", ".flac", ".mp3", ".m4a", ".opus"):
            continue
        if low.endswith("_64kb.mp3") or low.endswith("_vbr.mp3"):
            rank_deriv = 2
        elif f.get("source") == "original":
            rank_deriv = 0
        else:
            rank_deriv = 1
        try:
            size = int(f.get("size", 0))
        except Exception:
            size = 0
        if size < MIN_DOWNLOAD_BYTES or size > MAX_DOWNLOAD_BYTES:
            continue
        ext_rank = {".ogg": 0, ".oga": 0, ".wav": 1, ".flac": 1, ".mp3": 2}.get(ext, 3)
        preferred.append((rank_deriv, ext_rank, size, name, ext))
    if not preferred:
        return None
    preferred.sort()
    _, _, _, name, ext = preferred[0]
    encoded_name = urllib.parse.quote(name)
    return {
        "filename": name,
        "ext": ext,
        "url": f"{IA_DL}/{item['identifier']}/{encoded_name}",
    }


def trim_silence(x):
    if len(x) == 0:
        return x
    mx = np.max(np.abs(x))
    if mx < 1e-4:
        return np.zeros(0, dtype=np.float64)
    active = np.where(np.abs(x) > mx * 0.015)[0]
    if len(active) == 0:
        return np.zeros(0, dtype=np.float64)
    start = max(0, int(active[0]) - int(0.05 * SR))
    end = min(len(x), int(active[-1]) + int(0.08 * SR))
    return x[start:end]


def download_and_decode(session, item, f_info, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5(f_info["url"].encode()).hexdigest()[:12]
    raw_path = os.path.join(cache_dir, f"{key}{f_info['ext']}")
    part_path = raw_path + ".part"
    if not os.path.exists(raw_path):
        time.sleep(0.20)
        t0 = time.monotonic()
        try:
            r = session.get(f_info["url"], timeout=20, stream=True)
            r.raise_for_status()
            with open(part_path, "wb") as f:
                for chunk in r.iter_content(65536):
                    if time.monotonic() - t0 > MAX_DOWNLOAD_SECONDS:
                        raise TimeoutError(f"download exceeded {MAX_DOWNLOAD_SECONDS:.0f}s")
                    if chunk:
                        f.write(chunk)
            os.replace(part_path, raw_path)
        except Exception:
            if os.path.exists(part_path):
                os.unlink(part_path)
            raise

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [_get_ffmpeg(), "-y", "-loglevel", "error", "-i", raw_path, "-ac", "1", "-ar", str(SR), wav_path],
            check=True,
        )
        sr, data = wavfile.read(wav_path)
        if data.dtype == np.int16:
            x = data.astype(np.float64) / 32768.0
        elif data.dtype == np.int32:
            x = data.astype(np.float64) / 2147483648.0
        elif data.dtype in (np.float32, np.float64):
            x = data.astype(np.float64)
        else:
            x = data.astype(np.float64) / max(np.max(np.abs(data)), 1.0)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x - np.mean(x)
        return trim_silence(x)
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


def make_bed_from_recording(x, target_db):
    dur = len(x) / SR
    if dur < 8.0:
        return None
    if dur < 22.0:
        tiled = np.tile(x, int(np.ceil(46.0 / dur)) + 1)
        x = tiled[:N(46.0)]
    else:
        max_len = min(46.0, dur)
        # Prefer middle segment if very long (avoids handling noise at start/end of field recordings)
        if dur > 60.0:
            offset = N((dur - max_len) * 0.35)
            x = x[offset:offset + N(max_len)]
        else:
            x = x[:N(max_len)]
    xf = min(2.5, (len(x) / SR) * 0.15)
    out_len = max(len(x) / SR - xf, 8.0)
    y = loopify(x, out_len, xf=xf)
    y = to_rms(y, target_db)
    pk = np.max(np.abs(y))
    if pk > 0.9:
        y = y * (0.9 / pk)
    return y


def make_shots_from_recording(x, target_db, max_slices=2):
    dur = len(x) / SR
    if dur < 0.35:
        return []
    if dur <= 5.5:
        clips = [x]
    else:
        win = N(3.0)
        step = N(0.5)
        scores = []
        for s in range(0, len(x) - win, step):
            seg = x[s:s + win]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            scores.append((rms, s))
        scores.sort(reverse=True)
        chosen = []
        for rms, s in scores:
            if rms < 1e-4:
                continue
            if all(abs(s - c) > N(3.5) for c in chosen):
                chosen.append(s)
            if len(chosen) >= max_slices:
                break
        clips = [x[s:s + win] for s in chosen] if chosen else [x[:N(3.5)]]

    out = []
    for c in clips:
        y = fade(np.concatenate([c, np.zeros(N(0.05))]), 0.01, 0.05)
        y = to_rms(y, target_db)
        y = peak(y, min(np.max(np.abs(y)), 0.9))
        out.append(y)
    return out


def copy_synth_fallback_group(synth_dir, out_dir, cat, group):
    src = os.path.join(synth_dir, cat, group)
    dst = os.path.join(out_dir, cat, group)
    if not os.path.isdir(src):
        return 0
    os.makedirs(dst, exist_ok=True)
    count = 0
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".ogg") or fn.endswith(".ogg.meta"):
            shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))
            if fn.endswith(".ogg"):
                count += 1
    meta_src = src + ".meta"
    if os.path.exists(meta_src):
        shutil.copy2(meta_src, dst + ".meta")
    else:
        with open(dst + ".meta", "w") as f:
            f.write(FOLDER_META.format(guid=stable_guid(f"LocalizedSounds/{cat}/{group}")))
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(HERE, "packs", "cc0"))
    ap.add_argument("--synth", default=os.path.join(HERE, "packs", "synth"))
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache", "ia_raw"))
    ap.add_argument("--only", nargs="*", help="Only process these categories")
    args = ap.parse_args()

    if not args.only and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    seen_idents = set()
    license_rows = []
    coverage = {}

    all_cats = sorted(
        c for c in os.listdir(args.synth)
        if not c.endswith(".meta") and os.path.isdir(os.path.join(args.synth, c))
    )
    if args.only:
        all_cats = [c for c in all_cats if c in args.only]

    for cat in all_cats:
        synth_cat_dir = os.path.join(args.synth, cat)
        synth_groups = sorted(g for g in os.listdir(synth_cat_dir) if os.path.isdir(os.path.join(synth_cat_dir, g)))
        cat_specs = SEARCH_SPECS.get(cat, {})
        coverage[cat] = {"real_clips": 0, "synth_fallback_clips": 0, "groups": {}}

        for group in synth_groups:
            is_bed = group.startswith("bed")
            target_db = LEVEL["bed" if is_bed else "shot"] + CAT_TRIM.get(cat, 0)
            spec = cat_specs.get(group)
            dst_group_dir = os.path.join(args.out, cat, group)
            if os.path.isdir(dst_group_dir):
                shutil.rmtree(dst_group_dir)
            os.makedirs(dst_group_dir, exist_ok=True)
            real_written = 0

            if spec:
                candidates = []
                for term in spec["terms"]:
                    try:
                        candidates.extend(search_ia_items(session, term, prefer_soundica=not is_bed, rows=8))
                    except Exception as ex:
                        print(f"  [warn] IA search '{term}' failed: {ex}")
                uniq = []
                local_seen = set()
                for c in candidates:
                    if c["identifier"] in seen_idents or c["identifier"] in local_seen:
                        continue
                    local_seen.add(c["identifier"])
                    uniq.append(c)
                uniq.sort(key=lambda c: c["priority"])

                max_clips = spec["max_clips"]
                for cand in uniq:
                    if real_written >= max_clips:
                        break
                    try:
                        f_info = pick_best_audio_file(session, cand)
                        if not f_info:
                            continue
                        x = download_and_decode(session, cand, f_info, args.cache)
                        if len(x) < SR * 0.4 or float(np.sqrt(np.mean(x ** 2))) < 1e-4:
                            continue
                        if is_bed:
                            y = make_bed_from_recording(x, target_db)
                            if y is None:
                                continue
                            real_written += 1
                            fname = f"bed_{real_written}.ogg"
                            out_ogg = os.path.join(dst_group_dir, fname)
                            write_ogg(y, out_ogg)
                            rel = f"LocalizedSounds/{cat}/{group}/{fname}"
                            with open(out_ogg + ".meta", "w") as mf:
                                mf.write(META.format(guid=stable_guid(rel), load=2))
                            seen_idents.add(cand["identifier"])
                            license_rows.append((rel, cand["license"], str(cand["creator"]), str(cand["title"]), f"https://archive.org/details/{cand['identifier']}"))
                        else:
                            slices = make_shots_from_recording(x, target_db, max_slices=min(2, max_clips - real_written))
                            if not slices:
                                continue
                            for y in slices:
                                if real_written >= max_clips:
                                    break
                                real_written += 1
                                fname = f"real_{real_written:02d}.ogg"
                                out_ogg = os.path.join(dst_group_dir, fname)
                                write_ogg(y, out_ogg)
                                rel = f"LocalizedSounds/{cat}/{group}/{fname}"
                                with open(out_ogg + ".meta", "w") as mf:
                                    mf.write(META.format(guid=stable_guid(rel), load=1))
                            seen_idents.add(cand["identifier"])
                            license_rows.append((f"LocalizedSounds/{cat}/{group}/", cand["license"], str(cand["creator"]), str(cand["title"]), f"https://archive.org/details/{cand['identifier']}"))
                    except Exception as ex:
                        print(f"  [skip] {cand['identifier']}: {ex}")

            if real_written > 0:
                with open(dst_group_dir + ".meta", "w") as mf:
                    mf.write(FOLDER_META.format(guid=stable_guid(f"LocalizedSounds/{cat}/{group}")))
                coverage[cat]["real_clips"] += real_written
                coverage[cat]["groups"][group] = f"{real_written} real"
                print(f"[cc0] {cat}/{group}: {real_written} real recording(s)")
            else:
                fb = copy_synth_fallback_group(args.synth, args.out, cat, group)
                coverage[cat]["synth_fallback_clips"] += fb
                coverage[cat]["groups"][group] = f"{fb} synth-fallback"
                print(f"[fallback] {cat}/{group}: {fb} synth clip(s)")

        with open(os.path.join(args.out, cat) + ".meta", "w") as mf:
            mf.write(FOLDER_META.format(guid=stable_guid(f"LocalizedSounds/{cat}")))

    lic_path = os.path.join(args.out, "LICENSES.md")
    with open(lic_path, "w") as f:
        f.write("# CC0 / Public Domain Field Recording Attributions (Internet Archive)\n\n")
        f.write("| Asset Path | License | Creator | Title | Source |\n")
        f.write("|---|---|---|---|---|\n")
        for rel, lic, creator, title, url in license_rows:
            clean_creator = creator.replace("|", "/")[:80]
            clean_title = title.replace("|", "/")[:100]
            f.write(f"| `{rel}` | {lic} | {clean_creator} | {clean_title} | {url} |\n")

    cov_path = os.path.join(args.out, "COVERAGE.json")
    with open(cov_path, "w") as f:
        json.dump(coverage, f, indent=2)

    tot_real = sum(v["real_clips"] for v in coverage.values())
    tot_fb = sum(v["synth_fallback_clips"] for v in coverage.values())
    real_cats = sum(1 for v in coverage.values() if v["real_clips"] > 0)
    print(f"\nDone! {real_cats}/{len(coverage)} categories got real field recordings ({tot_real} real clips, {tot_fb} synth fallback clips)")


if __name__ == "__main__":
    main()
