#!/usr/bin/env python3
"""
Switch the active Unity localized sound library between cached packs
(e.g. 'cc0' real field recordings and 'synth' procedural synthesis) so only
one pack lives in Assets/Resources/LocalizedSounds/ at build time.

Usage:
  python3 Tools/LocalizedSound/sound_pack_manager.py status
  python3 Tools/LocalizedSound/sound_pack_manager.py use cc0
  python3 Tools/LocalizedSound/sound_pack_manager.py use synth
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from synth_soundscape import FOLDER_META, META, stable_guid  # noqa: E402

DEFAULT_PROJECT = os.path.normpath(os.path.join(HERE, "..", "..", "projects", "GaussianExample-URP"))
PACKS_DIR = os.path.join(HERE, "packs")
ACTIVE_FILE = os.path.join(HERE, "active_pack.txt")
ACTIVE_LICENSES = os.path.join(HERE, "ACTIVE_PACK_LICENSES.md")
RESOURCES_META_GUID = stable_guid("LocalizedSoundsRoot")


def stats_for_dir(root):
    if not os.path.isdir(root):
        return 0, 0, 0, 0, 0
    total_bytes = 0
    ogg_count = 0
    beds = 0
    shots = 0
    cats = set()
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            total_bytes += os.path.getsize(fp)
            if fn.endswith(".ogg"):
                ogg_count += 1
                rel = os.path.relpath(fp, root).replace("\\", "/")
                parts = rel.split("/")
                if parts:
                    cats.add(parts[0])
                if len(parts) > 1 and parts[1].startswith("bed"):
                    beds += 1
                else:
                    shots += 1
    return total_bytes, len(cats), ogg_count, beds, shots


def ensure_metas(resources_dir):
    root_meta = resources_dir + ".meta"
    if not os.path.exists(root_meta):
        with open(root_meta, "w") as f:
            f.write(FOLDER_META.format(guid=RESOURCES_META_GUID))

    for cat in sorted(os.listdir(resources_dir)):
        cat_path = os.path.join(resources_dir, cat)
        if not os.path.isdir(cat_path):
            continue
        cat_meta = cat_path + ".meta"
        if not os.path.exists(cat_meta):
            with open(cat_meta, "w") as f:
                f.write(FOLDER_META.format(guid=stable_guid(f"LocalizedSounds/{cat}")))
        for group in sorted(os.listdir(cat_path)):
            group_path = os.path.join(cat_path, group)
            if not os.path.isdir(group_path):
                continue
            group_meta = group_path + ".meta"
            if not os.path.exists(group_meta):
                with open(group_meta, "w") as f:
                    f.write(FOLDER_META.format(guid=stable_guid(f"LocalizedSounds/{cat}/{group}")))
            is_bed = group.startswith("bed")
            for fn in sorted(os.listdir(group_path)):
                if not fn.endswith(".ogg"):
                    continue
                ogg_path = os.path.join(group_path, fn)
                ogg_meta = ogg_path + ".meta"
                if not os.path.exists(ogg_meta):
                    rel = f"LocalizedSounds/{cat}/{group}/{fn}"
                    with open(ogg_meta, "w") as f:
                        f.write(META.format(guid=stable_guid(rel), load=2 if is_bed else 1))


def cmd_status(project_dir):
    res_dir = os.path.join(project_dir, "Assets", "Resources", "LocalizedSounds")
    active_name = open(ACTIVE_FILE).read().strip() if os.path.exists(ACTIVE_FILE) else "unknown"
    b, cats, oggs, beds, shots = stats_for_dir(res_dir)
    print(f"Active pack: {active_name}")
    print(f"  Path: {res_dir}")
    print(f"  Size: {b / (1024 * 1024):.1f} MB | {cats} categories | {oggs} .ogg clips ({beds} beds, {shots} shots)")
    if os.path.isdir(PACKS_DIR):
        print("Cached packs:")
        for p in sorted(os.listdir(PACKS_DIR)):
            pd = os.path.join(PACKS_DIR, p)
            if not os.path.isdir(pd):
                continue
            pb, pc, po, pbed, pshot = stats_for_dir(pd)
            print(f"  - {p}: {pb / (1024 * 1024):.1f} MB | {pc} categories | {po} .ogg ({pbed} beds, {pshot} shots)")


def cmd_use(project_dir, pack_name):
    src = os.path.join(PACKS_DIR, pack_name)
    if not os.path.isdir(src):
        sys.exit(f"Pack '{pack_name}' not found at {src}")

    res_dir = os.path.join(project_dir, "Assets", "Resources", "LocalizedSounds")
    if os.path.exists(res_dir):
        shutil.rmtree(res_dir)
    os.makedirs(res_dir, exist_ok=True)

    for entry in sorted(os.listdir(src)):
        src_entry = os.path.join(src, entry)
        if entry in ("LICENSES.md", "COVERAGE.json"):
            continue
        dst_entry = os.path.join(res_dir, entry)
        if os.path.isdir(src_entry):
            shutil.copytree(src_entry, dst_entry)
        elif os.path.isfile(src_entry):
            shutil.copy2(src_entry, dst_entry)

    ensure_metas(res_dir)

    lic_src = os.path.join(src, "LICENSES.md")
    if os.path.exists(lic_src):
        shutil.copy2(lic_src, ACTIVE_LICENSES)
    elif os.path.exists(ACTIVE_LICENSES):
        os.unlink(ACTIVE_LICENSES)

    with open(ACTIVE_FILE, "w") as f:
        f.write(pack_name + "\n")

    print(f"Activated pack '{pack_name}' -> {res_dir}")
    cmd_status(project_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p_use = sub.add_parser("use")
    p_use.add_argument("pack", choices=["cc0", "synth"])
    args = ap.parse_args()

    if args.cmd == "status":
        cmd_status(args.project)
    elif args.cmd == "use":
        cmd_use(args.project, args.pack)


if __name__ == "__main__":
    main()
