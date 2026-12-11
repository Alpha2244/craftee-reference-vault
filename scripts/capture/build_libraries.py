"""Aggregate the raw captures into the libraries a skill can read.

Reads  vault/cuts_analysis/*.json (Gemini vision, per cut)  and  vault/camera/*.json (OpenCV, measured)
Writes vault/libraries/{camera_playbook,expression_library,motion_library,character_looks,coverage}.json
       vault/characters|expressions|motion_refs/<name>/*.jpg   small cropped reference pictures
       vault/characters/_overview.jpg, vault/expressions/_sheet.jpg   one-image overviews for quick review

Works with whatever exists: with no Gemini data it still writes the camera part from OpenCV measurements.
Character look ids are stable across runs (existing ids are kept; new looks get new ids).
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter, defaultdict

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MAX_EXPR_REFS = 8
MAX_ACTION_REFS = 6
MAX_LOOK_REFS = 4


def frame_path(reel: str, cut_index: int) -> str:
    return os.path.join(C.FRAMES_DIR, reel, f"cut_{cut_index + 1:03d}.jpg")


def area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def load_all():
    analyses, cameras = {}, {}
    for p in sorted(glob.glob(os.path.join(C.CUTS_DIR, "*.json"))):
        d = C.read_json(p, None)
        if d and d.get("cuts"):
            analyses[d["reel_id"]] = d
    for p in sorted(glob.glob(os.path.join(C.CAMERA_DIR, "*.json"))):
        d = C.read_json(p, None)
        if d:
            cameras[d["reel_id"]] = {c["cut_index"]: c for c in d["cuts"]}
    return analyses, cameras


def dist(counter: Counter, top: int = 6) -> dict:
    total = sum(counter.values()) or 1
    return {k: round(v / total, 3) for k, v in counter.most_common(top)}


# ------------------------------------------------------------------ camera
def build_camera(analyses, cameras):
    by_size = defaultdict(list)
    nxt = defaultdict(Counter)
    hook = []
    all_durs = []
    cam_labels = Counter()
    cam_by_shot = defaultdict(Counter)
    for reel, st in analyses.items():
        cuts = st["cuts"]
        for i, c in enumerate(cuts):
            by_size[c.get("shot_size")].append(c)
            all_durs.append(c["dur"])
            if i + 1 < len(cuts):
                nxt[c.get("shot_size")][cuts[i + 1].get("shot_size")] += 1
            if c["t0"] < 3.0:
                hook.append(c)
            cm = cameras.get(reel, {}).get(c["cut_index"])
            if cm and cm["camera"] != "unmeasured":
                cam_by_shot[c.get("shot_size")][cm["camera"]] += 1
    shots = {}
    for size, items in by_size.items():
        if not size:
            continue
        mains = [x["main_subject"] for x in items if x.get("main_subject")]
        shots[size] = {
            "count": len(items),
            "median_duration_s": round(C.median([x["dur"] for x in items]) or 0, 2),
            "subject_height_ratio_median": C.median([m["height_ratio"] for m in mains]),
            "subject_center_x_median": C.median([m["center_x"] for m in mains]),
            "subject_center_y_median": C.median([m["center_y"] for m in mains]),
            "subject_feet_y_median": C.median([m["bottom_y"] for m in mains]),
            "camera_angle": dist(Counter(x.get("camera_angle") for x in items)),
            "camera_motion": dist(cam_by_shot[size]),
            "usually_followed_by": dist(nxt[size], 4),
        }
    for reel, cm in cameras.items():
        for c in cm.values():
            cam_labels[c["camera"]] += 1
    measured = [c for cm in cameras.values() for c in cm.values() if c["camera"] != "unmeasured"]
    return {
        "note": "subject_height_ratio = main character's visible box height / frame height. Use it to place the 3D camera.",
        "shot_types": dict(sorted(shots.items(), key=lambda kv: -kv[1]["count"])),
        "pacing": {
            "median_cut_s": C.median(all_durs),
            "hook_first_3s_shot_sizes": dist(Counter(h.get("shot_size") for h in hook)),
            "hook_median_cut_s": C.median([h["dur"] for h in hook]),
        },
        "measured_camera_motion": {
            "labels": dist(cam_labels, 12),
            "median_subject_motion": C.median([c.get("subject_motion") for c in measured]),
            "median_scene_flow_per_s": C.median([c.get("scene_flow_per_s") for c in measured]),
            "reels_measured": len(cameras),
            "caveat": "frames_4fps measurements are approximate for slow drift; video_12fps ones are better.",
        },
    }


# ------------------------------------------------------------------ expressions + motion
def sheet(images: list[tuple[str, str]], out_path: str, cell: int = 120, cols: int = 10):
    """images: [(path, label)] -> one contact sheet."""
    images = [(p, l) for p, l in images if os.path.exists(p)]
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    sh = Image.new("RGB", (cols * cell, rows * (cell + 14)), (18, 18, 22))
    d = ImageDraw.Draw(sh)
    for i, (p, label) in enumerate(images):
        r, c = divmod(i, cols)
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((cell, cell))
                sh.paste(im, (c * cell, r * (cell + 14) + 14))
        except OSError:
            continue
        d.text((c * cell + 2, r * (cell + 14) + 1), label[:18], fill=(255, 255, 0))
    sh.save(out_path, "JPEG", quality=82)


def build_expressions_and_motion(analyses, cameras):
    expr = defaultdict(list)
    act = defaultdict(list)
    for reel, st in analyses.items():
        for c in st["cuts"]:
            for ch in c["characters"]:
                if ch.get("face_box") and ch.get("expression") not in (None, "other"):
                    expr[ch["expression"]].append((reel, c, ch))
                if ch.get("action") not in (None, "other"):
                    act[ch["action"]].append((reel, c, ch))

    expr_lib, sheet_items = {}, []
    for name, items in sorted(expr.items(), key=lambda kv: -len(kv[1])):
        items_sorted = sorted(items, key=lambda t: -area(t[2]["face_box"]))
        refs, seen = [], set()
        for reel, c, ch in items_sorted:                       # one per reel first = variety
            if reel in seen and len(refs) < MAX_EXPR_REFS and len(seen) < len({i[0] for i in items}):
                continue
            seen.add(reel)
            out = os.path.join(C.EXPR_DIR, name, f"{reel}_{c['cut_index']}.jpg")
            if os.path.exists(out) or C.crop_box(frame_path(reel, c["cut_index"]), ch["face_box"], out, pad=0.25, max_side=160):
                refs.append(os.path.relpath(out, C.VAULT))
                sheet_items.append((out, name))
            if len(refs) >= MAX_EXPR_REFS:
                break
        expr_lib[name] = {
            "count": len(items),
            "mouth": dist(Counter(i[2].get("mouth") for i in items), 4),
            "eyes": dist(Counter(i[2].get("eyes") for i in items), 4),
            "brows": dist(Counter(i[2].get("brows") for i in items), 3),
            "typical_combo": Counter((i[2].get("mouth"), i[2].get("eyes"), i[2].get("brows")) for i in items).most_common(1)[0][0],
            "reference_crops": refs,
        }
    sheet(sheet_items[:200], os.path.join(C.EXPR_DIR, "_sheet.jpg"), cell=110, cols=12) if sheet_items else None

    motion_lib = {}
    for name, items in sorted(act.items(), key=lambda kv: -len(kv[1])):
        full = [i for i in items if i[2].get("visible") in ("full_body", "upper_body")] or items
        refs = []
        for reel, c, ch in sorted(full, key=lambda t: -area(t[2]["box"]))[:MAX_ACTION_REFS * 3]:
            out = os.path.join(C.MOTION_DIR, name, f"{reel}_{c['cut_index']}.jpg")
            if os.path.exists(out) or C.crop_box(frame_path(reel, c["cut_index"]), ch["box"], out, pad=0.06, max_side=300):
                refs.append(os.path.relpath(out, C.VAULT))
            if len(refs) >= MAX_ACTION_REFS:
                break
        poses = Counter(i[2]["pose"].lower() for i in items if i[2].get("pose"))
        cam_motion = Counter()
        subj = []
        for reel, c, _ in items:
            cm = cameras.get(reel, {}).get(c["cut_index"])
            if cm and cm["camera"] != "unmeasured":
                cam_motion[cm["camera"]] += 1
                subj.append(cm.get("subject_motion"))
        motion_lib[name] = {
            "count": len(items),
            "median_shot_duration_s": C.median([i[1]["dur"] for i in items]),
            "facing": dist(Counter(i[2].get("facing") for i in items), 4),
            "usually_filmed_as": dist(Counter(i[1].get("shot_size") for i in items), 3),
            "camera_motion_during": dist(cam_motion, 3),
            "measured_subject_motion_median": C.median(subj),
            "pose_examples": [p for p, _ in poses.most_common(8)],
            "holding_examples": [h for h, _ in Counter(i[2]["holding"].lower() for i in items if i[2].get("holding")).most_common(5)],
            "reference_crops": refs,
        }
    return expr_lib, motion_lib


# ------------------------------------------------------------------ character looks
def look_key(a: dict):
    if not a or not a.get("top_color_name"):
        return None
    return "|".join(str(a.get(k) or "?") for k in ("hair_style", "hair_color_name", "top_color_name", "top_pattern", "bottom_color_name"))


def build_looks(analyses):
    path = os.path.join(C.LIB_DIR, "character_looks.json")
    existing = C.read_json(path, {}) or {}
    ids = {l["key"]: l["id"] for l in existing.get("looks", [])}
    nxt = max([int(i.split("_")[1]) for i in ids.values()] + [0]) + 1

    groups = defaultdict(lambda: {"app": [], "sight": [], "reels": set()})
    for reel, st in analyses.items():
        roster = st.get("roster", {})
        for c in st["cuts"]:
            for ch in c["characters"]:
                key = look_key(roster.get(ch["label"], {}).get("appearance"))
                if not key:
                    continue
                g = groups[key]
                g["app"].append(roster[ch["label"]]["appearance"])
                g["sight"].append((reel, c, ch))
                g["reels"].add(reel)
        # a label that never got a face/box still counts as an appearance
    looks = []
    for key, g in sorted(groups.items(), key=lambda kv: -len(kv[1]["sight"])):
        if key not in ids:
            ids[key] = f"look_{nxt:03d}"
            nxt += 1
        lid = ids[key]
        apps = g["app"]
        spec = {f: C.mode([a.get(f) for a in apps]) for f in
                ("hair_style", "hair_color_name", "top_desc", "top_color_name", "top_pattern", "bottom_desc",
                 "bottom_color_name", "shoes", "face_style", "body_type", "notable")}
        for f in ("hair_hex", "skin_hex", "top_hex", "bottom_hex"):
            spec[f] = C.mode([a.get(f) for a in apps])
        spec["accessories"] = [x for x, _ in Counter(x for a in apps for x in (a.get("accessories") or [])).most_common(6)]

        cands = sorted(g["sight"], key=lambda t: -(area(t[2]["box"]) * (1.6 if t[2].get("visible") == "full_body" else 1.0)))
        refs, used = [], set()
        for reel, c, ch in cands:
            if reel in used and len(used) < len(g["reels"]):
                continue
            out = os.path.join(C.CHAR_DIR, lid, f"{reel}_{c['cut_index']}.jpg")
            if os.path.exists(out) or C.crop_box(frame_path(reel, c["cut_index"]), ch["box"], out, pad=0.05, max_side=360):
                refs.append(os.path.relpath(out, C.VAULT))
                used.add(reel)
            if len(refs) >= MAX_LOOK_REFS:
                break
        looks.append({
            "id": lid, "key": key, "sightings": len(g["sight"]), "reels": sorted(g["reels"]),
            "appearance": spec,
            "common_expressions": dist(Counter(s[2].get("expression") for s in g["sight"]), 4),
            "common_actions": dist(Counter(s[2].get("action") for s in g["sight"]), 4),
            "reference_crops": refs,
        })

    # same hair + same hair colour but different clothes = probably one character in several outfits (review by eye)
    by_hair = defaultdict(list)
    for l in looks:
        a = l["appearance"]
        by_hair[(a.get("hair_style"), a.get("hair_color_name"))].append(l["id"])
    same = [ids_ for ids_ in by_hair.values() if len(ids_) > 1]

    ov = [(os.path.join(C.VAULT, l["reference_crops"][0]), l["id"]) for l in looks[:60] if l["reference_crops"]]
    sheet(ov, os.path.join(C.CHAR_DIR, "_overview.jpg"), cell=150, cols=10)
    return {"looks": looks, "possibly_same_character_in_different_outfits": same,
            "note": "A look is one outfit+hair combination. Merging looks into characters needs a human/Claude review of the crops."}


def main():
    C.ensure_dir(C.LIB_DIR)
    analyses, cameras = load_all()
    print(f"[Libraries] vision-analysed reels: {len(analyses)} | camera-measured reels: {len(cameras)}", flush=True)

    C.write_json(os.path.join(C.LIB_DIR, "camera_playbook.json"), build_camera(analyses, cameras))
    if analyses:
        expr, motion = build_expressions_and_motion(analyses, cameras)
        C.write_json(os.path.join(C.LIB_DIR, "expression_library.json"), expr)
        C.write_json(os.path.join(C.LIB_DIR, "motion_library.json"), motion)
        looks = build_looks(analyses)
        C.write_json(os.path.join(C.LIB_DIR, "character_looks.json"), looks)
        print(f"[Libraries] {len(expr)} expressions | {len(motion)} actions | {len(looks['looks'])} outfit looks", flush=True)

    ids = C.reel_ids()
    C.write_json(os.path.join(C.LIB_DIR, "coverage.json"), {
        "reels_in_vault": len(ids),
        "reels_with_real_vision_blueprint": sum(1 for r in ids if C.blueprint_is_vision(r)),
        "reels_with_fabricated_fallback_blueprint": sum(1 for r in ids if not C.blueprint_is_vision(r)),
        "reels_cut_analysed_complete": sum(1 for a in analyses.values() if a.get("complete")),
        "reels_cut_analysed_partial": sum(1 for a in analyses.values() if not a.get("complete")),
        "reels_camera_measured": len(cameras),
        "warning": "Blueprints marked fabricated were written by the offline fallback and must not be trusted for places/objects.",
    })


if __name__ == "__main__":
    main()
