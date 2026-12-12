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
import pixels as PX  # noqa: E402

MAX_EXPR_REFS = 8
MAX_ACTION_REFS = 6
MAX_LOOK_REFS = 4
MAX_BG_REFS = 4
MAX_FX_REFS = 5
MAX_LOOK_VIEWS = 5
FACING_FAMILY = {"front": "front", "three_quarter_left": "three_quarter", "three_quarter_right": "three_quarter",
                 "side_left": "side", "side_right": "side", "back": "back", "three_quarter_back": "back"}


def frame_path(reel: str, cut_index: int) -> str:
    return os.path.join(C.FRAMES_DIR, reel, f"cut_{cut_index + 1:03d}.jpg")


def area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def load_all():
    analyses, cameras = {}, {}
    for p in sorted(glob.glob(os.path.join(C.CUTS_DIR, "*.json"))):
        d = C.read_json(p, None)
        if d and d.get("cuts"):
            for c in d["cuts"]:     # boxes/colours from non-Gemini models are unreliable: keep the text, drop boxes
                mu = c.get("model_used")
                if mu and not mu.startswith("gemini:"):
                    c["characters"] = []
                    if isinstance(c.get("background"), dict):
                        c["background"]["key_objects"] = []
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


# ------------------------------------------------------------------ backgrounds / sets
def build_backgrounds(analyses):
    """Group cuts by place_type: what objects, colours, lighting and layout each set has + clean reference frames."""
    places = defaultdict(lambda: {"cuts": [], "reels": set()})
    for reel, st in analyses.items():
        for c in st["cuts"]:
            bg = c.get("background")
            if bg and bg.get("place_type"):
                places[bg["place_type"]]["cuts"].append((reel, c, bg))
                places[bg["place_type"]]["reels"].add(reel)
    lib, sheet_items = {}, []
    for name, g in sorted(places.items(), key=lambda kv: -len(kv[1]["cuts"])):
        items = g["cuts"]
        objs = defaultdict(list)
        for _, c, bg in items:
            for o in bg["key_objects"]:
                objs[o["name"]].append(o)
        top_objs = []
        for oname, lst in sorted(objs.items(), key=lambda kv: -len(kv[1]))[:20]:
            boxes = [o["box"] for o in lst if o.get("box")]
            top_objs.append({
                "name": oname, "seen_in_cuts": len(lst),
                "color_hex": C.mode([o.get("color_hex") for o in lst]),
                "typical_center_xy": [round(C.median([(b[1] + b[3]) / 2000 for b in boxes]), 2),
                                      round(C.median([(b[0] + b[2]) / 2000 for b in boxes]), 2)] if boxes else None,
                "typical_size_wh": [round(C.median([(b[3] - b[1]) / 1000 for b in boxes]), 2),
                                    round(C.median([(b[2] - b[0]) / 1000 for b in boxes]), 2)] if boxes else None,
            })
        # cleanest reference frames = fewest / smallest characters in frame
        def clutter(t):
            return sum(area(ch["box"]) for ch in t[1]["characters"])
        refs = []
        for reel, c, _ in sorted(items, key=clutter)[: MAX_BG_REFS * 3]:
            src = frame_path(reel, c["cut_index"])
            out = os.path.join(C.BG_DIR, name, f"{reel}_{c['cut_index']}.jpg")
            if os.path.exists(out):
                refs.append(os.path.relpath(out, C.VAULT))
            elif os.path.exists(src):
                try:
                    with Image.open(src) as im:
                        im = im.convert("RGB")
                        im.thumbnail((360, 640))
                        C.ensure_dir(os.path.dirname(out))
                        im.save(out, "JPEG", quality=78)
                    refs.append(os.path.relpath(out, C.VAULT))
                except OSError:
                    continue
            if len(refs) >= MAX_BG_REFS:
                break
        sheet_items += [(os.path.join(C.VAULT, r), name) for r in refs[:1]]

        # object height relative to a full-body character standing on the same ground line = real-world scale cue
        ratios = defaultdict(list)
        for reel, c, bg in items:
            fulls = [ch for ch in c["characters"] if ch.get("visible") == "full_body" and (ch["box"][2] - ch["box"][0]) >= 250]
            if not fulls:
                continue
            ch = max(fulls, key=lambda x: area(x["box"]))
            hc = ch["box"][2] - ch["box"][0]
            for o in bg["key_objects"]:
                b = o.get("box")
                if b and abs(b[2] - ch["box"][2]) <= 80:
                    ratios[o["name"]].append((b[2] - b[0]) / hc)
        for o in top_objs:
            r = ratios.get(o["name"])
            o["height_vs_character"] = round(C.median(r), 2) if r and len(r) >= 2 else None
            o["scale_samples"] = len(r) if r else 0
        abs_refs = [os.path.join(C.VAULT, r) for r in refs]
        lib[name] = {
            "measured_palette": [{"hex": h, "share": sh} for h, sh in PX.palette(abs_refs, k=8)] if abs_refs else [],
            "cuts": len(items), "reels": sorted(g["reels"]),
            "key_objects": top_objs,
            "floor": C.mode([i[2]["floor"].lower() for i in items if i[2]["floor"]]),
            "walls": C.mode([i[2]["walls"].lower() for i in items if i[2]["walls"]]),
            "lighting": dist(Counter(i[2]["lighting"] for i in items), 3),
            "depth": dist(Counter(i[2]["depth"] for i in items if i[2]["depth"]), 3),
            "sky_or_ceiling": C.mode([i[2]["sky_or_ceiling"].lower() for i in items if i[2]["sky_or_ceiling"]]),
            "layout_examples": list(dict.fromkeys(i[2]["layout"] for i in items if i[2]["layout"]))[:5],
            "effects_seen": [e for e, _ in Counter(i[2]["effects"].lower() for i in items if i[2]["effects"]).most_common(4)],
            "reference_frames": refs,
        }
    sheet(sheet_items[:60], os.path.join(C.BG_DIR, "_sheet.jpg"), cell=150, cols=8) if sheet_items else None
    return lib


# ------------------------------------------------------------------ character looks
def pick_look_refs(lid: str, sightings: list):
    """Best reference crops for one look: caption-free, one per viewing angle first, then the biggest remaining."""
    scored = []
    for reel, c, ch in sorted(sightings, key=lambda t: -area(t[2]["box"]))[:70]:
        fp = frame_path(reel, c["cut_index"])
        if not os.path.exists(fp):
            continue
        cap = PX.caption_fraction(fp, ch["box"])
        size = area(ch["box"]) * (1.6 if ch.get("visible") == "full_body" else 1.0)
        scored.append((size * (1.0 - min(cap * 60, 0.9)), cap, reel, c, ch))
    scored.sort(key=lambda t: -t[0])
    chosen, fams, used = [], set(), set()
    for _ in range(2):  # pass 1: one per viewing angle; pass 2: fill with other reels
        for sc, cap, reel, c, ch in scored:
            fam = FACING_FAMILY.get(ch.get("facing"), "other")
            key = (reel, c["cut_index"])
            if key in used or len(chosen) >= MAX_LOOK_VIEWS:
                continue
            if _ == 0 and fam in fams:
                continue
            if _ == 1 and reel in {x[0] for x in chosen} and len({x[0] for x in scored}) > len({x[0] for x in chosen}):
                continue
            chosen.append((reel, c, ch, fam, cap)); fams.add(fam); used.add(key)
    refs, views, keep = [], [], set()
    for reel, c, ch, fam, cap in chosen:
        out = os.path.join(C.CHAR_DIR, lid, f"{fam}__{reel}_{c['cut_index']}.jpg")
        if os.path.exists(out) or C.crop_box(frame_path(reel, c["cut_index"]), ch["box"], out, pad=0.05, max_side=360):
            refs.append(os.path.relpath(out, C.VAULT).replace("\\", "/"))
            views.append({"view": fam, "visible": ch.get("visible"), "caption_fraction": round(cap, 3)})
            keep.add(os.path.basename(out))
    d = os.path.join(C.CHAR_DIR, lid)
    if os.path.isdir(d):  # these folders are generated output: drop crops from older runs that are no longer chosen
        for f in os.listdir(d):
            if f.endswith(".jpg") and f not in keep:
                os.remove(os.path.join(d, f))
    pix = []
    for sc, cap, reel, c, ch in scored[:40]:
        if cap < 0.03 and ch.get("visible") in ("full_body", "upper_body") and len(pix) < 8:
            pix.append(PX.region_pixels(frame_path(reel, c["cut_index"]), ch["box"]))
    return refs, views, PX.cluster_palette(pix, 6)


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
        refs, views, pal = pick_look_refs(lid, g["sight"])
        looks.append({
            "id": lid, "key": key, "sightings": len(g["sight"]), "reels": sorted(g["reels"]),
            "rig_type": spec.get("body_type"),
            "appearance": spec,
            "appearance_note": "hex values inside 'appearance' are model guesses; 'measured_palette' is read from real pixels (y_mean 0=top of body, 1=bottom).",
            "measured_palette": pal,
            "common_expressions": dist(Counter(s[2].get("expression") for s in g["sight"]), 4),
            "common_actions": dist(Counter(s[2].get("action") for s in g["sight"]), 4),
            "reference_crops": refs,
            "reference_views": views,
        })

    by_hair = defaultdict(list)
    for l in looks:
        a = l["appearance"]
        by_hair[(a.get("hair_style"), a.get("hair_color_name"))].append(l["id"])
    same = [ids_ for ids_ in by_hair.values() if len(ids_) > 1]
    ov = [(os.path.join(C.VAULT, l["reference_crops"][0]), l["id"]) for l in looks[:60] if l["reference_crops"]]
    sheet(ov, os.path.join(C.CHAR_DIR, "_overview.jpg"), cell=150, cols=10)
    return {"looks": looks, "possibly_same_character_in_different_outfits": same,
            "note": "A look is one outfit+hair combination. Merging looks into characters needs a review of the crops."}


# ------------------------------------------------------------------ effects
def build_effects(analyses):
    fx = defaultdict(list)
    for reel, st in analyses.items():
        for c in st["cuts"]:
            for ef in c.get("effects", []):
                fx[ef["type"]].append((reel, c, ef))
    lib, items = {}, []
    for name, lst in sorted(fx.items(), key=lambda kv: -len(kv[1])):
        refs = []
        for reel, c, ef in lst:
            if len(refs) >= MAX_FX_REFS:
                break
            out = os.path.join(C.FX_DIR, name, f"{reel}_{c['cut_index']}.jpg")
            src = frame_path(reel, c["cut_index"])
            ok = os.path.exists(out)
            if not ok and ef.get("box"):
                ok = C.crop_box(src, ef["box"], out, pad=0.15, max_side=300)
            if not ok and os.path.exists(src):
                try:
                    with Image.open(src) as im:
                        im = im.convert("RGB"); im.thumbnail((300, 540))
                        C.ensure_dir(os.path.dirname(out)); im.save(out, "JPEG", quality=78); ok = True
                except OSError:
                    ok = False
            if ok:
                refs.append(os.path.relpath(out, C.VAULT).replace("\\", "/")); items.append((out, name))
        lib[name] = {
            "count": len(lst), "reels": len({r for r, _, _ in lst}),
            "median_cut_duration_s": C.median([c["dur"] for _, c, _ in lst]),
            "usual_shot_size": dist(Counter(c.get("shot_size") for _, c, _ in lst), 3),
            "usual_action": dist(Counter(ch.get("action") for _, c, _ in lst for ch in c["characters"]), 3),
            "notes": [n for n, _ in Counter(e["note"].lower() for _, _, e in lst if e.get("note")).most_common(6)],
            "reference_crops": refs,
        }
    sheet(items[:60], os.path.join(C.FX_DIR, "_sheet.jpg"), cell=130, cols=10) if items else None
    return lib


# ------------------------------------------------------------------ shot sequences (the editing grammar)
def build_sequences(analyses, cameras):
    reels, firsts, lasts, n_cuts, empty, chars_per_cut, places_per_reel = {}, [], [], [], [], [], []
    by_pos = defaultdict(list)
    for reel, st in analyses.items():
        cuts = st["cuts"]
        if not cuts:
            continue
        seq = []
        for c in cuts:
            main = max(c["characters"], key=lambda ch: area(ch["box"])) if c["characters"] else None
            cm = cameras.get(reel, {}).get(c["cut_index"], {})
            seq.append({"i": c["cut_index"], "t0": c["t0"], "dur": c["dur"], "shot": c.get("shot_size"),
                        "angle": c.get("camera_angle"), "n_chars": len(c["characters"]),
                        "main": main["label"] if main else None, "action": main.get("action") if main else None,
                        "expression": main.get("expression") if main else None,
                        "place": (c.get("background") or {}).get("place_type"),
                        "fx": [e["type"] for e in c.get("effects", [])],
                        "camera": cm.get("camera"), "transition_in": cm.get("transition_in")})
        reels[reel] = {"complete": bool(st.get("complete")), "n_cuts": len(seq), "seq": seq}
        if st.get("complete"):
            firsts.append(seq[0]["shot"]); lasts.append(seq[-1]["shot"]); n_cuts.append(len(seq))
            places_per_reel.append(len({x["place"] for x in seq if x["place"]}))
        for k, x in enumerate(seq):
            by_pos[min(9, int(10 * k / len(seq)))].append(x["dur"])
            chars_per_cut.append(x["n_chars"])
            empty.append(1 if x["n_chars"] == 0 else 0)
    stats = {
        "reels_counted": len(n_cuts),
        "cuts_per_reel_median": C.median(n_cuts),
        "first_cut_shot": dist(Counter(firsts), 4), "last_cut_shot": dist(Counter(lasts), 4),
        "median_cut_s_by_position_decile": {str(k): round(C.median(v), 2) for k, v in sorted(by_pos.items())},
        "characters_per_cut": dist(Counter(min(c, 4) for c in chars_per_cut), 5),
        "share_cuts_without_characters": round(sum(empty) / max(1, len(empty)), 3),
        "distinct_places_per_reel_median": C.median(places_per_reel),
    }
    return {"stats": stats, "reels": reels}


# ------------------------------------------------------------------ movement speeds from motion timelines
def build_movement():
    allm = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(C.MOTION_TL_DIR, "*.json"))):
        d = C.read_json(p, None)
        if not d:
            continue
        for c in d.get("cuts", []):
            for ch in c.get("characters", []):
                allm[ch.get("movement")].append((d["reel_id"], c, ch))
    lib = {}
    for name, lst in sorted(allm.items(), key=lambda kv: -len(kv[1])):
        speeds, dh = [], []
        for _, c, ch in lst:
            s_, e_ = ch.get("start"), ch.get("end")
            if s_ and e_ and c["dur"] > 0:
                dx = e_["x"] - s_["x"]
                dy = (e_["y"] - s_["y"]) * (960 / 540)   # express vertical travel in screen WIDTHS too
                speeds.append(((dx * dx + dy * dy) ** 0.5) / c["dur"])
                if s_.get("height") is not None and e_.get("height") is not None:
                    dh.append(e_["height"] - s_["height"])
        lib[name] = {
            "count": len(lst),
            "speed_screen_widths_per_s_median": round(C.median(speeds), 3) if speeds else None,
            "speed_words": dist(Counter(ch.get("speed") for _, _, ch in lst), 4),
            "direction": dist(Counter(ch.get("direction") for _, _, ch in lst), 4),
            "height_change_median": round(C.median(dh), 3) if dh else None,
            "mouth_moving_share": round(sum(1 for _, _, ch in lst if ch.get("mouth_moving")) / max(1, sum(1 for _, _, ch in lst if ch.get("mouth_moving") is not None)), 2),
            "camera_follows_share": round(sum(1 for _, c, _ in lst if c.get("camera_follows_subject")) / len(lst), 2),
            "pose_start_examples": [x for x, _ in Counter(ch["pose_start"].lower() for _, _, ch in lst if ch.get("pose_start")).most_common(5)],
            "pose_end_examples": [x for x, _ in Counter(ch["pose_end"].lower() for _, _, ch in lst if ch.get("pose_end")).most_common(5)],
            "special_notes": [x for x, _ in Counter(ch["note"].lower() for _, _, ch in lst if ch.get("note")).most_common(6)],
        }
    return lib


# ------------------------------------------------------------------ gaps + spec
def build_gaps(analyses, cameras, expr, motion, looks, bgs, fx, movement):
    ids = C.reel_ids()
    todo_reels = [r for r in ids if not (analyses.get(r) or {}).get("complete")]
    no_dense = [r for r in ids if r not in cameras]
    gaps = []
    if todo_reels:
        gaps.append({"what": "reels not yet vision-analysed", "count": len(todo_reels), "fix": "keep running the workflow (stage cuts)"})
    if no_dense:
        gaps.append({"what": "reels without dense frames: camera motion can't be measured", "count": len(no_dense),
                     "fix": "run the workflow once with with_video=true (re-downloads reels, measures at 12 fps)"})
    thin_expr = {k: v["count"] for k, v in expr.items() if v["count"] < 5}
    if thin_expr:
        gaps.append({"what": "expressions with fewer than 5 samples", "detail": thin_expr, "fix": "more reels analysed, or send reels that use these faces"})
    thin_act = {k: v["count"] for k, v in motion.items() if v["count"] < 5}
    if thin_act:
        gaps.append({"what": "actions with fewer than 5 samples", "detail": thin_act, "fix": "more reels analysed"})
    once = [l["id"] for l in looks.get("looks", []) if l["sightings"] == 1]
    if once:
        gaps.append({"what": "outfit looks seen only once", "count": len(once), "ids": once[:30]})
    no_front = [l["id"] for l in looks.get("looks", []) if "front" not in {v["view"] for v in l.get("reference_views", [])}]
    if no_front:
        gaps.append({"what": "looks with no front-facing reference", "count": len(no_front), "ids": no_front[:30]})
    few_bg = [k for k, v in bgs.items() if len(v["reference_frames"]) < 2]
    if few_bg:
        gaps.append({"what": "places with fewer than 2 clean reference frames", "count": len(few_bg), "ids": few_bg[:30]})
    if not movement:
        gaps.append({"what": "no motion timelines yet (walk/run speeds, entrances)", "fix": "run stage motion after some reels have a complete cut analysis"})
    gaps.append({"what": "voice, captions, music, sound effects", "note": "intentionally not captured yet"})
    return gaps


def build_spec(coverage, camera, seqs, looks, expr, motion, bgs, fx, movement, gaps):
    ms = camera["shot_types"].get("ms", {})
    return {
        "purpose": "Index + summary a video-making skill reads first. Details live in the linked library files.",
        "frame": {"aspect": "9:16", "fps_target": 30},
        "style_signature": {
            "median_cut_s": camera["pacing"]["median_cut_s"],
            "hook_first_3s_shot_sizes": camera["pacing"]["hook_first_3s_shot_sizes"],
            "default_shot": {"type": "ms", "subject_height_ratio": ms.get("subject_height_ratio_median"),
                             "subject_center_x": ms.get("subject_center_x_median"), "feet_y": ms.get("subject_feet_y_median")},
            "camera_motion_labels": camera["measured_camera_motion"]["labels"],
            "editing": seqs["stats"],
        },
        "cast": {"looks": len(looks.get("looks", [])), "file": "libraries/character_looks.json", "overview_image": "characters/_overview.jpg"},
        "expressions": {k: v["count"] for k, v in expr.items()}, "expressions_file": "libraries/expression_library.json",
        "actions": {k: v["count"] for k, v in motion.items()}, "actions_file": "libraries/motion_library.json",
        "movement_types_measured": list(movement), "sets": {"places": len(bgs), "file": "libraries/backgrounds.json"},
        "effects": {k: v["count"] for k, v in fx.items()}, "effects_file": "libraries/effects_library.json",
        "shot_sequences_file": "libraries/shot_sequences.json",
        "coverage": coverage, "open_gaps": gaps,
    }


def main():
    C.ensure_dir(C.LIB_DIR)
    analyses, cameras = load_all()
    print(f"[Libraries] vision-analysed reels: {len(analyses)} | camera-measured reels: {len(cameras)}", flush=True)

    camera = build_camera(analyses, cameras)
    C.write_json(os.path.join(C.LIB_DIR, "camera_playbook.json"), camera)
    expr = motion = bgs = fx = {}
    looks = {"looks": []}
    seqs = {"stats": {}, "reels": {}}
    if analyses:
        expr, motion = build_expressions_and_motion(analyses, cameras)
        C.write_json(os.path.join(C.LIB_DIR, "expression_library.json"), expr)
        bgs = build_backgrounds(analyses)
        if bgs:
            C.write_json(os.path.join(C.LIB_DIR, "backgrounds.json"), bgs)
        looks = build_looks(analyses)
        C.write_json(os.path.join(C.LIB_DIR, "character_looks.json"), looks)
        fx = build_effects(analyses)
        if fx:
            C.write_json(os.path.join(C.LIB_DIR, "effects_library.json"), fx)
        seqs = build_sequences(analyses, cameras)
        C.write_json(os.path.join(C.LIB_DIR, "shot_sequences.json"), seqs)
    movement = build_movement()
    if movement:
        C.write_json(os.path.join(C.LIB_DIR, "movement_library.json"), movement)
    C.write_json(os.path.join(C.LIB_DIR, "motion_library.json"), motion)
    print(f"[Libraries] {len(expr)} expressions | {len(motion)} actions | {len(looks['looks'])} outfit looks | "
          f"{len(bgs)} places | {len(fx)} effect types | {len(movement)} movement types", flush=True)

    ids = C.reel_ids()
    coverage = {
        "reels_in_vault": len(ids),
        "reels_with_real_vision_blueprint": sum(1 for r in ids if C.blueprint_is_vision(r)),
        "reels_with_fabricated_fallback_blueprint": sum(1 for r in ids if not C.blueprint_is_vision(r)),
        "reels_cut_analysed_complete": sum(1 for a in analyses.values() if a.get("complete")),
        "reels_cut_analysed_partial": sum(1 for a in analyses.values() if not a.get("complete")),
        "reels_camera_measured": len(cameras),
        "reels_with_motion_timelines": len(glob.glob(os.path.join(C.MOTION_TL_DIR, "*.json"))),
        "cuts_analysed": sum(len(a["cuts"]) for a in analyses.values()),
        "warning": "Blueprints marked fabricated were written by the offline fallback and must not be trusted for places/objects.",
    }
    C.write_json(os.path.join(C.LIB_DIR, "coverage.json"), coverage)
    gaps = build_gaps(analyses, cameras, expr, motion, looks, bgs, fx, movement)
    C.write_json(os.path.join(C.LIB_DIR, "gaps.json"), gaps)
    C.write_json(os.path.join(C.LIB_DIR, "creation_spec.json"), build_spec(coverage, camera, seqs, looks, expr, motion, bgs, fx, movement, gaps))


if __name__ == "__main__":
    main()
