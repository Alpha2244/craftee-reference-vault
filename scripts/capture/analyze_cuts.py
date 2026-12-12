"""Per-cut vision analysis: framing, faces, poses, actions and outfits, with boxes so we can crop references.

For every cut frame (vault/frames/<reel>/cut_NNN.jpg) Gemini returns:
  shot_size, camera_angle, and for each visible character: box, face_box, facing, expression/mouth/eyes/brows,
  action + pose text, what they hold, and (once per outfit) a full appearance spec.

Design rules that fix problems in the old analyzer:
  * No invented fallback. If the API fails, the reel stays unanalysed and is retried next run.
  * Resumable. Progress is saved after every batch; a killed or rate-limited run loses nothing.
  * Closed vocabularies. Unknown values are kept as "other" + raw text so nothing is silently lost.

Env: GEMINI_API_KEY (required), MAX_REELS_PER_RUN (6), CUTS_PER_CALL (4), CALL_COOLDOWN_SEC (12),
     REELS (comma list to force specific reels), REDO_FALLBACK_FIRST (1 = reels whose old blueprint was fabricated go first)
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

VOCAB = {
    "shot_size": ["ews", "ws", "ms", "mcu", "cu", "ecu", "two", "ots", "pov", "ins", "crowd", "other"],
    "camera_angle": ["eye", "low", "high", "top_down", "dutch", "other"],
    "facing": ["front", "three_quarter_left", "three_quarter_right", "side_left", "side_right",
               "back", "three_quarter_back", "other"],
    "visible": ["full_body", "upper_body", "head_only", "partial"],
    "expression": ["neutral", "happy", "big_smile", "laugh", "sad", "cry", "angry", "annoyed", "surprised",
                   "scared", "worried", "embarrassed", "smug", "wink", "sleepy", "confused", "determined",
                   "disgusted", "love", "dizzy", "deadpan", "excited", "other"],
    "mouth": ["closed", "smile", "open_small", "open_wide", "o_shape", "frown", "teeth", "tongue_out", "other"],
    "eyes": ["open", "wide", "closed", "squint", "sparkle", "tears", "side_glance", "spiral", "hearts", "other"],
    "brows": ["neutral", "raised", "furrowed", "worried", "none_visible", "other"],
    "effect": ["glow", "aura", "fire", "ice_freeze", "lightning", "smoke_dust", "sparkles", "explosion", "speed_lines",
               "impact_flash", "rain_snow", "shadow_dark", "screen_shake", "text_pop", "other"],
    "action": ["idle", "talk", "walk", "run", "jump", "fall", "fly_float", "sit", "lie_down", "crouch", "wave",
               "point", "hold_item", "throw", "punch_hit", "kick", "dance", "hug", "push_pull", "carry", "ride",
               "look_around", "shrug", "facepalm", "recoil", "cheer", "clap", "crawl", "stumble", "other"],
}

SCHEMA = 3  # 3 = backgrounds + effects + rig types; older partial files are redone once
LIGHTING = ["bright_day", "overcast", "dim_indoor", "warm_indoor", "night", "sunset", "neon", "stormy", "snow", "other"]

APPEARANCE_FIELDS = ["hair_style", "hair_color_name", "hair_hex", "skin_hex", "top_desc", "top_color_name",
                     "top_hex", "top_pattern", "bottom_desc", "bottom_color_name", "bottom_hex", "shoes",
                     "accessories", "face_style", "body_type", "notable"]


def build_prompt(batch: list[dict], roster: dict, reel_hint: str, known_places: list | None = None) -> str:
    lines = "\n".join(f"  Image {i + 1} = cut_index {c['cut_index']} (starts {c['t0']:.1f}s, lasts {c['dur']:.1f}s)"
                      for i, c in enumerate(batch))
    known = "\n".join(f"  - {label}: {a.get('hair_style', '?')} hair ({a.get('hair_color_name', '?')}), "
                      f"{a.get('top_color_name', '?')} {a.get('top_pattern', '')} top, {a.get('bottom_color_name', '?')} bottom"
                      for label, a in roster.items()) or "  (none yet)"
    vocab = "\n".join(f"  {k}: {' | '.join(v)}" for k, v in VOCAB.items())
    places = ("\nPlace names already used in this project (REUSE the exact name when the location is the same place, "
              "even from a different angle; only invent a new snake_case name for a genuinely new place):\n  "
              + ", ".join(known_places[:40]) + "\n") if known_places else ""
    return f"""You are cataloguing frames from a vertical (9:16) Roblox animation reel so a 3D pipeline can later reproduce its look.
{reel_hint}
You get {len(batch)} frames, one per camera cut, in this order:
{lines}

Characters already identified in THIS reel (reuse the exact label when it is the same character wearing the same outfit):
{known}

{places}
Rules:
- A character with a different outfit or avatar look gets a NEW label (e.g. "Leo_hoodie"). Labels are short, no spaces.
- Boxes are [ymin, xmin, ymax, xmax] on a 0-1000 scale of THAT image, tight around the visible part of the character.
- face_box is the tight box around the face (head front) if a face is visible, else null.
- Describe only what you can see. Use null / "other" instead of guessing. Never invent objects or characters.
- hair_hex / skin_hex / top_hex / bottom_hex are your best estimate of the dominant colour as #rrggbb.
- Captions are burned into the frames; ignore them as content.
- EFFECTS: list visual effects (glow, aura, fire, freeze, lightning, particles, speed lines...) that are drawn on top of
  or around characters/objects. Empty list when there are none. Do not count normal lighting as an effect.
- BACKGROUND matters as much as characters: describe the place so it can be rebuilt from blocks. Give the main
  background/set objects (max 5, e.g. lockers, bed, tree, counter) with a tight box and dominant colour. Include
  floor and wall materials/colours, lighting and sky. Describe the scene even when no character is visible.
- Use ONLY these vocabulary values:
{vocab}

Return ONE JSON object, nothing else:
{{
 "new_characters": [ {{"label": str, "hair_style": str, "hair_color_name": str, "hair_hex": str, "skin_hex": str,
     "top_desc": str, "top_color_name": str, "top_hex": str, "top_pattern": "solid|striped|graphic_text|logo|plaid|other",
     "bottom_desc": str, "bottom_color_name": str, "bottom_hex": str, "shoes": str, "accessories": [str],
     "face_style": str, "body_type": "classic_blocky|rthro|slim|bulky|armor_suit|creature|glow_entity|ghost|prop_object|other",
     "notable": str}} ],
 "cuts": [ {{"cut_index": int, "shot_size": str, "camera_angle": str, "setting": str, "focus_object": str,
     "effects": [ {{"type": "effect vocab value", "box": [ymin,xmin,ymax,xmax] or null, "note": "<=8 words"}} ],
     "background": {{"place_type": "snake_case place name", "layout": "<=20 words: what is where, left/right/behind",
        "key_objects": [ {{"name": str, "box": [ymin,xmin,ymax,xmax], "color_hex": str}} ],
        "floor": str, "walls": str, "lighting": "{'|'.join(LIGHTING)}", "sky_or_ceiling": str,
        "depth": "shallow|medium|deep", "effects": str}},
     "characters": [ {{"label": str, "box": [ymin,xmin,ymax,xmax], "face_box": [ymin,xmin,ymax,xmax] or null,
        "visible": str, "facing": str, "expression": str, "mouth": str, "eyes": str, "brows": str,
        "action": str, "pose": "<=12 words describing body pose", "holding": str, "emotion_note": str}} ] }} ]
}}
"new_characters" lists ONLY labels not in the known list. "cuts" must contain exactly one entry per image, in order."""


def norm(value, key: str):
    """Snap a vocab value; returns (value, raw_if_unknown)."""
    allowed = VOCAB[key]
    if value is None:
        return None, None
    v = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v, None
    return "other", str(value)[:60]


def clean_character(ch: dict) -> dict | None:
    if not isinstance(ch, dict):
        return None
    box = C.clean_box(ch.get("box"))
    if not box:
        return None
    out = {"label": str(ch.get("label") or "unknown")[:40].replace(" ", "_"), "box": box,
           "face_box": C.clean_box(ch.get("face_box")),
           "pose": str(ch.get("pose") or "")[:120], "holding": str(ch.get("holding") or "")[:60],
           "emotion_note": str(ch.get("emotion_note") or "")[:80]}
    for key, field in (("visible", "visible"), ("facing", "facing"), ("expression", "expression"),
                       ("mouth", "mouth"), ("eyes", "eyes"), ("brows", "brows"), ("action", "action")):
        v, raw = norm(ch.get(field), key)
        out[field] = v
        if raw:
            out[f"{field}_raw"] = raw
    return out


def clean_background(bg) -> dict | None:
    if not isinstance(bg, dict):
        return None
    objs = []
    for o in (bg.get("key_objects") or [])[:6]:
        if isinstance(o, dict) and o.get("name"):
            objs.append({"name": str(o["name"]).strip().lower().replace(" ", "_")[:40],
                         "box": C.clean_box(o.get("box")), "color_hex": str(o.get("color_hex") or "")[:9]})
    light = str(bg.get("lighting") or "").strip().lower().replace(" ", "_")
    return {
        "place_type": str(bg.get("place_type") or "").strip().lower().replace(" ", "_")[:40],
        "layout": str(bg.get("layout") or "")[:160],
        "key_objects": objs,
        "floor": str(bg.get("floor") or "")[:60], "walls": str(bg.get("walls") or "")[:60],
        "lighting": light if light in LIGHTING else "other",
        "sky_or_ceiling": str(bg.get("sky_or_ceiling") or "")[:60],
        "depth": str(bg.get("depth") or "")[:10], "effects": str(bg.get("effects") or "")[:60],
    }


def clean_cut(entry: dict, cut: dict) -> dict:
    out = {"cut_index": cut["cut_index"], "t0": cut["t0"], "dur": cut["dur"]}
    for key in ("shot_size", "camera_angle"):
        v, raw = norm(entry.get(key), key)
        out[key] = v
        if raw:
            out[f"{key}_raw"] = raw
    out["setting"] = str(entry.get("setting") or "")[:80]
    out["focus_object"] = str(entry.get("focus_object") or "")[:60]
    out["background"] = clean_background(entry.get("background"))
    effects = []
    for ef in (entry.get("effects") or [])[:4]:
        if isinstance(ef, dict):
            t, raw = norm(ef.get("type"), "effect")
            if t:
                effects.append({"type": t, "box": C.clean_box(ef.get("box")), "note": str(ef.get("note") or "")[:60],
                                **({"type_raw": raw} if raw else {})})
    out["effects"] = effects
    chars = [c for c in (clean_character(x) for x in entry.get("characters") or []) if c]
    out["characters"] = chars
    # measured framing of the main subject (largest box): the numbers the 3D camera needs
    if chars:
        main = max(chars, key=lambda c: (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]))
        out["main_subject"] = {
            "label": main["label"],
            "height_ratio": round((main["box"][2] - main["box"][0]) / 1000.0, 3),
            "center_x": round((main["box"][1] + main["box"][3]) / 2000.0, 3),
            "center_y": round((main["box"][0] + main["box"][2]) / 2000.0, 3),
            "bottom_y": round(main["box"][2] / 1000.0, 3),
        }
    return out


def clean_appearance(a: dict) -> dict:
    out = {k: a.get(k) for k in APPEARANCE_FIELDS}
    acc = a.get("accessories")
    out["accessories"] = [str(x)[:40] for x in acc] if isinstance(acc, list) else ([str(acc)[:40]] if acc else [])
    for k in ("hair_color_name", "top_color_name", "bottom_color_name", "top_pattern", "hair_style", "body_type"):
        if isinstance(out.get(k), str):
            out[k] = out[k].strip().lower().replace(" ", "_")
    return out


def reel_hint(reel: str) -> str:
    bp = C.read_json(os.path.join(C.BLUEPRINT_DIR, f"{reel}.json"), {}) or {}
    if C.blueprint_is_vision(reel) and bp.get("story_arc"):
        return f"Story of this reel (for context only): {bp['story_arc'][:300]}"
    return ""


def analyze_reel(api_key: str, reel: str, per_call: int, cooldown: float, known_places: list | None = None) -> str:
    """Returns 'complete', 'partial' (API trouble) or 'skipped'."""
    cuts = C.read_json(os.path.join(C.FRAMES_DIR, reel, "cuts.json"), []) or []
    if not cuts:
        return "skipped"
    out_path = os.path.join(C.CUTS_DIR, f"{reel}.json")
    state = C.read_json(out_path, None)
    if not state or state.get("schema") != SCHEMA:   # first run, or an older partial file without backgrounds
        state = {"reel_id": reel, "schema": SCHEMA, "complete": False, "roster": {}, "cuts": []}
    done = {c["cut_index"] for c in state["cuts"]}
    todo = [c for c in cuts if c["cut_index"] not in done and os.path.exists(os.path.join(C.FRAMES_DIR, reel, c["frame"]))]
    hint = reel_hint(reel)

    for i in range(0, len(todo), per_call):
        batch = todo[i:i + per_call]
        paths = [os.path.join(C.FRAMES_DIR, reel, c["frame"]) for c in batch]
        try:
            data = C.call_gemini(api_key, build_prompt(batch, state["roster"], hint, known_places), paths)
        except RuntimeError as e:
            print(f"[Cuts] {reel}: stopping early, {e}", flush=True)
            C.write_json(out_path, state)
            return "partial"
        if not isinstance(data, dict):
            print(f"[Cuts] {reel}: unexpected response shape, retrying later", flush=True)
            C.write_json(out_path, state)
            return "partial"

        for nc in data.get("new_characters") or []:
            if isinstance(nc, dict) and nc.get("label"):
                label = str(nc["label"]).strip().replace(" ", "_")[:40]
                state["roster"].setdefault(label, {"first_cut": batch[0]["cut_index"], "appearance": clean_appearance(nc)})
        returned = {}
        for e in data.get("cuts") or []:
            try:
                returned[int(e.get("cut_index", -1))] = e
            except (TypeError, ValueError, AttributeError):
                continue
        for pos, cut in enumerate(batch):
            entry = returned.get(cut["cut_index"])
            if entry is None and len(returned) == len(batch):          # model numbered 1..N instead of cut_index
                entry = (data.get("cuts") or [])[pos]
            if entry is None:
                continue  # leave it for the next run rather than writing a blank
            state["cuts"].append(clean_cut(entry, cut))
            state["cuts"][-1]["model_used"] = C.last_model()
            pt = (state["cuts"][-1].get("background") or {}).get("place_type")
            if known_places is not None and pt and pt not in known_places:
                known_places.append(pt)
            for ch in state["cuts"][-1]["characters"]:   # label used but never introduced: keep a stub so it is not lost
                state["roster"].setdefault(ch["label"], {"first_cut": cut["cut_index"], "appearance": {}})
        state["cuts"].sort(key=lambda c: c["cut_index"])
        state["model_calls"] = state.get("model_calls", 0) + 1
        C.write_json(out_path, state)
        time.sleep(cooldown)

    remaining = [c for c in cuts if c["cut_index"] not in {x["cut_index"] for x in state["cuts"]}]
    state["complete"] = not remaining
    C.write_json(out_path, state)
    return "complete" if state["complete"] else "partial"


def pick_reels(limit: int) -> list[str]:
    forced = [r for r in os.environ.get("REELS", "").split(",") if r]
    if forced:
        return forced
    pending = []
    for reel in C.reel_ids():
        st = C.read_json(os.path.join(C.CUTS_DIR, f"{reel}.json"), None)
        if st and st.get("complete") and st.get("schema") == SCHEMA:
            continue   # finished with the current schema; older-schema files are redone (git history keeps the old copy)
        meta = C.read_json(os.path.join(C.VAULT, "raw_meta", f"{reel}.json"), {}) or {}
        fabricated = 0 if C.blueprint_is_vision(reel) else 1
        redo_first = os.environ.get("REDO_FALLBACK_FIRST", "1") == "1"
        pending.append(((-fabricated if redo_first else 0), -(meta.get("views") or 0), reel))
    pending.sort()
    return [p[2] for p in pending[:limit]]


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not C.any_key():
        print("[Cuts] neither GEMINI_API_KEY nor OPENROUTER_API_KEY is set; nothing analysed (no fake data written).", flush=True)
        return 0
    limit = int(os.environ.get("MAX_REELS_PER_RUN", "6"))
    per_call = int(os.environ.get("CUTS_PER_CALL", "3"))
    cooldown = float(os.environ.get("CALL_COOLDOWN_SEC", "12"))
    failures = 0
    counts: dict = {}
    for p in os.listdir(C.CUTS_DIR) if os.path.isdir(C.CUTS_DIR) else []:
        st = C.read_json(os.path.join(C.CUTS_DIR, p), None) or {}
        if st.get("schema") == SCHEMA:
            for c in st.get("cuts", []):
                pt = (c.get("background") or {}).get("place_type")
                if pt:
                    counts[pt] = counts.get(pt, 0) + 1
    known_places = [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])]
    for reel in pick_reels(limit):
        status = analyze_reel(api_key, reel, per_call, cooldown, known_places)
        print(f"[Cuts] {reel}: {status}", flush=True)
        failures = failures + 1 if status == "partial" else 0
        if failures >= 3:
            print("[Cuts] 3 reels in a row hit API trouble (quota?); stopping this run. Progress is saved.", flush=True)
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
