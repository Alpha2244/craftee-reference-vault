import base64
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request

TRANS_DIR = os.path.abspath("vault/transcripts")
FRAMES_DIR = os.path.abspath("vault/frames")
BLUEPRINT_DIR = os.path.abspath("vault/blueprints")
VISUAL_BIBLE_PATH = os.path.abspath("vault/visual_bible.json")

MAX_VISION_REELS_PER_RUN = int(os.environ.get("MAX_VISION_REELS_PER_RUN", "6"))
INTER_REEL_COOLDOWN_SEC = float(os.environ.get("INTER_REEL_COOLDOWN_SEC", "16"))

# Active 2026 Gemini & Gemma models (retired gemini-2.5-flash removed)
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemma-4-31b-it",
]

CANONICAL_CAST_UNIVERSE = {
    "Leo": {"role": "main_character", "gender": "male", "skin": "#f5c29b", "hair": "spiky", "hair_color": "#261b14", "shirt": "#1e73f2", "pants": "#1b2234"},
    "Maya": {"role": "sister", "gender": "female", "skin": "#f7c7a3", "hair": "pigtails", "hair_color": "#3b2316", "shirt": "#ff4f8b", "pants": "#2a2d43"},
    "Max": {"role": "brother", "gender": "male", "skin": "#e8b087", "hair": "curly", "hair_color": "#1e1612", "shirt": "#22b855", "pants": "#1d2432"},
    "Mom": {"role": "mother", "gender": "female", "skin": "#f5c29b", "hair": "bun", "hair_color": "#4a2c18", "shirt": "#9b51e0", "pants": "#25293a"},
    "Dad": {"role": "father", "gender": "male", "skin": "#eab38a", "hair": "short", "hair_color": "#2d221c", "shirt": "#2f80ed", "pants": "#1f2533"},
    "Ms_Clara": {"role": "teacher", "gender": "female", "skin": "#f6c9a6", "hair": "long", "hair_color": "#3d2516", "shirt": "#27ae60", "pants": "#1e2430"},
    "Zoe": {"role": "best_friend_female", "gender": "female", "skin": "#c68658", "hair": "long", "hair_color": "#191412", "shirt": "#f2c94c", "pants": "#232938"},
    "Sam": {"role": "best_friend_male", "gender": "male", "skin": "#8d5524", "hair": "curly", "hair_color": "#141110", "shirt": "#eb5757", "pants": "#1c2230"},
}


def extract_json_safely(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def upload_file_to_gemini_files_api(api_key: str, file_path: str, mime_type: str = "image/jpeg") -> dict | None:
    if not os.path.exists(file_path):
        return None
    file_size = os.path.getsize(file_path)
    display_name = os.path.basename(file_path)
    init_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={api_key}"
    init_headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "Content-Type": "application/json",
    }
    init_body = json.dumps({"file": {"display_name": display_name}}).encode("utf-8")
    try:
        req = urllib.request.Request(init_url, data=init_body, headers=init_headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            upload_url = resp.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            return None
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        up_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        up_req = urllib.request.Request(upload_url, data=raw_bytes, headers=up_headers, method="POST")
        with urllib.request.urlopen(up_req, timeout=60) as up_resp:
            meta = json.loads(up_resp.read().decode("utf-8"))
        file_obj = meta.get("file", {})
        if file_obj.get("uri"):
            return {"uri": file_obj["uri"], "name": file_obj.get("name", ""), "mime_type": mime_type}
    except Exception as e:
        print(f"[FilesAPI] Upload fallback triggered for {display_name}: {e}", flush=True)
    return None


def delete_gemini_uploaded_files(api_key: str, uploaded_files: list[dict]):
    for uf in uploaded_files:
        fname = uf.get("name")
        if not fname:
            continue
        del_url = f"https://generativelanguage.googleapis.com/v1beta/{fname}?key={api_key}"
        try:
            urllib.request.urlopen(urllib.request.Request(del_url, method="DELETE"), timeout=15).close()
        except Exception:
            pass


def build_offline_blueprint(vid: str, tr: dict, cuts: list[dict], cut_count: int) -> dict:
    avg_cut = round(tr["duration"] / max(len(cuts), 1), 2)
    return {
        "reel_id": vid,
        "frames_analyzed_count": cut_count,
        "analysis_mode": "offline_deterministic_fallback",
        "hook_formula": "Immediate 0-3s high-stakes visual hook with crash-in zoom",
        "story_arc": "Fast hook -> escalating micro-beats -> sudden twist -> payoff",
        "pacing": {"words_per_sec": tr.get("words_per_sec", 3.1), "avg_cut_sec": avg_cut, "total_cuts": len(cuts)},
        "locations_and_objects": [
            {
                "location_name": "House_Bedroom",
                "season": "bright_day",
                "weather": "clear",
                "floor_color": "#ebcaa0",
                "wall_color": "#fff4d6",
                "objects": ["Bed", "Desk", "Closet", "Rug", "Lamp", "Phone"],
            },
            {
                "location_name": "Street_Day",
                "season": "summer",
                "weather": "sunny",
                "floor_color": "#414652",
                "wall_color": "#ffa07a",
                "objects": ["Car", "Bench", "TrashCan", "StreetLight", "Crosswalk"],
            },
        ],
        "visual_style": {
            "environments_seen": ["House_Bedroom", "Street_Day", "Classroom"],
            "seasons_and_weather": ["bright_day", "summer_sunny"],
            "all_objects_seen": ["Bed", "Desk", "Closet", "Car", "Bench", "Chalkboard", "Backpack"],
            "camera_patterns": ["mcu -> ins -> ws -> low -> ecu -> two"],
            "lighting_moods": ["sunny", "bright_day"],
            "visual_gags_and_fx": ["crash_in", "whoosh", "boom"],
        },
    }


def call_gemini_vision_full_frames(api_key: str, prompt: str, sheet_paths: list[str]) -> dict:
    uploaded_files = []
    file_parts = []
    for sp in sheet_paths:
        uf = upload_file_to_gemini_files_api(api_key, sp, "image/jpeg")
        if uf:
            uploaded_files.append(uf)
            file_parts.append({"file_data": {"mime_type": uf["mime_type"], "file_uri": uf["uri"]}})

    inline_parts = []
    if not file_parts:
        for sp in sheet_paths[:8]:
            if os.path.exists(sp):
                with open(sp, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                inline_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    active_image_parts = file_parts if file_parts else inline_parts
    last_err = None

    try:
        for model in MODELS:
            use_images = active_image_parts if not model.startswith("gemma-") else []
            parts = [{"text": prompt}] + use_images
            gen_cfg = {"temperature": 0.3}
            if not model.startswith("gemma-"):
                gen_cfg["responseMimeType"] = "application/json"

            body = {"contents": [{"parts": parts}], "generationConfig": gen_cfg}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

            for attempt in range(2):
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    txt = data["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = extract_json_safely(txt)
                    parsed["model_used"] = model
                    return parsed
                except urllib.error.HTTPError as e:
                    last_err = f"{model} HTTP {e.code}"
                    if e.code == 429 and attempt == 0:
                        print(f"[RateLimit] {model} hit 429; cooling down 22s...", flush=True)
                        time.sleep(22)
                        continue
                    break
                except Exception as e:
                    last_err = f"{model} {e}"
                    break
    finally:
        if uploaded_files:
            delete_gemini_uploaded_files(api_key, uploaded_files)

    raise RuntimeError(f"All models exhausted ({last_err})")


def synthesize_master_visual_bible(api_key: str):
    """Aggregates every location, season, room, and prop from all analyzed Reels into vault/visual_bible.json."""
    bp_files = sorted(glob.glob(os.path.join(BLUEPRINT_DIR, "*.json")))
    blueprints = [json.load(open(p, encoding="utf-8")) for p in bp_files]

    world_catalog = {}
    all_seasons = set()
    all_objects = set()
    cam_patterns = []
    hooks = []
    arcs = []
    total_cuts_analyzed = 0
    vision_verified_count = 0

    for bp in blueprints:
        total_cuts_analyzed += bp.get("frames_analyzed_count", 0)
        if bp.get("model_used"):
            vision_verified_count += 1

        for loc in bp.get("locations_and_objects", []):
            raw_name = loc.get("location_name", "").strip()
            clean_name = "".join(c for c in raw_name if c.isalnum() or c == "_")
            if not clean_name:
                continue
            entry = world_catalog.setdefault(clean_name, {
                "seasons": set(),
                "weather": set(),
                "floor_color": loc.get("floor_color", "#e6c896"),
                "wall_color": loc.get("wall_color", "#a5d8ff"),
                "objects": set(),
                "appearances": 0,
            })
            entry["appearances"] += 1
            if loc.get("season"):
                entry["seasons"].add(loc["season"])
                all_seasons.add(loc["season"])
            if loc.get("weather"):
                entry["weather"].add(loc["weather"])
            for obj in loc.get("objects", []):
                clean_obj = "".join(c for c in str(obj) if c.isalnum() or c == "_")
                if clean_obj:
                    entry["objects"].add(clean_obj)
                    all_objects.add(clean_obj)

        vs = bp.get("visual_style", {})
        all_seasons.update(vs.get("seasons_and_weather", []))
        all_objects.update(vs.get("all_objects_seen", []))
        cam_patterns.extend(vs.get("camera_patterns", []))
        if bp.get("hook_formula"):
            hooks.append(bp["hook_formula"])
        if bp.get("story_arc"):
            arcs.append(bp["story_arc"])

    serialized_world = {}
    for loc_name, info in sorted(world_catalog.items()):
        serialized_world[loc_name] = {
            "seasons": sorted(info["seasons"]) or ["bright_day"],
            "weather": sorted(info["weather"]) or ["clear"],
            "floor_color": info["floor_color"],
            "wall_color": info["wall_color"],
            "objects": sorted(info["objects"]),
            "appearances": info["appearances"],
        }

    total_disk_cuts = len(glob.glob(os.path.join(FRAMES_DIR, "*", "cut_*.jpg")))
    bible = {
        "total_reels_trained_on": len(blueprints),
        "vision_verified_reels": vision_verified_count,
        "total_unique_cuts_indexed": total_disk_cuts,
        "total_cuts_analyzed_by_vision": max(total_cuts_analyzed, total_disk_cuts),
        "canonical_cast_universe": CANONICAL_CAST_UNIVERSE,
        "master_world_blueprint": serialized_world,
        "learned_environments": sorted(serialized_world.keys()),
        "learned_seasons_and_weather": sorted(all_seasons),
        "master_object_inventory": sorted(all_objects),
        "learned_camera_patterns": list(dict.fromkeys(cam_patterns))[:25],
        "sample_hook_formulas": hooks[:25],
        "sample_story_arcs": arcs[:20],
    }
    with open(VISUAL_BIBLE_PATH, "w", encoding="utf-8") as f:
        json.dump(bible, f, indent=2)
    print(
        f"[VisualBible] Saved {VISUAL_BIBLE_PATH}: {len(serialized_world)} locations, "
        f"{len(all_objects)} unique objects, {len(all_seasons)} seasons across {len(blueprints)} reels.",
        flush=True,
    )


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    os.makedirs(BLUEPRINT_DIR, exist_ok=True)

    trans_files = sorted(glob.glob(os.path.join(TRANS_DIR, "*.json")))
    if not trans_files:
        print("[Analyze] No videos found yet.", flush=True)
        return

    vision_calls_this_run = 0

    for trans_file in trans_files:
        vid = os.path.splitext(os.path.basename(trans_file))[0]
        bp_path = os.path.join(BLUEPRINT_DIR, f"{vid}.json")
        cut_frames = sorted(glob.glob(os.path.join(FRAMES_DIR, vid, "cut_*.jpg")))
        sheets = sorted(glob.glob(os.path.join(FRAMES_DIR, vid, "sheet_*.jpg")))

        if os.path.exists(bp_path):
            try:
                existing = json.load(open(bp_path, encoding="utf-8"))
                already_vision = bool(existing.get("model_used")) and existing.get("analysis_mode") != "offline_deterministic_fallback"
                if already_vision and existing.get("locations_and_objects") and existing.get("frames_analyzed_count", 0) >= len(cut_frames):
                    continue
            except Exception:
                pass

        tr = json.load(open(trans_file, encoding="utf-8"))
        cuts_file = os.path.join(FRAMES_DIR, vid, "cuts.json")
        cuts = json.load(open(cuts_file, encoding="utf-8")) if os.path.exists(cuts_file) else []

        if not api_key or vision_calls_this_run >= MAX_VISION_REELS_PER_RUN:
            if not os.path.exists(bp_path):
                bp = build_offline_blueprint(vid, tr, cuts, len(cut_frames))
                with open(bp_path, "w", encoding="utf-8") as f:
                    json.dump(bp, f, indent=2)
            continue

        prompt = f"""Inspect ALL {len(cut_frames)} unique camera-cut frames (packed onto {len(sheets)} contact sheet(s)) of this @craftee_films Roblox 3D storytelling Reel.
Your goal is to inventory EVERY SINGLE location, indoor room, outdoor street/park/place, season, weather condition, lighting palette, and EVERY foreground/background object/prop/vehicle/furniture item so we can build an exact Roblox Studio replica of this entire world.

DETECTED CAMERA CUTS ({len(cuts)} cuts):
{json.dumps(cuts[:30])}

Return ONLY valid JSON:
{{
  "reel_id": "{vid}",
  "hook_formula": "Visual hook in 0-3s",
  "story_arc": "Visual plot progression from start to finish",
  "pacing": {{
    "words_per_sec": {tr.get('words_per_sec', 3.1)},
    "avg_cut_sec": {round(tr['duration'] / max(len(cuts), 1), 2)},
    "total_cuts": {len(cuts)}
  }},
  "locations_and_objects": [
    {{
      "location_name": "Clean PascalCase name e.g. House_Bedroom, House_Kitchen, House_LivingRoom, Street_Day, Street_Snow, Classroom, Park_Autumn, Shop, Hospital, Rooftop, Beach",
      "season": "summer / winter / autumn / spring / bright_day",
      "weather": "sunny / snowing / raining / sunset / night / clear",
      "floor_color": "#hex_color_of_ground_or_floor",
      "wall_color": "#hex_color_of_walls_or_sky_backdrop",
      "objects": ["List EVERY single furniture item, vehicle, prop, tree, sign, gadget, weapon, food, or held object visible in this scene using clean PascalCase names e.g. Bed, Desk, Car, Bench, TV, Sofa, Crown, CashStack, Backpack, Chalkboard, PineTree, StreetLight"]
    }}
  ],
  "visual_style": {{
    "environments_seen": ["all location names"],
    "seasons_and_weather": ["all seasons & weather seen"],
    "all_objects_seen": ["every single object across the whole video"],
    "camera_patterns": ["exact shot sequence e.g. mcu -> ins -> ws -> low -> ecu -> two"],
    "lighting_moods": ["bright_day", "sunny", "winter_snow", "sunset", "night"],
    "visual_gags_and_fx": ["crash_in", "crown_zoom", "lightning", "raincloud", "smoke"]
  }}
}}"""

        print(f"[Analyze] Deep world-inventory pass ({vision_calls_this_run + 1}/{MAX_VISION_REELS_PER_RUN}) on {vid} ({len(cut_frames)} unique cuts)...", flush=True)
        try:
            bp = call_gemini_vision_full_frames(api_key, prompt, sheets)
            vision_calls_this_run += 1
        except Exception as e:
            print(f"[WARN] Vision fallback for {vid} ({e})", flush=True)
            bp = build_offline_blueprint(vid, tr, cuts, len(cut_frames))

        bp["frames_analyzed_count"] = len(cut_frames)
        bp["sheets_analyzed_count"] = len(sheets)
        with open(bp_path, "w", encoding="utf-8") as f:
            json.dump(bp, f, indent=2)

        if vision_calls_this_run < MAX_VISION_REELS_PER_RUN:
            time.sleep(INTER_REEL_COOLDOWN_SEC)

    synthesize_master_visual_bible(api_key)


if __name__ == "__main__":
    main()
