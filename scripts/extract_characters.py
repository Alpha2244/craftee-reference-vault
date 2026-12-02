import base64
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request

FRAMES_DIR = os.path.abspath("vault/frames")
VISUAL_BIBLE_PATH = os.path.abspath("vault/visual_bible.json")
CAST_CATALOG_PATH = os.path.abspath("vault/character_and_creature_encyclopedia.json")

BATCH_SIZE = 10  # 10 Reels per API call -> 70 Reels = only 7 Gemini calls total!
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-argon",
]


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


def call_gemini_batch_sheets(api_key: str, prompt: str, sheet_paths: list[str]) -> dict:
    parts = [{"text": prompt}]
    for sp in sheet_paths:
        if os.path.exists(sp):
            with open(sp, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    last_err = None
    for model in MODELS:
        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
        }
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
                return extract_json_safely(txt)
            except urllib.error.HTTPError as e:
                last_err = f"{model} HTTP {e.code}"
                if e.code == 429 and attempt == 0:
                    print(f"[RateLimit] {model} hit 429; cooling down 25s...", flush=True)
                    time.sleep(25)
                    continue
                break
            except Exception as e:
                last_err = f"{model} {e}"
                break
    raise RuntimeError(f"All models failed ({last_err})")


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    reel_sheets = []
    for reel_dir in sorted(glob.glob(os.path.join(FRAMES_DIR, "*"))):
        s1 = os.path.join(reel_dir, "sheet_001.jpg")
        if os.path.exists(s1):
            reel_sheets.append((os.path.basename(reel_dir), s1))

    print(f"[CastScan] Found {len(reel_sheets)} Reel contact sheets to scan for characters, animals & creatures.", flush=True)

    raw_entities = []
    for i in range(0, len(reel_sheets), BATCH_SIZE):
        batch = reel_sheets[i : i + BATCH_SIZE]
        batch_ids = [b[0] for b in batch]
        batch_paths = [b[1] for b in batch]

        prompt = f"""Inspect these {len(batch)} contact sheets from @craftee_films Roblox 3D storytelling Reels (IDs: {batch_ids}).
Extract EVERY DISTINCT human/Roblox character, background NPC, shopkeeper, teacher, principal, giant boss/monster, robot, and animal (cats, dogs, horses, birds, etc.) visible across ANY frame.

For EVERY unique character, creature, or animal, return ONLY valid JSON:
{{
  "entities": [
    {{
      "category": "character / animal / creature_or_boss / robot",
      "role_and_usage": "e.g. main_hero, female_crush, school_bully, shopkeeper, teacher, principal, elderly_grandma, giant_monster, pet_cat, puppy, horse, guard",
      "usable_for": "Short 1-sentence description of what story roles this character/creature fits best",
      "gender": "male / female / none",
      "skin_or_fur_hex": "#hex_color",
      "hair_style": "spiky / curly / long / pigtails / bun / short / bald / fur / none",
      "hair_color_hex": "#hex_color",
      "shirt_color_hex": "#hex_color",
      "shirt_text_or_design": "exact text, number, icon, or pattern on shirt e.g. 'crown logo', 'stripes', 'PRINCIPAL', 'plain', 'none'",
      "bottoms_type": "pants / shorts / skirt / dress / none",
      "bottoms_color_hex": "#hex_color",
      "has_cape": false,
      "cape_color_hex": "#none",
      "accessories": ["list any glasses, cap, crown, halo, backpack, sword, walker, collar, tie, apron"],
      "scale_multiplier": 1.0
    }}
  ]
}}"""

        print(f"[CastScan] Scanning batch {i // BATCH_SIZE + 1} ({len(batch)} Reels)...", flush=True)
        res = call_gemini_batch_sheets(api_key, prompt, batch_paths)
        found = res.get("entities", [])
        raw_entities.extend(found)
        print(f"[CastScan] Extracted {len(found)} entities from batch.", flush=True)
        if i + BATCH_SIZE < len(reel_sheets):
            time.sleep(15)

    # Deduplicate by visual signature (category + role + hair + shirt + bottoms + cape)
    deduped = {}
    for ent in raw_entities:
        sig = (
            ent.get("category", "character"),
            ent.get("gender", "male"),
            ent.get("hair_style", "short"),
            ent.get("shirt_color_hex", "#1e73f2").lower(),
            ent.get("shirt_text_or_design", "plain").lower(),
            ent.get("bottoms_type", "pants").lower(),
            bool(ent.get("has_cape", False)),
            ent.get("role_and_usage", "npc").lower(),
        )
        if sig not in deduped:
            deduped[sig] = ent

    # Assign clean numbered IDs: Character_01..N, Animal_01..N, Creature_01..N
    counters = {"character": 0, "animal": 0, "creature": 0}
    numbered_roster = {}
    for ent in deduped.values():
        cat = ent.get("category", "character")
        if cat == "animal":
            counters["animal"] += 1
            key = f"Animal_{counters['animal']:02d}"
        elif cat in ("creature_or_boss", "robot"):
            counters["creature"] += 1
            key = f"Creature_{counters['creature']:02d}"
        else:
            counters["character"] += 1
            key = f"Character_{counters['character']:02d}"
        numbered_roster[key] = ent

    with open(CAST_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(numbered_roster, f, indent=2)

    # Merge into vault/visual_bible.json so you still only need ONE master file
    if os.path.exists(VISUAL_BIBLE_PATH):
        bible = json.load(open(VISUAL_BIBLE_PATH, encoding="utf-8"))
    else:
        bible = {}
    bible["full_character_and_creature_roster"] = numbered_roster
    bible["roster_counts"] = counters
    with open(VISUAL_BIBLE_PATH, "w", encoding="utf-8") as f:
        json.dump(bible, f, indent=2)

    print(
        f"[CastScan] Done! Saved {counters['character']} characters, {counters['animal']} animals, "
        f"and {counters['creature']} creatures/robots into {VISUAL_BIBLE_PATH}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
