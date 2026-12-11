"""Separate real observations from fabricated ones, without touching any existing file.

The old analyzer writes an "offline_deterministic_fallback" blueprint (made-up bedroom/street/objects)
whenever the Gemini call fails, and the visual bible's cast is hard-coded. This script:
  * lists which reels have a real vision blueprint and which only have a fallback
  * rebuilds the place/object inventory from REAL blueprints only -> vault/libraries/places_verified.json
Re-run after more reels are analysed; the verified set only grows.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    real, fake = [], []
    places = defaultdict(lambda: {"reels": set(), "seasons": Counter(), "weather": Counter(),
                                  "floor_colors": Counter(), "wall_colors": Counter(), "objects": Counter()})
    for path in sorted(glob.glob(os.path.join(C.BLUEPRINT_DIR, "*.json"))):
        bp = C.read_json(path, {}) or {}
        reel = bp.get("reel_id") or os.path.splitext(os.path.basename(path))[0]
        if not C.blueprint_is_vision(reel):
            fake.append(reel)
            continue
        real.append(reel)
        for loc in bp.get("locations_and_objects", []):
            name = loc.get("location_name")
            if not name:
                continue
            p = places[name]
            p["reels"].add(reel)
            p["seasons"][loc.get("season")] += 1
            p["weather"][loc.get("weather")] += 1
            p["floor_colors"][loc.get("floor_color")] += 1
            p["wall_colors"][loc.get("wall_color")] += 1
            for o in loc.get("objects", []):
                p["objects"][o] += 1

    out = {
        "source": "blueprints written by a real vision pass only",
        "reels_used": len(real),
        "reels_ignored_fabricated": len(fake),
        "ignored_reel_ids": fake,
        "places": {
            name: {
                "appearances": len(p["reels"]),
                "reels": sorted(p["reels"]),
                "season_weather": [k for k, _ in (p["seasons"] + p["weather"]).most_common(4) if k],
                "floor_color": p["floor_colors"].most_common(1)[0][0] if p["floor_colors"] else None,
                "wall_color": p["wall_colors"].most_common(1)[0][0] if p["wall_colors"] else None,
                "objects": [o for o, _ in p["objects"].most_common(25)],
            }
            for name, p in sorted(places.items(), key=lambda kv: -len(kv[1]["reels"]))
        },
        "caveat": "Colours are approximate hex guesses from the vision model, not sampled pixels.",
    }
    C.write_json(os.path.join(C.LIB_DIR, "places_verified.json"), out)
    print(f"[Audit] real blueprints: {len(real)} | fabricated fallbacks ignored: {len(fake)} | "
          f"verified places: {len(out['places'])}", flush=True)


if __name__ == "__main__":
    main()
