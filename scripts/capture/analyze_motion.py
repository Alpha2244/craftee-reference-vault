"""Motion timelines: how characters actually move inside a cut (path, speed, pose change, mouth, camera follow).

Needs the dense ~4 fps frames (68 reels) and a finished cut analysis for the reel (so character labels are known).
For each cut of >= 0.75 s it builds ONE filmstrip image (up to 4 frames: start -> end) and asks Gemini to describe
the movement. Numbers (start/end position and size on a 0-1 screen scale) let us compute real speeds later.

Costly, so it is capped: MOTION_TOTAL_REELS (default 25) reels overall, MOTION_REELS_PER_RUN (default 4) per run,
most-viewed reels first. Resumable. No fake data on failure.

Env: GEMINI_API_KEY, MOTION_REELS_PER_RUN, MOTION_TOTAL_REELS, MOTION_CUTS_PER_CALL (4), CALL_COOLDOWN_SEC (12)
"""
from __future__ import annotations

import glob
import os
import sys
import time

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SCHEMA = 1
MOVES = ["stationary", "walk", "run", "jump", "fall", "slide_glide", "fly_float", "spin", "shake_tremble", "teleport_pop",
         "crawl", "dance", "fight_hit", "sit_down", "stand_up", "turn", "other"]
DIRS = ["none", "left", "right", "toward_camera", "away_from_camera", "up", "down", "diagonal", "other"]
SPEEDS = ["none", "slow", "normal", "fast", "very_fast"]


def dense_frames(reel: str):
    frames = sorted(glob.glob(os.path.join(C.FRAMES_DIR, reel, "frame_*.jpg")))
    dur = C.reel_duration(reel)
    if len(frames) < 8 or dur <= 0:
        return None, 0.0
    fps = len(frames) / dur
    return frames, (4.0 if abs(fps - 4.0) < 0.5 else fps)


def filmstrip(frames: list[str], fps: float, cut: dict, out_path: str):
    """Up to 4 evenly spaced frames of the cut side by side, each labelled with its time offset."""
    idx = [i for i in range(len(frames)) if cut["t0"] - 1e-6 <= i / fps < cut["t1"] - 1e-6]
    if len(idx) < 3:
        return False
    pick = sorted({idx[0], idx[len(idx) // 3], idx[(2 * len(idx)) // 3], idx[-1]})
    panels = []
    for i in pick:
        with Image.open(frames[i]) as im:
            im = im.convert("RGB").resize((180, 320))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 62, 13], fill=(0, 0, 0))
        d.text((2, 1), f"+{i / fps - cut['t0']:.2f}s", fill=(255, 255, 0))
        panels.append(im)
    strip = Image.new("RGB", (180 * len(panels), 320))
    for k, im in enumerate(panels):
        strip.paste(im, (k * 180, 0))
    C.ensure_dir(os.path.dirname(out_path))
    strip.save(out_path, "JPEG", quality=80)
    return True


def build_prompt(batch: list[dict], cuts_info: dict) -> str:
    lines = []
    for i, c in enumerate(batch):
        info = cuts_info.get(c["cut_index"], {})
        who = ", ".join(f"{ch['label']} (box at first frame {ch['box']})" for ch in info.get("characters", [])[:2]) or "no tracked characters"
        lines.append(f"  Image {i + 1} = cut_index {c['cut_index']}, lasts {c['dur']:.1f}s. Characters: {who}")
    return f"""Each image is a FILMSTRIP of one camera cut from a vertical Roblox animation: up to 4 frames, left to right in time,
each tagged with its time offset. Describe how the main character(s) MOVE across the strip.
{chr(10).join(lines)}

Positions are on a 0-1 scale of a single frame: x 0=left 1=right, y 0=top 1=bottom. height is the character's visible
height divided by frame height. Describe only what is visible; use null when you cannot tell.
Allowed values:
  movement: {' | '.join(MOVES)}
  direction: {' | '.join(DIRS)}
  speed: {' | '.join(SPEEDS)}

Return ONE JSON object, nothing else:
{{"cuts": [ {{"cut_index": int,
  "camera_follows_subject": true|false,
  "characters": [ {{"label": str, "start": {{"x": num, "y": num, "height": num}}, "end": {{"x": num, "y": num, "height": num}},
     "movement": str, "direction": str, "speed": str, "pose_start": "<=8 words", "pose_end": "<=8 words",
     "mouth_moving": true|false|null, "note": "<=12 words about anything special (bounce, squash, overshoot, anticipation)"}} ] }} ]}}
One entry per image, in order, at most 2 characters per cut."""


def snap(v, allowed):
    if v is None:
        return None
    s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
    return s if s in allowed else "other"


def num(v):
    try:
        f = float(v)
        return round(max(0.0, min(1.0, f)), 3)
    except (TypeError, ValueError):
        return None


def pos(p):
    if not isinstance(p, dict):
        return None
    out = {"x": num(p.get("x")), "y": num(p.get("y")), "height": num(p.get("height"))}
    return out if out["x"] is not None and out["y"] is not None else None


def clean_entry(e: dict, cut: dict) -> dict:
    chars = []
    for ch in (e.get("characters") or [])[:2]:
        if not isinstance(ch, dict):
            continue
        chars.append({
            "label": str(ch.get("label") or "unknown")[:40].replace(" ", "_"),
            "start": pos(ch.get("start")), "end": pos(ch.get("end")),
            "movement": snap(ch.get("movement"), MOVES), "direction": snap(ch.get("direction"), DIRS),
            "speed": snap(ch.get("speed"), SPEEDS),
            "pose_start": str(ch.get("pose_start") or "")[:60], "pose_end": str(ch.get("pose_end") or "")[:60],
            "mouth_moving": ch.get("mouth_moving") if isinstance(ch.get("mouth_moving"), bool) else None,
            "note": str(ch.get("note") or "")[:100],
        })
    return {"cut_index": cut["cut_index"], "t0": cut["t0"], "dur": cut["dur"],
            "camera_follows_subject": e.get("camera_follows_subject") if isinstance(e.get("camera_follows_subject"), bool) else None,
            "characters": chars}


def analyze_reel(api_key: str, reel: str, per_call: int, cooldown: float) -> str:
    frames, fps = dense_frames(reel)
    cuts_state = C.read_json(os.path.join(C.CUTS_DIR, f"{reel}.json"), None)
    if not frames or not cuts_state:
        return "skipped"
    cuts_info = {c["cut_index"]: c for c in cuts_state["cuts"]}
    cuts = [c for c in (C.read_json(os.path.join(C.FRAMES_DIR, reel, "cuts.json"), []) or []) if c["dur"] >= 0.75]
    out_path = os.path.join(C.MOTION_TL_DIR, f"{reel}.json")
    state = C.read_json(out_path, None)
    if not state or state.get("schema") != SCHEMA:
        state = {"reel_id": reel, "schema": SCHEMA, "complete": False, "cuts": []}
    done = {c["cut_index"] for c in state["cuts"]}
    todo = [c for c in cuts if c["cut_index"] not in done]

    tmp = os.path.join(C.VAULT, "_tmp_strips", reel)
    for i in range(0, len(todo), per_call):
        batch, paths = [], []
        for c in todo[i:i + per_call]:
            p = os.path.join(tmp, f"strip_{c['cut_index']:03d}.jpg")
            if filmstrip(frames, fps, c, p):
                batch.append(c); paths.append(p)
            else:
                state["cuts"].append({"cut_index": c["cut_index"], "t0": c["t0"], "dur": c["dur"], "skipped": "too_few_frames", "characters": []})
        if not batch:
            continue
        try:
            data = C.call_gemini(api_key, build_prompt(batch, cuts_info), paths)
        except RuntimeError as e:
            print(f"[Motion] {reel}: stopping early, {e}", flush=True)
            C.write_json(out_path, state)
            return "partial"
        returned = {}
        for e in (data.get("cuts") if isinstance(data, dict) else None) or []:
            try:
                returned[int(e.get("cut_index", -1))] = e
            except (TypeError, ValueError, AttributeError):
                continue
        for pos_i, c in enumerate(batch):
            e = returned.get(c["cut_index"])
            if e is None and len(returned) == len(batch):
                e = (data.get("cuts") or [])[pos_i]
            if e is not None:
                state["cuts"].append(clean_entry(e, c))
                state["cuts"][-1]["model_used"] = C.last_model()
        state["cuts"].sort(key=lambda c: c["cut_index"])
        C.write_json(out_path, state)
        time.sleep(cooldown)

    state["complete"] = all(c["cut_index"] in {x["cut_index"] for x in state["cuts"]} for c in cuts)
    C.write_json(out_path, state)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return "complete" if state["complete"] else "partial"


def pick_reels(limit: int, total_cap: int) -> list[str]:
    have = {os.path.splitext(os.path.basename(p))[0]: C.read_json(p, {}) for p in glob.glob(os.path.join(C.MOTION_TL_DIR, "*.json"))}
    started = len(have)
    cands = []
    for reel in C.reel_ids():
        cs = C.read_json(os.path.join(C.CUTS_DIR, f"{reel}.json"), None)
        if not cs or not cs.get("complete"):
            continue
        if have.get(reel, {}).get("complete"):
            continue
        frames, _ = dense_frames(reel)
        if not frames:
            continue
        meta = C.read_json(os.path.join(C.VAULT, "raw_meta", f"{reel}.json"), {}) or {}
        cands.append((reel not in have, -(meta.get("views") or 0), reel))   # unfinished ones first, then most viewed
    cands.sort(key=lambda t: (not t[0], t[1], t[2]))
    picked = []
    for _, _, reel in cands:
        if len(picked) >= limit:
            break
        if reel not in have and started + sum(1 for r in picked if r not in have) >= total_cap:
            continue
        picked.append(reel)
    return picked


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not C.any_key():
        print("[Motion] neither GEMINI_API_KEY nor OPENROUTER_API_KEY is set; nothing analysed.", flush=True)
        return 0
    limit = int(os.environ.get("MOTION_REELS_PER_RUN", "4"))
    total = int(os.environ.get("MOTION_TOTAL_REELS", "25"))
    per_call = int(os.environ.get("MOTION_CUTS_PER_CALL", "4"))
    cooldown = float(os.environ.get("CALL_COOLDOWN_SEC", "12"))
    reels = pick_reels(limit, total)
    if not reels:
        print("[Motion] no eligible reels yet (needs a complete cut analysis + dense frames).", flush=True)
    failures = 0
    for reel in reels:
        status = analyze_reel(api_key, reel, per_call, cooldown)
        print(f"[Motion] {reel}: {status}", flush=True)
        failures = failures + 1 if status == "partial" else 0
        if failures >= 3:
            print("[Motion] 3 reels in a row hit API trouble; stopping this run. Progress is saved.", flush=True)
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
