"""Shared helpers for the capture upgrade (paths, Gemini calls, cropping, safe JSON).

Everything resolves paths from VAULT_DIR (default: ./vault) so the scripts run from the repo root,
both locally and inside GitHub Actions.
"""
from __future__ import annotations

import base64
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request

from PIL import Image

VAULT = os.path.abspath(os.environ.get("VAULT_DIR", "vault"))
FRAMES_DIR = os.path.join(VAULT, "frames")
TRANS_DIR = os.path.join(VAULT, "transcripts")
BLUEPRINT_DIR = os.path.join(VAULT, "blueprints")
RAW_DIR = os.path.join(VAULT, "raw")

CAMERA_DIR = os.path.join(VAULT, "camera")              # measured camera motion per reel (OpenCV)
CUTS_DIR = os.path.join(VAULT, "cuts_analysis")         # per-cut vision analysis per reel (Gemini)
CHAR_DIR = os.path.join(VAULT, "characters")            # cropped character references
EXPR_DIR = os.path.join(VAULT, "expressions")           # cropped face references
MOTION_DIR = os.path.join(VAULT, "motion_refs")         # cropped action references
BG_DIR = os.path.join(VAULT, "backgrounds")             # clean background reference frames
MOTION_TL_DIR = os.path.join(VAULT, "motion_timelines")  # per-cut movement paths (Gemini, filmstrips)
FX_DIR = os.path.join(VAULT, "effects_refs")            # cropped visual-effect references
LIB_DIR = os.path.join(VAULT, "libraries")              # aggregated libraries (the skill reads these)

# Same model list the existing analyzer uses; override with GEMINI_MODELS="a,b,c".
DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-argon",
]


def models() -> list[str]:
    raw = os.environ.get("GEMINI_MODELS", "").strip()
    return [m.strip() for m in raw.split(",") if m.strip()] if raw else list(DEFAULT_MODELS)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: str, obj) -> None:
    """Atomic write so a killed job never leaves a half-written file."""
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def reel_ids() -> list[str]:
    ids = [os.path.basename(p.rstrip("/\\")) for p in glob.glob(os.path.join(FRAMES_DIR, "*/"))]
    return sorted(i for i in ids if os.path.exists(os.path.join(FRAMES_DIR, i, "cuts.json")))


def reel_duration(reel: str) -> float:
    tr = read_json(os.path.join(TRANS_DIR, f"{reel}.json"), {}) or {}
    return float(tr.get("duration") or 0.0)


def blueprint_is_vision(reel: str) -> bool:
    """True only for blueprints written by a real vision pass (not the offline fallback)."""
    bp = read_json(os.path.join(BLUEPRINT_DIR, f"{reel}.json"), {}) or {}
    return bp.get("analysis_mode") != "offline_deterministic_fallback" and bool(bp.get("model_used"))


# ---------------------------------------------------------------- Gemini
def extract_json_safely(raw_text: str):
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def call_gemini(api_key: str, prompt: str, image_paths: list[str], temperature: float = 0.2):
    """One multimodal call. Tries each model in turn; backs off on 429/503. Raises RuntimeError if all fail.

    Unlike the old analyzer there is NO invented fallback: if the API fails, the caller records nothing.
    """
    parts = [{"text": prompt}]
    for p in image_paths:
        with open(p, "rb") as f:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(f.read()).decode("ascii")}})
    body = json.dumps({
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }).encode("utf-8")

    last_err = "no model tried"
    budget = float(os.environ.get("GEMINI_CALL_BUDGET_SEC", "150"))   # never spend longer than this on one batch
    started = time.time()
    for model in models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(2):
            if time.time() - started > budget:
                raise RuntimeError(f"Gemini busy/limited for over {int(budget)}s. Last error: {last_err}")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return extract_json_safely(text)
            except urllib.error.HTTPError as e:
                err = e.read().decode("utf-8", errors="ignore")
                last_err = f"{model} HTTP {e.code}: {err[:200]}"
                print(f"[Gemini] {last_err[:230]}", flush=True)
                if e.code == 429 and re.search(r"PerDay|per day|daily", err, re.IGNORECASE):
                    break                      # this model's DAILY quota is gone: waiting is useless, try the next model
                if e.code in (429, 503) and attempt == 0:
                    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err)
                    wait = min(65.0, float(m.group(1)) + 1.0) if m else (15.0 if e.code == 429 else 8.0)
                    print(f"[Gemini] waiting {wait:.0f}s then retrying {model} once", flush=True)
                    time.sleep(wait)
                    continue
                break  # 400/403/404 or second failure: next model
            except (KeyError, IndexError, json.JSONDecodeError, urllib.error.URLError, TimeoutError) as e:
                last_err = f"{model} {type(e).__name__}: {e}"
                if attempt == 0:
                    time.sleep(5)
                    continue
                break
    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


# ---------------------------------------------------------------- boxes / crops
def clean_box(box):
    """Gemini boxes are [ymin, xmin, ymax, xmax] on a 0-1000 scale. Returns a valid box or None."""
    try:
        y0, x0, y1, x1 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    y0, y1 = sorted((max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))))
    x0, x1 = sorted((max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))))
    if (y1 - y0) < 15 or (x1 - x0) < 15:
        return None
    return [round(y0, 1), round(x0, 1), round(y1, 1), round(x1, 1)]


def crop_box(src: str, box, out_path: str, pad: float = 0.08, max_side: int = 320) -> bool:
    box = clean_box(box)
    if not box:
        return False
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            y0, x0, y1, x1 = box
            px, py = (x1 - x0) * pad, (y1 - y0) * pad
            l = max(0, int((x0 - px) / 1000 * w)); r = min(w, int((x1 + px) / 1000 * w))
            t = max(0, int((y0 - py) / 1000 * h)); b = min(h, int((y1 + py) / 1000 * h))
            if r - l < 8 or b - t < 8:
                return False
            c = im.crop((l, t, r, b))
            c.thumbnail((max_side, max_side))
            ensure_dir(os.path.dirname(out_path))
            c.save(out_path, "JPEG", quality=80)
            return True
    except OSError:
        return False


def median(values: list[float]) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def mode(values: list):
    vals = [v for v in values if v not in (None, "", "unknown")]
    if not vals:
        return None
    counts: dict = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]
