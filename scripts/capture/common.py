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
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


# ---- providers: Gemini (direct) and OpenRouter (free vision models). Either key alone is enough.
import threading

_TL = threading.local()          # per-thread: preferred provider order + last model that answered
DEAD: set = set()                # (provider, model) pairs that are out of daily quota / not found: skipped for the whole run
_OR_CACHE: list | None = None
OR_URL = "https://openrouter.ai/api/v1"
UA = {"User-Agent": "craftee-vault-capture/1.0 (+https://github.com/Alpha2244/craftee-reference-vault)", "Accept": "application/json"}


def any_key() -> bool:
    return any(os.environ.get(k, "").strip() for k in
               ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN"))


def last_model() -> str:
    return getattr(_TL, "last", "unknown")


def set_provider_order(order: list[str]) -> None:
    _TL.order = order


def provider_order() -> list[str]:
    if getattr(_TL, "order", None):
        return _TL.order
    raw = os.environ.get("PROVIDER_ORDER", "groq,openrouter,cloudflare,gemini")
    return [x.strip() for x in raw.split(",") if x.strip()]


def openrouter_models() -> list[str]:
    """Free vision-capable models, discovered live (the free list changes often). Override with OPENROUTER_MODELS."""
    global _OR_CACHE
    raw = os.environ.get("OPENROUTER_MODELS", "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    if _OR_CACHE is not None:
        return _OR_CACHE
    found: list[str] = []
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{OR_URL}/models", headers=UA), timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data", [])
        vision = [m for m in data if str(m.get("id", "")).endswith(":free")
                  and "image" in ((m.get("architecture") or {}).get("input_modalities") or [])]
        vision.sort(key=lambda m: -(m.get("context_length") or 0))
        found = [m["id"] for m in vision][:6]
        if any(m.get("id") == "openrouter/free" for m in data):   # the router picks a free vision model by itself
            found.insert(0, "openrouter/free")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        print(f"[OpenRouter] could not list models: {e}", flush=True)
    _OR_CACHE = found
    print(f"[OpenRouter] free vision models: {found}", flush=True)
    return found


GROQ_URL = "https://api.groq.com/openai/v1"
MAX_IMAGES = {"groq": 3}          # Groq accepts at most 3 images per request; bigger batches skip that provider
_GROQ_CACHE: list | None = None
_VISION_HINT = re.compile(r"scout|maverick|vision|qwen|llama-4|pixtral|gemma|-vl|vl-|kimi", re.I)
_NOT_CHAT = re.compile(r"whisper|tts|guard|safeguard|embed|prompt-guard|orpheus|compound", re.I)


def groq_models() -> list[str]:
    """Groq has no 'vision' flag in its model list, so pick likely vision models by name; models that refuse images are
    marked dead after one failed try. Override with GROQ_MODELS."""
    global _GROQ_CACHE
    raw = os.environ.get("GROQ_MODELS", "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    if _GROQ_CACHE is not None:
        return _GROQ_CACHE
    found: list[str] = []
    try:
        req = urllib.request.Request(f"{GROQ_URL}/models", headers={**UA, "Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "").strip()})
        with urllib.request.urlopen(req, timeout=30) as resp:
            ids = [m.get("id", "") for m in json.loads(resp.read().decode("utf-8")).get("data", [])]
        found = [i for i in ids if _VISION_HINT.search(i) and not _NOT_CHAT.search(i)]
        found.sort(key=lambda i: (0 if re.search(r"scout|vision|vl", i, re.I) else 1, i))
        found = found[:6]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        print(f"[Groq] could not list models: {e}", flush=True)
    if not found:
        found = ["meta-llama/llama-4-scout-17b-16e-instruct", "meta-llama/llama-4-maverick-17b-128e-instruct"]
    _GROQ_CACHE = found
    print(f"[Groq] candidate vision models: {found}", flush=True)
    return found


def cloudflare_models() -> list[str]:
    raw = os.environ.get("CLOUDFLARE_MODELS", "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    return ["@cf/mistralai/mistral-small-3.1-24b-instruct", "@cf/google/gemma-4-26b-a4b-it"]


def cloudflare_ready() -> bool:
    return bool(os.environ.get("CLOUDFLARE_API_TOKEN", "").strip() and os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip())


class _Fail(Exception):
    def __init__(self, msg, retry=None, dead=False):
        super().__init__(msg)
        self.retry, self.dead = retry, dead


def _http_fail(provider: str, model: str, e: urllib.error.HTTPError) -> _Fail:
    err = e.read().decode("utf-8", errors="ignore")
    msg = f"{provider}:{model} HTTP {e.code}: {err[:200]}"
    print(f"[Vision] {msg[:240]}", flush=True)
    daily = e.code == 429 and re.search(r"PerDay|per day|per-day|daily|free-models-per-day", err, re.IGNORECASE)
    if daily or e.code in (400, 401, 403, 404, 413):   # 413 = request can never fit this model's token limit
        return _Fail(msg, dead=True)
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err)
    retry = float(m.group(1)) + 1.0 if m else (15.0 if e.code == 429 else 8.0)
    return _Fail(msg, retry=min(65.0, retry) if e.code in (429, 503, 502, 500) else None)


def _post(url: str, headers: dict, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={**UA, **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _try_gemini(key: str, model: str, prompt: str, images: list[str], temperature: float):
    parts = [{"text": prompt}] + [{"inline_data": {"mime_type": "image/jpeg", "data": _b64(p)}} for p in images]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    data = _post(url, {"Content-Type": "application/json"},
                 {"contents": [{"parts": parts}], "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}})
    return extract_json_safely(data["candidates"][0]["content"]["parts"][0]["text"])


def _try_openai(provider: str, base: str, key: str, model: str, prompt: str, images: list[str], temperature: float):
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(p)}} for p in images]
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if provider == "openrouter":
        headers.update({"HTTP-Referer": "https://github.com/Alpha2244/craftee-reference-vault", "X-Title": "craftee vault capture"})
    data = _post(f"{base}/chat/completions", headers,
                 {"model": model, "messages": [{"role": "user", "content": content}], "temperature": temperature, "max_tokens": 8000})
    if isinstance(data, dict) and data.get("error"):            # some providers answer 200 with an error body
        code = (data["error"] or {}).get("code") if isinstance(data["error"], dict) else None
        raise _Fail(f"{provider}:{model} error {code}: {str(data['error'])[:160]}",
                    retry=10.0 if code in (429, 502, 503) else None, dead=code in (400, 401, 403, 404))
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
    if not text or not str(text).strip():
        raise _Fail(f"{provider}:{model} returned an empty answer", retry=None)
    return extract_json_safely(text)


def call_gemini(api_key: str, prompt: str, image_paths: list[str], temperature: float = 0.2):
    """One multimodal call using whichever providers have a key (name kept for the existing scripts).

    Round 1 tries every (provider, model) once WITHOUT waiting, so a rate-limited provider immediately hands over to the
    other one. Only if everything is limited does it wait (Google's own retry delay) and go round again, within a time budget.
    Models out of daily quota are skipped for the rest of the run. No invented fallback: raises RuntimeError if all fail.
    """
    keys = {"gemini": (api_key or os.environ.get("GEMINI_API_KEY", "")).strip(),
            "openrouter": os.environ.get("OPENROUTER_API_KEY", "").strip(),
            "groq": os.environ.get("GROQ_API_KEY", "").strip(),
            "cloudflare": os.environ.get("CLOUDFLARE_API_TOKEN", "").strip() if cloudflare_ready() else ""}
    budget = float(os.environ.get("GEMINI_CALL_BUDGET_SEC", "150"))
    started = time.time()
    last_err = "no provider with a key"
    for rnd in range(3):
        waits = []
        for provider in provider_order():
            key = keys.get(provider)
            if not key:
                continue
            if len(image_paths) > MAX_IMAGES.get(provider, 99):
                continue
            models_ = {"gemini": models, "openrouter": openrouter_models, "groq": groq_models,
                       "cloudflare": cloudflare_models}.get(provider, lambda: [])()
            for model in models_:
                if (provider, model) in DEAD:
                    continue
                if time.time() - started > budget:
                    raise RuntimeError(f"Vision providers busy/limited for over {int(budget)}s. Last error: {last_err}")
                try:
                    if provider == "gemini":
                        out = _try_gemini(key, model, prompt, image_paths, temperature)
                    else:
                        base = {"openrouter": OR_URL, "groq": GROQ_URL, "cloudflare":
                                f"https://api.cloudflare.com/client/v4/accounts/{os.environ.get('CLOUDFLARE_ACCOUNT_ID', '').strip()}/ai/v1"}[provider]
                        out = _try_openai(provider, base, key, model, prompt, image_paths, temperature)
                    _TL.last = f"{provider}:{model}"
                    return out
                except urllib.error.HTTPError as e:
                    f = _http_fail(provider, model, e)
                except _Fail as fail:
                    f = fail          # Python deletes the 'as' name after the block, so keep our own copy
                except Exception as e:  # noqa: BLE001 - any odd reply from one model must only skip that model
                    f = _Fail(f"{provider}:{model} {type(e).__name__}: {e}", retry=3.0)
                last_err = str(f)
                if f.dead:
                    DEAD.add((provider, model))
                elif f.retry:
                    waits.append(f.retry)
        if not waits:
            break
        wait = min(65.0, min(waits))      # the shortest hint = when the first model is likely usable again
        if time.time() - started + wait > budget:
            break
        print(f"[Vision] everything limited; waiting {wait:.0f}s (round {rnd + 1}/3)", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"All vision providers failed. Last error: {last_err}")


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
