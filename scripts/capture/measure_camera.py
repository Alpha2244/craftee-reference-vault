"""Measure real camera motion and subject motion for every cut, with OpenCV (no AI, no API key).

For each reel it walks consecutive frames INSIDE one cut, tracks features, fits a similarity transform
(pan / tilt / zoom) and then measures how much is still moving after the camera motion is removed
(that is the characters / props moving).

Sources, best first:
  --video   re-uses vault/raw/<reel>.mp4 (present only when a harvest run just downloaded them) at 12 fps
  default   the dense ~4 fps frames already stored in vault/frames/<reel>/frame_*.jpg (68 of 105 reels)
Reels with neither are skipped (they only have one still per cut, so nothing can be measured).

Output: vault/camera/<reel>.json
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WORK_W = 270  # analysis width; height follows (9:16 -> 480)

# Label thresholds. Rates are per second. Tuned on the reference reels; override with --calibrate output.
ZOOM_SLOW, ZOOM_RATE, ZOOM_FAST = 0.03, 0.10, 0.45     # scale change per second (log)
PAN_SLOW, PAN_RATE, PAN_FAST = 0.03, 0.10, 0.45        # fraction of frame width per second
TILT_SLOW, TILT_RATE, TILT_FAST = 0.025, 0.07, 0.35    # fraction of frame height per second
SCENE_FLOW = 0.04   # median picture movement (fraction of width per second) not explained by pan/zoom
MIN_INLIER = 0.30   # flow variance explained by camera motion; below = subjects dominate the frame


def load_gray(path: str):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    h, w = im.shape
    return cv2.resize(im, (WORK_W, int(round(h * WORK_W / w))), interpolation=cv2.INTER_AREA)


def estimate_pair(prev, cur):
    """Dense optical flow -> robust (IRLS) pan / zoom / roll fit -> leftover subject motion.

    Roblox scenes have big flat walls, so corner tracking locks onto the characters and mistakes their
    movement for camera movement. Dense flow over the whole frame lets the static background outvote them.
    """
    sp = cv2.resize(prev, (WORK_W // 2, prev.shape[0] // 2), interpolation=cv2.INTER_AREA)
    sc = cv2.resize(cur, (WORK_W // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(sp, sc, None, 0.5, 4, 15, 3, 5, 1.2, 0)
    h, w = sp.shape
    ys, xs = np.mgrid[0:h:3, 0:w:3]
    gh, gw = ys.shape
    xr = (xs.ravel() - w / 2.0).astype(np.float64)
    yr = (ys.ravel() - h / 2.0).astype(np.float64)
    u = flow[ys.ravel(), xs.ravel(), 0].astype(np.float64)
    v = flow[ys.ravel(), xs.ravel(), 1].astype(np.float64)

    # u = tx + s*x - r*y ; v = ty + r*x + s*y   (similarity: pan, zoom, roll)
    n = len(xr)
    A = np.zeros((2 * n, 4)); y = np.zeros(2 * n)
    A[:n, 0] = 1; A[:n, 2] = xr; A[:n, 3] = -yr; y[:n] = u
    A[n:, 1] = 1; A[n:, 2] = yr; A[n:, 3] = xr;  y[n:] = v
    wt = np.ones(2 * n)
    theta = np.zeros(4)
    for _ in range(6):  # Cauchy-weighted least squares: moving characters get down-weighted
        sw = np.sqrt(wt)
        theta, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        res = y - A @ theta
        wt = 1.0 / (1.0 + (res / 0.7) ** 2)
    tx, ty, s, _r = theta
    res = y - A @ theta
    res_mag = np.hypot(res[:n], res[n:])
    flow_mag = np.hypot(u, v)

    energy = float(np.mean(flow_mag ** 2))
    explained = 1.0 - float(np.mean(res_mag ** 2)) / energy if energy > 1e-6 else 1.0
    moving = (res_mag > 2.5).reshape(gh, gw).astype(np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return {"tx": float(tx) / w, "ty": float(ty) / h, "scale": 1.0 + float(s),
            "inlier": max(0.0, min(1.0, explained)), "changed": float(moving.mean()),
            "flow": float(np.median(flow_mag)) / w}


def _tier(rate: float, slow: float, normal: float, fast: float) -> str:
    a = abs(rate)
    if a >= fast:
        return "fast_"
    if a >= normal:
        return ""
    if a >= slow:
        return "slow_"
    return None


def label_motion(tx_rate: float, ty_rate: float, zoom_rate: float, inlier: float, flow_rate: float = 0.0) -> str:
    """One dominant move (with a speed tier: slow_ / plain / fast_), plus any other axis that is clearly strong.

    Weak secondary drift is ignored on purpose - at 4 fps it is mostly noise and made labels unreadable.
    """
    axes = [
        (abs(zoom_rate) / ZOOM_RATE, zoom_rate, ZOOM_SLOW, ZOOM_RATE, ZOOM_FAST, "push_in", "pull_out"),
        (abs(tx_rate) / PAN_RATE, tx_rate, PAN_SLOW, PAN_RATE, PAN_FAST, "pan_left", "pan_right"),
        (abs(ty_rate) / TILT_RATE, ty_rate, TILT_SLOW, TILT_RATE, TILT_FAST, "tilt_up", "tilt_down"),
    ]
    axes.sort(key=lambda a: a[0], reverse=True)
    parts = []
    for rank, (_, rate, slow, normal, fast, pos, neg) in enumerate(axes):
        tier = _tier(rate, slow, normal, fast)
        if tier is None:
            continue
        if rank > 0 and tier == "slow_":
            continue  # keep only the dominant slow drift
        parts.append(tier + (pos if rate > 0 else neg))
    if parts:
        return "+".join(parts)
    if flow_rate > SCENE_FLOW:
        return "drift_or_parallax"  # whole picture moves but not like a simple pan/zoom (dolly, sway, handheld)
    if inlier < MIN_INLIER:
        return "subject_dominant"  # camera barely moves but the frame is full of independent motion
    return "static"


def analyze_reel(reel: str, frames: list[str], fps: float, source: str) -> dict:
    cuts = C.read_json(os.path.join(C.FRAMES_DIR, reel, "cuts.json"), []) or []
    dt = 1.0 / fps
    grays = [None] * len(frames)

    def gray(i):
        if grays[i] is None:
            grays[i] = load_gray(frames[i])
        return grays[i]

    out_cuts = []
    for cut in cuts:
        t0, t1 = float(cut["t0"]), float(cut["t1"])
        idx = [i for i in range(len(frames)) if t0 - 1e-6 <= i * dt < t1 - 1e-6]
        pairs = []
        for a, b in zip(idx, idx[1:]):
            ga, gb = gray(a), gray(b)
            if ga is None or gb is None or ga.shape != gb.shape:
                continue
            r = estimate_pair(ga, gb)
            if r:
                pairs.append(r)
        entry = {"cut_index": cut["cut_index"], "t0": t0, "t1": t1, "dur": round(t1 - t0, 3), "n_pairs": len(pairs)}
        if len(idx) >= 3:   # how the cut starts: a white flash or a fade up from dark shows as a brightness jump
            lum = [float(gray(i).mean()) for i in idx[:4] if gray(i) is not None]
            if len(lum) >= 3 and np.median(lum[1:]) > 1:
                ratio = lum[0] / float(np.median(lum[1:]))
                entry["start_brightness_ratio"] = round(ratio, 2)
                entry["transition_in"] = "flash" if ratio > 1.35 else ("fade_from_dark" if ratio < 0.6 else "cut")
        if len(pairs) < 1:
            entry["camera"] = "unmeasured"
            out_cuts.append(entry)
            continue
        elapsed = len(pairs) * dt
        # median per-pair rates: one bad pair (a whip-pan, a flash) can't invent a camera move
        tx_rate = float(np.median([p["tx"] for p in pairs])) / dt
        ty_rate = float(np.median([p["ty"] for p in pairs])) / dt
        zoom_rate = float(np.median([math.log(max(p["scale"], 1e-6)) for p in pairs])) / dt
        zoom_total = math.exp(zoom_rate * elapsed)
        inlier = float(np.mean([p["inlier"] for p in pairs]))
        flow_rate = float(np.median([p["flow"] for p in pairs])) / dt
        jit_x = float(np.std([p["tx"] for p in pairs])) if len(pairs) > 2 else 0.0
        jit_y = float(np.std([p["ty"] for p in pairs])) if len(pairs) > 2 else 0.0
        entry.update({
            "camera": label_motion(tx_rate, ty_rate, zoom_rate, inlier, flow_rate),
            "scene_flow_per_s": round(flow_rate, 4),
            "pan_x_per_s": round(tx_rate, 4),
            "pan_y_per_s": round(ty_rate, 4),
            "zoom_per_s": round(zoom_rate, 4),
            "total_zoom": round(zoom_total, 3),
            "jitter": round(jit_x + jit_y, 4),
            "tracking_inlier": round(inlier, 3),
            "subject_motion": round(float(np.mean([p["changed"] for p in pairs])), 4),
        })
        out_cuts.append(entry)

    measured = [c for c in out_cuts if c["camera"] != "unmeasured"]
    labels: dict[str, int] = {}
    for c in measured:
        labels[c["camera"]] = labels.get(c["camera"], 0) + 1
    return {
        "reel_id": reel,
        "version": 2,
        "source": source,
        "fps": round(fps, 2),
        "cuts_total": len(out_cuts),
        "cuts_measured": len(measured),
        "camera_label_counts": labels,
        "cuts": out_cuts,
    }


def dense_frames(reel: str):
    frames = sorted(glob.glob(os.path.join(C.FRAMES_DIR, reel, "frame_*.jpg")))
    dur = C.reel_duration(reel)
    if len(frames) < 8 or dur <= 0:
        return None, 0.0
    fps = len(frames) / dur
    if abs(fps - 4.0) < 0.5:
        fps = 4.0  # the extractor samples at exactly 4 fps; absorb rounding
    return frames, fps


def video_frames(mp4: str, tmp: str, fps: int = 12):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"fps={fps},scale={WORK_W}:-2", "-q:v", "4",
         os.path.join(tmp, "f_%05d.jpg")],
        check=True,
    )
    return sorted(glob.glob(os.path.join(tmp, "f_*.jpg"))), float(fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true", help="use vault/raw/*.mp4 at 12 fps when present")
    ap.add_argument("--reels", default="", help="comma separated reel ids (default all)")
    ap.add_argument("--force", action="store_true", help="re-measure reels that already have output")
    args = ap.parse_args()

    only = {r for r in args.reels.split(",") if r}
    done = skipped = 0
    for reel in C.reel_ids():
        if only and reel not in only:
            continue
        out_path = os.path.join(C.CAMERA_DIR, f"{reel}.json")
        existing = C.read_json(out_path, None)
        mp4 = os.path.join(C.RAW_DIR, f"{reel}.mp4")
        use_video = args.video and os.path.exists(mp4)
        if existing and existing.get("version") == 2 and not args.force and not (use_video and existing.get("source") != "video_12fps"):
            continue
        tmp = None
        try:
            if use_video:
                tmp = tempfile.mkdtemp(prefix="cam_")
                frames, fps = video_frames(mp4, tmp)
                source = "video_12fps"
            else:
                frames, fps = dense_frames(reel)
                source = "frames_4fps"
            if not frames:
                skipped += 1
                continue
            result = analyze_reel(reel, frames, fps, source)
            C.write_json(out_path, result)
            done += 1
            print(f"[Camera] {reel}: {result['cuts_measured']}/{result['cuts_total']} cuts measured ({source}) "
                  f"{result['camera_label_counts']}", flush=True)
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
    print(f"[Camera] done={done} skipped_no_frames={skipped}", flush=True)


if __name__ == "__main__":
    main()
