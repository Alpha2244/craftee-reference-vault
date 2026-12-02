import glob
import json
import math
import os
import re
import subprocess
from PIL import Image, ImageDraw

RAW_DIR = os.path.abspath("vault/raw")
TRANS_DIR = os.path.abspath("vault/transcripts")
FRAMES_DIR = os.path.abspath("vault/frames")
CORPUS_PATH = os.path.abspath("vault/master_script_corpus.json")


def probe_duration(mp4_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            mp4_path,
        ],
        text=True,
    ).strip()
    return float(out)


def build_cut_sheets(
    cut_frames: list[str], cuts_meta: list[dict], out_dir: str, cols: int = 4, thumb_w: int = 270, thumb_h: int = 480
) -> list[str]:
    """Packs ONLY unique camera-cut frames onto clean contact sheets (typically 1 sheet per Reel)."""
    for old_sheet in glob.glob(os.path.join(out_dir, "sheet_*.jpg")):
        os.remove(old_sheet)

    if not cut_frames:
        return []

    per_sheet = 16  # 4x4 grid fits up to 16 unique scene cuts on ONE single sheet
    total_sheets = math.ceil(len(cut_frames) / per_sheet)
    created_sheets = []

    for s_idx in range(total_sheets):
        batch = cut_frames[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        sheet_rows = math.ceil(len(batch) / cols)
        sheet = Image.new("RGB", (cols * thumb_w, sheet_rows * thumb_h), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)

        for local_i, fp in enumerate(batch):
            global_i = s_idx * per_sheet + local_i
            t0 = cuts_meta[global_i]["t0"] if global_i < len(cuts_meta) else 0.0
            try:
                with Image.open(fp) as im:
                    im_resized = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                    r, c = divmod(local_i, cols)
                    x0, y0 = c * thumb_w, r * thumb_h
                    sheet.paste(im_resized, (x0, y0))
                    label = f"CUT {global_i + 1:02d} ({t0:.1f}s)"
                    draw.rectangle([x0 + 4, y0 + 4, x0 + 135, y0 + 24], fill=(0, 0, 0))
                    draw.text((x0 + 8, y0 + 8), label, fill=(255, 255, 255))
            except Exception:
                continue

        sheet_path = os.path.join(out_dir, f"sheet_{s_idx + 1:03d}.jpg")
        sheet.save(sheet_path, "JPEG", quality=85)
        created_sheets.append(sheet_path)

    return created_sheets


def extract_unique_scene_cuts(mp4_path: str, out_dir: str, total_dur: float) -> tuple[list[dict], list[str]]:
    """Extracts ONLY 1 frame per camera cut (no duplicate 4-fps frames)."""
    os.makedirs(out_dir, exist_ok=True)

    # Remove any old redundant frame_*.jpg if re-running
    for old_f in glob.glob(os.path.join(out_dir, "frame_*.jpg")):
        os.remove(old_f)

    # Extract 1 frame at the start + 1 frame every time the scene/camera cuts (threshold 0.24)
    cut_cmd = [
        "ffmpeg", "-v", "info", "-y", "-i", mp4_path,
        "-vf", "select='eq(n,3)+gt(scene,0.24)',showinfo,scale=540:-2",
        "-vsync", "vfr",
        "-q:v", "3",
        os.path.join(out_dir, "cut_%03d.jpg"),
    ]
    res = subprocess.run(cut_cmd, capture_output=True, text=True, check=True)
    timestamps = []
    for line in res.stderr.splitlines():
        if "pts_time:" in line:
            m = re.search(r"pts_time:([0-9.]+)", line)
            if m:
                timestamps.append(round(float(m.group(1)), 3))

    if not timestamps:
        timestamps = [0.0]

    cuts = []
    valid_cut_imgs = []
    for idx, t0 in enumerate(timestamps):
        t1 = timestamps[idx + 1] if idx + 1 < len(timestamps) else round(total_dur, 3)
        img_name = f"cut_{idx + 1:03d}.jpg"
        full_img = os.path.join(out_dir, img_name)
        if os.path.exists(full_img):
            valid_cut_imgs.append(full_img)
            cuts.append({
                "cut_index": idx,
                "t0": t0,
                "t1": t1,
                "dur": round(t1 - t0, 3),
                "frame": img_name,
            })

    sheets = build_cut_sheets(valid_cut_imgs, cuts, out_dir)
    return cuts, sheets


def rebuild_master_corpus():
    entries = []
    total_cuts = 0
    for tf in sorted(glob.glob(os.path.join(TRANS_DIR, "*.json"))):
        vid = os.path.splitext(os.path.basename(tf))[0]
        tr = json.load(open(tf, encoding="utf-8"))
        cuts_file = os.path.join(FRAMES_DIR, vid, "cuts.json")
        cuts = json.load(open(cuts_file, encoding="utf-8")) if os.path.exists(cuts_file) else []
        total_cuts += len(cuts)
        entries.append({
            "id": vid,
            "duration": tr.get("duration", 0),
            "total_unique_cuts": len(cuts),
        })

    corpus = {
        "total_videos_indexed": len(entries),
        "total_unique_scene_cuts": total_cuts,
        "avg_cuts_per_video": round(total_cuts / max(len(entries), 1), 1),
        "videos": entries,
    }
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    print(f"[Corpus] Indexed {len(entries)} videos ({total_cuts} unique scene cuts total).", flush=True)


def main():
    os.makedirs(TRANS_DIR, exist_ok=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)

    for mp4 in sorted(glob.glob(os.path.join(RAW_DIR, "*.mp4"))):
        vid = os.path.splitext(os.path.basename(mp4))[0]
        trans_path = os.path.join(TRANS_DIR, f"{vid}.json")
        cuts_path = os.path.join(FRAMES_DIR, vid, "cuts.json")
        existing_sheets = sorted(glob.glob(os.path.join(FRAMES_DIR, vid, "sheet_*.jpg")))

        if os.path.exists(trans_path) and os.path.exists(cuts_path) and existing_sheets:
            continue

        dur = probe_duration(mp4)
        with open(trans_path, "w", encoding="utf-8") as f:
            json.dump({"duration": round(dur, 3), "words_per_sec": 3.1, "text": ""}, f, indent=2)

        cuts, sheets = extract_unique_scene_cuts(mp4, os.path.join(FRAMES_DIR, vid), dur)
        with open(cuts_path, "w", encoding="utf-8") as f:
            json.dump(cuts, f, indent=2)

        print(f"[Extract] {vid} ({dur:.1f}s): {len(cuts)} unique scene cuts -> {len(sheets)} sheet(s).", flush=True)

    rebuild_master_corpus()


if __name__ == "__main__":
    main()
