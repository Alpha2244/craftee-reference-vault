# Capture upgrade for craftee-reference-vault

Adds the data the vault was missing for rebuilding your reels without Roblox Studio: **measured camera motion,
per-cut framing numbers, real outfit/hair looks with reference crops, face expressions, actions/poses**, plus an
audit that separates real observations from the old analyzer's fabricated fallback data.

Nothing existing is modified or deleted. Everything new goes in new folders.

## Install and run (PowerShell)

```powershell
cd <the unzipped folder>
powershell -ExecutionPolicy Bypass -File .\install.ps1          # uploads + starts the workflow
powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun  # preview only
```

Needs the GitHub CLI logged in (`gh auth login`). The script adds the `workflow` token scope if missing and checks that
the `GEMINI_API_KEY` secret exists. Re-run the workflow any time from the Actions tab ("Capture Upgrade") or with
`gh workflow run capture_upgrade.yml -f max_reels=10`.

## Stages (workflow input `stages`)

| stage | needs | what it does | writes |
|---|---|---|---|
| `audit` | nothing | lists real vs fabricated blueprints, rebuilds places from real ones only | `vault/libraries/places_verified.json` |
| `camera` | nothing (OpenCV) | pan / push-in / drift per cut + subject-motion index, for the 68 reels with dense frames | `vault/camera/<reel>.json` |
| `cuts` | `GEMINI_API_KEY` | per cut: shot size, angle, subject height/centre, every character's box, face box, expression, mouth/eyes/brows, action, pose, outfit | `vault/cuts_analysis/<reel>.json` |
| `libraries` | the above | aggregates + cropped reference pictures | `vault/libraries/*.json`, `vault/characters/`, `vault/expressions/`, `vault/motion_refs/` |

The `cuts` stage is resumable and quota-friendly: `max_reels` reels per run (default 6), progress saved after every
batch, no fake data on API failure. 105 reels need roughly 18 runs at 6 per run (fewer with a higher `max_reels` if your
Gemini quota allows). Reels whose old blueprint was fabricated are analysed first, then by view count.

Optional `with_video=true` re-downloads reels through Bright Data and measures camera motion at 12 fps instead of 4 fps.

## What to read after a run

- `vault/libraries/coverage.json` how much real data exists
- `vault/libraries/camera_playbook.json` shot types with measured subject height/centre, durations, camera motion, what follows what
- `vault/libraries/character_looks.json` + `vault/characters/_overview.jpg` every outfit/hair look with crops
- `vault/libraries/expression_library.json` + `vault/expressions/_sheet.jpg`
- `vault/libraries/motion_library.json` actions with pose text, facing, how they are usually filmed, crops

## Known limits (be aware)

- Camera numbers from 4 fps frames are good for push-ins and pans, approximate for slow drift. `subject_motion` is a
  relative index, not pixels. 37 reels have no dense frames, so only the vision stage covers them.
- Vision output (names, hex colours, expression labels) comes from the model and needs a spot check; the crops make that easy.
- A "look" is one outfit+hair combination. The same person in two outfits shows up as two looks; the file lists likely pairs.
- The repo is already about 3.7 GB; this upgrade adds roughly 20-40 MB of small crops. Keep an eye on GitHub's size guidance.
- Voice, captions and music are intentionally not captured here.
