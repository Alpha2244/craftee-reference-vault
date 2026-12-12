# Capture upgrade (complete) for craftee-reference-vault

Captures everything needed to rebuild your reels in 3D without Roblox Studio: camera, framing, characters,
outfits, faces, actions, movement speeds, backgrounds/sets, effects, editing rhythm. Voice, captions and music are
intentionally NOT included yet. Nothing existing is changed; all output goes to new folders.

## Install and run (PowerShell)

```powershell
cd <the unzipped folder>
powershell -ExecutionPolicy Bypass -File .\install.ps1 -MaxReels 12
```

`-DryRun` previews. Unchanged files are skipped, so it is safe to run again. Needs `gh auth login` and the
`GEMINI_API_KEY` repo secret. Start later runs from the Actions tab ("Capture Upgrade") or:
`gh workflow run capture_upgrade.yml -R Alpha2244/craftee-reference-vault -f max_reels=12`

## Stages (workflow input `stages`)

| stage | needs | captures | writes |
|---|---|---|---|
| audit | - | real vs fabricated blueprints | libraries/places_verified.json |
| camera | - (OpenCV) | pan / push-in / drift / flash per cut, subject-motion index | camera/ |
| cuts | Gemini | shot size+angle, subject height/centre, all characters (box, face, expression, mouth/eyes/brows, action, pose, outfit, rig type), background/set (layout, objects+boxes, floor, walls, lighting, sky), effects | cuts_analysis/ |
| motion | Gemini | per-cut movement from filmstrips: start/end position+size, movement type, direction, speed, pose change, mouth moving, camera follows | motion_timelines/ |
| libraries | the above | everything below + reference crops | libraries/, characters/, expressions/, motion_refs/, backgrounds/, effects_refs/ |

## Output files (vault/libraries/)

- `creation_spec.json` START HERE: summary + index of all other files + open gaps
- `gaps.json` what is still missing and how to fix it (the workflow keeps this up to date)
- `camera_playbook.json` shot types with measured subject height/centre/feet line, angles, camera motion, next-shot odds
- `shot_sequences.json` every analysed reel as a shot list + editing statistics (cuts per reel, pacing by position, first/last shots)
- `character_looks.json` every outfit/hair look: model description, **colours measured from real pixels**, rig type, caption-free reference crops from several viewing angles
- `expression_library.json` faces by expression with mouth/eyes/brows combos and crops
- `motion_library.json` actions (pose text, facing, how they are filmed) and `movement_library.json` measured speeds in screen widths per second
- `backgrounds.json` every set: objects with position/size/colour, **object height relative to a character**, floor/walls, lighting, measured palette, clean reference frames
- `effects_library.json` glow / aura / fire / freeze / lightning / particles ... with crops

Overview images for quick review: `characters/_overview.jpg`, `expressions/_sheet.jpg`, `backgrounds/_sheet.jpg`, `effects_refs/_sheet.jpg`.

## Cost and limits

- Resumable and quota-friendly: progress saved after every batch; no fake data on API failure; bounded retries.
- Defaults: 4 frames per request, 12 s between requests. ~8,000 cuts in total means many runs on the free Gemini tier;
  a paid key is much faster.
- Motion stage is capped (25 reels overall, `motion_reels` per run) because it is the costliest.
- 37 reels have no dense frames, so camera motion is only measured for the other 68 unless you run once with `with_video=true`.
- Camera numbers from 4 fps frames are good for push-ins and pans, approximate for slow drift.
- Model-written hex colours are guesses; use `measured_palette` for matching.
- Repo size: the repo is already ~3.7 GB; this adds roughly 30-60 MB of small crops.

## Vision providers (v5)
Order tried per request: Groq -> OpenRouter -> Cloudflare Workers AI -> Gemini. Any one key is enough; missing keys are skipped.
Secrets (set only the ones you have): GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID.
Each analysed cut records `model_used`. Batches are 3 frames per request (Groq's image limit).
Override: PROVIDER_ORDER, GROQ_MODELS, OPENROUTER_MODELS, CLOUDFLARE_MODELS, GEMINI_MODELS.
