# Wan 2.2 mode

FreeVideo normally makes video with MiniMax H3 (through VDN-H3). In **Wan 2.2 mode** it makes video with
[Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) instead, an Apache-2.0 model, and keeps
the rest of FreeVideo: the Create panel, Creations, the editor and the agent API.

One switch turns it on: the environment variable `FREEVIDEO_VIDEO_MODEL=wan22`. Unset (or `h3`), FreeVideo is
unchanged. In Wan mode FreeVideo never downloads, loads or runs a MiniMax H3 / VDN file.

## What Wan 2.2 mode does

| | Wan 2.2 mode |
|---|---|
| Text to video | Yes |
| Image to video | Yes: one picture, used as the first frame (cropped to the video's shape) |
| Length | 0.7 to 5.04 s (Wan makes 4n+1 frames at 24 fps, at most 121) |
| Size | Up to 0.9 MP: 1280 × 704 at 16:9, 704 × 1280 portrait, 928 × 928 square; sides in multiples of 32 |
| Quality | Light 20 steps, Medium 30 (default), High 40, Max 50; one pass |
| Sound | None: the video has a silent audio track |
| 4K and fast upscale of a finished video | Yes (Real-ESRGAN, as in H3 mode): 2 s at 960 × 544 to 3840 × 2176 in 17 s |

A larger size or longer length than Wan makes is made at Wan's largest size of the same shape and its longest
length, and FreeVideo says so ("Wan 2.2 makes 1280 × 704 instead of 1344 × 768 and 5.04 s instead of 10.0 s").

These H3 features give a plain "… is not available with Wan 2.2" message instead: preview and upscaling a preview,
the detailed 1.5× upscale, Fastest mode, continuing a video (videos longer than one block), last frames, middle
keyframes, reference pictures, clips and audio, character cards, LoRAs, depth references, voice references and hide
tail. The Create panel hides the controls for them.

**Licences.** Wan mode is meant to be usable commercially, so FreeVideo's picture and sound models are limited to
permissive ones by default. MiniMax H3 Image is hidden (its licence excludes the UK, EU, US and South Korea).
Qwen-Image 2.1 and the Bandit Plus sound separation model are for non-commercial use only: Qwen-Image is hidden
and Bandit Plus is off; set
`FREEVIDEO_ALLOW_NONCOMMERCIAL=1` to turn them back on for non-commercial work. Pictures are made with MOSS-Image.

**Speed** measured on an RTX 3060 12 GB:

| Video | Level | Whole request |
|---|---|---|
| 2.4 s at 832 × 480 | Light (20 steps) | about 4.5 minutes |
| 2 s at 960 × 544 | Light (20 steps) | about 5 minutes |
| 2 s at 960 × 544 | Max (50 steps) | about 10 minutes |
| 5 s at 1280 × 704 | Medium (30 steps) | about 41 minutes |
| 5 s at 1280 × 704 | Max (50 steps) | about 63 minutes |

About 2 minutes of each request is fixed: encoding the prompt, loading the model and decoding the video. At
1280 × 704 and 5 s, Wan mode peaks at about 29 GB of committed memory (RAM plus page file).

## Setup

Wan runs in its own Python environment, apart from FreeVideo's, and its weights are about 34 GB.

1. **Python environment** (tested with Python 3.13; on Windows, torch 2.13 with CUDA 13.0 — Smart App Control blocks
   older torch DLLs):

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
   .venv\Scripts\python -m pip install diffusers==0.43.0 transformers==5.25.0 accelerate==1.16.0 safetensors==0.8.0 ^
       huggingface_hub ftfy sentencepiece pillow av imageio imageio-ffmpeg psutil numpy
   ```

2. **Weights and the bf16 copy.** `wan_provision` downloads the Wan repository (with `--download`), converts its fp32
   transformer into a 9.3 GB bf16 copy one shard at a time (`transformer-bf16`, which roughly halves the RAM a
   video needs), and writes `wan_model` and `wan_python` into the engine's `machine.json`:

   ```
   .venv\Scripts\python -m freevideo_engine.wan_provision --root <FreeVideo engine folder> [--model <folder>] --download
   ```

   Without `--download` an existing model folder is checked and only the bf16 copy is made.

3. **Start FreeVideo with the switch on**, for example in the script that starts ComfyUI:

   ```
   set FREEVIDEO_VIDEO_MODEL=wan22
   ```

   Run one FreeVideo at a time on a graphics card.

Instead of `machine.json`, the environment variables `FREEVIDEO_WAN_PYTHON` (the Wan Python executable) and
`FREEVIDEO_WAN_MODEL` (the model folder) can name them; without either, FreeVideo looks for `.venv` in its source
folder and `models/wan22/Wan2.2-TI2V-5B-Diffusers` in the engine folder.

The FreeVideo launcher updates its own copy of FreeVideo automatically, which would replace this branch. Run Wan
mode from a separate clone of the branch with its own ComfyUI and engine folder (FreeVideo's `FREEVIDEO_HOME`).
Give it its own Python environments too (FreeVideo's ComfyUI and unified environments, their base Python, and
`vendor/vdn/diffusers` under the engine folder, which MOSS-Image imports), so a launcher update cannot change them.
Copies of an existing install work: point each copy's `pyvenv.cfg` `home` at the copied base Python, the unified
environment's `__editable__.diffusers-*.pth` at the copied `diffusers/src`, and `python` and `comfy_python` in
`machine.json` at the copied unified environment.

The agent API's length range is still H3's: it accepts 1.625 s at the least, though Wan can make 0.7 s.

## Command line

```
freevideo generate --prompt-file prompt.txt --out video.mp4 --seconds 5 --width 1280 --height 704 --level medium [--image first.png]
```

With the switch on, `freevideo generate` runs Wan 2.2. `--steps` sets a step count instead of a level.

## How it is built

New files hold the Wan engine; existing files only branch on the switch.

- `freevideo_engine/video_model.py`: the switch (`wan_mode()`) and the non-commercial opt-in.
- `wan_geometry.py`: Wan's frame counts, sizes and quality levels.
- `wan_worker.py`: the Wan pipeline in the Wan Python (group offload of the transformer, the text encoder in a
  child process, VAE tiling); writes FreeVideo's progress events.
- `wan_bridge.py`: the Create panel's and the agent API's generate call in Wan mode, refusals, the agent API's plan.
- `wan_generate.py`: the command line, the worker request and the run report.
- `wan_capabilities.py`: the sizes, lengths, levels and time estimates the page shows.
- `wan_prompt.py`: FreeVideo's sectioned H3 prompt flattened into one description, without its sound sections.
- `wan_provision.py`: download and bf16 copy.
- `web/video_engine.js`: tells the page which model runs.
- `wan22_proof.py`: the standalone script the port started from.

Tests (no GPU or model needed), from the repository root with FreeVideo's Python:

```
python -B -m unittest discover -s tests/wan22
```

They check that with the switch off each branch point behaves as upstream, and with it on that generation goes to
Wan, the H3 warm-ups and compiles are off, refusals name the feature, and the Wan modules import nothing that reads
H3 / VDN weights.

## Updating from upstream FreeVideo

The `wan22` branch is kept as commits on top of upstream `main`, so new FreeVideo releases come in by rebasing:

```
git fetch upstream
git switch wan22
git rebase upstream/main
python -B -m unittest discover -s tests/wan22
```

Conflicts can only come from the upstream files with small Wan branches. Each branch is a few lines starting with
`from .video_model import wan_mode` (or `WAN` from `video_engine.js` in the page), so a conflict is usually resolved
by keeping upstream's new code and putting the branch back at the top of the function:

| File | What the Wan branch does |
|---|---|
| `freevideo_engine/comfy_bridge.py` | `generate` hands over to `wan_bridge`; `validate_request` uses Wan's grid; `installation` needs no H3 files |
| `freevideo_engine/cli.py`, `managed.py` | `freevideo generate` runs `wan_generate` |
| `freevideo_engine/comfy_capabilities.py` | the page's sizes and levels, and the `/freevideo/video-model` route |
| `freevideo_engine/continuation.py` | continuing a video is unavailable |
| `freevideo_engine/video_warm.py`, `encoder_prewarm.py`, `background_compile.py` | no H3 preload, encoder read-ahead or kernel compile |
| `freevideo_engine/agent/jobs.py`, `agent/routes.py` | the agent API's refusals, long-video message and plan |
| `freevideo_engine/agent/errors.py`, `image_gen/failure.py` | the `model_license` and `stems_license` errors |
| `freevideo_engine/image_gen/service.py`, `image_model.py`, `stems/service.py` | the licence rules for picture and sound models |
| `web/studio.js`, `studio_size.js`, `capability_view.js`, `sampling_effort.js`, `freevideo.js`, `glass/media_tray.js`, `glass/advanced_tray.js`, `studio_columns.js`, `studio_extend.js`, `upscale_offer.js`, `image_generation.js`, `editor_stems.js` | Wan's sizes, lengths and levels, and hiding what Wan cannot take |

After a rebase, also check whether upstream added a new feature to the Create panel or the agent API that Wan cannot
do: it then needs a refusal in `wan_bridge.check_request` or `check_media`, and hiding in the page.
