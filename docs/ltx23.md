# LTX-2.3 mode

FreeVideo normally makes video with MiniMax H3 (through VDN-H3). In **LTX-2.3 mode** it makes video with
[LTX-2.3 Distilled](https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers) from Lightricks instead: video
**with sound** from one model. The rest of FreeVideo stays: the Create panel, Creations, the editor and the agent API.

One switch turns it on: the environment variable `FREEVIDEO_VIDEO_MODEL=ltx23`. Unset (or `h3`), FreeVideo is
unchanged. In LTX mode FreeVideo never downloads, loads or runs a MiniMax H3 / VDN file. Wan 2.2 mode
(`FREEVIDEO_VIDEO_MODEL=wan22`, [docs/wan22.md](wan22.md)) is a separate mode and is unchanged by this one.

## Licence: read this first

LTX-2.3's weights are under the **LTX-2 Community License Agreement** (5 January 2026,
[LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)), not an open-source licence. In short, as
the text reads (it is the text that counts, not this summary):

- **Free, worldwide, for any purpose** for a person or company with annual revenue under **USD 10 million**,
  counting every company under common control. At or above that, a paid commercial agreement with Lightricks is
  needed. No country is excluded, apart from sanctioned ones.
- **Say that published videos are AI-generated.** The licence's Attachment A does not allow placing generated
  content anywhere without stating plainly that it is machine generated. FreeVideo reminds you of this when a video
  is saved and on the Create panel's quality line.
- Lightricks claims no rights in your videos; you are responsible for what you make and how it is used (no
  defamation, harassment, impersonation without consent, or false information meant to harm).
- An **Acceptable Use Policy** applies, and Lightricks may update the model and its terms; the licence asks you to
  use the latest version.
- Commercially, the model may not be used to train another model or in a product that competes with Lightricks'
  own.
- Sharing the weights (or a changed copy) means passing on the licence and its use restrictions.

Like Wan mode, LTX mode keeps FreeVideo's picture and sound models to permissive ones by default (MiniMax H3 Image
always hidden; Qwen-Image 2.1 hidden and Bandit Plus off unless `FREEVIDEO_ALLOW_NONCOMMERCIAL=1`). Card pictures are made with
**FLUX.2 [klein] 4B** (Apache-2.0); its larger 9B sibling is non-commercial and is not used.

## What LTX-2.3 mode does

| | LTX-2.3 mode |
|---|---|
| Text to video | Yes, with sound (voices, effects, ambience) from the prompt |
| First frame | Yes (cropped to the video's shape) |
| Last frame and middle frames | Yes: a last frame, and up to three middle frames between a first and a last frame |
| Extend a video | Yes: the new part carries on from the previous video's last 0.7 s |
| Length | 1 to 10 s in one generation (8n+1 frames at 24 fps, at most 241); longer videos are made in parts of up to about 9 s, each continuing the last |
| Size | Up to 0.86 MP: 1280 × 704 at 16:9, 704 × 1280 portrait; sides in multiples of 32 |
| Quality | One recipe: the distilled model's 8 steps, no guidance pass (every level runs it) |
| LoRAs | Yes: up to 8 at once, each with its own strength, from `models/loras/ltx23` (see below) |
| Character, scene and prop cards | Their names and descriptions go into the prompt; a card's picture can be the first frame (see below) |
| 4K and fast upscale of a finished video | Yes (Real-ESRGAN, the same code as H3 mode; not timed in LTX mode) |

A larger size or longer single generation than LTX makes is made at its largest size of the same shape and its
longest length, and FreeVideo says so ("LTX-2.3 makes 1280 × 704 instead of …").

These H3 features give a plain "… is not available with LTX-2.3" message instead: preview and upscaling a preview,
the detailed 1.5× upscale, Fastest mode, reference pictures, clips and audio (other than cards), depth
references, and the film's first frame or a voice as a reference. The Create panel hides the controls for them.

**Known limits.** Each part of a long or extended video makes its own sound, so a join can sometimes be heard. A
part can be a few frames longer or shorter than planned, as LTX lengths come in steps of 8 frames. A middle frame
guides the video more loosely than a first or last frame, which it matches almost exactly.

**No "no subtitles" in the prompt.** The distilled model runs without a guidance pass, so it has no negative prompt,
and naming subtitles or on-screen text in the prompt, even to forbid them, makes it draw garbled captions. LTX mode
takes such words out of every prompt (`ltx_prompt.without_text_words`): "No subtitles, no on-screen text.", which
Autopilot adds to each shot, and the like in typed or written prompts. Text the picture should show ("a sign reads
OPEN") stays. Tested on the café shots Autopilot made: the same seeds drew captions with those words and none without.

## LoRAs

LTX-2.3 LoRAs go in their own folder, **`ltx23` inside ComfyUI's `loras` folder** (for example
`ComfyUI/models/loras/ltx23/style.safetensors`). In LTX mode the Create panel's LoRA tray lists only that folder, so a
MiniMax H3 LoRA is never offered to or applied to LTX-2.3. Before a LoRA is used, FreeVideo reads its header (names and
shapes only) and compares it with the installed model's own layers; a LoRA made for another model is refused, naming
the layer that does not fit.

Accepted files are LoRAs for the LTX-2.3 22B transformer in the usual forms: Lightricks' and ComfyUI's
(`diffusion_model.….lora_A/lora_B`), kohya-style (`lora_down/lora_up` with `alpha`), or diffusers'
(`transformer.…`). Parts for the text connector are not applied, so a LoRA that has them is refused. Lightricks'
IC-LoRAs (relighting, control and the like) need a reference video, which LTX mode does not take yet.

A LoRA is applied beside the fp8 weights, not merged into them: each adapted layer adds strength × B(A(x)), in bf16.
The kept worker keeps the LoRAs of the last video read, and switching LoRAs between videos does not reload the model.
Most LTX-2.3 LoRAs were trained on the full LTX-2.3 model rather than Distilled; how well each one works with the
Distilled model varies, so start at strength 1 and adjust.

LoRAs from other people come with their own licences, usually the LTX-2 Community License as well; check each one.

## Character, scene and prop cards

In the Create panel, @-mention a character, scene or prop from the library as in H3 mode. LTX-2.3 takes no reference
pictures or voices, so the card's name and description go into the prompt as plain sentences ("Maya: a woman with
short red hair. Maya waves …"); its voice clip is not used, and its pictures reach the video only through a first
frame (the one klein draws, below, or the card's own picture). Write how the person looks and what they wear in the
card's **Description** box: LTX-2.3 reads those words for the whole video.
A character saved with the box empty gets words anyway: views made with AI give theirs, and a card made from a photo
or uploaded pictures is described from its face and front views by the prompt model (Qwen3-VL-4B, Apache-2.0, about
15 s, `web/cast_describe.js`); words naming something absent ("no glasses") are cut, since naming it makes it drawn. A card edited after
its @ mention gives the prompt its new description when it is saved. In the media list, a card's picture shows
**+ First frame** (Use as first frame) instead of a role menu: it adds the card's front view (else another whole view, else the face)
as the first frame, replacing one already chosen, and the card stays, so its words stay in the prompt. A card picture
usually has a plain background, so the video starts from that picture.

**Card first frame.** A video with cards and no first or last frame of its own starts from a picture FLUX.2 [klein]
draws (`ltx_card_frame.py`): the opening moment of the prompt, with each named card's person (front view, then face
close-up), place and props as klein's reference pictures (four at most), at the video's shape. LTX-2.3 then animates it
(image to video), so the person keeps the card's face, hair and clothes instead of being drawn from words alone. Only
cards the prompt names are used (a card's rows stay in the media list after its @ mention is deleted), and each card's
pictures are read from the card, so its front view is used even when the mention brought only its sheet and face.
klein is told anyone else in the picture is a different person: without it a "passing friend" got the card's face.
klein gets the shot's opening moment, not the whole shot: given "sits, sips an espresso and smiles" it drew several of
those moments at once, a hand holding the cup at the mouth and two more on the table, and LTX-2.3 kept them. Free words
for that moment were not enough ("sipping an espresso ... his right hand holding the cup on its saucer" gave a cup at the
mouth and another on the saucer, and the video drank from both). So klein's own text encoder (Qwen3-4B, part of klein,
nothing more to download) fills in a form for the rest pose a moment before the actions: the place, the things the
actions will use and where they are, and for each named person their pose, expression, where both hands are and the
one thing they hold; nobody is drinking or handing over yet. klein's sentence is made from the form, without action
verbs, each person named once beside their card's description (named twice, klein drew two of them), and the shot's
unnamed people are kept ("a passing friend, who looks nothing like ..."). On the same three seeds every frame then had
one cup on its saucer and two hands on the table, and in the video the person picked the cup up and drank. "Both hands
on the table" was then drawn clasped, one across the other, and the video smeared the fingers together as it parted
them; and "one hand near the espresso cup", the cup named a second time, gave a second cup. So the hands are placed
without naming any object ("on the table", "in the lap") and always kept apart. With two people at a table (Mia hands
Theo a cup of tea) that was not enough: his hands were drawn one over the other on three seeds of four, and a cup "on
the table" that she also held was drawn twice. So the form places each hand on its own ("left hand on the table, right
hand on the knee", two different places), which gave separate hands on four seeds of four, and a thing someone holds
is named only in their hands (one cup on three seeds of four). In the browser the frame then had one cup in Mia's
hands and Theo's hands apart, and in the video she hands it across and he drinks.

Two cards bring four reference pictures. At 1024 × 768 each beside a 1440 × 816 frame that is 4.3 million pixels, at
the edge of a 12 GB card: one run drew in 56 s, two others ran out of memory (the video was then made from the words),
and where Windows let it spill into shared memory a drawing took 200 s. The frame and its references now share 3
million pixels, so with three or four references each is made smaller (about 780 × 585 for four); one or two keep
1024 × 768. The same two cards then drew in 51 s. While klein draws, the Create panel's warm-up does not load the
video model: one that is loading is stopped, and new ones are skipped until the drawing is done. Telling klein
which reference is the whole figure and which the face made it draw a split picture, so it is not done.

klein reads a card's name as words. A card called "Photo Test" got a look-alike beside him, or had his face hidden, on
two seeds of four; the same card called Daniel or Alex was drawn once, with his face, on all four, and "the man" failed
like "Photo Test". So in klein's words only, each person card goes by a plain first name chosen from its description
(a woman's, a man's, or a neutral one, never one the prompt already uses); the video's prompt, the card and the page
keep the real name. A woman alone on a park bench was drawn once and right on four seeds of four under her own name
"Mia", under the stand-in and under "Photo Test" (which added a stray backpack and book): the look-alike needs other
people in the scene. The words klein drew from, with the stand-in names, are saved beside the frame
(`card-first-frame.txt`).

A card renamed after its @ mention is renamed in the prompt too: "@Photo Test" becomes "@Daniel" (or "@Daniel (2)" when
another card in the media list is already Daniel), also in the prompt's saved original and enhanced versions; the
same words written without the @ are left as they are. A prompt saved earlier that still calls the card by its old
name is matched to it by the card's description for the first frame.

A card whose @ mention is no longer in the prompt leaves the media list when the @ list opens or the prompt box is left.
Backspacing through a mention already did this, but clearing the box, pasting over it or loading another prompt left the
card's pictures behind; they still counted toward "Up to 3 characters", so a new character was greyed out with only a
hover tip to say why. Rows turned off, a card picked a moment ago, frames and uploads stay. H3 mode is unchanged.
It runs in its own short process after the kept video model gives the card back, so the video model loads again
afterwards. On the RTX 3060 a 5 s Light video took about 340 s, of which about 60 s is the frame (11 s loading klein,
10-15 s filling in the form, 35-50 s drawing at 1440 × 816). The Create panel's and the Agent's times count it: 80 s
for klein, and the video model's loading again (135 s measured, where a kept model starts in 5 s), so a 5 s Light video
with cards is shown as about 366 s with the model kept (373 s measured with two cards). The panel counts it only when
klein will draw: not with a first or last frame of your own, or with the switch below off. The frame is `card-first-frame.png` in the run's folder and comfy-request.json's
`card_frame` lists the pictures used. If klein fails the video is made from the words alone, as before, and
`card_frame` says why. Not used for a continued part (Extend, and a long video's later parts), or with
`FREEVIDEO_LTX_CARD_FRAME=0`.

The Create panel's **Advanced** section has a switch, **Draw first frame from cards (FLUX.2 [klein])**, shown when klein
is installed and the variable is not 0. It is on by default; turned off, the panel's videos use the cards' names and
descriptions only (about 3 to 4 minutes quicker, and LTX-2.3 frames the shot freely), and comfy-request.json's
`card_frame` says it was off. The choice is kept with the generate node (`freevideo_ltx_card_frame` in its properties)
and saved with the project. Agent and Autopilot have their own: a video job's `card_frame` (default true; false keeps
the cards' words only, also in /plan's time), and a screenplay's `card_frame: false`, which keeps every shot of the film
in words. `FREEVIDEO_LTX_CARD_FRAME=0` turns it off for all of them.

Cards work the same way in a long video (each part's prompt opens with the cards' descriptions; the prompt model that
writes the part prompts gets the story with the names in it), in **Extend**, and in **Autopilot**, where every shot
carries its people's descriptions in words, as H3 mode does for a shot with its own first frame. An Autopilot shot that
starts afresh (no first frame or pictures of its own, not continuing the shot before) also carries its people's card
pictures, each marked with its card (`cast` on a video job's reference), so klein draws its first frame as for an @
mention; voices are left out. A continuing shot stays in words and starts from the shot before. A plain Agent request
that sends reference pictures without their cards is still refused. Tested with a two-shot film of Mia and Theo at a
kitchen table: klein drew the first shot's frame in 43 s with both faces right, one cup and hands apart.

A character's pictures (face close-up, front, side and back) are made **From a photo** or by **Generate with AI** with
FLUX.2 [klein] 4B (see Setup), and a scene's or prop's candidates too; without it installed the dialog shows only the
upload slots. klein makes every view (H3 Image and Qwen-Image are not used), takes no picture LoRAs (the dialog hides
the picker) and does not draw described clothes as a separate picture first; a masked repaint is drawn whole and only
the masked part kept. On an RTX 3060 a close-up or front takes about 25-35 s, and a side or back, which read three
pictures at 832 × 1472, about 90 s. The card prompts' checklist mention of glasses is left out for klein
(`klein.words`): naming glasses made it draw them on a person without. klein's VAE works in tiles, and a picture that fails
because the card is nearly full (out of memory, or a cuDNN execution failure) is drawn once more: the card also draws
the desktop, and three references at 832 × 1472 filled it once.

## Speed and memory

Measured on a PC with an RTX 3060 12 GB, an RTX 3060 Ti 8 GB and 40 GB of RAM, for 5 s at 544 × 960 with sound:

| | Time |
|---|---|
| One video, models loaded fresh (one card, or keeping off) | about 5 minutes (314 s) |
| Loading the models in advance (the Create panel's warm-up) | 91 s (185 s the very first time, making the 4-bit text encoder) |
| Each video while the models are kept loaded | 148 to 161 s |
| With a last frame, or first, middle and last frames | about 170 s kept (145 s of sampling instead of 125 s) |
| 16 s video in two parts | about 11 minutes |

Sampling is about 15 s a step and does not get faster with a second card; what the setup below changes is the
loading time and how much memory a video needs.

- **Kept models.** After a video the worker keeps the models loaded for 15 minutes
  (`FREEVIDEO_LTX_KEEP_SECONDS`, 0 turns it off). It gives the memory back sooner when free RAM drops under
  4 GB, when a picture or another task needs it, or when FreeVideo is asked to unload. Kept, it holds about 38 GB
  committed and leaves about 8 GB of RAM free on a 40 GB PC. Loading peaked at 55.5 GB committed for the whole
  PC (RAM plus page file), so leave Windows' page file free to grow.
- **A second card** (6 GB or more, Ampere or newer) holds the text encoder in 4-bit (Gemma 3 12B, nf4 via
  bitsandbytes), which is what lets the models stay loaded on 40 GB of RAM. Without a second card, the text encoder
  runs in its own short-lived process before each video, and a second card can instead hold the last transformer
  blocks. Choose it in **Settings › Models › Second graphics card**: Automatic, a card, or Off (saved in the
  installation's `ltx-settings.json`; it applies from the next video). The variable `FREEVIDEO_LTX_SECOND_GPU`,
  when set, wins over that choice: `auto`, `off`, or a card's index (as `nvidia-smi` lists it) or UUID.
  Automatic uses only cards your own `CUDA_VISIBLE_DEVICES` shows. If you set it to one card (for example, to make
  FreeVideo use your bigger card), Automatic finds no second card. Either choose the card in Settings or name it in
  `FREEVIDEO_LTX_SECOND_GPU` (a chosen card is used even when `CUDA_VISIBLE_DEVICES` hides it), or clear
  `CUDA_VISIBLE_DEVICES` and choose FreeVideo's main card with the setup's `--gpu` option instead (saved as
  `gpu_uuid` in `machine.json`).
  `FREEVIDEO_LTX_TEXT_ENCODER`: `auto` (default), `4bit` or `full`.
- The 4-bit text encoder is made once from the model's own and saved beside it as
  `<model folder>-text-encoder-nf4` (7.8 GB; or `FREEVIDEO_LTX_ENCODER_CACHE`). Its prompts match the full encoder
  to a cosine similarity of 0.999, and videos made with either looked the same in side-by-side tests.

## Setup

**From the launcher (one click).** On the model step of a first installation, choose **LTX-2.3 Video**. Setup then
installs FreeVideo, ComfyUI and the shared environment as usual, plus LTX-2.3's own environment (`envs/ltx`), and
downloads LTX-2.3 Distilled at its pinned revision (`freevideo_engine/ltx_pack.json`, about 95 GB, every file
hash-checked and resumable). No MiniMax H3 / VDN file is downloaded, and Qwen-Image is not fetched. A folder under
"Reuse models" that holds `LTX-2.3-Distilled-Diffusers` is checked and used where it is. machine.json records
`video_engine: ltx23`, so FreeVideo starts in LTX-2.3 mode without a start script (`FREEVIDEO_VIDEO_MODEL`, when set,
still wins). From a terminal the same is:

```
setup.cmd --only ltx [--ltx-model <existing LTX-2.3-Distilled-Diffusers folder>]
          [--ltx-picture [--ltx-picture-from <existing FLUX.2 [klein] 4B folder>]]
```

**Picture model and LoRAs in setup** (`freevideo_engine/ltx_extras.py`). The model step offers **Picture model for
character cards · FLUX.2 [klein] 4B** (Apache-2.0, about 15 GB), ticked by default. A copy in a "Reuse models" folder
(the folder itself, `flux2-klein-4b`, or an installation's `models/[vdn/]image_gen/flux2-klein-4b`) is hard-linked on the
same disk or copied, then every file is SHA-256 checked and only missing or different files are downloaded. Unticked,
the Images page installs it later. LoRAs are never downloaded: `.safetensors` files in an `ltx23` LoRA folder inside a
reuse folder (`ltx23`, `loras/ltx23`, `ComfyUI/models/loras/ltx23`) are copied into the new ComfyUI's `loras/ltx23` when
FreeVideo first opens, only those whose headers fit LTX-2.3; a file of the same name already there is left alone. Only
these fixed places are looked at, so a large folder costs nothing to add.

Setup still fetches VDN's and the H3 text encoder's source code (no weights): VDN brings the patched Diffusers the
picture models (MOSS-Image, FLUX.2 [klein]) run on.

**Settings › Models** shows LTX-2.3's own card (`/freevideo/ltx-model`, `ltx_pack.Installer`, `web/settings_open_video.js`):
whether every file matches the pinned release, **Check files** (a one-time hash check of files not yet checked) and
**Download missing** (only missing or different files, from the pinned revision). In LTX-2.3 and Wan 2.2 mode, MiniMax
H3's installer card, Check installation, Add-on models (Replace person, All quality levels) and Performance
measurement are hidden, and the engine refuses them too: `/freevideo/setup` inspect / install / use / calibrate, the
Replace person and Fast level downloads (`/freevideo/swap-lora`, `/freevideo/fast-pack`) and "Add video model"
(`/freevideo/launcher/add-video`).

**By hand.** LTX runs in its own Python environment, apart from FreeVideo's (the same one as Wan mode's works), and
its weights are about 95 GB (88 GiB).

1. **Python environment** (tested with Python 3.13; on Windows torch 2.13 with CUDA 13.0):

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
   .venv\Scripts\python -m pip install diffusers==0.43.0 transformers==5.25.0 accelerate==1.16.0 safetensors==0.8.0 ^
       huggingface_hub sentencepiece pillow av imageio imageio-ffmpeg psutil numpy bitsandbytes==0.50.2
   ```

   `bitsandbytes` is needed only for the 4-bit text encoder on a second card.

2. **Weights.** `ltx_provision` downloads the model (with `--download`: the pinned revision, hash-checked), checks it, optionally makes the 4-bit text
   encoder now (`--encoder-copy`, otherwise it is made on first use), and writes `ltx_model` and `ltx_python` into
   the engine's `machine.json`:

   ```
   .venv\Scripts\python -m freevideo_engine.ltx_provision --root <FreeVideo engine folder> [--model <folder>] --download [--encoder-copy]
   ```

3. **Start FreeVideo with the switch on**, for example in the script that starts ComfyUI:

   ```
   set FREEVIDEO_VIDEO_MODEL=ltx23
   ```

   Run one FreeVideo at a time on a graphics card. A fast NVMe disk helps: the model is read from disk on every
   cold start.

4. **Card pictures (optional): FLUX.2 [klein] 4B**, about 16 GB. On the Images page, choose FLUX.2 [klein] 4B in the
   model menu and press Install (or Generate): FreeVideo's picture-model downloader fetches the diffusers folders of
   the pinned revision (from Hugging Face, or its mirrors), checks every file's hash, pauses while a video is made and
   writes a licence notice beside them. It is offered only in LTX-2.3 mode. To fetch it by hand instead, from
   FreeVideo's own Python:

   ```
   python -c "from huggingface_hub import snapshot_download; snapshot_download('black-forest-labs/FLUX.2-klein-4B', revision='e7b7dc27f91deacad38e78976d1f2b499d76a294', allow_patterns=['model_index.json', 'LICENSE.md', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'transformer/*', 'vae/*'], local_dir=r'<FreeVideo engine folder>/models/image_gen/flux2-klein-4b')"
   ```

   It needs diffusers with `Flux2KleinPipeline` in the Python that runs FreeVideo's picture worker. It uses about
   9 GB of card memory and 18 GB of RAM while it works; beside a kept LTX worker (about 28 GB) a 40 GB PC is short of
   memory, and pictures then take longer.

Instead of `machine.json`, `FREEVIDEO_LTX_PYTHON` and `FREEVIDEO_LTX_MODEL` can name the Python and the model folder;
without either, FreeVideo uses Wan mode's Python if set, else `.venv` in its source folder, and
`models/ltx23/LTX-2.3-Distilled-Diffusers` in the engine folder.

As with Wan mode, the FreeVideo launcher updates its own copy of FreeVideo automatically, which would replace this
branch: run LTX mode from a separate clone with its own ComfyUI, engine folder and Python environments
([docs/wan22.md](wan22.md#setup) describes how).

## FreeVideo LTX (its own launcher)

This branch ships `freevideo_engine/product.json`, which makes its launcher **FreeVideo LTX**, installable next to
upstream FreeVideo on the same computer (`freevideo_engine/product.py` reads it; without the file every value is
upstream's):

| | Upstream FreeVideo | FreeVideo LTX |
|---|---|---|
| Launcher settings and window lock | `%LOCALAPPDATA%\FreeVideo-launcher` | `%LOCALAPPDATA%\FreeVideo-LTX-launcher` |
| Taskbar identity | `FlashML.FreeVideo.Launcher` | `FreeVideo.LTX.Launcher` |
| Desktop shortcut | `FreeVideo` | `FreeVideo LTX` |
| Default installation folder | `%USERPROFILE%\FreeVideo` | `%USERPROFILE%\FreeVideo-LTX` |
| First ComfyUI port | 8188 (then the next free one) | 8288 |
| Releases | FlashML-org/FreeVideo (+ ModelScope mirror) | raihan2006i/FreeVideo (no mirror) |
| Model step | MiniMax H3 Video / Image, LTX-2.3 Video | LTX-2.3 Video only |

Automatic updates are off (`"updates": false`) until FreeVideo LTX publishes releases signed with its own key:
upstream's releases are never taken, and the launcher points to this repository's Releases page instead. Only one of
the two can generate at a time on one graphics card.

**Building the EXE** (Windows, Python 3.12 with `constraints/windows-launcher.txt`): `python scripts/build_windows.py
--out <empty folder>` makes `dist/FreeVideo-LTX.exe` (named after product.json; upstream's build still makes
`FreeVideo.exe`), with this build's name and publisher in its file details. It is not code-signed, so Windows
SmartScreen warns about an unknown publisher on first run. The launcher of FreeVideo LTX offers neither MiniMax H3 nor
upstream's offline packages (they carry H3's environment and models): setup is Automatic, LTX-2.3 alone.

## Command line

```
freevideo generate --prompt-file prompt.txt --out video.mp4 --seconds 5 --width 544 --height 960 [--image first.png]
```

With the switch on, `freevideo generate` runs LTX-2.3. `ltx_proof.py` in the repository root is the standalone
script the port started from.

## How it is built

New files hold the LTX engine; existing files only branch on the switch.

- `freevideo_engine/video_model.py`: the switch (`ltx_mode()`, `open_mode()` for either Wan or LTX).
- `ltx_geometry.py`: LTX's frame counts, sizes, the 8-step recipe and the continued part's canvas.
- `ltx_worker.py`: the LTX pipelines in the LTX Python (fp8 transformer streamed a block at a time, framewise VAE
  decoding, the text encoder in a child process or kept in 4-bit on a second card, keyframes, continuing a video,
  `--serve` for a kept worker).
- `ltx_resident.py`: the kept worker in ComfyUI's process: idle limit, giving memory back, the warm-up's preload.
- `ltx_bridge.py`: the Create panel's and the agent API's generate call in LTX mode, refusals, the agent plan.
- `ltx_generate.py`: the command line, the worker request and the run report.
- `ltx_capabilities.py`: the sizes, lengths and time estimates the page and the agent API show (a request with cards has
  text-to-video's; the models' loading time only while the worker is not kept), and the licence notice.
- `ltx_devices.py`: which second card to use. `ltx_prompt.py`: FreeVideo's sectioned prompt as one description.
- `ltx_provision.py`: download, the 4-bit text encoder copy, `machine.json`. `ltx_pack.py` / `ltx_pack.json`: the
  pinned LTX-2.3 files and their hash-checked download. Setup's LTX-2.3 choice: `bootstrap.py` (`--only ltx`,
  `ltx_plan`, `install_ltx`), `environments.py` (`ltx`), `constraints/[windows-]ltx.txt`, the launcher
  (`launcher_session.py`, `launcher/Main.qml`, `comfy_setup.py`) and `video_model.installed` (machine.json
  `video_engine`).
- `ltx_lora.py`: which LoRAs fit (folder and header check) and applying them as hooks in the worker.
- `ltx_cast.py`: a card's words in the prompt; `web/ltx_cards.js`: a card picture's "Use as first frame".
- `ltx_card_frame.py`: the first frame klein draws for a video with cards (run as its own process).
- `image_gen/klein.py`: FLUX.2 [klein] 4B, the card picture model: its pinned files, its line in the picture
  models' list, the request checks and the picture worker's runner. Its download is the `flux2-klein-4b` group of
  `image_gen/image_models.json` (`image_pack.KLEIN_GROUP`), which the image service starts only in LTX-2.3 mode; the
  Images history gets a klein chip (`web/image_view_history.js`).
- `agent/open_words.py`: what an assistant reads in LTX mode: the MCP server's instructions and tool descriptions
  (it asks the server's status for `video_model`), and the prompt guide's caption tip.

Tests (no GPU or model needed), from the repository root with FreeVideo's Python:

```
python -B -m unittest discover -s tests/ltx23
```

They check that with the switch off each branch point behaves as upstream, and with it on that generation goes to
LTX, refusals name the feature, the kept worker and warm-up behave, keyframes land on their frames, and the LTX
modules import nothing that reads H3 / VDN weights.

## Updating from upstream FreeVideo

The `ltx23` branch is kept as commits on top of the `wan22` branch, which is on top of upstream `main`. Rebase
`wan22` first ([docs/wan22.md](wan22.md#updating-from-upstream-freevideo)), then:

```
git switch ltx23
git rebase wan22
python -B -m unittest discover -s tests/ltx23
python -B -m unittest discover -s tests/wan22
```

Besides the files Wan mode branches in, LTX mode adds a few lines, each starting with `ltx_mode()` (or `LTX` /
`KEYFRAMES` from `video_engine.js` in the page):

| File | What the LTX branch does |
|---|---|
| `freevideo_engine/continuation.py` | continuing a video is available (`supported()`); H3's part previews are not |
| `freevideo_engine/agent/length.py` | one generation is at most 241 frames, so long videos are planned in LTX-sized parts |
| `freevideo_engine/comfy_nodes.py` | a continued part keeps its last and middle frames as keyframes |
| `freevideo_engine/comfy_residency.py`, `resident_process.py` | unloading also gives back the kept LTX worker |
| `freevideo_engine/video_warm.py` | the Create panel's warm-up loads the LTX models; a picture cancels it |
| `freevideo_engine/gpu_pool.py` | one LTX video uses every card, so no one-video-per-card queue |
| `freevideo_engine/lora_check.py` | in LTX mode the LoRA check is `ltx_lora`'s (folder and the LTX model's layers) |
| `freevideo_engine/comfy_media.py` | in LTX mode a reference keeps its card mark, so card pictures are known |
| `freevideo_engine/chain_runner.py` | a long video's part prompts are written without the card definitions, which then head every part (`ltx_cast.without_cards`) |
| `freevideo_engine/agent/productions.py` | Autopilot carries a shot's cards in words, and a fresh shot's card pictures for klein (`ltx_cast.autopilot_cast`); a film counts the models' loading once, and a new film's join as 10 s |
| `freevideo_engine/comfy_nodes.py`, `comfy_bridge.py` | the Create panel's card-frame switch reaches the LTX bridge (`card_frame=False`), only when it is off and only in LTX mode |
| `freevideo_engine/agent/schema.py`, `agent/spec.py`, `agent/jobs.py`, `agent/drama.py` | a video job's reference may name its card (`cast`); in LTX mode the job passes it on, as the media list does for an @ mention, for klein's first frame. A video job's `card_frame` and a screenplay's `card_frame` turn klein's frame off; the job's choice rides in its run notes (`freevideo_agent`) to the node |
| `freevideo_engine/agent/comfy.py`, `agent/forecast.py` | the agent API reads LTX's own capability table (the H3 cache is empty in this mode) and times a generation with `ltx_capabilities.agent_estimate` |
| `freevideo_engine/agent/routes.py` | the status names the open model (`video_model`, absent in H3 mode); the guide's caption tip in LTX mode (`open_words.guide`) |
| `freevideo_engine/agent/mcp.py` | the instructions, tool list and guide title in LTX wording when the status says `ltx23` (`open_words`) |
| `freevideo_engine/lora_triggers.py` | in LTX mode, trigger words for LoRAs in the `ltx23` folder |
| `web/freevideo.js`, `glass/media_tray.js`, `studio.js`, `studio_extend.js` | last and middle frames, Extend, the licence notice, the LoRA tray, cards and @, and lengths over 10 s (made in parts) |
| `web/cast_library.js` | in LTX mode a card has a description box (views made with AI give their words when it is empty; otherwise `cast_describe.js` describes the face and front), the photo and AI makers need klein installed, and scenes get no picture LoRAs |
| `web/cast_generate.js`, `cast_photo.js` | klein (listed only in LTX mode) makes every view; klein installed counts as the picture models being there; no LoRA picker |
| `freevideo_engine/image_gen/service.py` | LTX mode lists klein (`wan_license_rows`), refuses it in other modes, gives a picture that names no model to klein, and plans it in its worker like MOSS |
| `freevideo_engine/image_gen/image_model.py`, `worker.py` | `known()` accepts klein in LTX mode only and the default choice is klein there; klein's sizes (MOSS-Image's); the worker's runner for it |
| `web/image_view_models.js`, `image_view_size.js`, `image_view.js` | the Images tab lists only the models the engine lists (klein in LTX mode; H3 Image left out), says a licence-off model is off for its licence, and gives klein MOSS's sizes and 4 references |
| `web/library.js`, `studio.js` | a work's title (Creations, and the bar under the Create panel's player) is the scene's words with card names, not the raw `subject_definitions:` prompt (`ltx_cards.readablePrompt`) |
| `web/studio.js`, `capability_view.js` | the card-frame switch in Advanced; a card request is timed with klein's frame only when it draws (`ltx_cards.ltxTask`); a card no longer @ mentioned leaves the media list |
| `web/lora_check.js` | the words for a LoRA outside the `ltx23` folder |

After a rebase, also check whether upstream added a new feature to the Create panel or the agent API that LTX cannot
do: it then needs a refusal in `ltx_bridge.check_request` or `check_media`, and hiding in the page.
