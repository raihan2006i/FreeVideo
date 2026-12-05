"""The Create panel's size, length and Quality menus in LTX-2.3 mode.

The same answer as wan_capabilities (wan_capabilities.grid), filled from LTX's own limits: up to 1280 x 704, 1 to
10 seconds (8n+1 frames at 24 fps), every level at the distilled model's 8 steps. Time estimates come from runs
on an RTX 3060 12 GB and are labelled with that basis.
"""
from . import ltx_geometry as lg
from .wan_capabilities import grid

# Measured on an RTX 3060 12 GB, transformer in fp8, streamed a block at a time (seconds per step by latent tokens):
# 960 x 544 x 49 frames (3570 tokens) 6.2 s, 544 x 960 x 121 (8160) 15.3 s, 704 x 1280 x 241 (27280) 72 s.
# Attention makes it grow faster than the token count: a * tokens + b * tokens^2 fits all three.
STEP_SECONDS_LINEAR, STEP_SECONDS_SQUARE = 1.55e-3, 4.0e-8
FIRST_STEP_EXTRA = 10.0       # the first step also fills the GPU stream
DECODE_SECONDS_PER_FRAME_MP = .3   # decoded a few frames at a time: 704 x 1280 x 241 took 74 s
FIXED_SECONDS = 185.0         # text encoder child (about 85 s) and loading the video model (70 to 100 s)
PRESETS = (.5, .75, .86)
RECOMMENDED = .5              # 960 x 544 at 16:9, 544 x 960 portrait: about 5 minutes for 5 s here
SECONDS = (1, 2, 3, 4, 5, 6, 8, 10)


def tokens(width, height, frames):
    return (width // lg.SIDE_STEP) * (height // lg.SIDE_STEP) * ((frames - 1) // lg.FRAME_STEP + 1)


def estimate_seconds(width, height, frames, steps):
    count = tokens(width, height, frames)
    return (FIXED_SECONDS + FIRST_STEP_EXTRA + steps * (STEP_SECONDS_LINEAR * count + STEP_SECONDS_SQUARE * count ** 2)
            + DECODE_SECONDS_PER_FRAME_MP * frames * width * height / 1e6)


def build(machine=None, *, aspect='16:9', size=None, task='t2va', **_):
    # A request with cards is a reference request to the Create panel (task ref2va); LTX-2.3 makes it from the cards'
    # words alone (ltx_cast), so its lengths are those of text to video. Other references are refused when it runs.
    task = 't2va' if task == 'ref2va' else task
    return grid(machine, aspect=aspect, size=size, task=task, model='ltx23', fit=lg.fit, frames_for=lg.frames_for,
                max_frames=lg.MAX_FRAMES, levels=lg.LEVELS, default_level=lg.DEFAULT_LEVEL, presets=PRESETS,
                recommended=RECOMMENDED, seconds=SECONDS, estimate=estimate_seconds, basis='ltx23_rtx3060_measured')


def page_settings():
    """What the Create panel needs to know before it is built (route /freevideo/video-model, web/video_engine.js)."""
    from .video_model import ltx_mode
    if not ltx_mode():
        return dict(model='h3')
    return dict(model='ltx23', label='LTX-2.3', presets=list(PRESETS), recommended=RECOMMENDED,
                max_pixels=lg.MAX_PIXELS / 1024 ** 2, min_seconds=SECONDS[0], max_seconds=SECONDS[-1],
                default_seconds=5, levels=dict(lg.LEVELS), audio=True, keyframes=True, loras=True, cards=True,
                notice='LTX-2.3 videos are under the LTX-2 Community License: free under USD 10 million annual '
                       'revenue, and say they are AI-generated wherever you publish them.')
