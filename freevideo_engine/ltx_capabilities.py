"""The Create panel's size, length and Quality menus in LTX-2.3 mode.

The same answer as wan_capabilities (wan_capabilities.grid), filled from LTX's own limits: up to 1280 x 704, 1 to
10 seconds (8n+1 frames at 24 fps), every level at the distilled model's 8 steps. Time estimates come from
ltx_proof.py on an RTX 3060 12 GB and are labelled with that basis.
"""
from . import ltx_geometry as lg
from .wan_capabilities import grid

# Measured with ltx_proof.py on an RTX 3060 12 GB, transformer in fp8, streamed a block at a time:
# 960 x 544 x 49 frames 6.2 s per step, 544 x 960 x 121 frames 15.1 s per step: about 1.8 ms per latent token.
STEP_SECONDS_PER_TOKEN = 1.8e-3
FIRST_STEP_EXTRA = 13.0       # the first step also fills the GPU stream
DECODE_SECONDS_PER_FRAME_MP = .17
FIXED_SECONDS = 185.0         # text encoder child (about 90 s) and loading the video model (70 to 100 s)
PRESETS = (.5, .75, .86)
RECOMMENDED = .5              # 960 x 544 at 16:9, 544 x 960 portrait: about 5 minutes for 5 s here
SECONDS = (1, 2, 3, 4, 5, 6, 8, 10)


def tokens(width, height, frames):
    return (width // lg.SIDE_STEP) * (height // lg.SIDE_STEP) * ((frames - 1) // lg.FRAME_STEP + 1)


def estimate_seconds(width, height, frames, steps):
    return (FIXED_SECONDS + FIRST_STEP_EXTRA + steps * tokens(width, height, frames) * STEP_SECONDS_PER_TOKEN
            + DECODE_SECONDS_PER_FRAME_MP * frames * width * height / 1e6)


def build(machine=None, *, aspect='16:9', size=None, task='t2va', **_):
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
                default_seconds=5, levels=dict(lg.LEVELS), audio=True)
