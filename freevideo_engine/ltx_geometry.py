"""LTX-2.3 canvas rules: 24 fps, 8n+1 frames, sides in multiples of 32.

Kept apart from geometry.py (MiniMax H3's grid) and wan_geometry.py (Wan 2.2's) so neither changes.

The limits here are where FreeVideo has measured LTX-2.3 Distilled on a 12 GB card with 40 GB of RAM
(ltx_proof.py): 960 x 544 for 2 s and 544 x 960 for 5 s ran comfortably. The largest size and longest length
are provisional until the engine is measured at them (port plan, phase 2).
"""
FPS = 24
FRAME_STEP = 8                     # the VAE compresses time 8x: valid counts are 8n+1
MIN_FRAMES, MAX_FRAMES = 25, 241   # 1.04 s .. 10.04 s
SIDE_STEP = 32                     # the VAE compresses space 32x
MIN_SIDE = 256
MAX_PIXELS = 1280 * 704            # 0.86 MP, the same ceiling as Wan mode until larger sizes are measured
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1280, 704
# A continued part starts from the previous video's last frames (0.71 s, 8n+1 so they are whole latent frames): the
# model sees how things move and carries on; those frames are not saved again (ltx_worker).
CONTEXT_FRAMES = 17

# The distilled model has one schedule: 8 steps with no guidance pass (diffusers DISTILLED_SIGMA_VALUES). Light,
# Medium and High run it. Max runs the full (dev) model, 30 steps with a guidance pass (ltx_worker FULL_GUIDANCE):
# measured on an RTX 3060 at 960 x 544 x 121, 30 s a step against 16 s, 15 minutes of sampling against 2; calmer,
# with the card's details kept, but no motion the distilled model cannot make (an umbrella still did not open).
DISTILLED_STEPS = 8
FULL_STEPS = 30
FULL_LEVELS = ('max',)
LEVELS = {'light': DISTILLED_STEPS, 'medium': DISTILLED_STEPS, 'high': DISTILLED_STEPS, 'max': FULL_STEPS}
DEFAULT_LEVEL = 'medium'


class LtxGeometryError(ValueError):
    """A plain-language reason the requested canvas cannot be made with LTX-2.3."""


def frames_for(seconds=None, frames=None):
    """Nearest valid frame count, clamped to what LTX-2.3 makes here."""
    if frames is None:
        if seconds is None:
            return MAX_FRAMES
        if not seconds > 0:
            raise LtxGeometryError('Video length must be more than 0 seconds.')
        frames = round(float(seconds) * FPS)
    frames = int(frames)
    snapped = (frames - 1 + FRAME_STEP // 2) // FRAME_STEP * FRAME_STEP + 1
    return max(MIN_FRAMES, min(MAX_FRAMES, snapped))


def side(value):
    return max(MIN_SIDE, (int(value) + SIDE_STEP // 2) // SIDE_STEP * SIDE_STEP)


def fit(width, height):
    """The largest LTX size (sides in multiples of 32, at most MAX_PIXELS) with the shape of width x height.
    A size that already fits is only snapped to the grid."""
    w, h = side(width), side(height)
    if w * h <= MAX_PIXELS:
        return w, h
    ratio = float(width) / float(height)
    native = DEFAULT_WIDTH / DEFAULT_HEIGHT
    if abs(ratio / native - 1) <= .06:
        return DEFAULT_WIDTH, DEFAULT_HEIGHT
    if abs(native * ratio - 1) <= .06:
        return DEFAULT_HEIGHT, DEFAULT_WIDTH
    if abs(ratio - 1) < 1e-6:
        edge = int(MAX_PIXELS ** .5) // SIDE_STEP * SIDE_STEP
        return edge, edge
    w = max(MIN_SIDE, int(round((MAX_PIXELS * ratio) ** .5 / SIDE_STEP)) * SIDE_STEP)
    h = max(MIN_SIDE, int(round((MAX_PIXELS / ratio) ** .5 / SIDE_STEP)) * SIDE_STEP)
    while w * h > MAX_PIXELS:
        # Shrink the side that keeps the shape closest to the request.
        if abs((w - SIDE_STEP) / h - ratio) <= abs(w / (h - SIDE_STEP) - ratio):
            w -= SIDE_STEP
        else:
            h -= SIDE_STEP
    return w, h


def continued(width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, frames=None, seconds=None):
    """The canvas of a part that continues a video: `frames` new frames (a multiple of 8) after the previous video's
    last CONTEXT_FRAMES, which the worker is given too (`worker_frames`); at most MAX_FRAMES - CONTEXT_FRAMES new."""
    asked = int(frames) if frames is not None else round(float(seconds) * FPS) if seconds is not None else MAX_FRAMES
    whole = geometry(width, height, frames=asked + CONTEXT_FRAMES)
    new = whole['frames'] - CONTEXT_FRAMES
    return dict(whole, frames=new, seconds=new / FPS, worker_frames=whole['frames'], context_frames=CONTEXT_FRAMES,
                requested=dict(whole['requested'], frames=asked),
                adjusted=(whole['width'], whole['height'], new) != (int(width), int(height), asked))


def geometry(width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, frames=None, seconds=None):
    """Snap a request onto LTX's grid and say what will actually be made (`adjusted`, `requested`)."""
    w, h = fit(width, height)
    count = frames_for(seconds, frames)
    requested = frames if frames is not None else (round(float(seconds) * FPS) if seconds is not None else count)
    return dict(width=w, height=h, frames=count, fps=FPS, seconds=count / FPS,
                requested=dict(width=int(width), height=int(height), frames=int(requested)),
                adjusted=(w, h, count) != (int(width), int(height), int(requested)))


def levels(max_full=True):
    """Each level's steps. With Settings' "Max quality uses" on the distilled model (ltx_devices.max_full), Max runs
    the distilled 8 steps like the other levels."""
    return dict(LEVELS) if max_full else {name: DISTILLED_STEPS for name in LEVELS}


def full_level(level, max_full=True):
    """Whether a quality level runs the full LTX-2.3 model rather than the distilled one."""
    return bool(max_full) and level in FULL_LEVELS


def steps_for(level=None, steps=None):
    """A level's step count. Other counts are refused: the distilled model is trained for its 8, and Max runs 30."""
    if steps is not None and int(steps) not in LEVELS.values():
        raise LtxGeometryError('LTX-2.3 runs %d steps (or %d with the full model at Max); it cannot run %s.'
                               % (DISTILLED_STEPS, FULL_STEPS, steps))
    level = level or DEFAULT_LEVEL
    if level not in LEVELS:
        raise LtxGeometryError('Unknown LTX-2.3 quality level: %s (use %s).' % (level, ', '.join(LEVELS)))
    return LEVELS[level]
