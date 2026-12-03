"""Wan 2.2 TI2V-5B canvas rules: 24 fps, 4n+1 frames, sides in multiples of 32.

Kept apart from geometry.py (MiniMax H3's 17n+5 grid) so the H3 path is untouched.
"""
FPS = 24
FRAME_STEP = 4                 # the VAE compresses time 4x: valid counts are 4n+1
MIN_FRAMES, MAX_FRAMES = 17, 121   # 0.71 s .. 5.04 s; the model is trained for 121
SIDE_STEP = 32                 # VAE 16x spatial compression times the 2x2 patch
MIN_SIDE = 256
MAX_PIXELS = 1280 * 704        # native 720p; larger canvases leave the training range
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1280, 704

# FreeVideo's quality names (tiers.TIERS) mapped to Wan step counts. The H3 recipes
# behind them (two-pass, learned upscale, step cache) do not exist for Wan. Medium is
# the Wan default: 20 steps is a draft for Wan (Checkpoint 2: 50 steps took ~63 min
# for 5 s at 720p on an RTX 3060, ~69 s per step).
LEVELS = {'light': 20, 'medium': 30, 'high': 40, 'max': 50}
DEFAULT_LEVEL = 'medium'
DEFAULT_GUIDANCE = 5.0


class WanGeometryError(ValueError):
    """A plain-language reason the requested canvas cannot be made with Wan 2.2."""


def frames_for(seconds=None, frames=None):
    """Nearest valid frame count, clamped to what Wan 2.2 TI2V-5B can make."""
    if frames is None:
        if seconds is None:
            return MAX_FRAMES
        if not seconds > 0:
            raise WanGeometryError('Video length must be more than 0 seconds.')
        frames = round(float(seconds) * FPS)
    frames = int(frames)
    snapped = (frames - 1 + FRAME_STEP // 2) // FRAME_STEP * FRAME_STEP + 1
    return max(MIN_FRAMES, min(MAX_FRAMES, snapped))


def side(value):
    return max(MIN_SIDE, (int(value) + SIDE_STEP // 2) // SIDE_STEP * SIDE_STEP)


def fit(width, height):
    """The largest Wan size (sides in multiples of 32, at most MAX_PIXELS) with the shape of width x height.
    A size that already fits is only snapped to the grid."""
    w, h = side(width), side(height)
    if w * h <= MAX_PIXELS:
        return w, h
    ratio = float(width) / float(height)
    native = DEFAULT_WIDTH / DEFAULT_HEIGHT
    # Near 16:9 (FreeVideo's 1344 x 768 is within 4%), the size Wan 2.2 was trained at.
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


def geometry(width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, frames=None, seconds=None):
    """Snap a request onto Wan's grid and say what will actually be made.

    A canvas larger than Wan's 0.9 MP is made at the largest Wan size of the same shape (FreeVideo's own size
    menu goes to 2 MP); `adjusted` and `requested` let the caller tell the user.
    """
    w, h = fit(width, height)
    count = frames_for(seconds, frames)
    requested = frames if frames is not None else (round(float(seconds) * FPS) if seconds is not None else count)
    return dict(width=w, height=h, frames=count, fps=FPS, seconds=count / FPS,
                requested=dict(width=int(width), height=int(height), frames=int(requested)),
                adjusted=(w, h, count) != (int(width), int(height), int(requested)))


def steps_for(level=None, steps=None):
    if steps is not None:
        steps = int(steps)
        if not 1 <= steps <= 100:
            raise WanGeometryError('Wan 2.2 steps must be between 1 and 100.')
        return steps
    level = level or DEFAULT_LEVEL
    if level not in LEVELS:
        raise WanGeometryError('Unknown Wan quality level: %s (use %s).' % (level, ', '.join(LEVELS)))
    return LEVELS[level]
