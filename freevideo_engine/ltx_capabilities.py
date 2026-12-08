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
# With the worker kept (ltx_resident) nothing is loaded: a 960 x 544 x 121 video took 157 s, of which encoding the
# prompt 1.2 s and saving 2.2 s; on one card the text encoder child still runs.
KEPT_SECONDS = 5.0
ENCODER_SECONDS = 85.0
# A card first frame (ltx_card_frame): klein loads (11 s), fills in the rest pose (15 s) and draws (43 to 51 s), 76 and
# 87 s in all for two cards. It needs the card, so the kept worker gives it back and the video model loads again: the
# video then took 237 and 286 s where a kept start makes it about 130 and 156 s.
CARD_FRAME_SECONDS = 80.0
RELOAD_SECONDS = 135.0
# The full model at Max (ltx_geometry.FULL_STEPS): its guidance pass doubles the batch. At 960 x 544 x 121 on the RTX
# 3060 a step took 29.5 s alone and 32 s on average from the Create panel (the kept encoder given back first; 47.5 s
# while it stayed, with the model paged), against about 15.3 s distilled. The model loads again: the kept one is distilled.
FULL_STEP_FACTOR = 2.1
JOIN_SECONDS = 10.0           # joining a film's shots took 4 to 6 s here (agent/productions.py, no earlier join to go by)
PRESETS = (.5, .75, .86)
RECOMMENDED = .5              # 960 x 544 at 16:9, 544 x 960 portrait: about 5 minutes for 5 s here
SECONDS = (1, 2, 3, 4, 5, 6, 8, 10)


def tokens(width, height, frames):
    return (width // lg.SIDE_STEP) * (height // lg.SIDE_STEP) * ((frames - 1) // lg.FRAME_STEP + 1)


def _kept_cards():
    try:
        from .ltx_resident import KEPT
        return KEPT.cards()
    except Exception:  # noqa: BLE001 -- unknown: the time of a fresh start
        return 0


def start_seconds(cards=None):
    """The time before sampling: loading the models, or next to nothing when the kept worker already holds them.
    `cards` is how many cards the kept worker runs on (ltx_resident.Kept.cards), 0 when none is kept."""
    if cards is None:
        cards = _kept_cards()
    return FIXED_SECONDS if not cards else KEPT_SECONDS if cards > 1 else KEPT_SECONDS + ENCODER_SECONDS


def estimate_seconds(width, height, frames, steps, cards=None, card_frame=False):
    """Seconds for one generation; with `card_frame`, klein draws the first frame first and the models load again.
    A step count other than the distilled 8 is the full model's (Max): slower steps, and the model loads."""
    count = tokens(width, height, frames)
    full = steps != lg.DISTILLED_STEPS
    start = max(start_seconds(cards), RELOAD_SECONDS) + CARD_FRAME_SECONDS if card_frame else start_seconds(cards)
    if full:
        start = max(start, RELOAD_SECONDS)
    step = (STEP_SECONDS_LINEAR * count + STEP_SECONDS_SQUARE * count ** 2) * (FULL_STEP_FACTOR if full else 1.)
    return start + FIRST_STEP_EXTRA + steps * step + DECODE_SECONDS_PER_FRAME_MP * frames * width * height / 1e6


def agent_estimate(spec, chain, cards=None):
    """The agent API's time for one generation in LTX-2.3 mode (agent/forecast.py) and how much of it is waiting for
    the models to load, or (None, 0). Each part is timed at the size and length LTX makes it (the Create panel's table
    lists only its preset lengths, and FreeVideo's own part plan counts H3's frames); only the first part waits for
    the models, which the worker then keeps. A film counts that wait once (agent/productions.py)."""
    blocks = (chain or {}).get('blocks') or []
    if not blocks:
        return None, 0
    if cards is None:
        cards = _kept_cards()
    drawn = card_frame(spec)
    try:
        total = 0.
        for index, block in enumerate(blocks):
            if index:
                shape = lg.continued(spec['width'], spec['height'], frames=block.get('new_frames', block['frames']))
                frames = shape['worker_frames']
            else:
                shape = lg.geometry(spec['width'], spec['height'], frames=block['frames'])
                frames = shape['frames']
            # A later part starts with the models held: on the cards the worker holds now, else on one (not known
            # before it starts; with two the estimate is then the text encoder's 85 s too long).
            held = cards if index == 0 else max(1, cards)
            total += estimate_seconds(shape['width'], shape['height'], frames,
                                      _levels().get(spec.get('quality'), lg.DISTILLED_STEPS), cards=held,
                                      card_frame=drawn and index == 0)
        # After a card frame the models load again whatever the worker held: no wait a film could count once.
        return round(total), 0 if drawn else round(start_seconds(cards) - start_seconds(max(1, cards)))
    except (KeyError, TypeError, ValueError, lg.LtxGeometryError):
        return None, 0


def card_frame(spec):
    """Whether an agent video job starts from a frame klein draws (ltx_card_frame.wanted): every reference names its
    card, no first or last frame, not a continued part, card_frame not false, and klein can draw."""
    media = (spec or {}).get('media') or {}
    references = media.get('references') or []
    if ((spec or {}).get('card_frame') is False or not references or media.get('first') or media.get('last') or (spec or {}).get('continue_from')
            or not all(isinstance(item, dict) and item.get('cast') for item in references)):
        return False
    from .ltx_cast import klein_frames
    return klein_frames()


def build(machine=None, *, aspect='16:9', size=None, task='t2va', **_):
    # A request with cards is a reference request to the Create panel (task ref2va); LTX-2.3 makes it from the cards'
    # words (ltx_cast), so its lengths are those of text to video. Without a first frame of its own klein draws one
    # (ltx_card_frame), which its times include when klein can draw. Other references are refused when it runs.
    estimate = estimate_seconds
    if task == 'ref2va':
        from .ltx_cast import klein_frames
        if klein_frames():
            estimate = lambda *args, **kw: estimate_seconds(*args, card_frame=True, **kw)
        task = 't2va'
    result = grid(machine, aspect=aspect, size=size, task=task, model='ltx23', fit=lg.fit,
                  frames_for=lg.frames_for, max_frames=lg.MAX_FRAMES, levels=_levels(),
                  default_level=lg.DEFAULT_LEVEL, presets=PRESETS, recommended=RECOMMENDED, seconds=SECONDS,
                  estimate=estimate, basis='ltx23_rtx3060_measured')
    for name in _full_levels():
        row = (result.get('tiers') or {}).get(name)
        if row is not None:
            # The page names the full model under Max (sampling_effort.js), and whether it is installed.
            row.update(full_model=True, full_model_ready=_full_model_ready())
    return result


def _max_full():
    try:
        from .ltx_devices import max_full
        return max_full()
    except Exception:  # noqa: BLE001 -- the default
        return True


def _levels():
    """Each level's steps: Max's depend on Settings' "Max quality uses" (ltx_devices.max_model)."""
    return lg.levels(_max_full())


def _full_levels():
    return list(lg.FULL_LEVELS) if _max_full() else []


def _full_model_ready():
    try:
        from .ltx_generate import full_model_ready, ltx_model
        from .comfy_bridge import installation
        return full_model_ready(ltx_model(installation(None)[0]))
    except Exception:  # noqa: BLE001 -- not known: the bridge says so plainly if Max is chosen
        return False


def _card_frame_ready():
    try:
        from .ltx_cast import klein_frames
        return bool(klein_frames())
    except Exception:  # noqa: BLE001 -- the page then shows no switch, as without klein
        return False


def page_settings():
    """What the Create panel needs to know before it is built (route /freevideo/video-model, web/video_engine.js)."""
    from .video_model import ltx_mode
    if not ltx_mode():
        return dict(model='h3')
    return dict(model='ltx23', label='LTX-2.3', presets=list(PRESETS), recommended=RECOMMENDED,
                max_pixels=lg.MAX_PIXELS / 1024 ** 2, min_seconds=SECONDS[0], max_seconds=SECONDS[-1],
                default_seconds=5, levels=_levels(), full_levels=_full_levels(),
                full_model_ready=_full_model_ready(), audio=True, keyframes=True, loras=True, cards=True,
                card_frame=_card_frame_ready(),
                notice='LTX-2.3 videos are under the LTX-2 Community License: free under USD 10 million annual '
                       'revenue, and say they are AI-generated wherever you publish them.')
