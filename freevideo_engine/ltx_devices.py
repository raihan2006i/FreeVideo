"""The second NVIDIA card an LTX-2.3 video may use besides the installation's own (ltx_worker's split).

LTX-2.3's transformer (48 blocks, about 18 GB in fp8) does not fit on one consumer card, so the installation's card
streams blocks from system memory a block at a time. A second card keeps the last blocks resident and runs them
itself: fewer blocks to stream, less system memory held, and the work of those blocks on another GPU.

One LTX video already needs most of a 40 GB machine's memory, so in LTX mode FreeVideo does not run one video per
card (gpu_pool.pool_allowed); a second card helps the one video instead.

FREEVIDEO_LTX_SECOND_GPU: auto (the default: the largest other card with 6 GB or more, Ampere or newer, of those the
user's CUDA_VISIBLE_DEVICES and FREEVIDEO_GPU_ALLOW allow), off, or a card's nvidia-smi index or UUID.

Without that variable the choice made in Settings > Models (saved in the installation's ltx-settings.json) applies. A
card named there, or by the variable, is used even when the user's CUDA_VISIBLE_DEVICES leaves it out: people often set
that variable to choose FreeVideo's main card, not to keep FreeVideo off the others.

The same file keeps Settings' "Max quality uses": the full model (the default; about 44 GB more on disk and most of
40 GB of system memory) or the distilled one, which makes Max run like High. FREEVIDEO_LTX_MAX_MODEL (full or
distilled) decides instead when it is set.
"""
import json
import os
from pathlib import Path

from . import gpu_pool

SETTING = 'FREEVIDEO_LTX_SECOND_GPU'
MIN_BYTES = 6 * 2 ** 30
MIN_CAPABILITY = (8, 0)  # bf16 compute


def second_gpu(main, environ=None, devices=None):
    """The gpu_pool.Device to hold part of the transformer, or None. ``main`` is the installation card's UUID.

    ``environ`` is the ComfyUI process's own (os.environ): under FreeVideo's launcher its CUDA_VISIBLE_DEVICES is
    FreeVideo's pin and the user's own value is kept beside it (gpu_pool.requested_visibility)."""
    environ = os.environ if environ is None else environ
    setting = (environ.get(SETTING) or saved_choice(environ) or 'auto').strip().lower()
    if setting in gpu_pool.OFF or not main or not main.upper().startswith('GPU-') or ',' in main:
        return None
    devices = gpu_pool.enumerate_devices(environ) if devices is None else devices
    others = [d for d in devices if d.uuid.lower() != main.lower()]
    if setting != 'auto':
        return next((d for d in others if setting in (str(d.index), d.uuid.lower())), None)
    shown = gpu_pool.visible_devices(devices, gpu_pool.requested_visibility(environ),
                                     gpu_pool.requested_order(environ)) or []
    allowed = {item.strip() for item in environ.get('FREEVIDEO_GPU_ALLOW', '').split(',') if item.strip()}
    fit = [d for d in others if d in shown and d.capability >= MIN_CAPABILITY and d.total_bytes >= MIN_BYTES
           and (not allowed or str(d.index) in allowed or d.uuid in allowed)]
    return max(fit, key=lambda d: (d.total_bytes, -d.index), default=None)


SAVED = 'ltx-settings.json'
KEY = 'second_gpu'


def _saved_path(environ=None):
    environ = os.environ if environ is None else environ
    if environ.get('FREEVIDEO_HOME'):
        return Path(environ['FREEVIDEO_HOME']).expanduser() / SAVED
    from .system import install_root
    return Path(install_root()) / SAVED


def saved_choice(environ=None):
    """The Settings choice: 'auto', 'off' or a card's UUID; None when nothing was saved or the file cannot be read."""
    try:
        value = json.loads(_saved_path(environ).read_text(encoding='utf-8')).get(KEY)
    except Exception:  # noqa: BLE001 -- no saved choice
        return None
    if value in ('auto', 'off') or (isinstance(value, str) and value.upper().startswith('GPU-') and len(value) < 80):
        return value
    return None


def save_choice(value, environ=None):
    """Save 'auto', 'off' or a card's UUID (the other settings in the file are kept)."""
    if not (value in ('auto', 'off') or (isinstance(value, str) and value.upper().startswith('GPU-') and len(value) < 80)):
        raise ValueError('Invalid second card')
    _save(KEY, value, environ)


MAX_KEY = 'max_model'
MAX_SETTING = 'FREEVIDEO_LTX_MAX_MODEL'
MAX_MODELS = ('full', 'distilled')


def max_model(environ=None):
    """What the Max level runs: 'full' (the default) or 'distilled' (the variable, else Settings)."""
    environ = os.environ if environ is None else environ
    value = (environ.get(MAX_SETTING) or '').strip().lower()
    if value in MAX_MODELS:
        return value
    try:
        value = json.loads(_saved_path(environ).read_text(encoding='utf-8')).get(MAX_KEY)
    except Exception:  # noqa: BLE001 -- nothing saved: the default
        return 'full'
    return value if value in MAX_MODELS else 'full'


def max_full(environ=None):
    """Whether the Max level runs the full model (ltx_geometry.levels)."""
    return max_model(environ) == 'full'


def max_settings(environ=None):
    """Settings > Models: what Max runs, whether the variable decides instead, and whether the full model is there."""
    environ = os.environ if environ is None else environ
    from .ltx_capabilities import _full_model_ready
    return dict(choice=max_model(environ), variable=(environ.get(MAX_SETTING) or '').strip().lower() in MAX_MODELS,
                full_ready=_full_model_ready())


def choose_max(value, environ=None):
    if value not in MAX_MODELS:
        raise ValueError('Invalid Max model')
    _save(MAX_KEY, value, environ)


def _save(key, value, environ=None):
    path = _saved_path(environ)
    try:
        current = json.loads(path.read_text(encoding='utf-8'))
        current = current if isinstance(current, dict) else {}
    except Exception:  # noqa: BLE001 -- a new or unreadable file starts afresh
        current = {}
    current[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + '.tmp')
    staged.write_text(json.dumps(current, indent=2), encoding='utf-8')
    os.replace(staged, path)


def usable(device):
    """'' when the card can hold part of LTX-2.3, else why not ('memory' or 'old')."""
    if device.total_bytes < MIN_BYTES:
        return 'memory'
    if device.capability < MIN_CAPABILITY:
        return 'old'
    return ''


def main_card(environ=None, devices=None):
    """The installation's card (the first CUDA_VISIBLE_DEVICES shows this process), or None."""
    environ = os.environ if environ is None else environ
    devices = gpu_pool.enumerate_devices(environ) if devices is None else devices
    shown = gpu_pool.visible_devices(devices, environ.get('CUDA_VISIBLE_DEVICES'), environ.get('CUDA_DEVICE_ORDER'))
    return shown[0] if shown else None


def settings(environ=None, devices=None):
    """What Settings > Models shows: the main card, every other card (by nvidia-smi index, never by UUID, since the
    page can be opened from the LAN), the saved choice, what Automatic picks and whether the variable overrides it."""
    environ = os.environ if environ is None else environ
    devices = gpu_pool.enumerate_devices(environ) if devices is None else devices
    main = main_card(environ, devices)
    saved = saved_choice(environ) or 'auto'
    if main is None:
        return dict(main=None, cards=[], choice='auto', auto=None, active=None, variable=bool(environ.get(SETTING)))
    others = [d for d in devices if d.uuid.lower() != main.uuid.lower()]
    automatic = second_gpu(main.uuid, {**environ, SETTING: 'auto'}, devices)
    active = second_gpu(main.uuid, environ, devices)
    chosen = next((d for d in others if d.uuid.lower() == saved.lower()), None)
    return dict(
        main=dict(index=main.index, name=main.name, total_bytes=main.total_bytes),
        cards=[dict(index=d.index, name=d.name, total_bytes=d.total_bytes, unusable=usable(d)) for d in others],
        choice=saved if saved in ('auto', 'off') else (chosen.index if chosen else 'auto'),
        auto=automatic.index if automatic else None, active=active.index if active else None,
        variable=bool(environ.get(SETTING)))


def choose(value, environ=None, devices=None):
    """Save the page's choice: 'auto', 'off' or another card's nvidia-smi index (saved as its UUID)."""
    environ = os.environ if environ is None else environ
    if value in ('auto', 'off'):
        save_choice(value, environ)
        return
    devices = gpu_pool.enumerate_devices(environ) if devices is None else devices
    main = main_card(environ, devices)
    card = next((d for d in devices if isinstance(value, int) and not isinstance(value, bool) and d.index == value
                 and (main is None or d.uuid != main.uuid)), None)
    if card is None or usable(card):
        raise ValueError('That card cannot be the second card')
    save_choice(card.uuid, environ)
