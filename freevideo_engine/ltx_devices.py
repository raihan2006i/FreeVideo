"""The second NVIDIA card an LTX-2.3 video may use besides the installation's own (ltx_worker's split).

LTX-2.3's transformer (48 blocks, about 18 GB in fp8) does not fit on one consumer card, so the installation's card
streams blocks from system memory a block at a time. A second card keeps the last blocks resident and runs them
itself: fewer blocks to stream, less system memory held, and the work of those blocks on another GPU.

One LTX video already needs most of a 40 GB machine's memory, so in LTX mode FreeVideo does not run one video per
card (gpu_pool.pool_allowed); a second card helps the one video instead.

FREEVIDEO_LTX_SECOND_GPU: auto (the default: the largest other card with 6 GB or more, Ampere or newer, of those the
user's CUDA_VISIBLE_DEVICES and FREEVIDEO_GPU_ALLOW allow), off, or a card's nvidia-smi index or UUID.
"""
import os

from . import gpu_pool

SETTING = 'FREEVIDEO_LTX_SECOND_GPU'
MIN_BYTES = 6 * 2 ** 30
MIN_CAPABILITY = (8, 0)  # bf16 compute


def second_gpu(main, environ=None, devices=None):
    """The gpu_pool.Device to hold part of the transformer, or None. ``main`` is the installation card's UUID.

    ``environ`` is the ComfyUI process's own (os.environ): under FreeVideo's launcher its CUDA_VISIBLE_DEVICES is
    FreeVideo's pin and the user's own value is kept beside it (gpu_pool.requested_visibility)."""
    environ = os.environ if environ is None else environ
    setting = (environ.get(SETTING) or 'auto').strip().lower()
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
