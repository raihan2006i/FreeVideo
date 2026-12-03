"""The Create panel's size, length and Quality menus in Wan 2.2 mode.

Same response shape as capabilities.build (status 'ready', sizes, lengths, tiers, summary), so the page needs no
change, but filled from Wan's own limits: up to 1280 x 704 (0.86 MP), 1 to 5 seconds (4n+1 frames at 24 fps),
and FreeVideo's level names at Wan step counts. Estimates come from the RTX 3060 12 GB measurements
(Checkpoint 2) scaled by work; they are labelled with that basis.
"""
import math

from . import wan_geometry as wg
from .capabilities import UNAVAILABLE, content_revision

GiB = 1024 ** 3
# Measured on an RTX 3060 12 GB, 1280 x 704 x 121 frames, transformer group offload (Checkpoint 2).
STEP_SECONDS = 71.0          # one step, both guidance passes
DECODE_SECONDS = 330.0       # VAE decode with tiling
FIXED_SECONDS = 60.0         # text encoding child + model load + saving
FULL_WORK = wg.DEFAULT_WIDTH * wg.DEFAULT_HEIGHT * wg.MAX_FRAMES
SIZE_SHARES = (.5, .75, 1.)  # of Wan's pixel limit
SECONDS = (1, 2, 3, 4, 5)


def sizes_for(aspect='16:9', size=None):
    """Wan sizes for an aspect, largest at Wan's pixel limit; one given size is checked against the limit."""
    if size is not None:
        shape = wg.geometry(*size)
        return [dict(pixels=shape['width'] * shape['height'] / 1024 ** 2, width=shape['width'], height=shape['height'])]
    try:
        a, b = (float(n) for n in str(aspect).split(':'))
        ratio = a / b
        if not (ratio > 0 and math.isfinite(ratio)):
            raise ValueError
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('Use a positive width:height aspect with supported dimensions.') from error
    result, seen = [], set()
    for share in SIZE_SHARES:
        pixels = wg.MAX_PIXELS * share
        width = max(wg.MIN_SIDE, int(round(math.sqrt(pixels * ratio) / wg.SIDE_STEP)) * wg.SIDE_STEP)
        height = max(wg.MIN_SIDE, int(round(math.sqrt(pixels / ratio) / wg.SIDE_STEP)) * wg.SIDE_STEP)
        while width * height > wg.MAX_PIXELS:
            # Shrink the side that keeps the shape closest to the aspect.
            if abs((width - wg.SIDE_STEP) / height - ratio) <= abs(width / (height - wg.SIDE_STEP) - ratio):
                width -= wg.SIDE_STEP
            else:
                height -= wg.SIDE_STEP
        if (width, height) not in seen:
            seen.add((width, height))
            result.append(dict(pixels=width * height / 1024 ** 2, width=width, height=height))
    return result


def estimate_seconds(width, height, frames, steps):
    share = width * height * frames / FULL_WORK
    return FIXED_SECONDS + share * (steps * STEP_SECONDS + DECODE_SECONDS)


def build(machine=None, *, aspect='16:9', size=None, task='t2va', **_):
    if task not in ('t2va', 'i2va', 't2v', 'i2v'):
        # References, keyframes, audio and video inputs: the bridge refuses them with a message.
        return dict(UNAVAILABLE, video_model='wan22', reason='wan22_task')
    sizes = sizes_for(aspect, size)
    lengths = [dict(seconds=s, frames=wg.frames_for(seconds=s)) for s in SECONDS]

    def rows(steps):
        times = [[max(1, round(estimate_seconds(s['width'], s['height'], l['frames'], steps))) for l in lengths]
                 for s in sizes]
        return dict(steps=steps, two_pass=False, step_cache=None, upscale=2, estimate_seconds=times,
                    max_seconds=[SECONDS[-1]] * len(sizes), max_frames=[wg.MAX_FRAMES] * len(sizes),
                    limit=['panel'] * len(sizes), plan=[[0] * len(lengths) for _ in sizes],
                    slow_by=[[None] * len(lengths) for _ in sizes])

    tiers = {name: rows(steps) for name, steps in wg.LEVELS.items()}
    machine = machine or {}
    hardware = machine.get('hardware') or {}
    default = len(sizes) - 1
    result = dict(version=1, status='ready', video_model='wan22',
                  machine=dict(gpu_name=hardware.get('gpu_name') or machine.get('gpu_name'),
                               vram_gib=(hardware.get('vram_total') or 0) / GiB,
                               ram_gib=(hardware.get('ram_total') or 0) / GiB,
                               system=machine.get('system'), compile_owed=False),
                  aspect=aspect, sizes=sizes, lengths=lengths, tiers=tiers,
                  fast_mode=dict(listed=False, unlisted_reason='engine'),
                  summary=dict(width=sizes[default]['width'], height=sizes[default]['height'], tier=wg.DEFAULT_LEVEL,
                               max_seconds=SECONDS[-1], max_frames=wg.MAX_FRAMES),
                  diagnostics=dict(basis='wan22_rtx3060_measured', model_reports=None, calibration=None,
                                   idle_basis='default', idle_in_use_gib={}, plan_names={'0': 'normal'}))
    result['revision'] = content_revision(result)
    return result
