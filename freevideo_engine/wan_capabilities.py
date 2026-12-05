"""The Create panel's size, length and Quality menus in Wan 2.2 mode.

Same response shape as capabilities.build (status 'ready', sizes, lengths, tiers, summary), so the page needs no
change, but filled from Wan's own limits: up to 1280 x 704 (0.86 MP), 1 to 5 seconds (4n+1 frames at 24 fps),
and FreeVideo's level names at Wan step counts. Estimates come from the RTX 3060 12 GB measurements
(Checkpoint 2) scaled by work; they are labelled with that basis.
"""
import math

from . import wan_geometry as wg
from . import tiers as quality_tiers
from .capabilities import UNAVAILABLE, content_revision

GiB = 1024 ** 3
# Measured on an RTX 3060 12 GB, 1280 x 704 x 121 frames, transformer group offload (Checkpoint 2).
STEP_SECONDS = 71.0          # one step, both guidance passes
DECODE_SECONDS = 330.0       # VAE decode with tiling
FIXED_SECONDS = 60.0         # text encoding child + model load + saving
FULL_WORK = wg.DEFAULT_WIDTH * wg.DEFAULT_HEIGHT * wg.MAX_FRAMES
# The page's size menu in Wan mode (web/video_engine.js reads these through page_settings): each is made at
# wan_geometry.fit, the largest Wan size of its shape where it is over the limit. Each row says what is made (wan_size).
PRESETS = (.5, .75, .86)
RECOMMENDED = .86   # 1280 x 704 at 16:9, the size Wan 2.2 was trained at
SECONDS = (1, 2, 3, 4, 5)


def sizes_for(aspect='16:9', size=None, *, presets=PRESETS, fit=wg.fit):
    """The page's sizes for an aspect (computed as the page does), each with the size the model makes it at
    (`wan_size`, the page's name for it in every open-model mode)."""
    if size is not None:
        rows = [(int(size[0]), int(size[1]))]
        pixels = [rows[0][0] * rows[0][1] / 1024 ** 2]
    else:
        try:
            a, b = (float(n) for n in str(aspect).split(':'))
            ratio = a / b
            if not (ratio > 0 and math.isfinite(ratio)):
                raise ValueError
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError('Use a positive width:height aspect with supported dimensions.') from error
        rows = [(int(round(math.sqrt(p * 1024 ** 2 * ratio) / 32)) * 32, int(round(math.sqrt(p * 1024 ** 2 / ratio) / 32)) * 32)
                for p in presets]
        pixels = list(presets)
    result = []
    for (width, height), share in zip(rows, pixels):
        made = fit(width, height)
        result.append(dict(pixels=share, width=width, height=height, wan_size=dict(width=made[0], height=made[1])))
    return result


def estimate_seconds(width, height, frames, steps):
    share = width * height * frames / FULL_WORK
    return FIXED_SECONDS + share * (steps * STEP_SECONDS + DECODE_SECONDS)


def build(machine=None, *, aspect='16:9', size=None, task='t2va', **_):
    return grid(machine, aspect=aspect, size=size, task=task, model='wan22', fit=wg.fit, frames_for=wg.frames_for,
                max_frames=wg.MAX_FRAMES, levels=wg.LEVELS, default_level=wg.DEFAULT_LEVEL, presets=PRESETS,
                recommended=RECOMMENDED, seconds=SECONDS, estimate=estimate_seconds, basis='wan22_rtx3060_measured')


def grid(machine, *, aspect, size, task, model, fit, frames_for, max_frames, levels, default_level, presets,
         recommended, seconds, estimate, basis):
    """The capability answer for an open model, from its own grid, levels and time estimate (Wan 2.2, LTX-2.3)."""
    if task not in ('t2va', 'i2va', 't2v', 'i2v'):
        # References, keyframes, audio and video inputs: the bridge refuses them with a message.
        return dict(UNAVAILABLE, video_model=model, reason=model + '_task')
    sizes = sizes_for(aspect, size, presets=presets, fit=fit)
    lengths = [dict(seconds=s, frames=frames_for(seconds=s)) for s in seconds]

    def rows(name, steps):
        # The page sets the node from a level's plan (sampling_effort.js effortsFrom) and the bridge knows the level by
        # that plan (comfy_bridge.request_level), so each level keeps FreeVideo's own plan; wan_steps is what the open
        # model runs.
        plan = quality_tiers.TIERS[name]
        times = [[max(1, round(estimate(s['wan_size']['width'], s['wan_size']['height'], l['frames'], steps))) for l in lengths]
                 for s in sizes]
        return dict(steps=plan['steps'], two_pass=plan['two_pass'], step_cache=plan['step_cache'], upscale=plan['upscale'],
                    wan_steps=steps, estimate_seconds=times,
                    max_seconds=[seconds[-1]] * len(sizes), max_frames=[max_frames] * len(sizes),
                    limit=['panel'] * len(sizes), plan=[[0] * len(lengths) for _ in sizes],
                    slow_by=[[None] * len(lengths) for _ in sizes])

    tiers = {name: rows(name, steps) for name, steps in levels.items()}
    machine = machine or {}
    hardware = machine.get('hardware') or {}
    default = next((i for i, s in enumerate(sizes) if s['pixels'] == recommended), len(sizes) - 1)
    result = dict(version=1, status='ready', video_model=model,
                  machine=dict(gpu_name=hardware.get('gpu_name') or machine.get('gpu_name'),
                               vram_gib=(hardware.get('vram_total') or 0) / GiB,
                               ram_gib=(hardware.get('ram_total') or 0) / GiB,
                               system=machine.get('system'), compile_owed=False),
                  aspect=aspect, sizes=sizes, lengths=lengths, tiers=tiers,
                  fast_mode=dict(listed=False, unlisted_reason='engine'),
                  summary=dict(width=sizes[default]['width'], height=sizes[default]['height'], tier=default_level,
                               max_seconds=seconds[-1], max_frames=max_frames),
                  diagnostics=dict(basis=basis, model_reports=None, calibration=None,
                                   idle_basis='default', idle_in_use_gib={}, plan_names={'0': 'normal'}))
    result['revision'] = content_revision(result)
    return result


def page_settings():
    """What the Create panel needs to know before it is built (route /freevideo/video-model, web/video_engine.js)."""
    from .video_model import selected
    try:
        model = selected()
    except ValueError:
        model = 'h3'
    if model != 'wan22':
        return dict(model='h3')
    return dict(model='wan22', label='Wan 2.2', presets=list(PRESETS), recommended=RECOMMENDED,
                max_pixels=wg.MAX_PIXELS / 1024 ** 2, min_seconds=SECONDS[0], max_seconds=SECONDS[-1],
                default_seconds=SECONDS[-1], levels=dict(wg.LEVELS), audio=False)
