"""ComfyUI's generate call in LTX-2.3 mode (FREEVIDEO_VIDEO_MODEL=ltx23).

comfy_bridge.generate hands every request here when LTX mode is on, with the same arguments, as it does to wan_bridge
in Wan mode. This module never reads an H3 / VDN file. Features LTX-2.3 mode cannot do (yet) are refused with a plain
message before anything loads; the H3-only ones are the same as in Wan mode.

Phase 1 of the port: the switch, the grid and the refusals are in place; the engine itself (ltx_worker) is not, so
a video request ends with ENGINE_NOT_READY. The 4K and fast upscales (Real-ESRGAN, no video model) already work.
"""
from . import ltx_geometry

LABEL = 'LTX-2.3'
NOT_AVAILABLE = 'is not available with LTX-2.3.'
ENGINE_NOT_READY = ('LTX-2.3 video generation is not ready in this FreeVideo build yet: its sizes, lengths and '
                    'menus are, the engine comes next. Nothing was generated.')
LONG_VIDEO_MESSAGE = ('LTX-2.3 mode makes one video of at most %d seconds and cannot continue it into a longer one.'
                      % (ltx_geometry.MAX_FRAMES // ltx_geometry.FPS))
LONG_VIDEO_NEXT = ('Ask for %d seconds or less, or make several videos and join them in the editor.'
                   % (ltx_geometry.MAX_FRAMES // ltx_geometry.FPS))


def _refuse(what):
    raise ValueError('%s %s' % (what, NOT_AVAILABLE))


def check_request(*, preview=False, refine_from=None, continue_from=None, upscale_from=None, fast_mode=None,
                  first_frame_reference=False, voice_reference=False, hide_tail=False, step_cache=None, **_):
    """Refuse what LTX-2.3 mode cannot make, by the name the page shows."""
    from .comfy_continuation import optional_text
    if preview:
        _refuse('Preview')
    if isinstance(optional_text(refine_from), str) and optional_text(refine_from).strip():
        _refuse('Upscaling a preview')
    if continue_from is not None:
        _refuse('Continuing a video (long videos and continued parts)')
    if isinstance(optional_text(upscale_from), str) and optional_text(upscale_from).strip():
        _refuse('The detailed 1.5x upscale of a finished video (it uses the H3 model; the 4K and fast upscales work)')
    if fast_mode is not None:
        _refuse('Fastest mode')
    if first_frame_reference:
        _refuse('The film\'s first frame as a reference')
    if voice_reference:
        _refuse('A voice reference')
    if hide_tail:
        _refuse('Hide tail')


def validate_request(width, height, seconds, *, frames=None, continue_from=None):
    """LTX's canvas for the page's size and length; larger or longer than LTX mode makes is made at its largest size
    of the same shape and its longest length, and `adjusted` tells the caller (see adjustment_note)."""
    if continue_from is not None:
        _refuse('Continuing a video (long videos and continued parts)')
    if frames is None and (isinstance(seconds, bool) or not isinstance(seconds, (float, int)) or not seconds > 0):
        raise ValueError('Duration must be a positive number of seconds.')
    return ltx_geometry.geometry(width, height, frames=frames, seconds=None if frames is not None else seconds)


def adjustment_note(shape):
    """What LTX makes instead of what was asked, in words; '' when it is what was asked."""
    asked, notes = shape.get('requested') or {}, []
    if (asked.get('width'), asked.get('height')) != (shape['width'], shape['height']):
        notes.append('%d × %d instead of %d × %d' % (shape['width'], shape['height'], asked['width'], asked['height']))
    if abs(asked.get('frames', shape['frames']) - shape['frames']) > ltx_geometry.FRAME_STEP:
        notes.append('%.2f s instead of %.1f s' % (shape['seconds'], asked['frames'] / ltx_geometry.FPS))
    return ('LTX-2.3 makes ' + ' and '.join(notes)) if notes else ''


def steps_for(base_steps, two_pass, refine_steps, step_cache, upscale_factor, fast_mode=None):
    """The level the page's settings name, and the distilled model's 8 steps. A custom plan has no LTX meaning."""
    from .comfy_bridge import request_level
    level = request_level(fast_mode, base_steps, two_pass, refine_steps, step_cache, upscale_factor)
    if level in ltx_geometry.LEVELS:
        return level, ltx_geometry.LEVELS[level]
    _refuse('A custom step plan (choose a Quality level)')


def agent_problems(spec, prefix=''):
    """The agent API's checks of a video job in LTX-2.3 mode, at submit and /plan (as wan_bridge.agent_problems)."""
    from .agent.schema import diagnostic
    if spec.get('kind') != 'generate':
        return []
    problems = []
    if spec.get('preview'):
        problems.append(diagnostic(prefix + '/preview', 'false (LTX-2.3 mode has no preview)', True))
    if spec.get('refine_from'):
        problems.append(diagnostic(prefix + '/refine_from', 'absent (LTX-2.3 mode has no preview to upscale)', None))
    if spec.get('loras'):
        problems.append(diagnostic(prefix + '/loras', 'empty (LTX-2.3 mode takes no LoRAs)', None))
    for key, value in (spec.get('media') or {}).items():
        if value and key != 'first':
            problems.append(diagnostic(prefix + '/media/' + key, 'absent (LTX-2.3 mode takes only a first frame)', None))
    for problem in problems:
        problem['message'] = problem['message'].replace('; received None.', '.')
    return problems


def agent_plan(result, spec):
    """The agent API's /plan answer with what LTX-2.3 makes: its size, length and steps, and a note when they differ
    from the request."""
    shape = validate_request(spec['width'], spec['height'], spec['seconds'], frames=spec.get('frames'))
    level = spec.get('quality')
    if level not in ltx_geometry.LEVELS:
        level = steps_for(spec['base_steps'], spec['two_pass'], spec['refine_steps'], spec.get('step_cache'),
                          spec.get('upscale'))[0]
    steps = ltx_geometry.LEVELS[level]
    result['geometry'] = dict(width=shape['width'], height=shape['height'], frames=shape['frames'],
                              seconds=shape['seconds'], fps=shape['fps'], video_model='ltx23')
    result['sampling'] = dict(two_pass=False, total_steps=steps, level=level, video_model='ltx23',
                              first_pass=dict(width=shape['width'], height=shape['height'], frames=shape['frames']),
                              second_pass=None)
    result['chain_plan'] = dict(seconds=shape['seconds'], frames=shape['frames'], single=True, hide_frames=0,
                                blocks=[dict(seconds=shape['seconds'], frames=shape['frames'], new_frames=shape['frames'])])
    result['warnings'] = [w for w in result['warnings'] if not w.startswith('Longer than 15 s')]
    note = adjustment_note(shape)
    if note:
        result['warnings'].append(note + '.')
    return result


def check_media(media):
    """LTX-2.3 mode takes at most one picture, as the first frame (for now); anything else is refused by name."""
    media = media or {}
    names = dict(last='A last frame', middle='Using middle keyframes',
                 references='Using reference pictures, clips, audio or character cards', loras='Using LoRAs',
                 audio='Using reference or original audio', depth='Using depth references')
    for key, value in media.items():
        if key in ('first', 'version', 'schema_version') or not value:
            continue
        _refuse(names.get(key, 'The input "%s"' % key))
    first = media.get('first')
    if first is not None and not isinstance(first, str):
        raise ValueError('The first frame must be a picture.')
    return first


def generate(prompt, width, height, seconds, seed, output_directory, *,
             source=None, environ=None, metadata=None, progress=None, interrupted=None,
             release_models=None, export_inputs=None, two_pass=True, encoder_prewarm=None,
             force_regenerate=False, base_steps=8, refine_steps=3, comfy_metadata=None,
             prompt_rewrite_report=None, preview=False, refine_from=None, report_extra=None,
             continue_from=None, frames=None, first_frame_reference=False, voice_reference=False, hide_tail=False,
             step_cache=None, upscale_factor=2, allow_empty_prompt=False, upscale_from=None, upscale_to=None,
             fast_mode=None, shown_estimate=None):
    from .comfy_bridge import upscale_frames
    from .comfy_environment import NOT_DISPATCHED, control_process
    if control_process(environ):
        raise RuntimeError(NOT_DISPATCHED)
    if upscale_to not in (None, '', '4k', 'fast'):
        raise ValueError('Upscale size must be 4k or fast')
    if upscale_to:
        # The 4K and quick 1.5x sizes use the small frame-wise model (Real-ESRGAN), not the video model.
        return upscale_frames(upscale_from, output_directory, source=source, environ=environ, progress=progress,
                              interrupted=interrupted, release_models=release_models, comfy_metadata=comfy_metadata,
                              kind=upscale_to)
    check_request(preview=preview, refine_from=refine_from, continue_from=continue_from, upscale_from=upscale_from,
                  fast_mode=fast_mode, first_frame_reference=first_frame_reference, voice_reference=voice_reference,
                  hide_tail=hide_tail)
    if not isinstance(prompt, str):
        raise ValueError('Prompt must be text')
    if not prompt.strip() and allow_empty_prompt is not True:
        raise ValueError('Write a description of the video, or allow an empty prompt.')
    if type(seed) is not int or not 0 <= seed < 2 ** 64:
        raise ValueError('Seed must be a whole number from 0 to 2^64 - 1')
    steps_for(base_steps, two_pass, refine_steps, step_cache, upscale_factor)
    validate_request(width, height, seconds, frames=frames)
    raise ValueError(ENGINE_NOT_READY)
