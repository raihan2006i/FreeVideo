"""ComfyUI's generate call in LTX-2.3 mode (FREEVIDEO_VIDEO_MODEL=ltx23).

comfy_bridge.generate hands every request here when LTX mode is on, with the same arguments, as it does to wan_bridge
in Wan mode. This module never reads an H3 / VDN file. Features LTX-2.3 mode cannot do (yet) are refused with a plain
message before anything loads; the H3-only ones are the same as in Wan mode. It runs ltx_worker in the LTX Python
environment; the run folder holds what the library reads: video.mp4 (with the sound LTX made), video.request.json,
video.engine.json, prompt.txt and comfy-request.json (whose command names 'generate').
"""
import json
import logging
import os
from pathlib import Path
import subprocess
import time
import uuid

from . import ltx_geometry, processes
from .ltx_generate import failure_message, ltx_model, ltx_python, worker_command, worker_request, write_report
from .monitoring import save

LABEL = 'LTX-2.3'
WORKER_ALLOCATOR = 'backend:native,expandable_segments:True'
NOT_AVAILABLE = 'is not available with LTX-2.3.'
LONG_VIDEO_MESSAGE = ('LTX-2.3 mode makes one video of at most %d seconds and cannot continue it into a longer one.'
                      % (ltx_geometry.MAX_FRAMES // ltx_geometry.FPS))
LONG_VIDEO_NEXT = ('Ask for %d seconds or less, or make several videos and join them in the editor.'
                   % (ltx_geometry.MAX_FRAMES // ltx_geometry.FPS))


def worker_setup(source, environ=None):
    """What runs the LTX worker for this installation: (root, machine, python, model, environment, second card).
    Shared by a video (generate) and the Create panel's warm-up (warm)."""
    from .comfy_bridge import engine_environment, installation
    root, machine = installation(source, environ)
    environment = engine_environment(root, source, environ)
    python = ltx_python(source, root, environment)
    model = ltx_model(root, environment)
    environment.update(FREEVIDEO_HOME=str(root), PYTHONPATH=str(source), PYTHONUNBUFFERED='1', PYTHONUTF8='1',
                       PYTHONIOENCODING='utf-8', NO_COLOR='1', FREEVIDEO_UI_EVENTS='1',
                       FREEVIDEO_HOST_PID=str(os.getpid()), FREEVIDEO_VIDEO_MODEL='ltx23',
                       # The worker streams transformer blocks to the GPU on a side stream. ComfyUI's own process uses
                       # the asynchronous allocator (backend:cudaMallocAsync) and its children inherit it; with it the
                       # first step failed with an illegal memory access. ltx_proof.py ran with this one.
                       PYTORCH_ALLOC_CONF=WORKER_ALLOCATOR, PYTORCH_CUDA_ALLOC_CONF=WORKER_ALLOCATOR)
    environment.setdefault('FREEVIDEO_LOCK_PATH', str(Path(root) / 'engine.lock'))
    # The installation's card, as managed.py gives the H3 engine (testing.environment); a pool's own binding wins.
    if not environment.get('CUDA_VISIBLE_DEVICES') and machine.get('gpu_uuid'):
        environment['CUDA_VISIBLE_DEVICES'] = machine['gpu_uuid']
    # A second card holds and runs the last transformer blocks (ltx_devices); the worker sees it as cuda:1.
    second = second_card(environment.get('CUDA_VISIBLE_DEVICES', ''))
    if second:
        environment['CUDA_VISIBLE_DEVICES'] += ',' + second.uuid
    for key in ('FREEVIDEO_RUNTIME_LOCK_FD', 'FREEVIDEO_RUNTIME_LOCK_HANDLE'):
        environment.pop(key, None)
    return root, machine, python, model, environment, second


def warm(level='full', mode='eager', environ=None):
    """The Create panel's warm-up in LTX mode (video_warm): with keeping on, start the kept worker and have it load
    the text encoder and the video model while the prompt is being written. 'light' and 'conservative' only report:
    reading 30 GB of files into the file cache would only push other things out of memory here."""
    from .ltx_resident import KEPT, keep_seconds
    if level != 'full' or mode == 'conservative':
        return dict(warm='ready' if KEPT.alive() else 'skipped', reason='ltx_full_only')
    from .comfy_bridge import source_root
    source = Path(source_root()).resolve()
    root, machine, python, model, environment, second = worker_setup(source, environ)
    if keep_seconds(environment) <= 0:
        return dict(warm='skipped', reason='keeping_off')
    folder = Path(root) / 'cache' / 'ltx-warm'
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / ('warm-%s.json' % uuid.uuid4().hex)
    shape = ltx_geometry.geometry(seconds=5)
    request = worker_request('', shape, ltx_geometry.DISTILLED_STEPS, 0, folder / 'warm.mp4', folder / 'warm.json',
                             model, second_gpu=second.name if second else None)
    save(staged, request)
    return KEPT.preload(python, source, environment, staged, Path(root) / 'logs' / 'ltx-warm.log',
                        Path(root) / 'logs' / 'ltx-worker.log')


def second_card(main):
    """ltx_devices.second_gpu for the ComfyUI process; a card that cannot be read leaves the video on one card."""
    try:
        from .ltx_devices import second_gpu
        return second_gpu(main)
    except Exception:  # noqa: BLE001 -- one card still makes the video
        logging.getLogger(__name__).warning('LTX-2.3: no second GPU', exc_info=True)
        return None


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
    from .comfy_bridge import (EventTail, _SafeProgress, _PlainProgress, _device_generation_lease, engine_environment,
                               installation, progress_message, source_root, upscale_frames)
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
    level, steps = steps_for(base_steps, two_pass, refine_steps, step_cache, upscale_factor)
    shape = validate_request(width, height, seconds, frames=frames)
    source = Path(source or source_root()).resolve()
    root, machine, python, model, environment, second = worker_setup(source, environ)
    run = Path(output_directory).resolve() / 'FreeVideo' / time.strftime('%Y-%m-%d', time.gmtime()) / uuid.uuid4().hex
    run.mkdir(parents=True, exist_ok=False)
    output = run / 'video.mp4'
    if prompt_rewrite_report:
        from .prompt_vlm.receipt import attach
        attach(root, prompt_rewrite_report, run)
    (run / 'prompt.txt').write_text(prompt, encoding='utf-8')
    if metadata is not None:
        save(run / 'workflow.json', metadata)
    staged = run / 'ltx-request.json'
    command = worker_command(python, staged)
    # The library reads the settings after 'generate' (comfy_library.run_settings); these are LTX's own.
    shown_command = command + ['generate', '--video-model', 'ltx23', '--width', str(shape['width']),
                               '--height', str(shape['height']), '--frames', str(shape['frames']),
                               '--seed', str(seed), '--steps', str(steps)]
    state = {'status': 'starting', 'video_model': 'ltx23', 'geometry': shape, 'seed': seed, 'installation': str(root),
             'command': shown_command, 'output': str(output), 'source': str(source), 'steps': steps,
             'model': str(model)}
    if level:
        state['level'] = level
    if second:
        state['second_gpu'] = second.name
    try:
        from server import PromptServer
        prompt_id = getattr(PromptServer.instance, 'last_prompt_id', None)
        if isinstance(prompt_id, str) and 0 < len(prompt_id) <= 128:
            state['comfy_prompt_id'] = prompt_id
    except (ImportError, AttributeError):
        pass
    save(run / 'comfy-request.json', state)
    started = time.monotonic()
    whole_progress = _SafeProgress(_PlainProgress())
    from .comfy_progress import REPORTS
    report_id = REPORTS.register(output)

    def send_progress(message, event=None):
        if progress:
            progress(whole_progress.annotate(dict(message, report_id=report_id), event=event))

    tail = EventTail(run / 'generate.log')

    def poll():
        if interrupted:
            interrupted()
        for event in tail.events():
            if event.get('event') in ('frame_preview', 'frame_preview_clear'):
                continue
            message = progress_message(event)
            if message:
                send_progress(message, event)

    process = None
    kept = False
    try:
        send_progress({'label': 'Preparing video'})
        if interrupted:
            interrupted()
        image = None
        if export_inputs:
            send_progress({'label': 'Retaining and checking input media', 'timing_phase': 'encoding'})
            extra = export_inputs(run, dict(shape)) or {}
            if extra.get('conditioning'):
                _refuse('Saved H3 conditioning')
            image = check_media(extra.get('media'))
            if extra.get('media'):
                save(run / 'media.json', extra['media'])
                from .private_refs import hold
                hold('video:' + run.name, extra['media'])
        request = worker_request(prompt, shape, steps, seed, output, run / 'video.engine.json', model, image=image,
                                 second_gpu=second.name if second else None)
        if not request['prompt'] and allow_empty_prompt is not True:
            raise ValueError('The prompt is empty for LTX-2.3.')
        save(staged, request)
        state['prompt_used'] = request['prompt']
        if image:
            state['task'] = 'i2v'
        save(run / 'comfy-request.json', state)
        note = adjustment_note(shape)
        if note:
            state['adjusted'] = note
            logging.warning('[FreeVideo] %s', note)
        send_progress({'label': 'Preparing %.2f s video with sound · %d × %d · LTX-2.3, %d steps%s'
                       % (shape['seconds'], shape['width'], shape['height'], steps, ' · ' + note if note else '')})
        if release_models:
            release_models()
        from .ltx_resident import KEPT, keep_seconds
        if keep_seconds(environment) > 0:
            # The kept worker (ltx_resident) loads the video model once and keeps it for the next video.
            kept = True
            (run / 'generate.log').touch()
            state.update(status='running', kept_worker=True)
            save(run / 'comfy-request.json', state)
            ok = KEPT.run(python, source, environment, staged, run / 'generate.log',
                          Path(root) / 'logs' / 'ltx-worker.log', poll)
            poll()
            returncode = 0 if ok else 1
        else:
            with _device_generation_lease(environment) as held, (run / 'generate.log').open('wb') as log:
                process = processes.popen(command, env=environment, cwd=source, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                          supervise=True, pass_fds=held)
                state.update(status='running', pid=process.pid)
                save(run / 'comfy-request.json', state)
                while process.poll() is None:
                    poll()
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
                poll()
            returncode = process.returncode
        try:
            engine = json.loads((run / 'video.engine.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            engine = {}
        report = write_report(output, request, engine, level=level, started=started, extra=report_extra)
        if returncode or not report['success'] or len(engine.get('step_seconds', [])) != steps:
            raise RuntimeError(failure_message(engine, returncode))
        if comfy_metadata:
            from .comfy_metadata import embed_comfy_metadata
            state['workflow_in_video'] = embed_comfy_metadata(output, **comfy_metadata)
        state.update(status='complete', request_seconds=report.get('request_seconds'),
                     engine_report=str(run / 'video.engine.json'))
        send_progress({'label': 'Video saved (LTX-2.3, with sound)', 'phase': 'complete', 'done': steps,
                       'total': steps})
        try:
            from .comfy_capabilities import changed
            changed()
        except Exception:
            pass
        return output
    except BaseException as error:
        cancelled = isinstance(error, KeyboardInterrupt) or type(error).__name__ in ('InterruptProcessingException', 'CancelledError')
        state.update(status='cancelled' if cancelled else 'failed', error=repr(error))
        try:
            if cancelled:
                save(run / 'comfy-request.json', state)
        finally:
            if process is not None:
                processes.stop(process)
            if kept:
                from .ltx_resident import KEPT
                KEPT.stop('cancelled' if cancelled else 'failed')
        raise
    finally:
        state['bridge_seconds'] = time.monotonic() - started
        save(run / 'comfy-request.json', state)
