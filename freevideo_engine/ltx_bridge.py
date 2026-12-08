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
# The LTX-2 Community License Agreement (5 January 2026, Attachment A item 5) asks that generated content is not
# placed anywhere without saying plainly that it is machine generated. Said when a video is saved, and in docs/ltx23.md.
AI_LABEL = 'Say it is AI-generated wherever you publish it (LTX-2 Community License).'
WORKER_ALLOCATOR = 'backend:native,expandable_segments:True'
NOT_AVAILABLE = 'is not available with LTX-2.3.'
# Said when a video longer than one part is asked for and parts cannot be run here (no chain runner).
LONG_VIDEO_MESSAGE = ('LTX-2.3 mode makes a video longer than %d seconds in parts, and parts cannot be run here.'
                      % (ltx_geometry.MAX_FRAMES // ltx_geometry.FPS))
LONG_VIDEO_NEXT = ('Ask for %d seconds or less, or start FreeVideo with the continuous generation backend.'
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
    from .ltx_card_frame import DRAWING
    if DRAWING.is_set():
        # klein is drawing a card frame and needs the card (ltx_card_frame.draw).
        return dict(warm='skipped', reason='card_frame')
    if level != 'full' or mode == 'conservative':
        return dict(warm='ready' if KEPT.alive() else 'skipped', reason='ltx_full_only')
    from .comfy_bridge import source_root
    source = Path(source_root()).resolve()
    root, machine, python, model, environment, second = worker_setup(source, environ)
    if keep_seconds(environment) <= 0:
        return dict(warm='skipped', reason='keeping_off')
    if not KEPT.alive() and lease_taken(environment.get('FREEVIDEO_LOCK_PATH') or Path(root) / 'engine.lock'):
        # The picture worker keeps klein (its session holds engine.lock), or something else runs: a worker started now
        # would end at once on the lock (preload_failed). As the H3 warm-up does, nothing is taken from it; a video
        # that starts stops an idle picture worker itself (stop_prestart_for_generation).
        return dict(warm='skipped', reason='lease_busy')
    folder = Path(root) / 'cache' / 'ltx-warm'
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / ('warm-%s.json' % uuid.uuid4().hex)
    shape = ltx_geometry.geometry(seconds=5)
    request = worker_request('', shape, ltx_geometry.DISTILLED_STEPS, 0, folder / 'warm.mp4', folder / 'warm.json',
                             model, second_gpu=second.name if second else None)
    save(staged, request)
    return KEPT.preload(python, source, environment, staged, Path(root) / 'logs' / 'ltx-warm.log',
                        Path(root) / 'logs' / 'ltx-worker.log')


def opening_preview(picture, run, steps):
    """klein's opening frame as the page's frame preview (the player shows it while the video is made), or None.

    The page shows H3's sampling previews from run/frame-preview.jpg (comfy_progress REPORTS.preview); LTX-2.3 has no
    sampling preview, so the drawn first frame is shown there instead, as a strip of one frame."""
    from .frame_preview import FILE
    try:
        from PIL import Image
        with Image.open(picture) as image:
            frame = image.convert('RGB')
        frame.thumbnail((640, 360))
        temporary = Path(run) / (FILE + '.tmp')
        frame.save(temporary, 'JPEG', quality=88)
        os.replace(temporary, Path(run) / FILE)
    except Exception as error:  # noqa: BLE001 -- a preview cannot prevent generation
        logging.warning('[FreeVideo] LTX-2.3: the first frame preview was not written: %r', error)
        return None
    return dict(serial=1, step=1, total=max(1, int(steps)), frames=1, frame_width=frame.width,
                frame_height=frame.height)


def lease_taken(path):
    """True while something holds the installation lock (engine.lock); it is taken and given back at once to tell."""
    from .locking import runtime_lock
    try:
        with runtime_lock(path, inherit=False):
            return False
    except (BlockingIOError, OSError):
        return True


class LtxProgress:
    """The whole video's fraction and time left for the page (the top bar, Run status), in LTX-2.3 mode.

    H3's estimator (comfy_bridge.WholeVideoProgress) is fitted to H3's stages; without one the messages carried no
    overall fraction and the page showed 0% to the end. Before sampling the fraction follows the time spent against
    ltx_capabilities.estimate_seconds; once steps arrive it is reckoned from the steps left (the measured step time
    once two are done), then the decoding. It never goes back and stays below 1 until the video is saved."""

    def __init__(self, shape, steps, clock=time.monotonic):
        from . import ltx_capabilities as caps
        self.clock, self.started, self.steps = clock, clock(), max(1, int(steps))
        width, height, frames = shape['width'], shape['height'], shape['frames']
        self.decode = caps.DECODE_SECONDS_PER_FRAME_MP * frames * width * height / 1e6
        sampling = caps.estimate_seconds(width, height, frames, self.steps, cards=2) - caps.KEPT_SECONDS - self.decode
        self.step = max(1., (sampling - caps.FIRST_STEP_EXTRA) / self.steps)
        self.estimate = lambda card_frame: caps.estimate_seconds(width, height, frames, self.steps, card_frame=card_frame)
        self.total = self.estimate(False)
        self.shown = 0.
        self.first_step = self.done_at = None
        self.done = 0

    def configure(self, card_frame=False, **facts):
        if card_frame:
            self.total = max(self.total, self.estimate(True))

    def observe(self, event):
        pass

    def heartbeat(self):
        return None

    def annotate(self, message, *, event=None):
        now = self.clock()
        elapsed = max(0., now - self.started)
        if message.get('phase') == 'complete':
            return dict(message, overall=dict(status='complete', estimated=True, fraction=1., remaining_seconds=0.,
                                              elapsed_seconds=elapsed))
        done, total = message.get('done'), message.get('total')
        if message.get('timing_phase') == 'sampling' and isinstance(done, int) and total == self.steps:
            if self.first_step is None:
                self.first_step = (now, done)
            elif done > self.first_step[1] + 1:
                # The measured time of a step, from the second step on (the first carries its warm-up).
                self.step = (now - self.first_step[0]) / (done - self.first_step[1])
            self.done = max(self.done, done)
            if self.done >= self.steps and self.done_at is None:
                self.done_at = now
        if self.done_at is not None:
            remaining = max(2., self.decode - (now - self.done_at))
        elif self.first_step is not None:
            remaining = (self.steps - self.done) * self.step + self.decode
        else:
            remaining = max(self.total - elapsed, self.steps * self.step + self.decode)
        self.shown = max(self.shown, min(.99, elapsed / (elapsed + remaining)))
        return dict(message, overall=dict(status='running', estimated=True, fraction=self.shown,
                                          remaining_seconds=remaining, elapsed_seconds=elapsed))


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
    if isinstance(optional_text(upscale_from), str) and optional_text(upscale_from).strip():
        _refuse('The detailed 1.5x upscale of a finished video (it uses the H3 model; the 4K and fast upscales work)')
    if fast_mode is not None:
        _refuse('Fastest mode')
    if first_frame_reference:
        _refuse('The film\'s first frame as a reference')
    if voice_reference and continue_from is None:
        # The chain runner asks every continued part to keep the voice (comfy_chain.ComfyHost.inputs); LTX-2.3
        # carries on from the previous part's last frames and makes its own sound, so it is not refused there.
        _refuse('A voice reference')
    # hide_tail (MiniMax H3 makes a few extra frames at the end of a part that another continues, then hides them) is
    # asked of every part but the last by the chain runner; LTX-2.3 continues from frames it shows, so it is ignored.


def validate_request(width, height, seconds, *, frames=None, continue_from=None):
    """LTX's canvas for the page's size and length; larger or longer than LTX mode makes is made at its largest size
    of the same shape and its longest length, and `adjusted` tells the caller (see adjustment_note)."""
    if frames is None and (isinstance(seconds, bool) or not isinstance(seconds, (float, int)) or not seconds > 0):
        raise ValueError('Duration must be a positive number of seconds.')
    if continue_from is not None:
        check_continued(continue_from, width, height)
        if frames is not None:
            # A part of a long video (chain_plan) counts MiniMax H3's overlap in its frames; LTX-2.3's own context
            # (ltx_geometry.CONTEXT_FRAMES) is added by ltx_geometry.continued.
            from .chain_plan import OVERLAP
            frames = max(1, int(frames) - OVERLAP)
        return ltx_geometry.continued(width, height, frames=frames, seconds=None if frames is not None else seconds)
    return ltx_geometry.geometry(width, height, frames=frames, seconds=None if frames is not None else seconds)


def check_continued(path, width, height):
    """The video a part continues: readable, long enough, and of the same shape as the new part."""
    import av
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            size, count = (stream.codec_context.width, stream.codec_context.height), stream.frames
    except (OSError, ValueError, IndexError, av.FFmpegError):
        raise ValueError('The video to continue could not be read.') from None
    if count and count < ltx_geometry.CONTEXT_FRAMES:
        raise ValueError('The video to continue is too short to carry on from (it needs at least %.1f s).'
                         % (ltx_geometry.CONTEXT_FRAMES / ltx_geometry.FPS))
    if abs(size[0] / size[1] - width / height) > .02 * width / height:
        raise ValueError('Use the same aspect ratio as the previous video (%d × %d).' % size)
    return size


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
        from .ltx_devices import max_full
        return level, ltx_geometry.levels(max_full())[level]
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
    for key, value in (spec.get('media') or {}).items():
        if key == 'references' and isinstance(value, list) and value and all(
                isinstance(item, dict) and item.get('cast') for item in value):
            continue  # card pictures, each marked with its card: klein draws the first frame (ltx_cast.autopilot_cast)
        if value and key not in KEYFRAME_KEYS:
            problems.append(diagnostic(prefix + '/media/' + key,
                                       'absent (LTX-2.3 mode takes first, last and middle frames only)', None))
    for problem in problems:
        problem['message'] = problem['message'].replace('; received None.', '.')
    return problems


def agent_plan(result, spec):
    """The agent API's /plan answer with what LTX-2.3 makes: its size, length and steps, and a note when they differ
    from the request."""
    planned = result.get('chain_plan') or {}
    parts = bool(planned.get('blocks')) and not planned.get('single')
    if spec.get('continue_from'):
        # The new part after a saved video (spec frames are the new frames, as chain_plan counts them).
        shape = ltx_geometry.continued(spec['width'], spec['height'], frames=spec.get('frames'),
                                       seconds=None if spec.get('frames') else spec['seconds'])
    elif parts:
        shape = validate_request(spec['width'], spec['height'], None, frames=planned['blocks'][0]['frames'])
    else:
        shape = validate_request(spec['width'], spec['height'], spec['seconds'], frames=spec.get('frames'))
    level = spec.get('quality')
    if level not in ltx_geometry.LEVELS:
        level = steps_for(spec['base_steps'], spec['two_pass'], spec['refine_steps'], spec.get('step_cache'),
                          spec.get('upscale'))[0]
    from .ltx_devices import max_full
    steps = ltx_geometry.levels(max_full())[level]
    result['geometry'] = dict(width=shape['width'], height=shape['height'], frames=shape['frames'],
                              seconds=shape['seconds'], fps=shape['fps'], video_model='ltx23')
    result['sampling'] = dict(two_pass=False, total_steps=steps, level=level, video_model='ltx23',
                              first_pass=dict(width=shape['width'], height=shape['height'], frames=shape['frames']),
                              second_pass=None)
    if parts:
        # Longer than one part: the parts as planned (each at most ltx_geometry.MAX_FRAMES; the first part is
        # the canvas above, and every next one continues from the part before it).
        result['geometry'].update(seconds=planned['seconds'], frames=round(planned['seconds'] * shape['fps']))
    else:
        result['chain_plan'] = dict(seconds=shape['seconds'], frames=shape['frames'], single=True, hide_frames=0,
                                    blocks=[dict(seconds=shape['seconds'], frames=shape['frames'],
                                                 new_frames=shape['frames'])])
    result['warnings'] = [w for w in result['warnings'] if not w.startswith('Longer than 15 s')]
    note = adjustment_note(dict(shape, requested=dict(shape['requested'], frames=shape['frames'])) if parts else shape)
    if note:
        result['warnings'].append(note + '.')
    return result


KEYFRAME_KEYS = ('first', 'last', 'middle')


def check_media(media):
    """LTX-2.3 mode takes pictures as keyframes: a first frame, a last frame, and middle frames between them (each
    {'path', 'frame'}). References are taken only when every one comes from a character, scene or prop card: the card's
    words are in the prompt (ltx_cast) and its pictures and voice are not used. Anything else is refused by name.
    Returns {'first', 'last', 'middle', 'loras', 'cards'} as present."""
    media = media or {}
    names = dict(references='Using reference pictures, clips or audio (character, scene and prop cards work)',
                 audio='Using reference or original audio', depth='Using depth references')
    from .ltx_cast import references
    cards = references(media.get('references')) if media.get('references') else None
    for key, value in media.items():
        if key in KEYFRAME_KEYS + ('loras', 'version', 'schema_version') or not value:
            continue
        if key == 'references' and cards is not None:
            continue  # a card's words are in the prompt (ltx_cast); its pictures and voice are not used
        _refuse(names.get(key, 'The input "%s"' % key))
    chosen = {}
    if cards is not None:
        chosen['cards'] = cards
    for key in ('first', 'last'):
        if media.get(key) is not None:
            if not isinstance(media[key], str):
                raise ValueError('The %s frame must be a picture.' % key)
            chosen[key] = media[key]
    middle = media.get('middle') or []
    if middle:
        if not ('first' in chosen and 'last' in chosen):
            raise ValueError('Middle frames need both a first frame and a last frame.')
        if not isinstance(middle, list) or not all(isinstance(row, dict) and isinstance(row.get('path'), str)
                                                    and type(row.get('frame')) is int for row in middle):
            raise ValueError('A middle frame must be a picture at a frame number.')
        chosen['middle'] = [dict(path=row['path'], frame=row['frame']) for row in middle]
    if media.get('loras'):
        chosen['loras'] = media['loras']  # checked against the model and the LTX folder in generate (ltx_lora)
    return chosen


def task_name(media):
    """The run's task, as video.request.json names it (ltx_generate.write_report): t2v, i2v, l2v or fl2v."""
    if media.get('last'):
        return 'fl2v' if media.get('first') else 'l2v'
    return 'i2v' if media.get('first') else 't2v'


def generate(prompt, width, height, seconds, seed, output_directory, *,
             source=None, environ=None, metadata=None, progress=None, interrupted=None,
             release_models=None, export_inputs=None, two_pass=True, encoder_prewarm=None,
             force_regenerate=False, base_steps=8, refine_steps=3, comfy_metadata=None,
             prompt_rewrite_report=None, preview=False, refine_from=None, report_extra=None,
             continue_from=None, frames=None, first_frame_reference=False, voice_reference=False, hide_tail=False,
             step_cache=None, upscale_factor=2, allow_empty_prompt=False, upscale_from=None, upscale_to=None,
             fast_mode=None, shown_estimate=None, card_frame=True):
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
    shape = validate_request(width, height, seconds, frames=frames, continue_from=continue_from)
    source = Path(source or source_root()).resolve()
    root, machine, python, model, environment, second = worker_setup(source, environ)
    full_model = None
    from .ltx_devices import max_full
    if ltx_geometry.full_level(level, max_full(environ)):
        from .ltx_generate import ltx_full_model
        full_model = ltx_full_model(model, environment)  # a plain message when it is not installed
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
             'model': str(full_model or model)}
    if level:
        state['level'] = level
    if full_model:
        state['schedule'] = 'full'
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
    try:
        whole_progress = LtxProgress(shape, steps)
    except Exception:  # noqa: BLE001 -- a progress estimate cannot prevent generation
        whole_progress = _PlainProgress()
    whole_progress = _SafeProgress(whole_progress)
    from .comfy_progress import REPORTS
    report_id = REPORTS.register(output)

    shown_frame = [None]

    def send_progress(message, event=None):
        if progress:
            value = whole_progress.annotate(dict(message, report_id=report_id), event=event)
            if shown_frame[0] is not None and message.get('phase') != 'complete':
                value = dict(value, frame_preview=shown_frame[0])
            progress(value)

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
        keys = {}
        if export_inputs:
            send_progress({'label': 'Retaining and checking input media', 'timing_phase': 'encoding'})
            extra = export_inputs(run, dict(shape)) or {}
            if extra.get('conditioning'):
                _refuse('Saved H3 conditioning')
            keys = check_media(extra.get('media'))
            if keys.get('loras'):
                from .ltx_lora import check_rows, lora_folders
                keys['loras'] = check_rows(keys['loras'], model, lora_folders())
            if extra.get('media'):
                save(run / 'media.json', extra['media'])
                from .private_refs import hold
                hold('video:' + run.name, extra['media'])
            from . import ltx_card_frame
            if card_frame and ltx_card_frame.wanted(keys, continue_from, environment):
                # Cards and no first frame: klein draws one with the cards' people in it (ltx_card_frame).
                whole_progress.configure(card_frame=True)
                send_progress({'label': 'Drawing the first frame from the cards (FLUX.2 [klein])',
                               'timing_phase': 'encoding'})
                try:
                    keys['first'], state['card_frame'] = ltx_card_frame.draw(
                        prompt, extra['media'].get('references'), shape, seed, run, output_directory=output_directory,
                        python=python, source=source, environment=environment, interrupted=interrupted)
                    shown_frame[0] = opening_preview(keys['first'], run, steps)
                    if shown_frame[0]:
                        send_progress({'label': 'First frame drawn; loading the video model'})
                except RuntimeError as error:
                    state['card_frame'] = dict(error=str(error))
                    logging.warning("[FreeVideo] LTX-2.3: %s; the video uses the cards' words only.", error)
                    send_progress({'label': "Could not draw the first frame; using the cards' words only"})
                save(run / 'comfy-request.json', state)
            elif not card_frame and (keys.get('cards') or {}).get('pictures'):
                state['card_frame'] = dict(off='Turned off (Create panel switch, or card_frame false); the video '
                                                'uses the cards\' words only.')
        request = worker_request(prompt, shape, steps, seed, output, run / 'video.engine.json', model,
                                 image=keys.get('first'), last=keys.get('last'), middle=keys.get('middle'),
                                 second_gpu=second.name if second else None, loras=keys.get('loras'),
                                 full_model=full_model)
        if not request['prompt'] and allow_empty_prompt is not True:
            raise ValueError('The prompt is empty for LTX-2.3.')
        save(staged, request)
        state['prompt_used'] = request['prompt']
        if continue_from is not None:
            if keys.get('first'):
                raise ValueError('A continued part starts where the previous video ends, so it takes no first frame. '
                                 'Remove the first frame, or clear "Extend from video".')
            # The worker makes the previous video's last frames and the new ones together (ltx_geometry.continued).
            request.update(frames=shape['worker_frames'], context=str(continue_from),
                           context_frames=shape['context_frames'])
            for row in request.get('middle') or ():
                row['frame'] += shape['context_frames']
            save(staged, request)
            state['continued_from'] = str(continue_from)
        if keys:
            state['task'] = task_name(keys)
        if keys.get('cards'):
            from .ltx_cast import NOTE
            state['cards'] = dict(keys['cards'], note=NOTE if 'seconds' not in (state.get('card_frame') or {}) else
                                  "LTX-2.3 started from a first frame FLUX.2 [klein] drew from the cards' pictures.")
            logging.info('[FreeVideo] %s', state['cards']['note'])
        if keys.get('loras'):
            state['loras'] = [dict(name=Path(row['path']).name, strength=row['strength']) for row in keys['loras']]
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
        send_progress({'label': 'Video saved (LTX-2.3, with sound). ' + AI_LABEL, 'phase': 'complete', 'done': steps,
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
