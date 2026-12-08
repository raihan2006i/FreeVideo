"""LTX-2.3 generation outside the H3 engine: paths, the worker request, the run's reports, and a CLI.

Shared by ltx_bridge (ComfyUI: Create panel, agent API) and ``freevideo generate`` in LTX mode (cli.py). Reads no
H3 / VDN file. The worker itself (ltx_worker) runs in the Python environment that has diffusers with LTX-2 (by
default the one Wan mode uses).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from . import ltx_geometry
from .monitoring import save
from .wan_generate import IGNORED_FLAGS, IGNORED_WITH_VALUE, UNSUPPORTED, _machine

MODEL_FOLDER = 'LTX-2.3-Distilled-Diffusers'
REPOSITORY = 'diffusers/LTX-2.3-Distilled-Diffusers'
LTX_PYTHON_ENV, LTX_MODEL_ENV = 'FREEVIDEO_LTX_PYTHON', 'FREEVIDEO_LTX_MODEL'
SETUP_HINT = 'Download %s into <FreeVideo engine folder>/models/ltx23/ or set %%s.' % REPOSITORY
# The full (dev) model the Max level runs (ltx_geometry.FULL_LEVELS), beside the distilled folder. Its text encoder,
# tokenizer, decoders and connector shards are the distilled repository's files (same hashes); the transformer differs.
FULL_MODEL_FOLDER = 'LTX-2.3-Dev-Diffusers'
FULL_REPOSITORY = 'diffusers/LTX-2.3-Diffusers'
LTX_FULL_MODEL_ENV = 'FREEVIDEO_LTX_FULL_MODEL'
MODEL_PARTS = ('model_index.json', 'transformer', 'text_encoder', 'tokenizer', 'connectors', 'vae', 'audio_vae',
               'vocoder', 'scheduler')


class LtxSetupError(ValueError):
    """LTX mode is chosen but its Python environment or model is not there. Shown as is."""


def ltx_python(source, root=None, environ=None):
    """The Python that runs the LTX worker: FREEVIDEO_LTX_PYTHON, machine.json ltx_python, Wan mode's Python
    (FREEVIDEO_WAN_PYTHON, machine.json wan_python), or the source's .venv."""
    environ = os.environ if environ is None else environ
    machine = _machine(root) if root else {}
    chosen = (environ.get(LTX_PYTHON_ENV) or machine.get('ltx_python') or environ.get('FREEVIDEO_WAN_PYTHON')
              or machine.get('wan_python'))
    if not chosen:
        venv = Path(source) / '.venv'
        chosen = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    chosen = Path(chosen).expanduser()
    if not chosen.is_file():
        raise LtxSetupError('The LTX-2.3 Python environment is missing (%s). Set %s to a Python with diffusers 0.43 '
                            'or newer.' % (chosen, LTX_PYTHON_ENV))
    return chosen


def ltx_model(root=None, environ=None):
    """The LTX-2.3 Distilled diffusers folder: FREEVIDEO_LTX_MODEL, machine.json ltx_model, or
    <root>/models/ltx23/LTX-2.3-Distilled-Diffusers."""
    environ = os.environ if environ is None else environ
    chosen = environ.get(LTX_MODEL_ENV) or (_machine(root).get('ltx_model') if root else None)
    if not chosen:
        if root is None:
            raise LtxSetupError('The LTX-2.3 model folder is not set. ' + SETUP_HINT % LTX_MODEL_ENV)
        chosen = Path(root) / 'models' / 'ltx23' / MODEL_FOLDER
    chosen = Path(chosen).expanduser()
    missing = [name for name in MODEL_PARTS if not (chosen / name).exists()]
    if missing:
        raise LtxSetupError('The LTX-2.3 model is missing or incomplete in %s (%s). %s'
                            % (chosen, ', '.join(missing), SETUP_HINT % LTX_MODEL_ENV))
    return chosen


def full_model_folder(distilled, environ=None):
    """Where the full LTX-2.3 model is looked for: FREEVIDEO_LTX_FULL_MODEL, or beside the distilled folder."""
    environ = os.environ if environ is None else environ
    chosen = environ.get(LTX_FULL_MODEL_ENV)
    return Path(chosen).expanduser() if chosen else Path(distilled).with_name(FULL_MODEL_FOLDER)


def full_model_ready(distilled, environ=None):
    """Every file of the pinned full model is there at its size (ltx_pack_full.json; no weights read), so a download
    stopped halfway is not taken for the model."""
    from .ltx_pack import FULL_CATALOG, catalog, status
    folder = full_model_folder(distilled, environ)
    return folder.is_dir() and not status(folder, catalog(FULL_CATALOG))['missing']


def ltx_full_model(distilled, environ=None):
    """The full LTX-2.3 model folder for the Max level, or a plain message when it is not there."""
    folder = full_model_folder(distilled, environ)
    if not full_model_ready(distilled, environ):
        raise LtxSetupError('The Max quality level runs the full LTX-2.3 model, which is not installed (%s). Choose '
                            'High or lower, download it in Settings > Models (about 38 GB beside the model you have), '
                            'or set "Max quality uses" there to the distilled model.' % folder)
    return folder


def worker_request(prompt, shape, steps, seed, output, metrics, model, *, image=None, audio='generated',
                   gpu_budget_bytes=None, second_gpu=None, last=None, middle=None, loras=None, full_model=None):
    from .ltx_prompt import flatten
    request = dict(model=str(model), prompt=flatten(prompt), width=shape['width'], height=shape['height'],
                   frames=shape['frames'], steps=int(steps), seed=int(seed), output=str(output), metrics=str(metrics),
                   audio=audio)
    if image:
        request['image'] = str(image)
    if loras:
        request['loras'] = [dict(path=str(row['path']), strength=float(row['strength'])) for row in loras]
    if last:
        request['last'] = str(last)  # the last frame's picture
    if middle:
        request['middle'] = [dict(path=str(row['path']), frame=int(row['frame'])) for row in middle]
    if gpu_budget_bytes:
        request['gpu_budget_bytes'] = int(gpu_budget_bytes)
    if second_gpu:
        request['second_gpu'] = str(second_gpu)  # the worker's cuda:1 (ltx_devices)
    if full_model:
        # Max: the full model's transformer with a guidance pass; the 4-bit text encoder copy stays the distilled
        # folder's (the same text encoder), so it is neither made twice nor rebuilt while a video model is held.
        request.update(model=str(full_model), schedule='full', encoder_model=str(model))
    return request


def worker_command(python, request_path):
    return [str(python), '-B', '-m', 'freevideo_engine.ltx_worker', '--request', str(request_path)]


def write_report(output, request, engine, *, level=None, started=None, extra=None):
    """video.request.json, the run summary the library and the bridge read (success, geometry, plan, timing)."""
    output = Path(output)
    count = request['frames'] - (int(request.get('context_frames') or 0) if request.get('context') else 0)
    shape = dict(width=request['width'], height=request['height'], frames=count,
                 fps=ltx_geometry.FPS, seconds=count / ltx_geometry.FPS)
    timings = engine.get('timings') or {}
    report = dict(success=engine.get('success') is True and output.is_file() and output.stat().st_size > 0,
                  video_model='ltx23', model=engine.get('model'), geometry=shape,
                  sampling_plan=engine.get('sampling_plan'), seed=request['seed'], steps=request['steps'],
                  prompt_used=request['prompt'], audio=request.get('audio', 'generated'),
                  task=('fl2v' if request.get('image') else 'l2v') if request.get('last')
                  else 'i2v' if request.get('image') else 't2v',
                  video=dict(sample_seconds=timings.get('sampling_seconds'),
                             torch_peak_reserved_bytes=engine.get('peak_vram_reserved_bytes')),
                  resources=dict(ram=dict(process_tree_peak_guard_bytes=engine.get('peak_private_bytes'),
                                          ram_guard_metric='private')),
                  license='LTX-2 Community License Agreement (5 January 2026); free for entities under '
                          'USD 10 million annual revenue; say published videos are AI-generated')
    if level:
        report['level'] = level
    if started is not None:
        report['request_seconds'] = time.monotonic() - started
    if engine.get('failure'):
        report['failure'] = engine['failure']
    report.update(extra or {})
    save(output.with_suffix('.request.json'), report)
    return report


def failure_message(engine, returncode=None):
    failure = (engine or {}).get('failure') or {}
    message = failure.get('message') if isinstance(failure, dict) else None
    if message:
        return message
    return 'LTX-2.3 generation stopped (exit code %s). Details are in generate.log.' % returncode


def refuse_unsupported(arguments):
    for argument in arguments:
        name = argument.split('=', 1)[0]
        if name in UNSUPPORTED:
            raise ValueError('%s is not available with LTX-2.3 (%s).' % (UNSUPPORTED[name], name))
        if name == '--steps':
            raise ValueError('LTX-2.3 Distilled runs %d steps; choose a --level instead of --steps.'
                             % ltx_geometry.DISTILLED_STEPS)


def main(argv=None):
    """``freevideo generate`` in LTX mode: same --prompt-file/--out/--width/--height/--seconds/--seed."""
    argv = list(sys.argv[1:] if argv is None else argv)
    refuse_unsupported(argv)
    parser = argparse.ArgumentParser(prog='freevideo generate', description='Generate a video with sound with LTX-2.3')
    parser.add_argument('--prompt-file', type=Path, required=True)
    parser.add_argument('--allow-empty-prompt', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--width', type=int, default=ltx_geometry.DEFAULT_WIDTH)
    parser.add_argument('--height', type=int, default=ltx_geometry.DEFAULT_HEIGHT)
    length = parser.add_mutually_exclusive_group()
    length.add_argument('--frames', type=int)
    length.add_argument('--seconds', type=float)
    parser.add_argument('--seed', type=int, default=2026090901)
    parser.add_argument('--level', choices=tuple(ltx_geometry.LEVELS), help='Quality level (all run 8 steps)')
    parser.add_argument('--image', type=Path, help='First frame (image-to-video)')
    parser.add_argument('--no-audio', action='store_true', help='Leave out the sound LTX makes')
    parser.add_argument('--model', type=Path, help='LTX-2.3 Distilled diffusers folder')
    for flag in IGNORED_WITH_VALUE:
        parser.add_argument(flag, help=argparse.SUPPRESS)
    for flag in IGNORED_FLAGS:
        parser.add_argument(flag, action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    prompt = args.prompt_file.read_text(encoding='utf-8')
    if not prompt.strip() and not args.allow_empty_prompt:
        raise ValueError('The prompt is empty. Pass --allow-empty-prompt to generate from an empty prompt.')
    root = os.environ.get('FREEVIDEO_HOME')
    source = Path(__file__).resolve().parent.parent
    model = args.model or ltx_model(root)
    python = ltx_python(source, root)
    from .ltx_bridge import validate_request
    shape = validate_request(args.width, args.height, args.seconds if args.frames is None else None,
                             frames=args.frames) if (args.seconds or args.frames) \
        else ltx_geometry.geometry(args.width, args.height, seconds=5)
    if shape['adjusted']:
        print('LTX-2.3 makes %d x %d, %d frames (%.2f s) for this request.'
              % (shape['width'], shape['height'], shape['frames'], shape['seconds']), file=sys.stderr)
    level = args.level or ltx_geometry.DEFAULT_LEVEL
    count = ltx_geometry.steps_for(level)
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = output.with_suffix('.engine.json')
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED='1', PYTHONUTF8='1')
    gpu = _machine(root).get('gpu_uuid') if root else None
    if not env.get('CUDA_VISIBLE_DEVICES') and gpu:
        env['CUDA_VISIBLE_DEVICES'] = gpu
    from .ltx_devices import second_gpu
    second = second_gpu(env.get('CUDA_VISIBLE_DEVICES', ''))
    if second:
        env['CUDA_VISIBLE_DEVICES'] += ',' + second.uuid
    request = worker_request(prompt, shape, count, args.seed, output, metrics, model,
                             image=args.image.resolve() if args.image else None,
                             audio='none' if args.no_audio else 'generated',
                             second_gpu=second.name if second else None)
    staged = output.with_suffix('.ltx-request.json')
    save(staged, request)
    started = time.monotonic()
    from . import processes
    from .locking import LOCK_ENV
    # Under managed.py the engine lease is already held: the worker inherits it rather than waiting on it.
    held = (int(env[LOCK_ENV]),) if env.get(LOCK_ENV, '').isdigit() else ()
    process = processes.popen(worker_command(python, staged), env=env, start_new_session=True, pass_fds=held)
    try:
        returncode = process.wait()
    except KeyboardInterrupt:
        processes.stop(process)
        raise
    try:
        engine = json.loads(metrics.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        engine = {}
    report = write_report(output, request, engine, level=level, started=started)
    if returncode or not report['success']:
        print(failure_message(engine, returncode), file=sys.stderr)
        return returncode or 1
    print(json.dumps(dict(output=str(output), geometry=report['geometry'], steps=count,
                          request_seconds=round(report['request_seconds'], 1))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
