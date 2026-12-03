"""Wan 2.2 generation outside the H3 engine: paths, the worker request, the run's reports, and a CLI.

Shared by wan_bridge (ComfyUI: Create panel, agent API) and ``freevideo generate`` in Wan mode
(cli.py). Reads no H3 / VDN file. The worker itself runs in the Wan Python environment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import wan_geometry
from .monitoring import save

MODEL_FOLDER = 'Wan2.2-TI2V-5B-Diffusers'
WAN_PYTHON_ENV, WAN_MODEL_ENV = 'FREEVIDEO_WAN_PYTHON', 'FREEVIDEO_WAN_MODEL'
SETUP_HINT = 'Run Wan setup (python -m freevideo_engine.wan_provision) or set %s.'


class WanSetupError(ValueError):
    """Wan mode is chosen but its Python environment or model is not there. Shown as is."""


def _machine(root):
    try:
        value = json.loads((Path(root) / 'machine.json').read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def wan_python(source, root=None, environ=None):
    """The Python that runs the Wan worker: FREEVIDEO_WAN_PYTHON, machine.json wan_python, or the source's .venv."""
    environ = os.environ if environ is None else environ
    chosen = environ.get(WAN_PYTHON_ENV) or (_machine(root).get('wan_python') if root else None)
    if not chosen:
        venv = Path(source) / '.venv'
        chosen = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    chosen = Path(chosen).expanduser()
    if not chosen.is_file():
        raise WanSetupError('The Wan 2.2 Python environment is missing (%s). %s' % (chosen, SETUP_HINT % WAN_PYTHON_ENV))
    return chosen


def wan_model(root=None, environ=None):
    """The Wan 2.2 TI2V-5B diffusers folder: FREEVIDEO_WAN_MODEL, machine.json wan_model, or <root>/models/wan22/."""
    environ = os.environ if environ is None else environ
    chosen = environ.get(WAN_MODEL_ENV) or (_machine(root).get('wan_model') if root else None)
    if not chosen:
        if root is None:
            raise WanSetupError('The Wan 2.2 model folder is not set. ' + SETUP_HINT % WAN_MODEL_ENV)
        chosen = Path(root) / 'models' / 'wan22' / MODEL_FOLDER
    chosen = Path(chosen).expanduser()
    missing = [name for name in ('model_index.json', 'vae', 'text_encoder', 'tokenizer', 'scheduler')
               if not (chosen / name).exists()]
    if not ((chosen / 'transformer-bf16').is_dir() or (chosen / 'transformer').is_dir()):
        missing.append('transformer')
    if missing:
        raise WanSetupError('The Wan 2.2 model is missing or incomplete in %s (%s). %s'
                            % (chosen, ', '.join(missing), SETUP_HINT % WAN_MODEL_ENV))
    return chosen


def canvas(width, height, seconds=None, frames=None):
    """FreeVideo's size and length on Wan's grid; a plain ValueError when Wan cannot make it."""
    return wan_geometry.geometry(width, height, frames=frames, seconds=seconds)


def worker_request(prompt, shape, steps, seed, output, metrics, model, *, image=None,
                   guidance=wan_geometry.DEFAULT_GUIDANCE, gpu_budget_bytes=None):
    from .wan_prompt import flatten
    request = dict(model=str(model), prompt=flatten(prompt), width=shape['width'], height=shape['height'],
                   frames=shape['frames'], steps=int(steps), guidance=float(guidance), seed=int(seed),
                   output=str(output), metrics=str(metrics), audio='silent')
    if image:
        request['image'] = str(image)
    if gpu_budget_bytes:
        request['gpu_budget_bytes'] = int(gpu_budget_bytes)
    return request


def worker_command(python, request_path):
    return [str(python), '-B', '-m', 'freevideo_engine.wan_worker', '--request', str(request_path)]


def write_report(output, request, engine, *, level=None, started=None, extra=None):
    """video.request.json, the run summary the library and the bridge read (success, geometry, plan, timing)."""
    output = Path(output)
    shape = dict(width=request['width'], height=request['height'], frames=request['frames'],
                 fps=wan_geometry.FPS, seconds=request['frames'] / wan_geometry.FPS)
    timings = engine.get('timings') or {}
    report = dict(success=engine.get('success') is True and output.is_file() and output.stat().st_size > 0,
                  video_model='wan22', model=engine.get('model'), geometry=shape,
                  sampling_plan=engine.get('sampling_plan'), seed=request['seed'], steps=request['steps'],
                  guidance=request['guidance'], prompt_used=request['prompt'], audio='silent',
                  task='i2v' if request.get('image') else 't2v',
                  video=dict(sample_seconds=timings.get('sampling_seconds'),
                             torch_peak_reserved_bytes=engine.get('peak_vram_reserved_bytes')),
                  resources=dict(ram=dict(process_tree_peak_guard_bytes=engine.get('peak_private_bytes'),
                                          ram_guard_metric='private')))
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
    return 'Wan 2.2 generation stopped (exit code %s). Details are in generate.log.' % returncode


# Options the H3 CLI takes that Wan 2.2 cannot do: refused by name, never ignored.
UNSUPPORTED = {
    '--continue-from': 'Continuing a video', '--continuation-snapshot': 'Continuing a video',
    '--continue-anchor': 'Continuing a video', '--first-frame-reference': 'Continuing a video',
    '--voice-reference': 'A voice reference', '--media': 'Reference media, keyframes and LoRAs',
    '--audio': 'Reference or original audio', '--audio-use': 'Reference or original audio',
    '--redo-sound': 'Making new sound', '--preview': 'Preview', '--refine-from': 'Upscaling a preview',
    '--upscale-from': 'Upscaling a finished video by 1.5x', '--fast-mode': 'Fastest mode',
    '--step-cache': 'The step cache', '--upscale-factor': 'The upscale factor', '--ten-bit': 'The 10-bit copy',
    '--hide-tail': 'Hide tail', '--conditioning': 'Saved H3 conditioning', '--task': 'H3 tasks',
    '--base-steps': 'H3 step counts (use --level or --steps)', '--refine-steps': 'H3 step counts (use --level or --steps)',
}
# H3 engine settings that managed.py or the H3 CLI pass along; they mean nothing to Wan.
IGNORED_WITH_VALUE = ('--cache', '--base', '--checkpoint', '--profile', '--encoder-python', '--comfy-python',
                      '--encoder-root', '--comfy-root', '--model-paths', '--encoder', '--vram-gib', '--ram-gib',
                      '--gpu-reserve-gib', '--ram-reserve-gib', '--attention', '--allocator-limit-gib',
                      '--resource-retries')
IGNORED_FLAGS = ('--two-pass', '--no-two-pass', '--no-history-placement', '--recover-placement', '--no-tuning')


def refuse_unsupported(arguments):
    for argument in arguments:
        name = argument.split('=', 1)[0]
        if name in UNSUPPORTED:
            raise ValueError('%s is not available with Wan 2.2 (%s).' % (UNSUPPORTED[name], name))


def main(argv=None):
    """``freevideo generate`` in Wan mode: same --prompt-file/--out/--width/--height/--seconds/--seed."""
    argv = list(sys.argv[1:] if argv is None else argv)
    refuse_unsupported(argv)
    parser = argparse.ArgumentParser(prog='freevideo generate', description='Generate a video with Wan 2.2 TI2V-5B')
    parser.add_argument('--prompt-file', type=Path, required=True)
    parser.add_argument('--allow-empty-prompt', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--width', type=int, default=wan_geometry.DEFAULT_WIDTH)
    parser.add_argument('--height', type=int, default=wan_geometry.DEFAULT_HEIGHT)
    length = parser.add_mutually_exclusive_group()
    length.add_argument('--frames', type=int)
    length.add_argument('--seconds', type=float)
    parser.add_argument('--seed', type=int, default=2026090901)
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument('--level', choices=tuple(wan_geometry.LEVELS), help='Quality level (default: medium, 30 steps)')
    steps.add_argument('--steps', type=int, metavar='1..100')
    parser.add_argument('--image', type=Path, help='First frame (image-to-video)')
    parser.add_argument('--model', type=Path, help='Wan 2.2 TI2V-5B diffusers folder')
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
    model = args.model or wan_model(root)
    python = wan_python(source, root)
    from .wan_bridge import validate_request
    shape = validate_request(args.width, args.height, args.seconds if args.frames is None else None,
                             frames=args.frames) if (args.seconds or args.frames) else canvas(args.width, args.height)
    if shape['adjusted']:
        print('Wan 2.2 makes %d x %d, %d frames (%.2f s) for this request.'
              % (shape['width'], shape['height'], shape['frames'], shape['seconds']), file=sys.stderr)
    level = None if args.steps else (args.level or wan_geometry.DEFAULT_LEVEL)
    count = wan_geometry.steps_for(level, args.steps)
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = output.with_suffix('.engine.json')
    request = worker_request(prompt, shape, count, args.seed, output, metrics, model,
                             image=args.image.resolve() if args.image else None)
    staged = output.with_suffix('.wan-request.json')
    save(staged, request)
    started = time.monotonic()
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED='1', PYTHONUTF8='1')
    gpu = _machine(root).get('gpu_uuid') if root else None
    if not env.get('CUDA_VISIBLE_DEVICES') and gpu:
        env['CUDA_VISIBLE_DEVICES'] = gpu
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
