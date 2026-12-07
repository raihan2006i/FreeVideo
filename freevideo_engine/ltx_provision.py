"""LTX-2.3 setup: download LTX-2.3 Distilled (diffusers), make the 4-bit text encoder copy, record the paths.

Run with the LTX Python environment (it needs torch, diffusers 0.43 or newer and huggingface_hub; the 4-bit copy
also needs bitsandbytes):

    .venv\\Scripts\\python -m freevideo_engine.ltx_provision --root <FreeVideo engine folder> [--model DIR]
        [--download] [--encoder-copy]

Fetches only the LTX-2.3 repository (LTX-2 Community License Agreement), its pinned revision with every file's
sha256 (ltx_pack); never an H3 / VDN file. Without --download
an existing model folder is checked. machine.json gains ltx_model and ltx_python; nothing else in it changes.

--encoder-copy makes the ready-made 4-bit Gemma text encoder beside the model now (about a minute and 7.8 GB on
disk; ltx_worker.build_encoder_cache) instead of on the first kept video. It runs on the installation's card
(machine.json gpu_uuid) and needs about 8 GB of its memory free.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

from .ltx_generate import MODEL_FOLDER, REPOSITORY


def default_model(root):
    return Path(root) / 'models' / 'ltx23' / MODEL_FOLDER


def download(model, revision=None, *, root=None):
    """The pinned revision's files (ltx_pack.json), hash-checked and resumable; --revision fetches another
    revision with huggingface_hub instead, unchecked."""
    if revision:
        from huggingface_hub import snapshot_download
        snapshot_download(REPOSITORY, revision=revision, local_dir=str(model))
        return
    from . import ltx_pack
    shown = {}

    def progress(value):
        step = (value['phase'], int(100 * value['done'] / max(1, value['total'])) // 5)
        if step != shown.get('step'):
            shown['step'] = step
            print('%s %d%% of %.1f GB' % ('Checking' if value['phase'] == 'verify' else 'Downloading',
                                         5 * step[1], value['total'] / 1e9), flush=True)
    ltx_pack.install(model, progress, engine_root=root)


def record(root, model, python):
    """Add ltx_model and ltx_python to machine.json; every other key stays as it is."""
    from .monitoring import save
    path = Path(root) / 'machine.json'
    machine = json.loads(path.read_text(encoding='utf-8'))
    machine.update(ltx_model=str(model), ltx_python=str(python))
    save(path, machine)


def encoder_copy(root, model):
    """The 4-bit text encoder copy, made on the installation's card. Returns its folder."""
    if importlib.util.find_spec('bitsandbytes') is None:
        raise SystemExit('The 4-bit text encoder needs bitsandbytes: pip install bitsandbytes (in the LTX Python).')
    try:
        machine = json.loads((Path(root) / 'machine.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        machine = {}
    if machine.get('gpu_uuid') and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        os.environ['CUDA_VISIBLE_DEVICES'] = machine['gpu_uuid']
    from . import ltx_worker
    request = dict(model=str(model))
    if not ltx_worker.encoder_cache_ready(request):
        ltx_worker.build_encoder_cache(request)
    return ltx_worker.encoder_cache(request)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ltx_provision', description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path, required=True, help='FreeVideo engine folder (holds machine.json)')
    parser.add_argument('--model', type=Path, help='LTX-2.3 Distilled folder (default: <root>/models/ltx23/%s)'
                        % MODEL_FOLDER)
    parser.add_argument('--download', action='store_true',
                        help='Download missing files from %s (about 88 GB)' % REPOSITORY)
    parser.add_argument('--revision', help='Another repository revision to download, unchecked (default: the pinned '
                        'revision in ltx_pack.json, every file hash-checked)')
    parser.add_argument('--encoder-copy', action='store_true',
                        help='Make the 4-bit text encoder copy now (7.8 GB, needs bitsandbytes and a GPU)')
    args = parser.parse_args(argv)
    model = (args.model or default_model(args.root)).expanduser().resolve()
    if args.download:
        model.mkdir(parents=True, exist_ok=True)
        download(model, args.revision, root=args.root)
    from .ltx_generate import LtxSetupError, ltx_model
    try:
        ltx_model(environ={'FREEVIDEO_LTX_MODEL': str(model)})  # every part present, or a plain message
    except LtxSetupError as error:
        raise SystemExit('%s Pass --download to fetch it (about 88 GB), or --model DIR.' % error) from None
    copy = encoder_copy(args.root, model) if args.encoder_copy else None
    record(args.root, model, sys.executable)
    print(json.dumps(dict(ltx_model=str(model), ltx_python=sys.executable, machine=str(args.root / 'machine.json'),
                          encoder_copy=None if copy is None else str(copy))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
