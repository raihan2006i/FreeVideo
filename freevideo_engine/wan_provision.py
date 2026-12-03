"""Wan 2.2 setup: download Wan 2.2 TI2V-5B, make its bf16 transformer copy, and record the paths in machine.json.

Run with the Wan Python environment (it needs torch, safetensors and huggingface_hub):

    .venv\\Scripts\\python -m freevideo_engine.wan_provision --root <FreeVideo engine folder> [--model DIR] [--download]

Fetches only the Wan repository (Apache-2.0); never an H3 / VDN file. Without --download an existing model folder
is checked and completed (the bf16 copy). machine.json gains wan_model and wan_python; nothing else in it changes.
The published transformer is fp32 (20 GB): loading it held several copies at once and pushed committed memory past
40 GB, so the worker reads a bf16 copy (9.3 GB), converted here one shard at a time.
"""
import argparse
import json
import os
from pathlib import Path
import sys

REPOSITORY = 'Wan-AI/Wan2.2-TI2V-5B-Diffusers'
BF16 = 'transformer-bf16'
INDEX = 'diffusion_pytorch_model.safetensors.index.json'


def default_model(root):
    from .wan_generate import MODEL_FOLDER
    return Path(root) / 'models' / 'wan22' / MODEL_FOLDER


def download(model, revision=None):
    from huggingface_hub import snapshot_download
    snapshot_download(REPOSITORY, revision=revision, local_dir=str(model),
                      ignore_patterns=['examples/*', 'assets/*'])


def bf16_ready(model):
    target = Path(model) / BF16
    try:
        index = json.loads((target / INDEX).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (target / 'config.json').is_file() and all((target / shard).is_file()
                                                      for shard in set(index['weight_map'].values()))


def make_bf16(model, progress=print):
    """transformer/ (fp32 shards) -> transformer-bf16/, one shard at a time; the index is written last."""
    import torch
    from safetensors.torch import load_file, save_file
    source, target = Path(model) / 'transformer', Path(model) / BF16
    index = json.loads((source / INDEX).read_text(encoding='utf-8'))
    target.mkdir(exist_ok=True)
    (target / INDEX).unlink(missing_ok=True)
    shards = sorted(set(index['weight_map'].values()))
    for number, shard in enumerate(shards, 1):
        tensors = load_file(str(source / shard))
        converted = {key: (value.to(torch.bfloat16) if value.is_floating_point() else value).contiguous()
                     for key, value in tensors.items()}
        del tensors
        partial = target / (shard + '.partial')
        save_file(converted, str(partial), metadata={'format': 'pt'})
        os.replace(partial, target / shard)
        del converted
        progress('bf16 copy: %d / %d shards' % (number, len(shards)))
    (target / 'config.json').write_text((source / 'config.json').read_text(encoding='utf-8'), encoding='utf-8')
    total = sum((target / shard).stat().st_size for shard in shards)
    index['metadata'] = dict(index.get('metadata', {}), total_size=total)
    (target / INDEX).write_text(json.dumps(index, indent=2), encoding='utf-8')


def record(root, model, python):
    """Add wan_model and wan_python to machine.json; every other key stays as it is."""
    from .monitoring import save
    path = Path(root) / 'machine.json'
    machine = json.loads(path.read_text(encoding='utf-8'))
    machine.update(wan_model=str(model), wan_python=str(python))
    save(path, machine)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='wan_provision', description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path, required=True, help='FreeVideo engine folder (holds machine.json)')
    parser.add_argument('--model', type=Path, help='Wan 2.2 TI2V-5B folder (default: <root>/models/wan22/...)')
    parser.add_argument('--download', action='store_true', help='Download missing files from %s (about 34 GB)' % REPOSITORY)
    parser.add_argument('--revision', help='Repository revision to download (default: main)')
    args = parser.parse_args(argv)
    model = (args.model or default_model(args.root)).expanduser().resolve()
    if args.download:
        model.mkdir(parents=True, exist_ok=True)
        download(model, args.revision)
    if not (model / 'model_index.json').is_file():
        raise SystemExit('No Wan 2.2 model in %s. Pass --download to fetch it (about 34 GB), or --model DIR.' % model)
    if not bf16_ready(model):
        make_bf16(model)
    from .wan_generate import wan_model
    wan_model(environ={'FREEVIDEO_WAN_MODEL': str(model)})  # every part present, or a plain message
    record(args.root, model, sys.executable)
    print(json.dumps(dict(wan_model=str(model), wan_python=sys.executable, machine=str(args.root / 'machine.json'))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
