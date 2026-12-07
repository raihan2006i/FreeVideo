"""LTX-2.3 mode's optional extras in setup: the picture model (FLUX.2 [klein] 4B) and LTX-2.3 LoRAs already on this PC.

The picture model draws character cards and their first frames. Setup offers it beside the video model: a copy found in a
"Reuse models" folder is linked (same disk) or copied in, then every file is hash-checked by image_pack.install, which
downloads only what is missing or differs. LoRAs are never downloaded: LTX-2.3 LoRAs found in those folders are copied into
ComfyUI's loras/ltx23 once ComfyUI exists, only those whose headers fit the installed LTX-2.3 model.

Only fixed places inside each folder are looked at (no folder walk), so adding a large folder costs nothing.
"""
import os
from pathlib import Path
import shutil

KLEIN_LICENSE = 'https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/LICENSE.md'
# Where a FreeVideo installation, a test install or a plain download keeps klein, relative to an added folder.
KLEIN_PLACES = ('', 'flux2-klein-4b', 'FLUX.2-klein-4B', 'image_gen/flux2-klein-4b', 'models/image_gen/flux2-klein-4b',
                'vdn/image_gen/flux2-klein-4b', 'models/vdn/image_gen/flux2-klein-4b', 'engine/models/image_gen/flux2-klein-4b',
                'FreeVideo-engine/models/vdn/image_gen/flux2-klein-4b', 'FreeVideo-engine/models/image_gen/flux2-klein-4b')
LORA_PLACES = ('', 'ltx23', 'loras/ltx23', 'models/loras/ltx23', 'ComfyUI/models/loras/ltx23')
LORA_LIMIT = 200          # files looked at per installation
LORA_MAX_BYTES = 8 * 2**30


def _group():
    from .image_gen import image_pack
    return image_pack.KLEIN_GROUP


def _rows():
    from .image_gen import image_pack
    return image_pack.rows(group=_group())


def _inside(row):
    """A klein row's path inside the klein folder itself (rows are 'flux2-klein-4b/...')."""
    return row['file'].split('/', 1)[1]


def klein_folder(folders):
    """A FLUX.2 [klein] 4B diffusers folder in one of the folders (sizes match the pinned files), or None."""
    try:
        rows = _rows()
    except Exception:
        return None
    for folder in folders or ():
        if not isinstance(folder, str) or not folder.strip():
            continue
        base = Path(folder).expanduser()
        for place in KLEIN_PLACES:
            candidate = base / place if place else base
            if not (candidate / 'model_index.json').is_file():
                continue
            if all(_size(candidate / _inside(row)) == row['bytes'] for row in rows):
                return str(candidate.resolve())
    return None


def _size(path):
    try:
        return path.stat().st_size if path.is_file() else None
    except OSError:
        return None


def picture_plan(model_dir, source=None):
    """What setup does for the picture model: total size, bytes to download, and the found copy (None: download)."""
    from .image_gen import image_pack
    found = image_pack.status(model_dir, group=_group())
    rows = _rows()
    reused = 0
    if source:
        for row, item in zip(rows, found['files']):
            if not item['ready'] and _size(Path(source) / _inside(row)) == row['bytes']:
                reused += row['bytes']
    return dict(group=_group(), source=source, total_bytes=found['total_bytes'], ready=found['ready'],
                reuse_bytes=reused, download_bytes=max(0, found['bytes'] - reused), license=KLEIN_LICENSE)


def _same_disk(source, folder):
    try:
        from .local_models import can_link
        return can_link(source, folder)
    except (ImportError, OSError):
        return False


def _place(source, path, check):
    """Link (same disk) or copy one file to path through a side file, so a stopped copy never looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    side = path.with_name(path.name + '.placing')
    if side.exists():
        side.unlink()
    if _same_disk(source, path.parent):
        try:
            os.link(source, side)
        except OSError:
            shutil.copyfile(source, side)
    else:
        with open(source, 'rb') as reader, open(side, 'wb') as writer:
            while True:
                check()
                chunk = reader.read(16 * 2**20)
                if not chunk:
                    break
                writer.write(chunk)
    os.replace(side, path)


def install_picture(model_dir, source, progress, check, *, engine_root=None):
    """Bring in the found copy's files that are missing here, then hash-check everything and download the rest."""
    from .image_gen import image_pack
    if source:
        for row in _rows():
            path = image_pack.target(row, model_dir)
            origin = Path(source) / _inside(row)
            check()
            if not path.exists() and _size(origin) == row['bytes']:
                _place(origin, path, check)
    image_pack.install(model_dir, progress, check, engine_root=engine_root, group=_group())


def lora_files(folders):
    """LTX-2.3 LoRA candidates (.safetensors in an ltx23 LoRA folder) in the folders: [{'path', 'name', 'bytes'}]."""
    seen, found = set(), []
    for folder in folders or ():
        if not isinstance(folder, str) or not folder.strip():
            continue
        base = Path(folder).expanduser()
        for place in LORA_PLACES:
            candidate = base / place if place else base
            # A bare folder counts only when it is itself named ltx23: elsewhere a .safetensors may be any model.
            if not candidate.is_dir() or (candidate.name.lower() != 'ltx23' and place in ('',)):
                continue
            try:
                entries = sorted(candidate.iterdir())
            except OSError:
                continue
            for entry in entries:
                size = _size(entry)
                if entry.suffix.lower() != '.safetensors' or size is None or not 0 < size <= LORA_MAX_BYTES:
                    continue
                if entry.name.lower() in seen:
                    continue
                seen.add(entry.name.lower())
                found.append(dict(path=str(entry.resolve()), name=entry.name, bytes=size))
                if len(found) >= LORA_LIMIT:
                    return found
    return found


def copy_loras(files, comfy_root, model):
    """Copy the LoRAs that fit the installed LTX-2.3 model into <ComfyUI>/models/loras/ltx23.

    Returns {'copied': [names], 'present': [names], 'skipped': [{'name', 'reason'}]}; a file already there with the same
    size is left alone, and no file of the destination is ever replaced."""
    from .ltx_lora import FOLDER, check_file
    target = Path(comfy_root) / 'models' / 'loras' / FOLDER
    result = dict(copied=[], present=[], skipped=[])
    for item in files or ():
        source = Path(item['path'])
        name = source.name
        destination = target / name
        if _size(source) is None:
            result['skipped'].append(dict(name=name, reason='missing'))
            continue
        if destination.exists():
            (result['present'] if _size(destination) == _size(source) else result['skipped']).append(
                name if _size(destination) == _size(source) else dict(name=name, reason='name-taken'))
            continue
        try:
            verdict = check_file(source, model)
        except ValueError:
            verdict = {'usable': False, 'reason': 'model'}
        if not verdict.get('usable'):
            result['skipped'].append(dict(name=name, reason=verdict.get('reason') or 'format'))
            continue
        _place(source, destination, lambda: None)
        result['copied'].append(name)
    return result
