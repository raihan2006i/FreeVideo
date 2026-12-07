"""LTX-2.3 Distilled (diffusers) as FreeVideo installs it: the pinned revision's files (ltx_pack.json), each with
its size and sha256, fetched with the picture models' transfer (the user's download source and proxy settings,
Hugging Face or its mirror, resumable partials, a sha256 check of every file).

Only the LTX-2.3 repository is read; never an H3 / VDN file. A file already in the model folder is hashed once and
kept when it matches; one that does not match is set aside under another name, never overwritten. What was checked
is remembered (`.freevideo-verified.json` in the model folder, by size and change time), so a later check of an
unchanged folder reads no weights.

Used by setup's LTX-2.3 choice (bootstrap --only ltx) and by ltx_provision --download.
"""
import json
from pathlib import Path

RECEIPTS = '.freevideo-verified.json'
LOCK = 'ltx-download.lock'
RESERVE = 2 * 2**30  # free space kept beyond the files still to fetch


class PackError(RuntimeError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason, self.details = reason, details


def catalog():
    spec = json.loads(Path(__file__).with_name('ltx_pack.json').read_text(encoding='utf-8'))
    if spec.get('format') != 1 or not spec.get('files'):
        raise PackError('invalid_catalog')
    for row in spec['files']:
        name = row['file']
        if (not isinstance(name, str) or name.startswith('/') or '\\' in name or ':' in name
                or any(part in ('', '.', '..') for part in name.split('/'))):
            raise PackError('invalid_catalog')
    return spec


def total_bytes(spec=None):
    return sum(row['bytes'] for row in (spec or catalog())['files'])


def remote(spec, row):
    """One catalog file on the pinned Hugging Face revision, from the official host or its mirror."""
    from .network import source_url
    path = '/%s/resolve/%s/%s' % (spec['repo'], spec['revision'], row['file'])
    return dict(repo=spec['repo'], revision=spec['revision'], file=row['file'], family='image',
                sha256=row['sha256'], bytes=row['bytes'],
                sources=[dict(id=name, url=source_url('models', name) + path) for name in ('official', 'hf-mirror')])


def _receipts(model):
    try:
        value = json.loads((Path(model) / RECEIPTS).read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _checked(model, receipts, row):
    """True when this file was hashed before and has not changed since."""
    path = Path(model) / row['file']
    try:
        return receipts.get(row['file']) == [*_stamp(path), row['sha256']]
    except OSError:
        return False


def status(model, spec=None):
    """What a model folder lacks, from sizes and earlier checks only (no weights read)."""
    spec = spec or catalog()
    model = Path(model)
    receipts = _receipts(model)
    missing, unchecked = [], []
    for row in spec['files']:
        path = model / row['file']
        try:
            size = path.stat().st_size if path.is_file() else None
        except OSError:
            size = None
        if size != row['bytes']:
            missing.append(row['file'])
        elif not _checked(model, receipts, row):
            unchecked.append(row['file'])
    return dict(ready=not missing and not unchecked, missing=missing, unchecked=unchecked,
                total_bytes=total_bytes(spec),
                missing_bytes=sum(r['bytes'] for r in spec['files'] if r['file'] in missing))


def install(model, progress=None, check=None, *, engine_root=None, spec=None, download=True):
    """Check the folder and fetch what is missing or different. progress gets dict(phase='verify'|'download', done,
    total) in bytes. download=False only checks (PackError 'missing' names what is not there)."""
    from . import disk_space, network
    from .depth_reference import digest
    from .image_gen.image_pack import PackError as TransferError, _download_plan, _transfer
    from .locking import runtime_lock
    from .monitoring import save
    from .paths import data_root
    spec = spec or catalog()
    progress = progress or (lambda value: None)
    check = check or (lambda: None)
    model = Path(model)
    lock_root = Path(engine_root) if engine_root is not None else data_root()
    try:
        lock_root.mkdir(parents=True, exist_ok=True)
        with runtime_lock(lock_root / LOCK, inherit=False):
            model.mkdir(parents=True, exist_ok=True)
            receipts = _receipts(model)
            # Files that are there in full but not yet checked are hashed first (a folder reused from elsewhere).
            hashing = [row for row in spec['files'] if (model / row['file']).is_file()
                       and (model / row['file']).stat().st_size == row['bytes'] and not _checked(model, receipts, row)]
            done, total = 0, sum(row['bytes'] for row in hashing)
            todo = []
            for row in spec['files']:
                check()
                path = model / row['file']
                if _checked(model, receipts, row):
                    continue
                if row in hashing:
                    progress(dict(phase='verify', done=done, total=total, file=row['file']))
                    good = digest(path, check) == row['sha256']
                    done += row['bytes']
                    progress(dict(phase='verify', done=done, total=total, file=row['file']))
                    if good:
                        receipts[row['file']] = [*_stamp(path), row['sha256']]
                        save(model / RECEIPTS, receipts)
                        continue
                if path.exists() or path.is_symlink():
                    network.retain_partial(path, 'set-aside')   # not the pinned file: kept under another name
                todo.append(row)
            if not todo:
                return 'ready'
            if not download:
                raise PackError('missing', files=[row['file'] for row in todo])
            total = sum(row['bytes'] for row in todo)
            partial = lambda row: (model / row['file']).with_name(Path(row['file']).name + '.partial')
            retained = sum(min(partial(r).stat().st_size, r['bytes']) for r in todo if partial(r).is_file())
            if disk_space.free_bytes(model) < total - retained + RESERVE:
                raise PackError('disk_space', needed=total - retained + RESERVE)
            plan = _download_plan(engine_root)
            plan.update(quiet=True, resource_check=check)
            done = 0
            progress(dict(phase='download', done=0, total=total))
            for row in todo:
                check()
                (model / row['file']).parent.mkdir(parents=True, exist_ok=True)

                def moved(current, size, speed, **kwargs):
                    progress(dict(phase='download', done=done + current, total=total, file=row['file'],
                                  bytes_per_second=speed))
                    check()
                _transfer(plan, remote(spec, row), model / row['file'], moved, check)
                partial(row).with_name(partial(row).name + '.source.json').unlink(missing_ok=True)
                receipts[row['file']] = [*_stamp(model / row['file']), row['sha256']]
                save(model / RECEIPTS, receipts)
                done += row['bytes']
                progress(dict(phase='download', done=done, total=total))
            return 'installed'
    except (PackError, InterruptedError):
        raise
    except TransferError as error:
        raise PackError(error.reason) from error
    except BlockingIOError as error:
        raise PackError('busy') from error
