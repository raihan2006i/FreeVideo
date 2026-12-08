"""LTX-2.3 Distilled (diffusers) as FreeVideo installs it: the pinned revision's files (ltx_pack.json), each with
its size and sha256, fetched with the picture models' transfer (the user's download source and proxy settings,
Hugging Face or its mirror, resumable partials, a sha256 check of every file).

Only the LTX-2.3 repository is read; never an H3 / VDN file. A file already in the model folder is hashed once and
kept when it matches; one that does not match is set aside under another name, never overwritten. What was checked
is remembered (`.freevideo-verified.json` in the model folder, by size and change time), so a later check of an
unchanged folder reads no weights.

Used by setup's LTX-2.3 choice (bootstrap --only ltx) and by ltx_provision --download.

The full (dev) model that the Max quality level runs (ltx_pack_full.json, from diffusers/LTX-2.3-Diffusers) is fetched
the same way from Settings > Models, into its folder beside the distilled one. The files both models share (the text
encoder, the audio and video VAEs, the vocoder, the connectors) are hard-linked from the distilled folder when they
were checked there, so only the full model's own files (about 38 GB) are downloaded.
"""
import json
import os
from pathlib import Path

CATALOG = 'ltx_pack.json'
FULL_CATALOG = 'ltx_pack_full.json'
RECEIPTS = '.freevideo-verified.json'
LOCK = 'ltx-download.lock'
RESERVE = 2 * 2**30  # free space kept beyond the files still to fetch


class PackError(RuntimeError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason, self.details = reason, details


def catalog(name=CATALOG):
    spec = json.loads(Path(__file__).with_name(name).read_text(encoding='utf-8'))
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


def _linkable(shared, spec):
    """The files of `spec` that `shared` = (folder, catalog) holds identical and checked (link_shared)."""
    source, source_spec = Path(shared[0]), shared[1]
    theirs = _receipts(source)
    rows = {row['file']: row for row in source_spec['files']}
    return {row['file'] for row in spec['files'] if (other := rows.get(row['file'])) is not None
            and other['sha256'] == row['sha256'] and other['bytes'] == row['bytes'] and _checked(source, theirs, other)}


def status(model, spec=None, shared=None):
    """What a model folder lacks, from sizes and earlier checks only (no weights read). With `shared`, files that
    would be linked from the other model are not counted as bytes to download, nor in the total."""
    spec = spec or catalog()
    model = Path(model)
    receipts = _receipts(model)
    linkable = _linkable(shared, spec) if shared is not None else set()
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
                total_bytes=sum(r['bytes'] for r in spec['files'] if r['file'] not in linkable),
                missing_bytes=sum(r['bytes'] for r in spec['files'] if r['file'] in missing and r['file'] not in linkable),
                shared=len(linkable))


def link_shared(model, shared, spec, receipts):
    """Hard-link into `model` the files it lacks that `shared` = (folder, its catalog) holds with the same name and
    sha256 and has already checked; they count as checked here too (the same file). Returns how many were linked.
    A link that cannot be made (another drive, a file system without links) leaves the file to be downloaded."""
    source, source_spec = Path(shared[0]), shared[1]
    theirs = _receipts(source)
    rows = {row['file']: row for row in source_spec['files']}
    linked = 0
    for row in spec['files']:
        other = rows.get(row['file'])
        path = model / row['file']
        if other is None or other['sha256'] != row['sha256'] or other['bytes'] != row['bytes']:
            continue
        if not _checked(source, theirs, other):
            continue
        if path.exists():
            # Already a link to the checked file (made by hand, or before the receipt was saved): checked here too.
            try:
                if not _checked(model, receipts, row) and os.path.samefile(path, source / row['file']):
                    receipts[row['file']] = [*_stamp(path), row['sha256']]
                    linked += 1
            except OSError:
                pass
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(source / row['file'], path)
        except OSError:
            continue
        receipts[row['file']] = [*_stamp(path), row['sha256']]
        linked += 1
    return linked


def install(model, progress=None, check=None, *, engine_root=None, spec=None, download=True, shared=None):
    """Check the folder and fetch what is missing or different. progress gets dict(phase='verify'|'download', done,
    total) in bytes. download=False only checks (PackError 'missing' names what is not there). `shared` is
    (folder, catalog) of a model whose identical, checked files are linked rather than fetched (link_shared)."""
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
            if shared is not None and link_shared(model, shared, spec, receipts):
                save(model / RECEIPTS, receipts)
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


def installed_folder(environ=None):
    """(engine root, LTX-2.3 model folder) as a video would use them, without requiring the folder to be complete:
    FREEVIDEO_LTX_MODEL, machine.json ltx_model, or <root>/models/ltx23/LTX-2.3-Distilled-Diffusers."""
    import os
    from .comfy_bridge import installation
    from .ltx_generate import LTX_MODEL_ENV, MODEL_FOLDER
    environ = os.environ if environ is None else environ
    root, machine = installation(None, environ)
    chosen = environ.get(LTX_MODEL_ENV) or machine.get('ltx_model') or Path(root) / 'models' / 'ltx23' / MODEL_FOLDER
    return Path(root), Path(chosen).expanduser()


def full_folder(environ=None):
    """(engine root, the full model's folder): FREEVIDEO_LTX_FULL_MODEL, else beside the distilled one."""
    import os
    from .ltx_generate import full_model_folder
    environ = os.environ if environ is None else environ
    root, distilled = installed_folder(environ)
    return root, full_model_folder(distilled, environ)


def _distilled_shared():
    """The distilled folder and its catalog, for the full model's shared files (link_shared)."""
    return installed_folder()[1], catalog()


class Installer:
    """Settings > Models in LTX-2.3 mode: the model folder's state, and one background check-and-repair at a time
    (files already checked are not read again; missing or different ones are fetched from the pinned revision).
    Both models' installers take the same download lock, so one runs at a time (the other is told 'busy')."""

    def __init__(self, folder=installed_folder, spec_name=CATALOG, shared=None):
        import threading
        self.folder = folder
        self.spec_name, self.shared = spec_name, shared
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.value = dict(state='idle', phase=None, done=0, total=0, reason=None)

    def state(self):
        with self.lock:
            return dict(self.value)

    def _set(self, **kwargs):
        with self.lock:
            self.value.update(kwargs)

    def status(self):
        spec = catalog(self.spec_name)
        result = dict(repo=spec['repo'], revision=spec['revision'], license=spec.get('license'),
                      install=self.state())
        try:
            _, model = self.folder()
            result.update(folder=str(model), **status(model, spec, self.shared() if self.shared else None))
        except (OSError, ValueError) as error:
            result.update(folder=None, ready=False, error=str(error))
        return result

    def start(self):
        import threading
        import time
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return dict(self.value)
            self.stop = threading.Event()
            self.value = dict(state='running', phase='verify', done=0, total=0, reason=None, started=time.time())
            self.thread = threading.Thread(target=self._run, args=(self.stop,), name='freevideo-ltx-model', daemon=True)
            self.thread.start()
            return dict(self.value)

    def cancel(self):
        self.stop.set()
        return self.state()

    def _run(self, stop):
        def check():
            if stop.is_set():
                raise InterruptedError('cancelled')

        def progress(value):
            self._set(phase=value.get('phase'), done=value.get('done', 0), total=value.get('total', 0))
        try:
            root, model = self.folder()
            result = install(model, progress, check, engine_root=root, spec=catalog(self.spec_name),
                             shared=self.shared() if self.shared else None)
            self._set(state='done', result=result, reason=None)
        except InterruptedError:
            self._set(state='cancelled', reason=None)
        except PackError as error:
            self._set(state='failed', reason=error.reason)
        except Exception:
            self._set(state='failed', reason='failed')


def register():
    """GET /freevideo/ltx-model: the LTX-2.3 folder's state; POST {action: check|cancel}. LTX-2.3 mode only.
    /freevideo/ltx-full-model: the same for the full model the Max level runs (downloaded only when asked)."""
    import asyncio
    from aiohttp import web
    from server import PromptServer
    from .video_model import current
    server = PromptServer.instance
    if server is None or getattr(server, '_freevideo_ltx_model', None) is not None:
        return
    server._freevideo_ltx_model = Installer()

    def reply(value, status=200):
        return web.json_response(value, status=status, headers={'Cache-Control': 'no-store'})

    def model_routes(path, installer):
        @server.routes.get(path)
        async def model_status(request):
            if current() != 'ltx23':
                return reply({'reason': 'not_ltx'}, 404)
            return reply(await asyncio.to_thread(installer.status))

        @server.routes.post(path)
        async def model_action(request):
            if current() != 'ltx23':
                return reply({'reason': 'not_ltx'}, 404)
            try:
                body = await request.json()
                if not isinstance(body, dict) or set(body) != {'action'} or body['action'] not in ('check', 'cancel'):
                    raise ValueError('Invalid request')
            except (ValueError, TypeError):
                return reply({'reason': 'failed'}, 400)
            if body['action'] == 'cancel':
                installer.cancel()
            else:
                installer.start()
            return reply(await asyncio.to_thread(installer.status))

    model_routes('/freevideo/ltx-model', server._freevideo_ltx_model)
    model_routes('/freevideo/ltx-full-model', Installer(full_folder, FULL_CATALOG, _distilled_shared))

    @server.routes.get('/freevideo/ltx-second-gpu')
    async def ltx_second_gpu(request):
        """Settings > Models: the second card LTX-2.3 may use (ltx_devices.settings)."""
        if current() != 'ltx23':
            return reply({'reason': 'not_ltx'}, 404)
        from .ltx_devices import settings
        return reply(await asyncio.to_thread(settings))

    @server.routes.get('/freevideo/ltx-max-model')
    async def ltx_max_model(request):
        """Settings > Models: what the Max level runs, the full model or the distilled one (ltx_devices.max_settings)."""
        if current() != 'ltx23':
            return reply({'reason': 'not_ltx'}, 404)
        from .ltx_devices import max_settings
        return reply(await asyncio.to_thread(max_settings))

    @server.routes.post('/freevideo/ltx-max-model')
    async def ltx_max_model_choose(request):
        """{choice: 'full' | 'distilled'}; the next video and the Create panel's next reading use it."""
        if current() != 'ltx23':
            return reply({'reason': 'not_ltx'}, 404)
        from .ltx_devices import choose_max, max_settings
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {'choice'}:
                raise ValueError('Invalid request')
            await asyncio.to_thread(choose_max, body['choice'])
        except (ValueError, TypeError, OSError):
            return reply({'reason': 'failed'}, 400)
        return reply(await asyncio.to_thread(max_settings))

    @server.routes.post('/freevideo/ltx-second-gpu')
    async def ltx_second_gpu_choose(request):
        """{choice: 'auto' | 'off' | an nvidia-smi index}; the next video uses it (the kept worker restarts for it)."""
        if current() != 'ltx23':
            return reply({'reason': 'not_ltx'}, 404)
        from .ltx_devices import choose, settings
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {'choice'}:
                raise ValueError('Invalid request')
            await asyncio.to_thread(choose, body['choice'])
        except (ValueError, TypeError, OSError):
            return reply({'reason': 'failed'}, 400)
        return reply(await asyncio.to_thread(settings))
