"""The kept LTX-2.3 worker: ComfyUI starts ltx_worker --serve once and hands it each video, so the video model
(about 18 GB in fp8, plus the parts on the cards) is not read again for the next one.

What it holds between videos: the video model in system memory and on the cards, no lock. It gives everything back
  * after FREEVIDEO_LTX_KEEP_SECONDS idle (default 900; 0 turns keeping off: every video starts a worker as before),
  * when free system memory falls below HOST_FLOOR,
  * when something else wants the card: a picture, a ComfyUI model, or the agent API (comfy_residency and
    resident_process call release()),
  * when a video fails or is cancelled (the worker ends itself or is stopped), or ComfyUI exits.
The text encoder is not kept: it runs in its own short-lived process for every video, as before.
"""
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time

from . import processes

KEEP_ENV = 'FREEVIDEO_LTX_KEEP_SECONDS'
KEEP_SECONDS = 900.
HOST_FLOOR = 4 * 2 ** 30
WATCH_SECONDS = 10.
# What the worker's start depends on: a change starts a new one.
KEY_NAMES = ('CUDA_VISIBLE_DEVICES', 'FREEVIDEO_HOME', 'FREEVIDEO_LTX_MODEL', 'PYTORCH_ALLOC_CONF')
COMMAND = ('-B', '-m', 'freevideo_engine.ltx_worker', '--serve')

log = logging.getLogger(__name__)


def keep_seconds(environ=None):
    environ = os.environ if environ is None else environ
    try:
        value = float(environ.get(KEEP_ENV, KEEP_SECONDS))
    except ValueError:
        return KEEP_SECONDS
    return max(0., value)


def host_available():
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:  # noqa: BLE001 -- without a reading only the idle limit applies
        return None


class Kept:
    def __init__(self):
        self.mutex = threading.RLock()
        self.process = self.key = None
        self.answers, self.ended, self.arrived = {}, False, threading.Condition(self.mutex)
        self.busy = 0          # videos and preloads sent and not yet answered
        self.preloading = None  # the preload under way, if any (its request file)
        self.idle_since = None
        self.generation = 0
        self.released = []

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def _start(self, python, source, environment, key, worker_log):
        Path(worker_log).parent.mkdir(parents=True, exist_ok=True)
        with open(worker_log, 'ab') as startup:
            # Output between videos (start, idle) goes to the worker log; each video's goes to its own run folder.
            self.process = processes.popen([str(python), *COMMAND],
                                           env=environment, cwd=source, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=startup, start_new_session=True, supervise=True)
        self.key = key
        self.answers, self.ended = {}, False
        process = self.process

        def read():
            try:
                for line in process.stdout:
                    try:
                        answer = json.loads(line)
                    except ValueError:
                        continue
                    with self.mutex:
                        if self.process is process:
                            self.answers[answer.get('request')] = answer
                            self.arrived.notify_all()
            except (ValueError, OSError):
                pass  # _stop closed the pipe while this thread was reading: the worker has ended

            with self.mutex:
                if self.process is process:
                    self.ended = True  # the worker ended: whoever still waits gets no answer
                    self.arrived.notify_all()
        threading.Thread(target=read, name='ltx-kept-answers', daemon=True).start()

    def _send(self, python, source, environment, request_path, run_log, worker_log, preload=False):
        """Start the worker if needed (or again, if its settings changed) and queue one command. Holds the mutex."""
        key = tuple(environment.get(name) for name in KEY_NAMES) + (str(python),)
        self.generation += 1
        if self.alive() and self.key != key and not self.busy:
            self._stop('settings_changed')
        if not self.alive():
            self._start(python, source, environment, key, worker_log)
        self.busy += 1
        self.idle_since = None
        command = dict(request=str(request_path), log=str(run_log))
        if preload:
            command['preload'] = True
        self.process.stdin.write((json.dumps(command) + '\n').encode())
        self.process.stdin.flush()
        return self.process

    def _answer(self, process, request_path, poll=None):
        """Wait for this command's answer: the answer, or None when the worker ended first."""
        with self.mutex:
            while True:
                if self.process is not process:
                    return None
                answer = self.answers.pop(str(request_path), None)
                if answer is not None:
                    return answer
                if self.ended:
                    return None
                self.arrived.wait(.25)
                if poll is not None:
                    self.mutex.release()
                    try:
                        poll()
                    finally:
                        self.mutex.acquire()

    def _done(self, ok):
        """After an answer (or none): a worker that is idle again starts its idle watch; a failure stops it."""
        self.busy = max(0, self.busy - 1)
        if not ok:
            return
        if not self.busy and self.alive():
            self.idle_since = time.monotonic()
            self._watch(self.generation)

    def run(self, python, source, environment, request_path, run_log, worker_log, poll):
        """Run one video in the kept worker (starting one if needed). True when it succeeded; on failure the worker
        has ended or is stopped. ``poll`` is called about every 0.25 s while it runs (progress, cancellation). A
        video queued behind a preload that failed before the video began is sent once more to a fresh worker."""
        for attempt in (1, 2):
            ok = answered = False
            with self.mutex:
                process = self._send(python, source, environment, request_path, run_log, worker_log)
            try:
                answer = self._answer(process, request_path, poll)
                answered = answer is not None
                ok = bool(answer and answer.get('ok'))
            finally:
                with self.mutex:
                    self._done(ok)
                    if not ok:
                        # A video cut short (cancelled, ComfyUI interrupted) is stopped at once, not asked to finish.
                        self._stop('failed' if answered else 'cancelled', graceful=answered)
            began = Path(run_log).is_file() and Path(run_log).stat().st_size > 0
            if ok or answered or began or attempt == 2:
                return ok
        return False

    def preload(self, python, source, environment, request_path, run_log, worker_log):
        """Have the worker load the models before a video asks (the Create panel's warm-up); returns at once.
        Skipped while anything runs or a worker is already kept."""
        with self.mutex:
            if self.busy:
                return dict(warm='skipped', reason='busy')
            if self.alive():
                return dict(warm='ready')
            process = self._send(python, source, environment, request_path, run_log, worker_log, preload=True)
            self.preloading = str(request_path)

        def wait():
            ok = False
            try:
                answer = self._answer(process, request_path)
                ok = bool(answer and answer.get('ok'))
            finally:
                with self.mutex:
                    if self.preloading == str(request_path):
                        self.preloading = None
                    self._done(ok)
                    if not ok and self.process is process:
                        self._stop('preload_failed', graceful=False)
        threading.Thread(target=wait, name='ltx-kept-preload', daemon=True).start()
        return dict(warm='loading', level='full')

    def cancel_preload(self, reason='cancelled'):
        """Stop a preload that nothing waits for yet (a picture or another task starts); a video behind it keeps it."""
        with self.mutex:
            if self.preloading is not None and self.busy <= 1:
                self.preloading = None
                self._stop(reason, graceful=False)
                return dict(warm='cancelled')
            return dict(warm='none')

    def _watch(self, generation):
        limit = keep_seconds()

        def watch():
            while True:
                time.sleep(WATCH_SECONDS)
                with self.mutex:
                    if self.generation != generation or self.busy or not self.alive():
                        return
                    if time.monotonic() - self.idle_since >= limit:
                        self._stop('idle')
                        return
                    available = host_available()
                    if available is not None and available < HOST_FLOOR:
                        self._stop('host_memory')
                        return
        threading.Thread(target=watch, name='ltx-kept-idle', daemon=True).start()

    def _stop(self, reason, graceful=True):
        process, self.process, self.key = self.process, None, None
        self.generation += 1
        if process is None:
            return
        idle = None if self.idle_since is None else round(time.monotonic() - self.idle_since, 1)
        self.idle_since = None
        if process.poll() is None and graceful:
            try:
                process.stdin.write(b'{"stop": true}\n')
                process.stdin.flush()
                process.wait(timeout=10)
            except Exception:  # noqa: BLE001 -- a worker that does not stop is stopped
                pass
        if process.poll() is None:
            processes.stop(process)
        for pipe in (process.stdin, process.stdout):
            try:
                pipe.close()
            except Exception:  # noqa: BLE001 -- the reader thread may be closing it too
                pass
        self.released = (self.released + [dict(reason=reason, idle_seconds=idle, at=time.time())])[-20:]
        log.info('[FreeVideo] LTX-2.3: released the kept video model (%s)', reason)

    def stop(self, reason):
        """Stop the worker whatever it is doing (a cancelled video)."""
        with self.mutex:
            self._stop(reason, graceful=False)

    def release(self, reason='requested'):
        """Give the cards and memory back if the worker is idle; a running video is never touched."""
        with self.mutex:
            if self.busy:
                return dict(released=False, reason='busy')
            if not self.alive():
                return dict(released=False, reason='nothing_held')
            self._stop(reason)
            return dict(released=True, reason=reason)

    def cards(self):
        """How many cards the kept worker runs on, 0 when none is kept. On two it also holds the text encoder
        (ltx_worker.encode_kept), so its next video starts at once; on one the encoder still runs in its own process."""
        with self.mutex:
            if not self.alive() or not self.key:
                return 0
            return max(1, len([card for card in (self.key[0] or '').split(',') if card.strip()]))

    def status(self):
        with self.mutex:
            return dict(kept=self.alive(), busy=self.busy, released=list(self.released),
                        idle_seconds=None if self.idle_since is None else round(time.monotonic() - self.idle_since, 1))


KEPT = Kept()


def release(reason='requested'):
    """For the places that ask FreeVideo's kept workers for the card (comfy_residency, resident_process): a no-op
    unless an LTX worker is kept."""
    try:
        return KEPT.release(reason)
    except Exception:  # noqa: BLE001 -- releasing only frees memory early
        log.warning('[FreeVideo] LTX-2.3: could not release the kept video model', exc_info=True)
        return dict(released=False, reason='error')
