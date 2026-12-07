"""Which video model FreeVideo runs: MiniMax H3 (the default), Wan 2.2 or LTX-2.3.

One switch, ``FREEVIDEO_VIDEO_MODEL`` (or, when it is unset, the open model setup recorded in machine.json as
``video_engine``). Unset, empty or ``h3`` keeps every H3 path exactly as it was; ``wan22`` sends generation to the Wan 2.2 TI2V-5B engine (wan_bridge / wan_worker)
and ``ltx23`` to the LTX-2.3 engine (ltx_bridge / ltx_worker). Both are "open model" modes:
the same H3-only features are off, and every H3 / VDN weight stays unread. Imported by the few
seams that branch, so it must stay free of heavy imports.
"""
import importlib
import os
from pathlib import Path

ENV = 'FREEVIDEO_VIDEO_MODEL'
H3, WAN22, LTX23 = 'h3', 'wan22', 'ltx23'
MODELS = (H3, WAN22, LTX23)
OPEN_MODELS = (WAN22, LTX23)
LABELS = {H3: 'MiniMax H3', WAN22: 'Wan 2.2', LTX23: 'LTX-2.3'}
# Each open model's modules: the generate call (bridge), the page's menus (capabilities) and the command line.
ENGINES = {WAN22: dict(bridge='wan_bridge', capabilities='wan_capabilities', cli='wan_generate'),
           LTX23: dict(bridge='ltx_bridge', capabilities='ltx_capabilities', cli='ltx_generate')}
# Open-model modes are safe for commercial use by default: models whose licence forbids it stay hidden
# unless this is set (they are then labelled non-commercial).
NONCOMMERCIAL_ENV = 'FREEVIDEO_ALLOW_NONCOMMERCIAL'

NONCOMMERCIAL_MESSAGE = ('%s is licensed for non-commercial use only, so it is off in %s mode. '
                         'Set FREEVIDEO_ALLOW_NONCOMMERCIAL=1 to use it for non-commercial work.')


# Setup's LTX-2.3 choice (bootstrap --only ltx) records the mode in machine.json, so an installation made for it
# starts in it without a start script. FREEVIDEO_VIDEO_MODEL, when set, still wins.
INSTALLED_KEY = 'video_engine'
_installed_choice = []


def installed(root=None):
    """The open model this installation was set up for (machine.json video_engine), or None."""
    import json
    try:
        if root is None:
            from .system import install_root
            root = install_root()
        value = json.loads((Path(root) / 'machine.json').read_text(encoding='utf-8')).get(INSTALLED_KEY)
    except Exception:  # noqa: BLE001 - no installation or an unreadable one: no recorded choice
        return None
    return value if value in OPEN_MODELS else None


def selected(environ=None):
    if environ is None:
        environ = os.environ
        if not environ.get(ENV):
            if not _installed_choice:
                _installed_choice.append(installed())
            if _installed_choice[0]:
                os.environ[ENV] = _installed_choice[0]   # the workers and ComfyUI it starts inherit it
    value = (environ.get(ENV) or H3).strip().lower()
    if value not in MODELS:
        raise ValueError('%s must be one of %s, not %r.' % (ENV, ', '.join(MODELS), value))
    return value


def current(environ=None):
    """The chosen model; an unreadable value is H3, so H3 stays untouched."""
    try:
        return selected(environ)
    except ValueError:
        return H3


def wan_mode(environ=None):
    """True only when Wan 2.2 is chosen."""
    return current(environ) == WAN22


def ltx_mode(environ=None):
    """True only when LTX-2.3 is chosen."""
    return current(environ) == LTX23


def open_mode(environ=None):
    """True when an open model (Wan 2.2 or LTX-2.3) replaces MiniMax H3."""
    return current(environ) in OPEN_MODELS


def label(environ=None):
    return LABELS[current(environ)]


def engine(part='bridge', environ=None):
    """The open model's module for this part ('bridge', 'capabilities' or 'cli'), or None in H3 mode."""
    model = current(environ)
    if model not in ENGINES:
        return None
    # Relative to this package: under ComfyUI it is loaded inside the custom node, not as top-level freevideo_engine.
    return importlib.import_module('.' + ENGINES[model][part], __package__)


def allow_noncommercial(environ=None):
    environ = os.environ if environ is None else environ
    return (environ.get(NONCOMMERCIAL_ENV) or '').strip().lower() in ('1', 'true', 'yes', 'on')


def noncommercial_blocked(name, environ=None):
    """In an open-model mode without the opt-in: the plain message for a non-commercial model; otherwise None."""
    if open_mode(environ) and not allow_noncommercial(environ):
        return NONCOMMERCIAL_MESSAGE % (name, label(environ))
    return None
