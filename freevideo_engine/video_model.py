"""Which video model FreeVideo runs: MiniMax H3 (the default) or Wan 2.2.

One switch, ``FREEVIDEO_VIDEO_MODEL``. Unset, empty or ``h3`` keeps every H3 path exactly
as it was; ``wan22`` sends generation to the Wan 2.2 TI2V-5B engine (wan_bridge / wan_worker)
and keeps every H3 / VDN weight unread. Imported by the few seams that branch, so it must
stay free of heavy imports.
"""
import os

ENV = 'FREEVIDEO_VIDEO_MODEL'
H3, WAN22 = 'h3', 'wan22'
MODELS = (H3, WAN22)
# Wan mode is safe for commercial use by default: models whose licence forbids it stay hidden
# unless this is set (they are then labelled non-commercial).
NONCOMMERCIAL_ENV = 'FREEVIDEO_ALLOW_NONCOMMERCIAL'

NONCOMMERCIAL_MESSAGE = ('%s is licensed for non-commercial use only, so it is off in Wan 2.2 mode. '
                         'Set FREEVIDEO_ALLOW_NONCOMMERCIAL=1 to use it for non-commercial work.')


def selected(environ=None):
    environ = os.environ if environ is None else environ
    value = (environ.get(ENV) or H3).strip().lower()
    if value not in MODELS:
        raise ValueError('%s must be one of %s, not %r.' % (ENV, ', '.join(MODELS), value))
    return value


def wan_mode(environ=None):
    """True only when Wan 2.2 is chosen. An unreadable value is not Wan mode: H3 stays untouched."""
    try:
        return selected(environ) == WAN22
    except ValueError:
        return False


def allow_noncommercial(environ=None):
    environ = os.environ if environ is None else environ
    return (environ.get(NONCOMMERCIAL_ENV) or '').strip().lower() in ('1', 'true', 'yes', 'on')


def noncommercial_blocked(name, environ=None):
    """In Wan mode without the opt-in: the plain message for a non-commercial model; otherwise None."""
    if wan_mode(environ) and not allow_noncommercial(environ):
        return NONCOMMERCIAL_MESSAGE % name
    return None
