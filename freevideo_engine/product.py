"""Which FreeVideo this is: its name and the places that keep two builds apart on one computer.

Upstream FreeVideo has no product.json: every value is upstream's own, so it behaves exactly as before. A build that
ships product.json beside this file (FreeVideo LTX) gets its own launcher folder (settings, window lock), taskbar
identity, desktop shortcut, default installation folder and ComfyUI port, its own release repository, and the video
models its launcher offers. It can then be installed next to upstream FreeVideo without either one taking the other
over. Standard library only: the launcher reads it before anything else is loaded.
"""
import json
from pathlib import Path

UPSTREAM = dict(
    name='FreeVideo',
    app_id='FlashML.FreeVideo.Launcher',
    launcher_folder='FreeVideo-launcher',
    install_folder='FreeVideo',
    shortcut='FreeVideo',
    port=8188,
    repository='FlashML-org/FreeVideo',
    # Whether the launcher looks for new releases (upstream's are signed with upstream's release key).
    updates=True,
    # The release mirror on ModelScope (upstream's own); None: GitHub only.
    mirror='https://modelscope.cn/models/BowenXue/FreeVideo-releases/resolve/master',
    # What the launcher's model step offers: 'h3' (MiniMax H3 Video and Image) and/or 'ltx23' (LTX-2.3 Video).
    video_models=('h3', 'ltx23'),
)
FILE = Path(__file__).with_name('product.json')
_value = []


def _checked(value):
    product = dict(UPSTREAM)
    if not isinstance(value, dict) or value.get('format') != 1:
        raise ValueError('product.json: unknown format')
    for key, default in UPSTREAM.items():
        if key not in value:
            continue
        given = value[key]
        if key == 'port':
            if not isinstance(given, int) or isinstance(given, bool) or not 1024 <= given <= 65535:
                raise ValueError('product.json: port must be a number from 1024 to 65535')
        elif key == 'updates':
            if not isinstance(given, bool):
                raise ValueError('product.json: updates must be true or false')
        elif key == 'mirror':
            if given is not None and not (isinstance(given, str) and given.startswith('https://')):
                raise ValueError('product.json: mirror must be an https address or null')
        elif key == 'video_models':
            if not isinstance(given, list) or not given or any(m not in ('h3', 'ltx23') for m in given):
                raise ValueError('product.json: video_models must list h3 and/or ltx23')
            given = tuple(given)
        else:
            if (not isinstance(given, str) or not given.strip() or given != given.strip()
                    or any(ch in given for ch in '\\:*?"<>|') or (key != 'repository' and '/' in given)):
                raise ValueError('product.json: %s must be a plain name' % key)
        product[key] = given
    return product


def current():
    """This build's values: upstream's, or product.json's where it sets them."""
    if not _value:
        try:
            text = FILE.read_text(encoding='utf-8')
        except FileNotFoundError:
            _value.append(dict(UPSTREAM))
        else:
            _value.append(_checked(json.loads(text)))
    return _value[0]


def get(key):
    return current()[key]


def upstream():
    """True for upstream FreeVideo itself (no product.json, or one that changes nothing)."""
    return current() == UPSTREAM


def ltx_only():
    """The launcher offers LTX-2.3 Video alone (no MiniMax H3 choice)."""
    return tuple(get('video_models')) == ('ltx23',)
