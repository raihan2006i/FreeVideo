"""FreeVideo prompts flattened for LTX-2.3, which reads one plain description of picture and sound.

FreeVideo writes MiniMax H3's sectioned prompt (see wan_prompt). LTX-2.3 makes sound with the video, so unlike Wan
mode the sound sections are kept: the picture description first, then "Sound: ..." and "Music: ...". Shot labels and
timestamps become plain sentences. A prompt with no section labels is used as typed.
"""
from .wan_prompt import NOTHING, PICTURE_SECTIONS, sections, tidy

SOUND_SECTIONS = (('overall_soundscape', 'Sound'), ('non_diegetic_music', 'Music'))


def flatten(text):
    """The plain LTX prompt for a FreeVideo prompt. Card definitions in front (ltx_cast) become plain sentences."""
    from .ltx_cast import plain
    introduction, text = plain((text or '').strip())
    flat = _flatten(text.strip())
    return tidy(introduction + ' ' + flat) if introduction else flat


def _flatten(text):
    parts = sections(text)
    if not parts:
        return tidy(text)

    def said(name):
        value = parts.get(name, '').strip()
        return value if value.lower() not in NOTHING else ''

    kept = [said(name) for name in PICTURE_SECTIONS if said(name)]
    if not kept and said('summary'):
        kept = [said('summary')]
    picture = tidy(' '.join(kept))
    sound = [label + ': ' + tidy(said(name)) for name, label in SOUND_SECTIONS if said(name)]
    return ' '.join(part for part in [picture] + sound if part)
