"""FreeVideo prompts flattened for LTX-2.3, which reads one plain description of picture and sound.

FreeVideo writes MiniMax H3's sectioned prompt (see wan_prompt). LTX-2.3 makes sound with the video, so unlike Wan
mode the sound sections are kept: the picture description first, then "Sound: ..." and "Music: ...". Shot labels and
timestamps become plain sentences. A prompt with no section labels is used as typed, apart from the next point.

Words that forbid on-screen text ("No subtitles, no on-screen text.") are taken out. LTX-2.3 Distilled runs without
guidance, so it has no negative prompt, and naming subtitles in the prompt, even to forbid them, makes it draw garbled
captions: the same Autopilot shots on the same seeds had captions with those words and none without them.
"""
import re

from .wan_prompt import NOTHING, PICTURE_SECTIONS, sections, tidy

_TEXT = r'(?:on-?screen\s+|extra\s+|burned-?in\s+|any\s+)?(?:subtitles?|captions?|text|lettering|watermarks?|logos?|title\s+cards?)'
# A clause ("No subtitles, no glitches, no extra text.") that only forbids things, one of them text.
_FORBIDS = re.compile(r'^\s*(?:and\s+)?(?:no|without)\b[^.!?;]*$', re.I)
_NAMES_TEXT = re.compile(r'\b' + _TEXT + r'\b', re.I)
# The same inside a sentence: "..., with no subtitles or captions".
_INLINE = re.compile(r'(?:\s*,)?\s+(?:with\s+no|without|no)\s+' + _TEXT + r'(?:\s*(?:,|or|and|nor)\s*(?:no\s+)?' + _TEXT + r')*\b', re.I)

SOUND_SECTIONS = (('overall_soundscape', 'Sound'), ('non_diegetic_music', 'Music'))


def flatten(text, cards_first=False):
    """The plain LTX prompt for a FreeVideo prompt. Card definitions in front (ltx_cast) become plain sentences, placed
    after the shot's first sentence, as LTX-2.3's own prompt guide orders them: the main action first, then how people,
    places and things look. (On one seed with the same first frame the two orders gave nearly the same video.)"""
    from .ltx_cast import plain
    introduction, text = plain((text or '').strip())
    if cards_first:  # klein's picture words (ltx_card_frame.picture_words): the cards in front, as before
        flat = _flatten(text.strip())
        return tidy(introduction + ' ' + flat) if introduction else flat
    flat = _spaced(_flatten(text.strip()))
    if not introduction:
        return flat
    first, rest = _first_sentence(flat)
    return tidy(' '.join(part for part in (first, introduction, rest) if part))


# A mention chip leaves a space before the punctuation after it ("in Harbour Cafe , then").
_SPACE_BEFORE = re.compile(r'\s+([,;:!?]|\.(?!\.))')


def _spaced(text):
    return _SPACE_BEFORE.sub(lambda match: match.group(1), text)


def _first_sentence(text):
    """(first sentence, the rest) of the flattened shot; ('', text) when it has no sentence end."""
    match = re.search(r'[.!?]["”’)]*(?:\s+|$)', text)
    if not match:
        return text, ''
    return text[:match.end()].strip(), text[match.end():].strip()


def without_text_words(text):
    """`text` without the words that forbid on-screen text (see the module note). A sentence left without its full
    stop gets one, so the next sentence does not run on."""
    sentences = []
    for sentence in re.split(r'(?<=[.!?])\s+', text.strip()):
        clauses = [clause for clause in re.split(r'\s*;\s*', sentence.strip())
                   if not (_FORBIDS.match(clause.rstrip('.!? ')) and _NAMES_TEXT.search(clause))]
        sentence = _INLINE.sub('', '; '.join(clauses)).strip().rstrip(',;: ')
        if sentence.rstrip('.!? '):
            sentences.append(sentence if sentence[-1] in '.!?' else sentence + '.')
    return ' '.join(sentences)


def _flatten(text):
    parts = sections(text)
    if not parts:
        return tidy(without_text_words(text))

    def said(name):
        value = parts.get(name, '').strip()
        return value if value.lower() not in NOTHING else ''

    kept = [said(name) for name in PICTURE_SECTIONS if said(name)]
    if not kept and said('summary'):
        kept = [said('summary')]
    picture = tidy(without_text_words(' '.join(kept)))
    sound = [label + ': ' + tidy(without_text_words(said(name))) for name, label in SOUND_SECTIONS if said(name)]
    return ' '.join(part for part in [picture] + sound if part)
