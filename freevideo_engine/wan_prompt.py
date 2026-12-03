"""FreeVideo prompts flattened for Wan 2.2, which reads one plain description.

FreeVideo writes MiniMax H3's sectioned prompt (``integrated_multimodal_description:``,
``overall_soundscape:``, ``non_diegetic_music:``, or the reference form with
``subject_definitions:`` and ``detailed_description:``). Wan makes no sound, so the sound
sections are dropped; shot labels and timestamps become plain sentences. A prompt with no
section labels is used as typed.
"""
import re

PICTURE_SECTIONS = ('subject_definitions', 'integrated_multimodal_description', 'detailed_description')
OTHER_SECTIONS = ('summary', 'retention_analysis', 'overall_soundscape', 'non_diegetic_music')
SECTION = re.compile(r'(?mi)^[ \t]*(%s)[ \t]*:' % '|'.join(PICTURE_SECTIONS + OTHER_SECTIONS))
# Inline run-on labels the prompt model sometimes writes ("... overall_soundscape: N/A").
INLINE = re.compile(r'(?i)\b(%s)[ \t]*:' % '|'.join(n for n in PICTURE_SECTIONS + OTHER_SECTIONS if '_' in n))
SHOT = re.compile(r'\[\s*Shot\s+\d+\s*\]\s*', re.I)
TIMESTAMP = re.compile(r'\b(?:At|From)\s+\d{1,2}:\d{2}(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d{1,2}:\d{2}(?:\.\d+)?)?\s*,\s*', re.I)
NOTHING = {'', 'n/a', 'na', 'none'}


def sections(text):
    """{label: body} for a sectioned prompt, {} for a plain one."""
    starts = {}
    for match in list(SECTION.finditer(text)) + list(INLINE.finditer(text)):
        starts.setdefault(match.start(1), match)
    found = [starts[at] for at in sorted(starts)]
    if not found:
        return {}
    result = {}
    for index, match in enumerate(found):
        end = found[index + 1].start() if index + 1 < len(found) else len(text)
        result[match.group(1).lower()] = text[match.end():end].strip()
    return result


def tidy(text):
    text = SHOT.sub('', text)
    text = TIMESTAMP.sub(lambda m: '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\s*\n\s*', ' ', text)
    # A sentence that started after a removed timestamp starts with a capital.
    text = re.sub(r'([.!?]\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), text).strip()
    return text[:1].upper() + text[1:]


def flatten(text):
    """The plain Wan prompt for a FreeVideo prompt."""
    text = (text or '').strip()
    parts = sections(text)
    if not parts:
        return tidy(text)
    kept = [parts[name] for name in PICTURE_SECTIONS
            if parts.get(name) and parts[name].strip().lower() not in NOTHING]
    if not kept and parts.get('summary', '').strip().lower() not in NOTHING:
        kept = [parts['summary']]
    return tidy(' '.join(kept))
