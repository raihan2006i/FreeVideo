"""Enhance in LTX-2.3 mode: the prompt model rewrites the scene as LTX-2.3 reads it best, not as MiniMax H3's sections.

LTX-2.3 takes one flowing paragraph of plain English in the present tense: the main action first, then movement and
gestures, how people and things look, the setting, the camera, light and colour, and the sound (ambience, effects, music),
with spoken lines in double quotes after who says them and how. No headings, lists, shot numbers, timestamps or markup:
anything like that reaches the model as words. Words that forbid captions are left out, because naming subtitles makes
the Distilled model draw them (ltx_prompt.without_text_words).

The service marks a video rewrite in LTX-2.3 mode with engine='ltx23' (service.start); the worker then runs rewrite()
here instead of H3's, and the service checks the answer with validate().
"""
import re
import time

ENGINE = 'ltx23'
MAX_CHARACTERS = 2400
OUTPUT_TOKENS = 700

_LABEL = re.compile(r'\s*\(?<(?:Picture|Video) \d+>\)?')
_MARKUP = re.compile(r'</?d>|\(S\d+\)|\[S\d+\]|\[\s*Shot\s+\d+\s*\]', re.I)
# Markdown emphasis (*thud*, __splash__): LTX would read the marks as text.
_EMPHASIS = re.compile(r'(?<!\w)[*_]{1,2}([^*_\n]+?)[*_]{1,2}(?!\w)')
_LIST = re.compile(r'(?m)^\s*(?:#{1,6}\s|\*\*|[-*•]\s|\d+[.)]\s)')


def instruction(value):
    seconds = value.get('seconds') or 5
    pictures = [row for row in value.get('media') or () if row.get('kind', 'image') == 'image']
    roles = {row['role'] for row in pictures}
    lines = [
        'You rewrite a user\'s video idea as a prompt for LTX-2.3, a model that makes a video with sound from one '
        'paragraph of plain English.',
        'Write one flowing paragraph in the present tense, about 80 to 200 words, as a single continuous shot.',
        'Start with the main action in one sentence. Then add, in the order they happen: specific movements and gestures; '
        'how each person and important object looks (age, build, hair, clothing, colours, materials); the setting and '
        'background; the camera (shot size, angle, and any movement such as a slow push in, pan or handheld follow); the '
        'lighting, colours and mood; and the sound: ambience, sound effects and any music, each described in words.',
        'The clip lasts about %g seconds: describe only what can happen in that time, one clear sequence of action.' % seconds,
        'Keep every action, person, name and detail the user asked for, in the order the user gave them, and do not add '
        'new story events or new people.',
        'Keep every name exactly as the user wrote it, including names that start with @.',
        'Spoken words: keep each line the user gave word for word, in its original language, inside double quotes, '
        'right after who says it and how, at the moment it is said in the action (for example: She looks up and says '
        'softly, "We made it."); a reaction to a line comes after the line. Do not invent dialogue when the user gave none.',
        'Write no headings, labels, lists, bullet points, shot numbers, timestamps, brackets, tags or notes, and nothing '
        'before or after the paragraph.',
        'Do not mention subtitles, captions, on-screen text, logos or watermarks at all, not even to forbid them. Only '
        'describe writing that the user asked to see in the scene.',
    ]
    if roles & {'first', 'last'}:
        lines.append('The pictures shown are the %s of the video: describe the people, clothing and setting as they '
                     'appear there, and continue the action from it.' % (
                         'opening and closing frames' if roles >= {'first', 'last'} else
                         'opening frame' if 'first' in roles else 'closing frame'))
    elif pictures:
        lines.append('The pictures shown are references for how the people, clothing and setting look: describe them '
                     'accurately in words.')
    if pictures:
        lines.append('Never write picture labels such as <Picture 1>; describe what they show instead.')
    return '\n'.join(lines)


def user_text(value):
    from .rules import language, spoken_lines
    text = 'User idea to rewrite (keep every requested action):\n' + value['text']
    said = spoken_lines(value['text'])
    if said:
        text += '\n\nSpoken lines to keep word for word, in double quotes:\n' + '\n'.join(
            '- [%s] %s' % (language(line), line) for line in said)
    return text


def clean(text):
    """The paragraph as LTX reads it: picture labels removed, words that forbid captions dropped, spaces tidied."""
    from ..ltx_prompt import without_text_words
    from ..wan_prompt import tidy
    text = _EMPHASIS.sub(lambda match: match.group(1), _LABEL.sub('', text.strip().strip('"').strip()))
    return tidy(without_text_words(text))


def validate(text, value):
    """The cleaned paragraph, or rules.InvalidOutput: empty or too long, H3 sections or markup, lists, lost dialogue."""
    from .rules import InvalidOutput, missing_lines
    from ..wan_prompt import sections
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARACTERS:
        raise InvalidOutput('type_or_length', text, value)
    if sections(text) or _MARKUP.search(text) or _LIST.search(text):
        raise InvalidOutput('headings', text, value)
    result = clean(text)
    if not result or len(result) > MAX_CHARACTERS:
        raise InvalidOutput('type_or_length', text, value)
    if missing_lines(result, value['text']):
        raise InvalidOutput('missing_text', text, value)
    return result


def rewrite(folder, value, stats):
    """worker.rewrite for LTX-2.3 mode: one draft, and one correction turn when the draft lost a spoken line or the format."""
    from . import worker
    from .rules import ContextLength, InvalidOutput, label, missing_lines
    stats.update(stage='imports', pid=worker.os.getpid(), image_count=len(value['media']), mode=value['mode'],
                 dtype='bfloat16', attention='sdpa', kv_cache='dynamic', backend='transformers', accelerations=[],
                 persistent_model=False, rules='ltx23')
    torch, checkpoint = worker.begin(stats)
    from transformers import AutoProcessor
    checkpoint('preprocess')
    preparing = time.monotonic()
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    messages = [{'role': 'system', 'content': instruction(value)}]
    content = []
    for row in value['media']:
        content.extend([{'type': 'text', 'text': '%s (%s)' % (label(row), row['role'])},
                        {'type': 'image', 'image': worker.open_image(row['path'])}])
    content.append({'type': 'text', 'text': user_text(value)})
    messages.append({'role': 'user', 'content': content})
    inputs = worker.tokenize(processor, messages)
    shrunk = {}
    for per_image in (256, 128, 64):
        if inputs.input_ids.shape[-1] <= 6500 or not value['media']:
            break
        shrunk = dict(max_pixels=per_image * 32 * 32)
        inputs = worker.tokenize(processor, messages, **shrunk)
    if inputs.input_ids.shape[-1] > 6500:
        raise ContextLength(inputs.input_ids.shape[-1], 6500, len(value['media']))
    stats.update(input_tokens=int(inputs.input_ids.shape[-1]), preprocess_seconds=time.monotonic() - preparing)
    model, device = worker.load_model(folder, torch, stats, checkpoint)
    loaded = time.monotonic()
    checkpoint('prefill', 'rewriting')
    shown = [0.]

    def on_token(timing):
        stats.update(output_tokens=timing['output_tokens'], decode_seconds=timing['decode_seconds'],
                     decode_tokens_per_second=timing['decode_tokens_per_second'])
        stats['time_to_first_output_seconds'] = timing['first_output_seconds']
        stats.setdefault('first_output_epoch', timing['first_output_epoch'])
        if time.monotonic() - shown[0] > .5:
            checkpoint('decode', 'rewriting')
            shown[0] = time.monotonic()
    ids, _ = worker.generate(torch, model, inputs.to(device), OUTPUT_TOKENS, loaded, on_token)
    stats.update(rewrite_seconds=time.monotonic() - loaded, output_tokens=len(ids))
    checkpoint('validate', 'rewriting')
    text = processor.decode(ids, skip_special_tokens=True)
    try:
        if len(ids) >= OUTPUT_TOKENS:
            raise InvalidOutput('output_token_limit', text, value)
        result = validate(text, value)
    except InvalidOutput as error:
        stats.setdefault('output_rejections', []).append(error.details)
        missing = missing_lines(text, value['text'])
        correction = ('Rewrite it as one plain paragraph only: no headings, labels, lists, tags or notes.\n'
                      if error.details['condition'] != 'missing_text' else '')
        if missing:
            correction += 'Keep these spoken lines word for word, inside double quotes:\n' + '\n'.join(
                '- ' + line for line in missing) + '\n'
        correction = correction or 'Write it again as one paragraph of at most 200 words.\n'
        retry = messages + [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': correction}]
        retry_inputs = worker.tokenize(processor, retry, **shrunk)
        if not worker.retry_allowed(retry_inputs.input_ids.shape[-1], stats):
            raise
        again, _ = worker.generate(torch, model, retry_inputs.to(device), OUTPUT_TOKENS, time.monotonic(), lambda timing: None)
        second = processor.decode(again, skip_special_tokens=True)
        stats.update(retry_output_tokens=len(again), rewrite_seconds=time.monotonic() - loaded, dialogue_retry=bool(missing))
        try:
            if len(again) >= OUTPUT_TOKENS:
                raise InvalidOutput('output_token_limit', second, value)
            result = validate(second, value)
        except InvalidOutput as again_error:
            again_error.details['retried'] = True
            stats['output_rejections'].append(again_error.details)
            raise again_error
    stats['stage'] = 'complete'
    worker.emit(phase='complete', text=result, diagnostics=dict(stats))
