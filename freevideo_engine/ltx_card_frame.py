"""LTX-2.3 mode: a video with character, scene or prop cards and no first frame of its own starts from a picture that
FLUX.2 [klein] 4B draws from the cards' pictures and the video's words.

LTX-2.3 takes no reference pictures, so without this a card reaches the video only through its description, and a
person drawn from words alone looks different in every video. klein (Apache-2.0, image_gen/klein.py) takes up to four
reference pictures: it draws the opening moment with each card's person (front view, then face close-up), place and
props, at the video's shape, and LTX-2.3 animates that picture (image to video).

The kept LTX worker gives the card back first (ltx_resident), and klein runs in its own short process
(``python -m freevideo_engine.ltx_card_frame request.json``), so everything it loaded is gone before the video model
loads again.

Not used when FREEVIDEO_LTX_CARD_FRAME=0, when klein is not installed, when the user chose a first or last frame, or
for a continued part (it starts from the previous video). If klein fails, the video is made from the words alone, as
before, and the run's comfy-request.json says why (``card_frame``).
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ENV = 'FREEVIDEO_LTX_CARD_FRAME'
MAX_IMAGES = 4
MAX_PIXELS = 1.25e6
SCALES = (2, 1.75, 1.5, 1.25, 1)
# Each reference picture is made smaller than this many pixels: four full card views would not fit a 12 GB card.
REFERENCE_PIXELS = 1024 * 768
TIMEOUT = 600.
# A card's whole-body views come before its face; a character sheet is a collage and comes last.
WHOLE = ('front', 'other', 'side', 'back', None, 'sheet', 'face')
CARD_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')


def enabled(environ=None):
    return str((os.environ if environ is None else environ).get(ENV, '1')).strip().lower() not in ('0', 'off', 'false', 'no')


def wanted(keys, continue_from=None, environ=None):
    """True when this video should start from a frame klein draws: card pictures, no first or last frame chosen, not a
    continued part, the switch on and klein installed."""
    cards = keys.get('cards') or {}
    if not cards.get('pictures') or keys.get('first') or keys.get('last') or continue_from is not None:
        return False
    if not enabled(environ):
        return False
    from .image_gen import klein
    return klein.ready()


def drawing_size(width, height):
    """klein draws at the video's shape, as large as about 1.25 MP allows, both sides a multiple of 16; the picture is
    then made the video's size."""
    for scale in SCALES:
        w, h = width * scale, height * scale
        if (w * h <= MAX_PIXELS and w == int(w) and h == int(h) and int(w) % 16 == 0 and int(h) % 16 == 0
                and 256 <= min(w, h) and max(w, h) <= 2048):
            return int(w), int(h)
    return max(256, round(width / 16) * 16), max(256, round(height / 16) * 16)


def card_record(output_directory, card_id):
    """The stored card (output/FreeVideo/.agent/jobs/cast/<id>.json), read only, or None."""
    if not isinstance(card_id, str) or not CARD_ID.fullmatch(card_id):
        return None
    path = Path(output_directory) / 'FreeVideo' / '.agent' / 'jobs' / 'cast' / (card_id + '.json')
    try:
        card = json.loads(path.read_text(encoding='utf-8')).get('card')
    except (OSError, ValueError, AttributeError):
        return None
    return card if isinstance(card, dict) else None


def _file(item):
    file = (item.get('media') or {}).get('file') if isinstance(item, dict) else None
    return file.replace('\\', '/').lstrip('/') if isinstance(file, str) and file.strip() else None


def card_pictures(row, card):
    """[(path, label)] for every picture of the card, in the input folder the row's picture is in; [] when the row's
    picture is not one of the card's. Card uploads are all named media.png in their own folders, so a picture is
    matched by its whole input path."""
    where = Path(row['path'])
    shown = where.as_posix().lower()
    for item in card.get('images') or ():
        file = _file(item)
        if file and shown.endswith('/' + file.lower()):
            base = Path(where.as_posix()[:len(where.as_posix()) - len(file)])
            found = []
            for other in card.get('images') or ():
                name = _file(other)
                if name and '..' not in name.split('/') and (base / name).is_file():
                    found.append((str(base / name), other.get('label')))
            return found
    return []


def pick(rows, output_directory, prompt=''):
    """The reference pictures klein gets, at most four: each person's whole-body view, the place, each person's face,
    then props. Each is {'path', 'name', 'kind', 'label'}.

    Only cards the prompt names are used: a card row can stay in the media list after its @ mention is deleted. Each
    card's pictures are taken from the card itself, so its front view is used even when the mention brought only its
    sheet and face."""
    cards, people, places, props = {}, {}, [], []
    words = (prompt or '').lower()
    for row in rows or ():
        if not isinstance(row, dict) or row.get('kind') != 'image' or not row.get('cast') or not isinstance(row.get('path'), str):
            continue
        identity = row['cast']
        if identity in cards:
            continue
        card = cards[identity] = card_record(output_directory, identity) or {}
        name = str(card.get('name') or '').strip()
        if name and words and name.lower() not in words:
            continue
        kind = card.get('kind') if card.get('kind') in ('character', 'setting', 'prop') else 'character'
        found = card_pictures(row, card) or [(other['path'], None) for other in rows if isinstance(other, dict)
                                              and other.get('cast') == identity and other.get('kind') == 'image'
                                              and isinstance(other.get('path'), str)]
        for path, label in found:
            entry = dict(path=path, name=name, kind=kind, label=label)
            (places if kind == 'setting' else props if kind == 'prop' else people.setdefault(identity, [])).append(entry)
    order = lambda entry: WHOLE.index(entry['label']) if entry['label'] in WHOLE else WHOLE.index(None)
    wholes, faces = [], []
    for entries in people.values():
        entries = sorted(entries, key=order)
        wholes.append(entries[0])
        face = next((entry for entry in entries[1:] if entry['label'] == 'face'), None)
        if face:
            faces.append(face)
    return (wholes + places[:1] + faces + props)[:MAX_IMAGES]


def picture_words(prompt):
    """The video's picture description: LTX's flattened prompt without its sound."""
    from .ltx_prompt import flatten
    text = re.split(r'\s(?:Sound|Music):', ' ' + flatten(prompt))[0].strip()
    # Sentences about sound ("Sound of rain.") say nothing a picture can show.
    return ' '.join(sentence for sentence in re.split(r'(?<=[.!?])\s+', text)
                    if not re.match(r'(?:sounds?|music|audio)\b', sentence, re.I))


# klein given a whole shot ("sits, sips an espresso and smiles") drew several of its moments at once: a hand holding the
# cup at the mouth and two more resting on the table. klein's text encoder (Qwen3-4B, Apache-2.0 with klein) first writes
# the shot's opening moment as one still, naming where each person's two hands are.
STILL = ('Here is a shot for a video:\n\n{shot}\n\nDescribe the first frame of this shot as one still photograph, the '
         'moment before the action starts. In two or three sentences say where each named person is, their posture and '
         'expression, and where each of their two hands is (for example: his left hand rests on the table, his right '
         'hand holds the cup on its saucer). Call each person by their name exactly as written, and keep their clothes '
         'as written. Only what is visible in that single moment: no motion, no later events, no sound, no camera '
         'words. Reply with the description only.')
# Telling it the actions "have not begun" and "each held object in one place" was worse on the same three seeds: an arm
# from outside the picture, cups in the air.
STILL_TOKENS = 220


def still_words(pipe, shot, device='cuda'):
    """The shot's opening moment in words, written by klein's text encoder; '' when it gives nothing usable."""
    import torch
    tokenizer, model = pipe.tokenizer, pipe.text_encoder
    text = tokenizer.apply_chat_template([dict(role='user', content=STILL.format(shot=shot))], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(text, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=STILL_TOKENS, do_sample=False)
    words = tokenizer.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True)
    words = re.sub(r'<think>.*?</think>', '', words, flags=re.S)
    words = ' '.join(words.split())
    return words[:1500] if len(words) > 20 else ''


def prompt_for(prompt, chosen, still=None):
    """klein's words: the shot (or its opening moment, `still`), and which reference picture shows whom."""
    text = still or picture_words(prompt)
    numbers = {}
    for index, entry in enumerate(chosen, 1):
        numbers.setdefault((entry['name'], entry['kind']), []).append(index)
    lines = []
    for (name, kind), found in numbers.items():
        where = ' and '.join('image %d' % number for number in found)
        if kind == 'setting':
            lines.append('The place is the one in %s.' % where)
        elif kind == 'prop':
            lines.append('%s is the object in %s.' % (name or 'The object', where))
        else:
            lines.append('%s is the person in %s, with the same face, hair and clothes.' % (name or 'The person', where))
    people = sum(1 for _, kind in numbers if kind == 'character')
    acting = ('The people act in the scene as described' if people > 1 else
              'The person acts in the scene as described' if people else 'Everything is as described')
    if people:
        # Without this klein gave the card's face to other people in the scene too (a "passing friend").
        acting = 'Each of them appears once; anyone else in the picture is a different person. ' + acting
    return ('The opening frame of a film shot, a realistic photo. %s %s %s, in natural light.'
            % (text, ' '.join(lines), acting)).strip()


def chosen_rows(chosen):
    """What the klein process needs of the chosen pictures to write its words again."""
    return [dict(name=entry['name'], kind=entry['kind']) for entry in chosen]


def draw(prompt, rows, shape, seed, run, *, output_directory, python, source, environment, interrupted=None):
    """Draw the first frame into run/card-first-frame.png. Returns (path, info); raises RuntimeError if klein fails."""
    chosen = pick(rows, output_directory, prompt)
    if not chosen:
        raise RuntimeError('no card pictures')
    width, height = drawing_size(shape['width'], shape['height'])
    out = Path(run) / 'card-first-frame.png'
    request = dict(prompt=prompt_for(prompt, chosen), shot=picture_words(prompt), chosen=chosen_rows(chosen),
                   images=[entry['path'] for entry in chosen], width=width,
                   height=height, video_width=shape['width'], video_height=shape['height'], seed=int(seed) % 2 ** 32,
                   output=str(out))
    request_path = Path(run) / 'card-frame.request.json'
    request_path.write_text(json.dumps(request, indent=2), encoding='utf-8')
    # The kept video model holds the card between videos; klein needs it (ltx_resident).
    from .ltx_resident import release
    release('card first frame')
    from . import processes
    started = time.monotonic()
    log_path = Path(run) / 'card-frame.log'
    with log_path.open('wb') as log:
        process = processes.popen([python, '-B', '-m', 'freevideo_engine.ltx_card_frame', str(request_path)],
                                  env=environment, cwd=source, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True, supervise=True)
        try:
            while process.poll() is None:
                if interrupted:
                    interrupted()
                if time.monotonic() - started > TIMEOUT:
                    raise RuntimeError('klein took longer than %d s' % TIMEOUT)
                try:
                    process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                processes.stop(process)
    seconds = round(time.monotonic() - started, 1)
    if process.returncode or not out.is_file():
        try:
            tail = log_path.read_text(encoding='utf-8', errors='replace').strip().splitlines()[-1:]
        except OSError:
            tail = []
        raise RuntimeError('klein could not draw the first frame (exit %s)%s'
                           % (process.returncode, ': ' + tail[0][-300:] if tail else ''))
    return str(out), dict(seconds=seconds, size=[width, height],
                          pictures=[dict(name=entry['name'], kind=entry['kind'], view=entry['label']) for entry in chosen])


def _import_diffusers():
    """The picture worker's diffusers (the vendored copy beside the engine), without the rest of that folder."""
    try:
        import diffusers  # noqa: F401
        return
    except ImportError:
        pass
    from .paths import vdn_root
    folder = vdn_root().resolve() / 'diffusers' / 'src'
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def main(argv):
    request = json.loads(Path(argv[1]).read_text(encoding='utf-8'))
    _import_diffusers()
    from PIL import Image
    from .image_gen.klein import KleinRunner, folder
    started = time.monotonic()
    runner = KleinRunner(None, where=folder())
    loaded = time.monotonic()
    pictures = []
    for path in request['images']:
        picture = Image.open(path).convert('RGB')
        if picture.width * picture.height > REFERENCE_PIXELS:
            scale = (REFERENCE_PIXELS / (picture.width * picture.height)) ** .5
            picture = picture.resize((max(64, int(picture.width * scale)), max(64, int(picture.height * scale))),
                                     Image.LANCZOS)
        pictures.append(picture)
    prompt, still = request['prompt'], ''
    if request.get('shot'):
        try:
            still = still_words(runner.pipe, request['shot'])
        except Exception as error:  # noqa: BLE001 - the shot's own words are used instead
            print(json.dumps(dict(event='card_frame_still_failed', error=repr(error)[:300])), flush=True)
        if still:
            prompt = prompt_for('', request.get('chosen') or [], still=still)
    written = time.monotonic()
    image = runner.generate(prompt, width=request['width'], height=request['height'], seed=request['seed'],
                            reference_images=pictures)
    image = image.resize((request['video_width'], request['video_height']), Image.LANCZOS)
    image.save(request['output'])
    Path(request['output']).with_suffix('.txt').write_text(prompt, encoding='utf-8')
    print(json.dumps(dict(event='card_frame', load_seconds=round(loaded - started, 1),
                          still_seconds=round(written - loaded, 1), still=bool(still),
                          draw_seconds=round(time.monotonic() - written, 1), plan=runner.stats().get('plan'))), flush=True)
    runner.close()


if __name__ == '__main__':
    main(sys.argv)
