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
import threading
import time

ENV = 'FREEVIDEO_LTX_CARD_FRAME'
MAX_IMAGES = 4
MAX_PIXELS = 1.25e6
SCALES = (2, 1.75, 1.5, 1.25, 1)
# Each reference picture is made smaller than this many pixels: four full card views would not fit a 12 GB card.
REFERENCE_PIXELS = 1024 * 768
# The frame and its references together: two cards' four pictures at 1024 x 768 beside a 1440 x 816 frame (4.3 million
# pixels) ran out of a 12 GB card on two runs of three, and drew in 200 s instead of 50 where Windows let it spill.
DRAWING_PIXELS = 3.0e6


def reference_pixels(frame, count):
    """The most pixels each of `count` references may have beside a frame of `frame` pixels."""
    if count <= 0:
        return REFERENCE_PIXELS
    return int(max(256 * 256, min(REFERENCE_PIXELS, (DRAWING_PIXELS - frame) / count)))
TIMEOUT = 600.
# Set while klein draws a card frame: the Create panel's warm-up does not load the video model meanwhile.
DRAWING = threading.Event()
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
    # A card renamed after its @ mention is still called by its old name in the prompt, whose definition carries the
    # card's description (kept up to date, ltx_cards.js withCardWords): it is found by that and goes by the old name.
    defined = {' '.join(words.split()).lower(): name for name, words in descriptions(prompt).items()}
    for row in rows or ():
        if not isinstance(row, dict) or row.get('kind') != 'image' or not row.get('cast') or not isinstance(row.get('path'), str):
            continue
        identity = row['cast']
        if identity in cards:
            continue
        card = cards[identity] = card_record(output_directory, identity) or {}
        name = str(card.get('name') or '').strip()
        if name and words and not _named(name).search(words):
            name = defined.get(' '.join(str(card.get('description') or '').split()).strip(' .').lower())
            if not name:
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


def descriptions(prompt):
    """{name: description} of the cards defined at the head of the prompt (ltx_cast)."""
    from .ltx_cast import definitions, split
    head = split(prompt or '')[0]
    found = {}
    for sentence in definitions(head)[1] if head else ():
        name, colon, description = sentence.partition(': ')
        if colon and name.strip() and description.strip(' .'):
            found[name.strip()] = description.strip(' .')
    return found


def picture_words(prompt, cards=True):
    """The video's picture description: LTX's flattened prompt without its sound, and without the cards' descriptions
    when `cards` is false (the still form is written from the shot alone: given them, it listed a person's clothes as
    things lying about the scene)."""
    from .ltx_prompt import flatten
    if not cards:
        from .ltx_cast import plain
        prompt = plain(prompt or '')[1]
    text = re.split(r'\s(?:Sound|Music):', ' ' + flatten(prompt, cards_first=True))[0].strip()
    # Sentences about sound ("Sound of rain.") say nothing a picture can show.
    return ' '.join(sentence for sentence in re.split(r'(?<=[.!?])\s+', text)
                    if not re.match(r'(?:sounds?|music|audio)\b', sentence, re.I))


# klein given a whole shot ("sits, sips an espresso and smiles") drew several of its moments at once: a hand holding the
# cup at the mouth and two more resting on the table. Free words for the opening moment were not enough: "sipping an
# espresso ... his right hand holding the cup on its saucer" gave a cup at the mouth and another on the saucer, and the
# video drank from both. So klein's text encoder (Qwen3-4B, Apache-2.0 with klein) fills in a form for the moment
# before the actions, a rest pose in which each person holds one thing at most, and the sentence klein reads is made
# from the form here, with no action verbs in it.
STILL = ('Here is a shot for a video:\n\n{shot}\n\nThe video starts from a still photo taken a moment before the shot\'s '
         'actions begin. Describe that photo as JSON with these keys:\n'
         '"place": a short phrase.\n'
         '"things": the objects the actions will use that nobody holds, and where each one is at that moment, for '
         'example "an espresso cup on a saucer on the table". Only objects named in the shot; nothing new.\n'
         '"people": one entry per named person: {{"name": exactly as written, "pose": where they are and their '
         'posture, "expression": a short phrase, "left hand": where the left hand rests, "right hand": where the right '
         'hand rests (each a place such as "on the table", "on the knee" or "at the side", naming no object; the two '
         'places differ), "holds": the one object in their hands, or "nothing"}}.\n'
         '"others": the people the shot mentions without a name (for example "a passing friend") and where they are, '
         'or "nobody".\n'
         'Before the actions, nobody is drinking, eating, opening or handing over yet: a cup to be drunk from is on the '
         'table and not held; something to be handed over is held by the giver only. Reply with the JSON only.')
STILL_TOKENS = 400
NOTHING = ('', 'nothing', 'none', 'no', 'empty', 'null')
CLASPED = re.compile(r'\b(?:clasped|folded|crossed|interlaced|intertwined|together|touching)\b', re.I)


def _phrase(value, limit=160):
    if isinstance(value, list):
        value = ', '.join(str(item) for item in value if isinstance(item, (str, int, float)))
    return ' '.join(str(value).split()).strip(' .,;')[:limit] if isinstance(value, (str, list)) else ''


LITTLE = {'the', 'and', 'with', 'her', 'his', 'their', 'its', 'one', 'other', 'hand', 'hands', 'table', 'lap', 'holding',
          'held', 'full', 'small', 'large', 'white', 'hot', 'warm', 'freshly', 'made'}


def _same_thing(words, thing):
    """Whether `words` name the object `thing` ("a cup of tea on the table" and "a cup of tea" do)."""
    def main(text):
        text = re.split(r'\s(?:on|in|at|by|beside|near|under|next to)\s', ' %s ' % text.lower())[0]
        return {word for word in re.findall(r'[a-z]+', text) if len(word) > 2 and word not in LITTLE}
    return bool(main(thing)) and bool(main(words) & main(thing))


def _words(text):
    return {word for word in re.findall(r'[a-z]+', (text or '').lower()) if len(word) > 2 and word not in LITTLE}


def _in_shot(thing, shot):
    """Whether the shot names the object `thing` ("an espresso cup on a saucer" is not in a shot about an umbrella)."""
    main = re.split(r'\s(?:on|in|at|by|beside|near|under|next to)\s', ' %s ' % thing.lower())[0]
    return bool(_words(main) & _words(shot))


def still_sentence(form, described=None, shot=None, props=()):
    """klein's sentence for the opening still, from the text encoder's form; '' when the form is not usable. Each
    person is named once, with their card's description (`described`, {name: words}) beside their pose: named twice
    ("Photo Test: a young man ... Photo Test: sitting ...") klein drew two of him.

    With the `shot`, things it never names are left out: the form's own example ("an espresso cup on a saucer on the
    table") was copied into a shot about an umbrella, and klein drew the cup. Each prop card in `props` that the form
    left out goes in the hands of the shot's one person, not yet used: "then opens her umbrella" gave a form with no
    umbrella in it, so the prop card's picture never reached the frame and the video made up an umbrella of its own.
    Put near her instead, it was drawn as an open parasol behind her ("close at hand, not yet in use") or as two
    umbrellas on the ground ("lying within reach"), and in the video it flew to her hand. With nobody whose hands are
    free it lies on the table, or nearby."""
    described = {name.lower(): words for name, words in (described or {}).items()}
    if not isinstance(form, dict) or not isinstance(form.get('people'), list) or not form['people']:
        return ''
    parts, names = [], []
    people = [dict(person) for person in form['people'][:6] if isinstance(person, dict) and _phrase(person.get('name'))]
    held = [_phrase(person.get('holds')) for person in people]
    held = [thing for thing in held if thing.lower() not in NOTHING]
    place, things = _phrase(form.get('place')), _phrase(form.get('things'), 300)
    # A thing someone holds is named once, in their hands: "a cup of tea on the table" beside "holding a cup of tea"
    # drew a cup on the table and another in her hand.
    things = [item for item in re.split(r',\s*|;\s*|\s+and\s+(?=an?\b|the\b)', things)
              if item.strip() and not any(_same_thing(item, thing) for thing in held)
              and (shot is None or _in_shot(item, shot))]
    for prop in props or ():
        if not prop or any(_words(prop) <= _words(item) for item in things + held):
            continue
        free = [person for person in people if _phrase(person.get('holds')).lower() in NOTHING]
        if len(people) == 1 and free:
            free[0]['holds'] = 'the %s, not yet opened or used' % prop
            free[0]['right hand'] = 'holding it'  # not "at the side" as well: said once, after the hands
            held.append(free[0]['holds'])
        else:
            table = re.search(r'\btables?\b', ' '.join((place, ', '.join(things), shot or '')), re.I)
            things.append('the %s %s, not yet opened or used' % (prop, 'lying on the table' if table else 'lying nearby'))
    things = ', '.join(things)
    if place:
        parts.append('The place: %s.' % place)
    if things:
        parts.append('In the scene: %s.' % things)
    for person in people:
        details = [_phrase(person.get(key)) for key in ('pose', 'expression', 'hands')]
        # Each hand in its own place: "both hands on the table, the two hands apart" was still drawn clasped on three
        # seeds of four with two people at a table.
        left, right = (_phrase(person.get(key)) for key in ('left hand', 'right hand'))
        if left and right and left.lower() != right.lower():
            details[2] = ', '.join('%s hand %s' % (side, re.sub(r'^(?:the\s+)?(?:left|right)\s+hand\s+', '', place, flags=re.I))
                                   for side, place in (('left', left), ('right', right)))
        elif left or right:
            details[2] = details[2] or left or right
        holds = _phrase(person.get('holds'))
        holds = '' if holds.lower() in NOTHING else holds
        if details[2] and holds:
            # The hands name places; the one thing held is said once, after them.
            details[2] = ', '.join(clause for clause in details[2].split(',')
                                   if not re.search(r'\bhold', clause, re.I) and not _same_thing(clause, holds)).strip()
        if details[2] and not re.search(r'\bhands?\b', details[2], re.I):
            details[2] = 'hands ' + details[2]  # "on the table" alone reads as the person on the table
        if details[2]:
            # "both hands on the table" was drawn clasped, one across the other, and the video smeared the fingers
            # together as it pulled them apart: the hands are kept apart.
            details[2] = ' '.join(CLASPED.sub('', details[2]).split()).strip(' ,')
            if not re.search(r'\bapart\b', details[2], re.I):
                details[2] += ', the two hands apart'
        if holds:
            details.append('holding ' + holds)
        details = [detail for detail in details if detail]
        name = _phrase(person['name'])
        about = described.get(name.lower())
        if details:
            parts.append('%s%s: %s.' % (name, ' (%s)' % about if about else '', ', '.join(details)))
            names.append(name)
    if not names:
        return ''
    # A single named person at a cafe table got a twin in the other seat on two of three seeds; the shot's unnamed
    # people are kept, and with none the person is alone in front.
    others = _phrase(form.get('others'), 200)
    if others.lower() not in NOTHING + ('nobody', 'no one', 'none mentioned'):
        parts.append('Also there: %s, who look%s nothing like %s.' % (others, '' if ' and ' in others else 's',
                                                                     ' or '.join(names)))
    elif len(names) == 1:
        parts.append('%s is alone in the foreground.' % names[0])
    return ' '.join(parts)


def still_words(pipe, shot, described=None, device='cuda', props=()):
    """The shot's opening moment in words (still_sentence of the form klein's text encoder fills in); '' when it
    gives nothing usable."""
    import torch
    tokenizer, model = pipe.tokenizer, pipe.text_encoder
    text = tokenizer.apply_chat_template([dict(role='user', content=STILL.format(shot=shot))], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(text, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=STILL_TOKENS, do_sample=False)
    words = tokenizer.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True)
    words = re.sub(r'<think>.*?</think>', '', words, flags=re.S)
    start, end = words.find('{'), words.rfind('}')
    try:
        form = json.loads(words[start:end + 1]) if 0 <= start < end else None
    except ValueError:
        form = None
    return still_sentence(form, described, shot=shot, props=props)[:1500]


def prompt_for(prompt, chosen, still=None):
    """klein's words: the shot (or its opening moment, `still`, which carries the cards' descriptions), and which
    reference picture shows whom."""
    text = still or picture_words(prompt)
    numbers = {}
    for index, entry in enumerate(chosen, 1):
        numbers.setdefault((entry['name'], entry['kind']), []).append((index, entry.get('label')))
    lines = []
    for (name, kind), found in numbers.items():
        where = ' and '.join('image %d' % number for number, _ in found)
        if kind == 'setting':
            lines.append('The place is the one in %s.' % where)
        elif kind == 'prop':
            lines.append('%s is the object in %s.' % (name or 'The object', where))
        else:
            # Saying image 1 is the whole figure and image 2 a close-up of the face made klein draw a split picture
            # (figure on the left, face on the right) on three seeds of three.
            lines.append('%s is the person in %s, with the same face, hair and clothes.' % (name or 'The person', where))
    people = sum(1 for _, kind in numbers if kind == 'character')
    acting = ('A still moment, everything as described' if still else
              'The people act in the scene as described' if people > 1 else
              'The person acts in the scene as described' if people else 'Everything is as described')
    if people:
        # Without this klein gave the card's face to other people in the scene too (a "passing friend").
        acting = 'Each of them appears once; anyone else in the picture is a different person. ' + acting
    return ('The opening frame of a film shot, a realistic photo. %s %s %s, in natural light.'
            % (text, ' '.join(lines), acting)).strip()


# klein reads a card's name as words: "Photo Test is the person in image 1" drew the card's face on a twin beside him, or
# hid it, on two seeds of four; the same card called Daniel or Alex was drawn once, with his face, on all four, and
# "the man" failed like "Photo Test". So klein's words give each person card a plain first name; the video's prompt
# and the card keep the real one.
STAND_INS = {'woman': ('Anna', 'Laura', 'Sofia', 'Emma', 'Clara', 'Julia'),
             'man': ('Daniel', 'Thomas', 'Lucas', 'Martin', 'Peter', 'Oliver'),
             None: ('Alex', 'Robin', 'Jordan', 'Morgan', 'Casey', 'Riley')}
WOMAN = re.compile(r'\b(?:woman|women|girl|lady|female|she|her|mother|grandmother|wife|daughter|sister)\b', re.I)
MAN = re.compile(r'\b(?:man|men|boy|gentleman|male|he|his|father|grandfather|husband|son|brother)\b', re.I)


def _named(name):
    return re.compile(r'(?<![\w])%s(?![\w])' % re.escape(name), re.I)


def stand_ins(prompt, chosen):
    """(prompt, chosen) with each person card's name swapped for a plain first name, chosen by the card's description
    (a woman's, a man's, or neither) and not one the prompt already uses."""
    described = {name.lower(): words for name, words in descriptions(prompt).items()}
    taken, given = (prompt or '').lower(), {}
    for entry in chosen:
        name = entry['name']
        if entry['kind'] != 'character' or not name or name in given:
            continue
        words = described.get(name.lower(), '')
        woman, man = WOMAN.search(words), MAN.search(words)
        group = 'woman' if woman and not man else 'man' if man and not woman else None
        given[name] = next((other for other in STAND_INS[group]
                            if not _named(other).search(taken) and other not in given.values()), name)
    # Longer names first, so "Ann Lee" is swapped before "Ann".
    for name in sorted(given, key=len, reverse=True):
        prompt = _named(name).sub(given[name], prompt)
    return prompt, [dict(entry, name=given.get(entry['name'], entry['name'])) for entry in chosen]


def chosen_rows(chosen):
    """What the klein process needs of the chosen pictures to write its words again."""
    return [dict(name=entry['name'], kind=entry['kind'], label=entry.get('label')) for entry in chosen]


def draw(prompt, rows, shape, seed, run, *, output_directory, python, source, environment, interrupted=None):
    """Draw the first frame into run/card-first-frame.png. Returns (path, info); raises RuntimeError if klein fails."""
    chosen = pick(rows, output_directory, prompt)
    if not chosen:
        raise RuntimeError('no card pictures')
    width, height = drawing_size(shape['width'], shape['height'])
    out = Path(run) / 'card-first-frame.png'
    words, named = stand_ins(prompt, chosen)
    request = dict(prompt=prompt_for(words, named), shot=picture_words(words, cards=False),
                   described=descriptions(words), chosen=chosen_rows(named),
                   images=[entry['path'] for entry in chosen], width=width,
                   height=height, video_width=shape['width'], video_height=shape['height'], seed=int(seed) % 2 ** 32,
                   output=str(out))
    request_path = Path(run) / 'card-frame.request.json'
    request_path.write_text(json.dumps(request, indent=2), encoding='utf-8')
    # The kept video model holds the card between videos, and the Create panel's warm-up loads it again while the
    # prompt is written: started during a drawing it filled the card and klein ran out of memory. While klein draws,
    # a warm-up already loading is stopped and new ones are skipped (ltx_bridge.warm, DRAWING).
    from .ltx_resident import KEPT, release
    DRAWING.set()
    try:
        KEPT.cancel_preload('card first frame')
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
    finally:
        DRAWING.clear()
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
    each = reference_pixels(request['width'] * request['height'], len(request['images']))
    for path in request['images']:
        picture = Image.open(path).convert('RGB')
        if picture.width * picture.height > each:
            scale = (each / (picture.width * picture.height)) ** .5
            picture = picture.resize((max(64, int(picture.width * scale)), max(64, int(picture.height * scale))),
                                     Image.LANCZOS)
        pictures.append(picture)
    prompt, still = request['prompt'], ''
    if request.get('shot'):
        try:
            props = [row['name'] for row in request.get('chosen') or () if row.get('kind') == 'prop']
            still = still_words(runner.pipe, request['shot'], request.get('described'), props=props)
        except Exception as error:  # noqa: BLE001 - the shot's own words are used instead
            print(json.dumps(dict(event='card_frame_still_failed', error=repr(error)[:300])), flush=True)
        if still:
            prompt = prompt_for('', request.get('chosen') or [], still=still)
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()  # what the form's writing left cached is not needed for drawing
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
