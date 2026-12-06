"""Character, scene and prop cards in LTX-2.3 mode: the card's words go into the prompt; its pictures and voice do not.

FreeVideo sends a card as reference rows (pictures, and a person's voice clip) and a prompt that opens with the card's
words in MiniMax H3's form (web/cast_mention.js expandCast, agent/drama.py subject_definitions):

    subject_definitions: <Subject 1> is Maya: a woman with short red hair. <Picture 1> to <Picture 2> show its
    appearance; <Audio 1> is its voice. setting: Harbour cafe: tables by the water. <Picture 3> shows the place.

    <Subject 1> sips coffee at the window.

LTX-2.3 takes no reference pictures or voices, so here the definitions become plain sentences ("Maya: a woman with
short red hair. Harbour cafe: tables by the water."), <Subject N> becomes the name, and the sentences that point at
pictures and audio are left out. The card's pictures reach the video only as a keyframe the user chooses (the Create
panel's "Use as first frame"); its voice clip is not used.
"""
import re

HEAD = re.compile(r'^\s*(subject_definitions|setting|prop)\s*:', re.I)
# Another section of FreeVideo's sectioned prompt ends the definitions (wan_prompt.SECTION, less subject_definitions).
NEXT = re.compile(r'(?mi)^[ \t]*(integrated_multimodal_description|detailed_description|summary|retention_analysis|'
                  r'overall_soundscape|non_diegetic_music)[ \t]*:')
SUBJECT = re.compile(r'<Subject (\d+)> is ')
# Where a scene or prop line starts inside the definitions (expandCast joins them with spaces).
PLACE = re.compile(r'(?:^|\s)(setting|prop):\s*', re.I)
# A sentence that points at reference pictures or audio: "<Picture 1> to <Picture 2> show its appearance; <Audio 1> is
# its voice." or "<Picture 3> shows the place."
POINTER = re.compile(r'\s*<(?:Picture|Audio) \d+>[^.]*\.?')
TAG = re.compile(r'<Subject (\d+)>')


def split(text):
    """(definitions, rest) of a prompt that opens with card definitions; ('', text) for any other prompt."""
    text = text or ''
    if not HEAD.match(text):
        return '', text
    blank = re.search(r'\n[ \t]*\n', text)
    other = NEXT.search(text)
    ends = [match.start() for match in (blank, other) if match]
    end = min(ends) if ends else len(text)
    return text[:end].strip(), text[end:].strip()


def _entry(body):
    """(name, description) of "Name: description." or "Name."."""
    body = POINTER.sub('', body).strip()
    name, colon, description = body.partition(':')
    if not colon:
        name, description = body, ''
    return name.strip().rstrip('.').strip(), description.strip().rstrip('.').strip()


def definitions(head):
    """({number: name}, [sentence]) for the definitions part."""
    head = re.sub(r'^\s*subject_definitions\s*:\s*', '', head, flags=re.I)
    names, sentences = {}, []
    # Subjects come first; any scene and prop lines follow them.
    place = PLACE.search(head)
    subjects, places = (head[:place.start()], head[place.start():]) if place else (head, '')
    starts = list(SUBJECT.finditer(subjects))
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(subjects)
        name, description = _entry(subjects[match.end():end])
        if not name:
            continue
        names[int(match.group(1))] = name
        if description:
            sentences.append('%s: %s.' % (name, description))
    marks = list(PLACE.finditer(places))
    for index, match in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(places)
        name, description = _entry(places[match.end():end])
        if name:
            sentences.append('%s: %s.' % (name, description) if description else '%s.' % name)
    return names, sentences


def plain(text):
    """(introduction, rest): the card sentences, and the prompt after them with <Subject N> written as the name."""
    head, rest = split(text)
    if not head:
        return '', text or ''
    names, sentences = definitions(head)
    rest = TAG.sub(lambda match: names.get(int(match.group(1)), match.group(0)), rest)
    return ' '.join(sentences), rest


def references(rows):
    """{'pictures': n, 'voices': n} for reference rows that all come from cards, or None when any does not."""
    rows = rows or []
    if not all(isinstance(row, dict) and row.get('cast') for row in rows):
        return None
    return dict(pictures=sum(1 for row in rows if row.get('kind') == 'image'),
                voices=sum(1 for row in rows if row.get('kind') == 'audio'))


NOTE = ('LTX-2.3 used the cards\' names and descriptions. Their pictures and voices are not used: to start from a '
        'card\'s picture, choose "Use as first frame".')


def without_cards(value):
    """(value, restore) for the prompt model that writes a long video's part prompts (chain_runner).

    In LTX-2.3 mode the card definitions are kept from it: it would take a card's description for the scene's shared
    words and drop the name. It gets the story with each <Subject N> written as the name, and restore(texts) puts the
    definitions back at the head of every part, where ltx_prompt.flatten reads them as for a single video. In any other
    mode, or for a prompt without cards, value is unchanged and restore returns the texts as they are."""
    from .video_model import ltx_mode
    text = value.get('text') if isinstance(value, dict) else None
    head, rest = split(text) if ltx_mode() and isinstance(text, str) else ('', '')
    names = definitions(head)[0] if head else {}
    if not names or not rest:
        return value, lambda texts: texts
    body = TAG.sub(lambda match: names.get(int(match.group(1)), match.group(0)), rest)
    return dict(value, text=body), lambda texts: None if texts is None else [
        head + '\n\n' + text if isinstance(text, str) else text for text in texts]


def autopilot_cast(resolve, play, shot, cards, *, continues=False):
    """resolve(play, shot, cards, continues=...), Autopilot's drama.cast_references, for an Autopilot shot
    (productions._carry).

    In LTX-2.3 mode the cast is carried in words only (autopilot_shot), except in a shot that starts afresh while klein
    can draw card first frames: no first frame or pictures of its own and not continuing the previous shot. That shot
    carries its people's card pictures, each marked with its card (`cast`), so the video starts from a frame FLUX.2
    [klein] draws with them in it (ltx_card_frame), as a Create panel video with @ mentioned cards does. Voices are left
    out: LTX-2.3 cannot use them. A screenplay with card_frame false keeps every shot in words. In any other mode this
    is resolve itself."""
    from .video_model import ltx_mode
    if (not ltx_mode() or not isinstance(shot, dict) or continues or shot.get('first') is not None
            or (isinstance(play, dict) and play.get('card_frame') is False)
            or shot.get('references') is not None or not klein_frames()):
        return resolve(play, autopilot_shot(shot), cards, continues=continues)
    silent = {identity: dict(card, voice=None) if isinstance(card, dict) else card for identity, card in cards.items()}
    result = resolve(play, shot, silent, continues=continues)
    marked, at = [], result['own_pictures']
    for person in result['people']:
        marked += [dict(item, cast=person['card']) for item in result['references'][at:at + person['pictures']]]
        at += person['pictures']
    if not marked:
        return resolve(play, autopilot_shot(shot), cards, continues=continues)
    result['references'] = marked
    return result


def klein_frames():
    """Whether card first frames are switched on and klein is installed (ltx_card_frame.wanted)."""
    from .ltx_card_frame import enabled
    from .image_gen import klein
    return enabled() and klein.ready()


def autopilot_shot(shot):
    """The shot Autopilot gives drama.cast_references: in LTX-2.3 mode its cast is carried in words only.

    LTX-2.3 takes no reference pictures or voices, so each carded person is written into the prompt from the card's
    description, as MiniMax H3 mode does for a shot that has its own first frame (cast_references' first-frame
    branch). A copy marked that way is returned; in any other mode the shot itself."""
    from .video_model import ltx_mode
    if not ltx_mode() or not isinstance(shot, dict):
        return shot
    return dict(shot, first=True if shot.get('first') is None else shot['first'], references=None)
