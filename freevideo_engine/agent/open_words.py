"""What an assistant reads about the video model through MCP when FreeVideo runs LTX-2.3 instead of MiniMax H3.

The MCP server is a separate process the assistant starts, without FreeVideo's settings, so it learns the model from
the server's status (`video_model`, sent only in an open-model mode). In H3 mode, or when the status cannot be read,
everything stays as written in mcp.py.
"""

LTX23 = 'ltx23'

LTX_NOTE = """In this installation the video model is LTX-2.3 (an open model), not MiniMax H3. It makes the sound with the picture.
Write prompts as the guide says; FreeVideo turns the sections into one plain description for LTX-2.3. One generation is at most
about 10 seconds; a longer video is made in parts that continue each other. LTX-2.3 takes a first frame, a last frame and
middle frames, but no reference pictures, clips or voices of its own. A character, scene or prop card gives its name and
description, which FreeVideo writes into each prompt. When FLUX.2 [klein] is installed, a card's pictures can also start the
video: pass them as references that each name their card ({"file": ..., "cast": card ID}, from the card's images) with no
first or last frame, and klein draws a first frame with the cards' people in it (about 80 s, and the video model loads again,
about 2 minutes more; plan and job estimates include it). card_frame false on the job, or "card_frame": false in a screenplay,
keeps the cards' words only. Autopilot does this itself for each shot that starts afresh; a continuing shot starts from the
shot before. Pictures that do not name a card are refused. Do not write "no subtitles" or similar: LTX-2.3 has no negative prompt, naming
subtitles makes it draw them, and FreeVideo takes such words out. A feature LTX-2.3 cannot do answers with a plain message."""

# Tool descriptions as they read in LTX-2.3 mode, by tool name.
LTX_TOOLS = {
    'freevideo_prompt_guide': dict(title='Prompt guide'),
    'freevideo_generate': dict(description=(
        'Generate one video from a prompt with LTX-2.3, with sound. One generation is at most about 10 seconds; a longer '
        'video, up to 60 seconds, is cut into parts that continue each other and join automatically. Use this for any '
        'single video, also after freevideo_enhance_prompt (pass its job id as prompt, {from_job: id}); the drama tools '
        'are only for a film of several separately chosen shots. Optionally from a first frame, a last frame or middle '
        'frames (files, local paths, or frames of earlier jobs). Reference pictures only as cast card pictures, each naming '
        'its card ({file, cast}): FLUX.2 [klein], when installed, draws the first frame with those people in it '
        '(card_frame false: only the cards\' words, quicker); other reference pictures, clips and voices are not '
        'available with LTX-2.3. Returns the job; with wait, its result (video path and URL).')),
    'freevideo_enhance_prompt': dict(description=(
        'Rewrite a rough idea (any language) into a complete prompt with the local VLM. To generate from the result, '
        'pass the enhance job id as the prompt, {"from_job": id}; do not retype the text.')),
    'freevideo_generate_image': dict(description=(
        'Generate a picture from a prompt, on its own or as a first frame, with the installed picture model that this '
        'mode allows (models that are off for licence reasons answer with a plain message). With images, change or '
        'combine input pictures; with people, make a first frame with them near the places you say, in the scene from '
        'scene_image or the prompt. The result is an input file to use as a first frame or in images again; LTX-2.3 '
        'does not take it as a reference picture.')),
}


def video_model(client):
    """The open model the server runs ('ltx23'), or None for H3 or when its status cannot be read."""
    try:
        status = client.capabilities()
    except Exception:  # noqa: BLE001 - an unreadable status keeps the H3 words; the tools report errors themselves
        return None
    model = status.get('video_model') if isinstance(status, dict) else None
    return model if isinstance(model, str) else None


def instructions(text, model):
    if model != LTX23:
        return text
    return text.replace('generates videos (MiniMax H3)', 'generates videos (LTX-2.3)') + '\n' + LTX_NOTE


PICTURE_FIELDS = {
    'model': ('MiniMax H3 Image and Qwen-Image 2.1 are off in this mode because of their licences (choosing one answers '
              'model_license); leave model out to use the picture model this mode allows.'),
    'tier': 'A larger picture (high) or the usual size (standard), with picture models that offer both.',
}


def tools(rows, model):
    if model != LTX23:
        return rows
    return [_picture_fields(dict(row, **LTX_TOOLS.get(row.get('name'), {}))) for row in rows]


def _picture_fields(row):
    properties = (row.get('inputSchema') or {}).get('properties')
    if row.get('name') != 'freevideo_generate_image' or not isinstance(properties, dict):
        return row
    properties = {name: dict(field, description=PICTURE_FIELDS[name]) if name in PICTURE_FIELDS and isinstance(field, dict)
                  else field for name, field in properties.items()}
    return dict(row, inputSchema=dict(row['inputSchema'], properties=properties))


LTX_CAPTIONS = ('LTX-2.3 has no negative prompt: naming subtitles or captions, even to forbid them, makes it draw them, '
                'so do not write "No subtitles" or similar (FreeVideo takes such words out). Captions are rare without '
                'them; if one appears, ask the VLM whether text is drawn over the picture and retake with another seed. '
                'A captioned frame that seeds the next shot can be cleaned with the edit recipe operation remove_text.')


def guide(value):
    """The prompt guide (agent/guide.py GUIDE) as it reads in this mode: in LTX-2.3 mode its H3 caption tip is replaced.
    Runs in the server, which has FreeVideo's settings."""
    from ..video_model import ltx_mode
    if not ltx_mode() or not isinstance(value.get('dialogue'), list):
        return value
    tips = [LTX_CAPTIONS if isinstance(tip, str) and tip.startswith('H3 may still caption') else tip for tip in value['dialogue']]
    return dict(value, dialogue=tips)


def guide_title(title, model):
    return 'Prompt guide' if model == LTX23 else title
