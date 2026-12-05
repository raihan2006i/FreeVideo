"""LoRAs in LTX-2.3 mode: which files can be used, and applying them to the streamed fp8 transformer.

LTX-2.3 LoRAs live in their own folder, `ltx23` inside ComfyUI's `loras` folder, so a LoRA made for MiniMax H3 is
never offered to, read by or applied to LTX-2.3 (and an LTX LoRA never to H3). Whether a file fits is told from its
safetensors header alone (key names and shapes; no weights are read), against the installed model's own layer shapes,
read the same way from the transformer's shard headers.

Accepted key forms, per adapted layer (the layer named as diffusers names it, or as Lightricks' / ComfyUI's
`diffusion_model.` checkpoints name it, which diffusers' LTX-2 conversion renames):
    <prefix>.<layer>.lora_A.weight / .lora_B.weight      (PEFT, ltx-trainer)
    <prefix>.<layer>.lora_down.weight / .lora_up.weight  (kohya-style), with an optional <prefix>.<layer>.alpha
where <prefix> is `diffusion_model` or `transformer`.

The worker applies a LoRA as a forward hook on each adapted linear layer (out += strength * scale * B(A(x)), scale =
alpha / rank): the fp8 weights stay as they are, the block streaming is untouched, and switching LoRAs between videos
of the kept worker is only removing and adding hooks. No PEFT, no merging into fp8 weights.
"""
import json
import os
from pathlib import Path
import re
import threading

FOLDER = 'ltx23'
PREFIXES = ('diffusion_model.', 'transformer.')
# diffusers' _convert_non_diffusers_ltx2_lora_to_diffusers (0.43), for the transformer's layers.
RENAMES = (
    ('audio_patchify_proj', 'audio_proj_in'), ('patchify_proj', 'proj_in'),
    ('av_ca_video_scale_shift_adaln_single', 'av_cross_attn_video_scale_shift'),
    ('av_ca_a2v_gate_adaln_single', 'av_cross_attn_video_a2v_gate'),
    ('av_ca_audio_scale_shift_adaln_single', 'av_cross_attn_audio_scale_shift'),
    ('av_ca_v2a_gate_adaln_single', 'av_cross_attn_audio_v2a_gate'),
    ('scale_shift_table_a2v_ca_video', 'video_a2v_cross_attn_scale_shift_table'),
    ('scale_shift_table_a2v_ca_audio', 'audio_a2v_cross_attn_scale_shift_table'),
    ('q_norm', 'norm_q'), ('k_norm', 'norm_k'),
    ('audio_prompt_adaln_single', 'audio_prompt_adaln'), ('prompt_adaln_single', 'prompt_adaln'),
)
PART = re.compile(r'^(?P<layer>.+?)\.(?P<part>lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)$')
MAX_LORAS = 8
FOLDER_MESSAGE = ('LTX-2.3 mode uses LoRAs from the "%s" folder inside ComfyUI\'s loras folder, so a MiniMax H3 LoRA '
                  'is never applied to LTX-2.3. Put LTX-2.3 LoRAs there.' % FOLDER)
UNUSABLE = 'This LoRA was not made for LTX-2.3 and cannot be used.'


def in_folder(name):
    """Whether a name from ComfyUI's loras list is in the LTX-2.3 folder (`ltx23/...`, either slash)."""
    parts = re.split(r'[\\/]', str(name))
    return len(parts) > 1 and parts[0].lower() == FOLDER


def layer_name(key):
    """The diffusers layer a LoRA key adapts and which part it is, or None for a key that is not a LoRA part."""
    for prefix in PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    else:
        return None
    match = PART.match(key)
    if not match:
        return None
    layer = match['layer']
    for old, new in RENAMES:
        layer = layer.replace(old, new)
    # adaln_single / audio_adaln_single are time_embed / audio_time_embed in diffusers.
    if layer.startswith('adaln_single.'):
        layer = 'time_embed.' + layer[len('adaln_single.'):]
    elif layer.startswith('audio_adaln_single.'):
        layer = 'audio_time_embed.' + layer[len('audio_adaln_single.'):]
    part = {'lora_A.weight': 'A', 'lora_down.weight': 'A', 'lora_B.weight': 'B', 'lora_up.weight': 'B',
            'alpha': 'alpha'}[match['part']]
    return layer, part


def adapters(keys):
    """{layer: {'A': key, 'B': key, 'alpha': key?}} for every LoRA key; other keys in `other`."""
    layers, other = {}, []
    for key in keys:
        found = layer_name(key)
        if found is None:
            other.append(key)
            continue
        layers.setdefault(found[0], {})[found[1]] = key
    return layers, other


_LAYOUTS = {}
_LOCK = threading.Lock()


def layout(model):
    """{layer: (out, in)} for every 2-D weight of the installed transformer, from its shard headers."""
    from .lora_check import read_header
    folder = Path(model) / 'transformer'
    index = folder / 'diffusion_pytorch_model.safetensors.index.json'
    try:
        stamp = (str(folder), os.stat(index).st_mtime_ns)
    except OSError:
        raise ValueError('The LTX-2.3 model was not found, so its LoRAs cannot be checked.') from None
    with _LOCK:
        if stamp in _LAYOUTS:
            return _LAYOUTS[stamp]
    shards = sorted(set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values()))
    shapes = {}
    for shard in shards:
        names, _ = read_header(folder / shard)
        for name, shape in names.items():
            if name.endswith('.weight') and len(shape) == 2:
                shapes[name[:-len('.weight')]] = tuple(shape)
    with _LOCK:
        _LAYOUTS.clear()
        _LAYOUTS[stamp] = shapes
    return shapes


def assess(shapes, model_layout):
    """None when every LoRA part fits the model, else {'reason', ...} as lora_check's verdicts."""
    from .lora_check import family
    layers, other = adapters(shapes)
    if not layers:
        made_for = family(list(shapes))
        return dict(reason='format', **({'family': made_for} if made_for else {}))
    bad = []
    for layer, parts in sorted(layers.items()):
        if 'A' not in parts or 'B' not in parts:
            return dict(reason='format', layer=layer)
        expected = model_layout.get(layer)
        a, b = shapes[parts['A']], shapes[parts['B']]
        if expected is None:
            bad.append(dict(layer=layer, expected=None, actual=None))
            continue
        if len(a) != 2 or len(b) != 2 or a[0] != b[1] or (b[0], a[1]) != expected:
            bad.append(dict(layer=layer, expected=list(expected), actual=[b[0] if len(b) == 2 else None,
                                                                         a[1] if len(a) == 2 else None]))
        if 'alpha' in parts and shapes[parts['alpha']] not in ((), (1,)):
            return dict(reason='format', layer=layer)
    if bad:
        first = bad[0]
        block = re.match(r'transformer_blocks\.(\d+)\.', first['layer'])
        return dict(reason='shape', layer=first['layer'], count=len(bad), expected=first['expected'],
                    actual=first['actual'], **({'block': int(block[1])} if block else {}))
    if other:
        # Text-connector parts (text_embedding_projection.) and anything else LTX mode does not apply.
        return dict(reason='format', layer=other[0])
    return None


def check_file(path, model, name=None):
    """{'usable', 'reason', ...} for one LoRA file in LTX-2.3 mode (the page's /freevideo/lora/check)."""
    from .lora_check import read_header, summarize
    if name is not None and not in_folder(name):
        return {'usable': False, 'reason': 'ltx-folder', 'message': FOLDER_MESSAGE}
    try:
        shapes, metadata = read_header(path)
    except (OSError, ValueError):
        return {'usable': False, 'reason': 'unreadable'}
    problem = assess(shapes, layout(model))
    return {'usable': problem is None, 'reason': None, **(problem or {}), 'summary': summarize(shapes, metadata)}


def require_usable(path, model, name=None):
    result = check_file(path, model, name)
    if not result['usable']:
        raise ValueError(FOLDER_MESSAGE if result['reason'] == 'ltx-folder' else UNUSABLE)


def check_rows(rows, model, folders):
    """The request's LoRAs ([{'path', 'strength'}] from the page), each in the LTX folder and fitting the model.
    Returns [{'path', 'strength'}] without the ones at strength 0."""
    if not isinstance(rows, list):
        raise ValueError('Invalid LoRA selection')
    if len(rows) > MAX_LORAS:
        raise ValueError('Use at most %d LoRAs at once in LTX-2.3 mode.' % MAX_LORAS)
    roots = [Path(folder).resolve() / FOLDER for folder in folders]
    chosen = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('path'), str):
            raise ValueError('Invalid LoRA item')
        strength = row.get('strength', 1.)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not -100 <= strength <= 100:
            raise ValueError('LoRA strength must be a number between -100 and 100')
        if strength == 0:
            continue
        path = Path(row['path']).resolve()
        if not any(root in path.parents for root in roots):
            raise ValueError(FOLDER_MESSAGE)
        require_usable(path, model)
        chosen.append(dict(path=str(path), strength=float(strength)))
    return chosen


def installed_model():
    """This installation's LTX-2.3 model folder, as a video would use it (ltx_bridge.worker_setup)."""
    from .comfy_bridge import installation
    from .ltx_generate import ltx_model
    root, _ = installation()
    return ltx_model(root)


def lora_folders():
    import folder_paths
    return folder_paths.get_folder_paths('loras')


def in_ltx_folder(path, folders=None):
    """Whether a file is inside <a ComfyUI loras folder>/ltx23."""
    path = Path(path).resolve()
    return any(Path(folder).resolve() / FOLDER in path.parents for folder in (lora_folders() if folders is None
                                                                               else folders))


def check_installed_file(path):
    """lora_check.check_installed_file in LTX-2.3 mode: the folder, then the header against the installed model."""
    if not in_ltx_folder(path):
        return {'usable': False, 'reason': 'ltx-folder', 'message': FOLDER_MESSAGE, 'precision': None}
    try:
        model = installed_model()
    except Exception as error:  # LtxSetupError, or no installation: say so on the row
        return {'usable': False, 'reason': 'unreadable', 'message': str(error), 'precision': None}
    return dict(check_file(path, model), precision=None)


def require_installed(path):
    result = check_installed_file(path)
    if not result['usable']:
        raise ValueError(FOLDER_MESSAGE if result['reason'] == 'ltx-folder' else result.get('message') or UNUSABLE)


# --- In the LTX worker (torch) ---------------------------------------------------------------------------------------

def stamp(row):
    stat = os.stat(row['path'])
    return (row['path'], stat.st_size, stat.st_mtime_ns)


def read_adapter(path, torch):
    """{layer: (A bf16, B bf16 with alpha / rank folded in)} from one LoRA file."""
    from safetensors.torch import load_file
    tensors = load_file(str(path))
    layers, _ = adapters(tensors)
    result = {}
    for layer, parts in layers.items():
        a = tensors[parts['A']].to(torch.bfloat16)
        b = tensors[parts['B']].float()
        if 'alpha' in parts:
            b = b * (float(tensors[parts['alpha']].reshape(-1)[0]) / a.shape[0])
        result[layer] = (a.contiguous(), b.to(torch.bfloat16).contiguous())
    return result


def modules(transformer):
    """{diffusers layer name: module}, seeing through the second card's OnCard wrappers (`.block.`)."""
    found = {}
    for name, module in transformer.named_modules():
        found[re.sub(r'^(transformer_blocks\.\d+)\.block\.', r'\1.', name)] = module
    return found


class Applied:
    """The LoRAs hooked into a transformer now; `apply` makes them the given list, reusing what is already read."""

    def __init__(self):
        self.key, self.handles, self.cache = (), [], {}

    def apply(self, transformer, rows, torch):
        key = tuple((stamp(row), float(row['strength'])) for row in rows)
        if key == self.key:
            return False
        self.clear()
        wanted = {stamp(row) for row in rows}
        self.cache = {k: v for k, v in self.cache.items() if k in wanted}
        targets = modules(transformer)
        by_layer = {}
        for row in rows:
            name = stamp(row)
            if name not in self.cache:
                self.cache[name] = read_adapter(row['path'], torch)
            for layer, (a, b) in self.cache[name].items():
                if layer not in targets:
                    raise ValueError(UNUSABLE)
                by_layer.setdefault(layer, []).append((a, b, float(row['strength'])))
        for layer, parts in by_layer.items():
            self.handles.append(targets[layer].register_forward_hook(hook(parts, torch)))
        self.key = key
        return True

    def clear(self):
        for handle in self.handles:
            handle.remove()
        self.handles, self.key = [], ()

    def layers(self):
        return len(self.handles)


def hook(parts, torch):
    """out + sum(strength * B(A(x))) for one linear layer; the small A and B go to the layer's card once."""
    placed = {}

    def run(module, args, output):
        x = args[0]
        device = x.device
        if device not in placed:
            placed[device] = [(a.to(device), b.to(device), s) for a, b, s in parts]
        extra = None
        for a, b, strength in placed[device]:
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x.to(a.dtype), a), b) * strength
            extra = delta if extra is None else extra + delta
        return output + extra.to(output.dtype)
    return run
