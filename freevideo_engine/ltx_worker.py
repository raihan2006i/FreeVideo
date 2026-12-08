"""Isolated LTX-2.3 Distilled sampling and decode worker for one request, with sound.

The LTX counterpart of wan_worker.py: it reads one request JSON, prints the same JSON-line progress events
(worker_start, model_load_phase, sampling_plan, loaded, sampling progress, sample_finalize, decode_phase), keeps a
metrics file in the same shape (success, phase, geometry, step_seconds, sampling_plan, failure) and writes one MP4
with the sound LTX made. It never imports or reads MiniMax H3 / VDN code or weights.

Memory (measured on an RTX 3060 12 GB with 40 GB of RAM, ltx_proof.py):
- the Gemma 3 12B text encoder runs in a child process that exits before the video model loads;
- the 22B transformer is read one shard at a time straight into fp8 storage (about 18 GB, bf16 compute) and streamed
  to the GPU a block at a time; shards are read whole, not memory-mapped: Windows charges a mapped file to committed
  memory, which measured 66 GB against 34 GB;
- the VAE, audio VAE and vocoder stay on the GPU, the VAE decoding in tiles.

Request keys:
  model     LTX-2.3-Distilled-Diffusers folder
  prompt    text (already flattened by ltx_prompt)
  width, height, frames   already on LTX's grid (see ltx_geometry)
  steps     8 (the distilled schedule); seed
  image     optional first-frame picture (image-to-video)
  output    the .mp4 to write; metrics: the metrics JSON path
  audio     'generated' (default: the sound LTX makes) or 'none'
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__' and '--encode-to' not in sys.argv:
    print(json.dumps({'event': 'worker_start', 'pid': os.getpid(), 'epoch': time.time(),
                      'video_model': 'ltx23'}), flush=True)

# The model is on disk: nothing is fetched from the network (transformers would otherwise look for hub kernels).
os.environ.setdefault('HF_HUB_OFFLINE', '1')

# Before torch loads: the asynchronous allocator a ComfyUI parent passes down broke the side-stream block transfers
# (an illegal memory access on the first step); ltx_bridge.WORKER_ALLOCATOR is what LTX was measured with.
for _key in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'):
    if 'cudaMallocAsync' in os.environ.get(_key, ''):
        os.environ[_key] = 'backend:native,expandable_segments:True'

from .monitoring import save
from .sampling_progress import SamplingProgress
from .wan_worker import RamPeak, emit, first_frame

MODEL_NAME = 'ltx23-distilled'
AUDIO_RATE = 32000        # FreeVideo's editor and exports use 32 kHz stereo AAC
VIDEO_OPTIONS = {'crf': '18', 'preset': 'fast'}
REQUIRED = ('model', 'prompt', 'width', 'height', 'frames', 'steps', 'seed', 'output', 'metrics')


# request['schedule'] == 'full': the full (dev) LTX-2.3 model, which runs any number of steps with a guidance pass
# (classifier-free guidance only: the batch is doubled, one transformer pass per step; the spatio-temporal and
# modality guidance passes the diffusers defaults add would make each step two to three times slower again).
FULL_MAX_STEPS = 60
FULL_GUIDANCE = dict(guidance_scale=3.0, audio_guidance_scale=7.0, stg_scale=0.0, audio_stg_scale=0.0,
                     modality_scale=1.0, audio_modality_scale=1.0)
DISTILLED_GUIDANCE = dict(guidance_scale=1.0, audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0,
                          modality_scale=1.0, audio_modality_scale=1.0)


def full_schedule(request):
    return request.get('schedule') == 'full'


class LtxUnsupported(ValueError):
    """A request LTX-2.3 mode cannot make; the message is shown to the user as is."""


def sampling_plan(request):
    """A single-pass receipt; comfy_bridge labels it 'Single-pass · N steps'."""
    shape = {key: request[key] for key in ('width', 'height', 'frames')}
    return dict(version=1, video_model='ltx23', mode='ltx23', requested=False, enabled=False,
                base_steps=request['steps'], refine_steps=0, total_steps=request['steps'],
                first=shape, second=None, reason='LTX-2.3 makes video and sound in one %d-step pass%s.' % (
                    request['steps'], ' with guidance (full model)' if full_schedule(request) else ''))


def validate(request):
    from .ltx_geometry import DISTILLED_STEPS, FRAME_STEP, MAX_FRAMES, MAX_PIXELS, SIDE_STEP
    missing = [key for key in REQUIRED if key not in request]
    if missing:
        raise LtxUnsupported('LTX request is missing: ' + ', '.join(missing))
    w, h, f = request['width'], request['height'], request['frames']
    if w % SIDE_STEP or h % SIDE_STEP or w * h > MAX_PIXELS:
        raise LtxUnsupported('LTX-2.3 needs width and height in multiples of 32, up to %d pixels.' % MAX_PIXELS)
    if (f - 1) % FRAME_STEP or not 1 < f <= MAX_FRAMES:
        raise LtxUnsupported('LTX-2.3 needs 8n+1 frames, at most %d.' % MAX_FRAMES)
    if full_schedule(request):
        if not isinstance(request['steps'], int) or not 1 <= request['steps'] <= FULL_MAX_STEPS:
            raise LtxUnsupported('The full LTX-2.3 model runs 1 to %d steps.' % FULL_MAX_STEPS)
    elif request['steps'] != DISTILLED_STEPS:
        raise LtxUnsupported('LTX-2.3 Distilled runs %d steps.' % DISTILLED_STEPS)
    if request.get('audio', 'generated') not in ('generated', 'none'):
        raise LtxUnsupported('Audio must be "generated" or "none" in LTX-2.3 mode.')
    for flag in ('continuation', 'two_pass', 'lora', 'original_audio', 'voice_reference', 'reference_video'):
        if request.get(flag):
            raise LtxUnsupported('LTX-2.3 mode does not support %s.' % flag.replace('_', ' '))
    loras = request.get('loras') or []
    if not isinstance(loras, list) or not all(isinstance(row, dict) and isinstance(row.get('path'), str)
                                              and isinstance(row.get('strength'), (int, float)) for row in loras):
        raise LtxUnsupported('LoRAs must be a list of {path, strength}.')


ENCODER_ENV = 'FREEVIDEO_LTX_TEXT_ENCODER'  # auto (default), 4bit or full
ENCODER_FREE_BYTES = int(6.5 * 2 ** 30)  # measured: 5.5 GB held, 7.0 GB at its peak while encoding


def encoder_choice(request, torch, keep):
    """'4bit' to keep Gemma in 4-bit on the second card (kept worker only), else 'full' (its own process, bf16)."""
    wanted = os.environ.get(ENCODER_ENV, 'auto').strip().lower()
    if wanted == 'full' or not keep or not request.get('second_gpu') or torch.cuda.device_count() < 2:
        return 'full'
    if KEPT.get('encoder') is not None:
        return '4bit'
    if not encoder_cache_ready(request) and KEPT.get('pipe') is not None:
        return 'full'  # making the 4-bit copy needs the first card's memory, which the kept video model now uses
    import importlib.util
    if importlib.util.find_spec('bitsandbytes') is None:
        return 'full'
    if torch.cuda.mem_get_info(1)[0] < ENCODER_FREE_BYTES:
        return 'full'
    return '4bit'


def gemma_hidden(torch):
    class GemmaHidden(torch.nn.Module):
        """Gemma 3 in 4-bit on the second card, without its output layer (LTX reads only the hidden states). The
        262k-word table (2 GB in bf16) is looked up in system memory and only the result goes to the card."""

        def __init__(self, folder, device):
            super().__init__()
            from safetensors import safe_open
            from transformers import BitsAndBytesConfig, Gemma3ForConditionalGeneration
            self.device = device
            index = json.loads((folder / 'model.safetensors.index.json').read_text(encoding='utf-8'))
            name = next(key for key in index['weight_map'] if key.endswith('embed_tokens.weight') and 'vision' not in key)
            with safe_open(str(folder / index['weight_map'][name]), 'pt') as shard:
                self.table = shard.get_tensor(name).to(torch.bfloat16)
            on_card = str(device)
            quant = encoder_quantization(torch)
            # Only the language layers go to the card; the image part and output layer are never used.
            placement = {'model.language_model.embed_tokens': 'cpu', 'model.vision_tower': 'cpu',
                         'model.multi_modal_projector': 'cpu', 'lm_head': 'cpu', 'model.language_model.layers': on_card,
                         'model.language_model.norm': on_card, 'model.language_model.rotary_emb': on_card,
                         'model.language_model.rotary_emb_local': on_card}
            full = Gemma3ForConditionalGeneration.from_pretrained(
                folder, quantization_config=quant, torch_dtype=torch.bfloat16, device_map=placement,
                low_cpu_mem_usage=True, use_kernels=False).eval()
            # Keep only the language layers: the parts left in system memory (word table, image part, output layer)
            # are held there in fp32 and are never used here (measured: 14 GB held after loading, not 2 GB).
            self.language = full.model.language_model
            self.language.embed_tokens = torch.nn.Identity()
            self.scale = torch.tensor(full.config.text_config.hidden_size ** .5, dtype=torch.bfloat16)
            del full
            gc.collect()

        def forward(self, input_ids, attention_mask=None, **kwargs):
            embeds = torch.nn.functional.embedding(input_ids.cpu(), self.table) * self.scale
            return self.language(inputs_embeds=embeds.to(self.device),
                                                  attention_mask=attention_mask.to(self.device), **kwargs)

        @property
        def dtype(self):
            return torch.bfloat16
    return GemmaHidden


CACHE_ENV = 'FREEVIDEO_LTX_ENCODER_CACHE'
CACHE_MARK = 'freevideo-encoder.json'


def encoder_cache(request):
    """Where the ready-made 4-bit text encoder is kept: FREEVIDEO_LTX_ENCODER_CACHE, else a folder beside the model
    (<model folder>-text-encoder-nf4). Made once from the model's own text encoder (build_encoder_cache)."""
    chosen = os.environ.get(CACHE_ENV)
    if chosen:
        return Path(chosen)
    model = Path(request.get('encoder_model') or request['model'])
    return model.with_name(model.name + '-text-encoder-nf4')


def encoder_cache_ready(request):
    return (encoder_cache(request) / CACHE_MARK).is_file()


def encoder_quantization(torch):
    """Gemma's language layers in nf4; its image part and output layer, never used here, stay unquantized and are
    placed in system memory when loading (which is why fp32 CPU offload is allowed)."""
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                              bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=True,
                              llm_int8_skip_modules=['lm_head', 'vision_tower', 'model.vision_tower',
                                                     'multi_modal_projector', 'model.multi_modal_projector'])


def build_encoder_cache(request):
    """--build-encoder-cache (its own process): quantize the model's Gemma to nf4 on the first card and save it.
    Reading the 46 GB fp32 text encoder takes about a minute and much memory, so it happens once, before any video
    model is loaded; later loads read the 7.8 GB copy in seconds."""
    import shutil
    import torch
    from transformers import Gemma3ForConditionalGeneration
    cache = encoder_cache(request)
    partial = cache.with_name(cache.name + '.partial')
    shutil.rmtree(partial, ignore_errors=True)
    full = Gemma3ForConditionalGeneration.from_pretrained(
        Path(request['model']) / 'text_encoder', quantization_config=encoder_quantization(torch),
        torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, low_cpu_mem_usage=True, use_kernels=False)
    full.save_pretrained(partial, max_shard_size='2GB')
    (partial / CACHE_MARK).write_text(json.dumps(dict(
        kind='gemma3-12b-nf4', source=str(Path(request['model']) / 'text_encoder'), made=time.time(),
        note='Made by FreeVideo from the LTX-2.3 text encoder; delete to make it again.'), indent=1), encoding='utf-8')
    if cache.exists():
        shutil.rmtree(cache)
    partial.rename(cache)


def ensure_encoder_cache(request, metrics):
    """The ready-made 4-bit text encoder, made first if missing (in a child process, as the bf16 encoder runs)."""
    if encoder_cache_ready(request):
        return encoder_cache(request)
    import subprocess
    emit('model_load_phase', phase='Preparing the text encoder (once, about a minute)', stage='text_encoder')
    started = time.perf_counter()
    staged = Path(request.get('metrics') or encoder_cache(request)).with_suffix('.cache-request.json')
    staged.write_text(json.dumps(request), encoding='utf-8')
    try:
        code = subprocess.run([sys.executable, '-B', '-m', 'freevideo_engine.ltx_worker', '--request', str(staged),
                               '--build-encoder-cache'], stdout=sys.stdout, stderr=sys.stderr).returncode
    finally:
        try:
            staged.unlink()
        except OSError:
            pass
    if code != 0 or not encoder_cache_ready(request):
        raise RuntimeError('Preparing the LTX-2.3 text encoder stopped (exit code %d).' % code)
    metrics['timings']['encoder_cache_seconds'] = time.perf_counter() - started
    return encoder_cache(request)


def load_kept_encoder(request, torch, metrics):
    """The 4-bit Gemma on the second card, from the ready-made copy; kept in KEPT['encoder']."""
    if KEPT.get('encoder') is not None:
        metrics['timings']['text_encoder_load_seconds'] = 0.
        return KEPT['encoder']
    from diffusers import LTX2Pipeline
    cache = ensure_encoder_cache(request, metrics)
    emit('model_load_phase', phase='Encoding prompt', stage='text_encoder')  # page: "Processing the prompt"
    started = time.perf_counter()
    text = LTX2Pipeline.from_pretrained(request['model'], transformer=None, connectors=None, vae=None,
                                        audio_vae=None, vocoder=None, text_encoder=None, torch_dtype=torch.bfloat16)
    text.text_encoder = gemma_hidden(torch)(cache, torch.device('cuda', 1))
    KEPT['encoder'] = text
    metrics['timings']['text_encoder_load_seconds'] = time.perf_counter() - started
    gc.collect()
    return text


def encode_kept(request, torch, metrics, ram=None):
    """The prompt through the 4-bit Gemma the kept worker holds on the second card (loaded on the first video)."""
    device = torch.device('cuda', 1)
    load_kept_encoder(request, torch, metrics)
    emit('encoder_compute_start')
    started = time.perf_counter()
    with torch.inference_mode():
        positive, mask, negative, negative_mask = KEPT['encoder'].encode_prompt(
            request['prompt'], **negative_words(request), device=device)
    metrics['timings']['encode_seconds'] = time.perf_counter() - started
    metrics['text_encoder'] = dict(kind='gemma3-12b-nf4', card=torch.cuda.get_device_name(device),
                                   held_bytes=torch.cuda.memory_allocated(device))
    emit('encoder_complete')
    if ram is not None:
        ram.mark('after_encode')
    return positive.cpu(), mask.cpu(), *_cpu(negative, negative_mask)


def negative_words(request):
    """encode_prompt's guidance arguments: the full schedule also encodes the model card's negative prompt."""
    if not full_schedule(request):
        return dict(do_classifier_free_guidance=False)
    from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT
    return dict(do_classifier_free_guidance=True, negative_prompt=DEFAULT_NEGATIVE_PROMPT)


def _cpu(*tensors):
    return tuple(None if value is None else value.cpu() for value in tensors)


def encode(request, torch, metrics, ram=None):
    """The text encoder in its own short-lived process: holding it and the video model together does not fit."""
    import subprocess
    out = Path(request['metrics']).with_suffix('.conditioning.pt')
    staged = Path(request['metrics']).with_suffix('.encode-request.json')
    staged.write_text(json.dumps(request), encoding='utf-8')
    started = time.perf_counter()
    try:
        code = subprocess.run([sys.executable, '-B', '-m', 'freevideo_engine.ltx_worker', '--request', str(staged),
                               '--encode-to', str(out)], stdout=sys.stdout, stderr=sys.stderr).returncode
        if code != 0:
            raise RuntimeError('LTX-2.3 text encoding stopped (exit code %d).' % code)
        saved = torch.load(out, map_location='cpu', weights_only=True)
    finally:
        for path in (staged, out):
            try:
                path.unlink()
            except OSError:
                pass
    metrics['timings']['encode_process_seconds'] = time.perf_counter() - started
    metrics['timings'].update(saved['timings'])
    if ram is not None:
        ram.mark('after_encode')
    return saved['positive'], saved['mask'], saved.get('negative'), saved.get('negative_mask')


def encode_here(request, out):
    """The encode child: Gemma 3 12B -> prompt embeddings file. Holds no lock: the parent does."""
    import torch
    from diffusers import LTX2Pipeline
    from diffusers.hooks import apply_group_offloading
    device = torch.device('cuda')
    timings = {}
    emit('model_load_phase', phase='Encoding prompt', stage='text_encoder')  # page: "Processing the prompt"
    started = time.perf_counter()
    text = LTX2Pipeline.from_pretrained(request['model'], transformer=None, connectors=None, vae=None, audio_vae=None,
                                        vocoder=None, torch_dtype=torch.bfloat16)
    # 23 GB in bf16: stream it to the GPU layer by layer.
    apply_group_offloading(text.text_encoder, onload_device=device, offload_device=torch.device('cpu'),
                           offload_type='leaf_level')
    timings['text_encoder_load_seconds'] = time.perf_counter() - started
    emit('encoder_compute_start')
    started = time.perf_counter()
    with torch.inference_mode():
        positive, mask, negative, negative_mask = text.encode_prompt(request['prompt'], **negative_words(request),
                                                                     device=device)
    timings['encode_seconds'] = time.perf_counter() - started
    negative, negative_mask = _cpu(negative, negative_mask)
    torch.save(dict(positive=positive.cpu(), mask=mask.cpu(), negative=negative, negative_mask=negative_mask,
                    timings=timings), out)
    emit('encoder_complete')


def pin_in_place(module):
    """Move a module's CPU weights to pinned (page-locked) memory one tensor at a time, freeing each original."""
    for tensor in [*module.parameters(), *module.buffers()]:
        if tensor.device.type == 'cpu' and not tensor.is_pinned():
            tensor.data = tensor.data.pin_memory()


def load_transformer_fp8(folder, torch):
    """LTX2VideoTransformer3DModel with fp8 storage and bf16 compute, read a shard at a time (ltx_proof.py)."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from diffusers import LTX2VideoTransformer3DModel
    from safetensors.torch import load as load_safetensors
    config = LTX2VideoTransformer3DModel.load_config(folder)
    with init_empty_weights():
        model = LTX2VideoTransformer3DModel.from_config(config).to(torch.bfloat16)
    # Marks which weights are stored in fp8 (linear and conv layers, not norms) and casts them to bf16 per layer.
    model.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    wanted = dict(model.named_parameters())
    wanted.update(model.named_buffers())
    loaded = set()
    shards = sorted(Path(folder).glob('*.safetensors'))
    if not shards:
        raise LtxUnsupported('The LTX-2.3 transformer weights are missing from %s.' % folder)
    for shard in shards:
        tensors = load_safetensors(shard.read_bytes())
        for name in list(tensors):
            value = tensors.pop(name)
            if name in wanted:
                target = wanted[name].dtype
                set_module_tensor_to_device(model, name, 'cpu',
                                            value=value.to(target if target.is_floating_point else value.dtype))
                loaded.add(name)
            del value
        del tensors
        gc.collect()
    missing = sorted(set(dict(model.named_parameters())) - loaded)
    if missing:
        raise LtxUnsupported('The LTX-2.3 transformer is incomplete (missing %s).' % ', '.join(missing[:5]))
    return model.eval()


def second_card_reserve(request):
    """Card memory the second card keeps free for one block's work: activations grow with the video's tokens.

    Measured on an RTX 3060 Ti at 544 x 960 x 121 frames (8160 tokens): a block's work took more than 2.3 GB, so
    14 resident blocks (5 GB) of a free 7 GB ran out. 384 KiB a token, plus 1 GiB for the inputs it is given."""
    tokens = (request['width'] // 32) * (request['height'] // 32) * ((request['frames'] - 1) // 8 + 1 + keyframes(request))
    return int(2 ** 30 + tokens * 384 * 1024)


def keyframes(request):
    """Pictures a video passes through after its first frame: a last frame and middle frames. Each adds one latent
    frame of tokens to the work (diffusers appends it beside the video's own)."""
    return (1 if request.get('last') else 0) + len(request.get('middle') or ())


def pipeline_kind(request):
    """Text-to-video, first frame (image-to-video), or keyframes (a last frame or middle frames, with or without a
    first frame: LTX2ConditionPipeline)."""
    from diffusers import LTX2ConditionPipeline, LTX2ImageToVideoPipeline, LTX2Pipeline
    if keyframes(request) or request.get('context'):
        return LTX2ConditionPipeline
    return LTX2ImageToVideoPipeline if request.get('image') else LTX2Pipeline


def context_frames(path, count, width, height):
    """The last ``count`` frames of the video a part continues, each fitted to the canvas as a first frame is."""
    import av
    from PIL import Image, ImageOps
    from collections import deque
    try:
        with av.open(str(path)) as container:
            tail = deque((frame.to_image() for frame in container.decode(video=0)), maxlen=count)
    except (OSError, ValueError, av.FFmpegError) as error:
        raise LtxUnsupported('The video to continue could not be read.') from error
    if len(tail) < count:
        raise LtxUnsupported('The video to continue is too short: it needs at least %d frames.' % count)
    return [ImageOps.fit(frame.convert('RGB'), (int(width), int(height)), method=Image.LANCZOS, centering=(.5, .5))
            for frame in tail]


def keyframe_conditions(request, pipe):
    """The pictures as LTX2ConditionPipeline conditions, each at its own frame number.

    diffusers reads a condition's index as a latent frame and places a picture there at pixel frame (index - 1) * 8 + 1,
    the start of that latent frame's eight; a last frame would then sit seven frames before the end. LTX-2's own
    keyframe pipeline places a picture at any pixel frame, so each picture keeps a latent index of its own (for the
    order and the token count) and its position is set to the frame asked for."""
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
    frames = request['frames']
    latents = (frames - 1) // 8 + 1
    wanted = []  # (frame, picture path), in time order
    for row in request.get('middle') or ():
        wanted.append((int(row['frame']), row['path']))
    if request.get('last'):
        wanted.append((frames - 1, request['last']))
    wanted.sort()
    conditions, placed, used = [], [], set()
    if request.get('context'):
        # A continued part: the previous video's last frames are this video's first ones (dropped when it is saved).
        conditions.append(LTX2VideoCondition(frames=context_frames(request['context'], request['context_frames'],
                                                                   request['width'], request['height']),
                                             index=0, strength=1.0))
        used.update(range((request['context_frames'] - 1) // 8 + 1))
    elif request.get('image'):
        conditions.append(LTX2VideoCondition(frames=first_frame(request['image'], request['width'], request['height']),
                                             index=0, strength=1.0))
    for frame, path in wanted:
        if not 1 <= frame <= frames - 1:
            raise LtxUnsupported('A keyframe at frame %d is outside the %d-frame video.' % (frame, frames))
        index = min(latents - 1, max(1, round((frame - 1) / 8) + 1))
        while index in used and index < latents - 1:
            index += 1
        if index in used:
            index = max(1, min(used) - 1)
        used.add(index)
        conditions.append(LTX2VideoCondition(frames=first_frame(path, request['width'], request['height']),
                                             index=index, strength=1.0))
        placed.append(frame)
    positions = iter(placed)
    default = type(pipe)._prepare_keyframe_coords.__get__(pipe)  # the class's own: a kept pipe is reused

    def at_frame(*args, **kwargs):
        kwargs['pixel_frame_idx'] = next(positions)
        return default(*args, **kwargs)
    pipe._prepare_keyframe_coords = at_frame
    return conditions, placed


def resident_count(total_blocks, block_bytes, free_bytes, reserve_bytes):
    """How many of the last transformer blocks the second card holds (at least one block stays streamed)."""
    if block_bytes <= 0:
        return 0
    return max(0, min(total_blocks - 1, int((free_bytes - reserve_bytes) // block_bytes)))


def on_card(torch):
    """A transformer block that runs on another card: inputs go across once per step, the result comes back after
    the last such block."""
    class OnCard(torch.nn.Module):
        def __init__(self, block, card, home, shared, first, last):
            super().__init__()
            self.block = block
            self.card, self.home, self.shared, self.first, self.last = card, home, shared, first, last

        def move(self, value):
            if torch.is_tensor(value):
                if value.device == self.card:
                    return value
                # The rotary embeddings, prompt and timestep tensors are the same objects for every block of a step.
                hit = self.shared.get(id(value))
                if hit is None or hit[0] is not value:
                    hit = self.shared[id(value)] = (value, value.to(self.card))
                return hit[1]
            if isinstance(value, (tuple, list)):
                return type(value)(self.move(item) for item in value)
            return value

        def forward(self, **kwargs):
            if self.first:
                self.shared.clear()
            out = self.block(**{name: self.move(value) for name, value in kwargs.items()})
            if self.last:
                self.shared.clear()
                out = tuple(item.to(self.home) if torch.is_tensor(item) else item for item in out)
            return out
    return OnCard


def load(request, torch, device, metrics, ram=None, second=None):
    from diffusers import LTX2ImageToVideoPipeline, LTX2Pipeline
    emit('model_load_phase', phase='Loading video model', stage='engine')
    started = time.perf_counter()
    transformer = load_transformer_fp8(Path(request['model']) / 'transformer', torch)
    if ram is not None:
        ram.mark('transformer_read')
    kind = pipeline_kind(request)
    pipe = kind.from_pretrained(request['model'], transformer=transformer, text_encoder=None, tokenizer=None,
                                torch_dtype=torch.bfloat16)
    if ram is not None:
        ram.mark('video_model_read')
    blocks = list(pipe.transformer.transformer_blocks)
    resident = []
    if second is not None:
        # The last blocks live on the second card (ltx_devices) and run there; the rest stream to the first card.
        free = torch.cuda.mem_get_info(second)[0]
        size = sum(t.numel() * t.element_size() for t in list(blocks[-1].parameters()) + list(blocks[-1].buffers()))
        count = resident_count(len(blocks), size, free, second_card_reserve(request))
        metrics['second_gpu'] = dict(name=torch.cuda.get_device_name(second), free_bytes=free, block_bytes=size,
                                     resident_blocks=count)
        resident = blocks[len(blocks) - count:] if count else []
    streamed = blocks[:len(blocks) - len(resident)]
    pipe.transformer.transformer_blocks = torch.nn.ModuleList(streamed)
    # One block at a time: diffusers streams with use_stream only one block per group.
    # Not low_cpu_mem_usage: that pins a new copy of each block on every transfer and PyTorch caches the pinned
    # buffers (measured: a kept worker grew to 58 GB committed, against 49 GB with one pinned copy made up front).
    # The streamed blocks are pinned in place first, a weight at a time: diffusers keeps a weight already pinned, and
    # otherwise makes a pinned copy of every block while the originals stay until the first video (+17.5 GB at load).
    for block in streamed:
        pin_in_place(block)
    pipe.transformer.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                          offload_type='block_level', num_blocks_per_group=1, use_stream=True)
    if resident:
        OnCard = on_card(torch)
        shared = {}
        wrapped = []
        for index, block in enumerate(resident):
            block.to(second)
            wrapped.append(OnCard(block, second, device, shared, index == 0, index == len(resident) - 1))
        pipe.transformer.transformer_blocks = torch.nn.ModuleList(streamed + wrapped)
        gc.collect()
    pipe.connectors.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                         offload_type='leaf_level')
    for part in (pipe.vae, pipe.audio_vae, pipe.vocoder):
        part.to(device)
    pipe.vae.enable_tiling()
    # Decode in time as well as space: at 704 x 1280 x 241 frames, decoding all frames at once spilled past 12 GB
    # into shared memory (15.7 GB reserved) and took 391 s.
    pipe.vae.use_framewise_decoding = True
    metrics['timings']['load_seconds'] = time.perf_counter() - started
    return pipe


# --serve keeps the loaded video model here between videos (ltx_resident); one-shot runs never fill it.
KEPT = {}
# The LoRAs hooked into the loaded transformer (ltx_lora.Applied), and the adapters already read from disk.
LORAS = None


def apply_loras(request, pipe, hit, torch, metrics):
    """Make the transformer's LoRAs the request's: none, or each at its strength. A fresh load starts without any."""
    global LORAS
    from .ltx_lora import Applied
    if LORAS is None:
        LORAS = Applied()
    if not hit:
        LORAS.clear()
    rows = request.get('loras') or []
    started = time.perf_counter()
    changed = LORAS.apply(pipe.transformer, rows, torch)
    if rows:
        metrics['loras'] = dict(files=[dict(name=Path(row['path']).name, strength=float(row['strength']))
                                       for row in rows], layers=LORAS.layers(), changed=changed,
                                seconds=round(time.perf_counter() - started, 2))


def pipeline(request, torch, device, metrics, ram, second, keep, count=True):
    """The pipeline for this request: the kept one when it fits, else a fresh load (kept when ``keep``)."""
    kind = pipeline_kind(request)
    key = (str(request['model']), None if second is None else str(second))
    pipe = KEPT.get('pipe') if KEPT.get('key') == key else None
    if pipe is not None and KEPT.get('resident') and second_card_reserve(request) > KEPT['reserve']:
        # A larger video needs more room for its work on the second card than the kept placement left: place again.
        # (Measuring the card again is no test: what the last video left cached reads as a little less free memory.)
        pipe = None
    if pipe is None:
        drop_kept(torch, keep_encoder=True)
        pipe = load(request, torch, device, metrics, ram, second)
        if keep:
            placed = metrics.get('second_gpu') or {}
            KEPT.update(key=key, pipe=pipe, resident=placed.get('resident_blocks', 0),
                        reserve=second_card_reserve(request),
                        block_bytes=placed.get('block_bytes', 0), second_gpu=dict(placed), videos=0)
        hit = False
    else:
        metrics['timings']['load_seconds'] = 0.
        if KEPT.get('second_gpu'):
            metrics['second_gpu'] = dict(KEPT['second_gpu'])
        hit = True
    if type(pipe) is not kind:
        pipe = switch(pipe, kind)
        if keep:
            KEPT['pipe'] = pipe
    if keep and count:
        KEPT['videos'] = KEPT.get('videos', 0) + 1
        metrics['kept'] = dict(reused=hit, video=KEPT['videos'])
    return pipe, hit


def switch(pipe, kind):
    """The same loaded parts as a pipeline of another kind (text to video, or with keyframes). Each kind takes only
    its own parts: the keyframe pipeline has an audio scheduler the text-to-video one does not accept."""
    import inspect
    accepted = inspect.signature(kind.__init__).parameters
    return kind(**{name: part for name, part in pipe.components.items() if name in accepted})


def drop_kept(torch, keep_encoder=False):
    if LORAS is not None:
        LORAS.clear()
        LORAS.cache.clear()
    encoder = KEPT.get('encoder') if keep_encoder else None
    if KEPT:
        KEPT.clear()
        if encoder is not None:
            KEPT['encoder'] = encoder
        gc.collect()
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                torch.cuda.empty_cache()


def release_encoder(torch):
    """Give back the kept 4-bit text encoder (the full model's run needs the memory); the video model stays."""
    if KEPT.pop('encoder', None) is None:
        return
    gc.collect()
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()


def stereo_at(audio, rate):
    """float32 (channels, samples) at `rate` -> float32 (2, samples) at AUDIO_RATE, by linear interpolation."""
    import numpy as np
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None]
    audio = audio[:2] if audio.shape[0] >= 2 else np.repeat(audio[:1], 2, axis=0)
    if rate != AUDIO_RATE:
        count = int(round(audio.shape[1] * AUDIO_RATE / rate))
        source = np.arange(audio.shape[1]) / rate
        target = np.arange(count) / AUDIO_RATE
        audio = np.stack([np.interp(target, source, channel) for channel in audio]).astype(np.float32)
    return np.clip(audio, -1., 1.)


def write_mp4(frames, path, audio=None):
    """uint8 frames (F, H, W, 3) and optional float32 stereo audio (2, N) at AUDIO_RATE to H.264 / AAC MP4."""
    import av
    import numpy as np
    from .ltx_geometry import FPS
    partial = path.with_name(path.stem + '.partial' + path.suffix)
    partial.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = frames.shape[:3]
    with av.open(str(partial), 'w', format='mp4') as container:
        video = container.add_stream('libx264', rate=FPS)
        video.width, video.height, video.pix_fmt = width, height, 'yuv420p'
        video.options = dict(VIDEO_OPTIONS)
        sound = container.add_stream('aac', rate=AUDIO_RATE, layout='stereo') if audio is not None else None
        for frame in frames:
            for packet in video.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        if sound is not None:
            # As long as the picture: trimmed or padded with silence.
            total, chunk = round(count / FPS * AUDIO_RATE), 1024
            audio = audio[:, :total]
            if audio.shape[1] < total:
                audio = np.concatenate([audio, np.zeros((2, total - audio.shape[1]), np.float32)], axis=1)
            for start in range(0, total, chunk):
                block = np.ascontiguousarray(audio[:, start:start + chunk])
                piece = av.AudioFrame.from_ndarray(block, format='fltp', layout='stereo')
                piece.sample_rate, piece.pts = AUDIO_RATE, start
                for packet in sound.encode(piece):
                    container.mux(packet)
            for packet in sound.encode():
                container.mux(packet)
    os.replace(partial, path)


def generate(request, keep=False):
    import torch
    started = time.perf_counter()
    output = Path(request['output'])
    metrics = {'success': False, 'phase': 'load', 'video_model': 'ltx23', 'model': MODEL_NAME,
               'geometry': {key: request.get(key) for key in ('width', 'height', 'frames')},
               'timings': {}, 'step_seconds': []}
    save(request['metrics'], metrics)
    ram = RamPeak()
    try:
        validate(request)
        plan = sampling_plan(request)
        metrics['sampling_plan'] = plan
        emit('sampling_plan', **plan)
        if not torch.cuda.is_available():
            raise RuntimeError('LTX-2.3 mode needs an NVIDIA GPU with CUDA.')
        device = torch.device('cuda')
        metrics['gpu'] = torch.cuda.get_device_name(device)
        budget = request.get('gpu_budget_bytes')
        if budget:
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., budget / total), torch.cuda.current_device())
            metrics['gpu_budget_bytes'] = budget
        torch.cuda.reset_peak_memory_stats()
        ram.__enter__()

        metrics['phase'] = 'encode'
        save(request['metrics'], metrics)
        kept_encoder = encoder_choice(request, torch, keep) == '4bit'
        if kept_encoder:
            ensure_encoder_cache(request, metrics)  # once, before the video model takes memory
        else:
            # The bf16 text encoder (23 GB) runs in its own process before the video model is read: both do not fit.
            metrics['text_encoder'] = dict(kind='gemma3-12b-bf16', process='separate')
            positive, mask, negative, negative_mask = encode(request, torch, metrics, ram)

        metrics['phase'] = 'load'
        save(request['metrics'], metrics)
        second = None
        # With the text encoder kept there, the second card holds no transformer blocks.
        if request.get('second_gpu') and torch.cuda.device_count() > 1 and not kept_encoder:
            second = torch.device('cuda', 1)
            torch.cuda.reset_peak_memory_stats(second)
        pipe, hit = pipeline(request, torch, device, metrics, ram, second, keep)
        apply_loras(request, pipe, hit, torch, metrics)
        if kept_encoder:
            # The kept 4-bit encoder loads after the video model: reading the video model is the memory peak, and
            # loading the encoder leaves about 7 GB committed beyond its weights (measured), so not both at once.
            metrics['phase'] = 'encode'
            save(request['metrics'], metrics)
            positive, mask, negative, negative_mask = encode_kept(request, torch, metrics, ram)
            if full_schedule(request):
                # The full model and the kept encoder together left about 4 GB of RAM free on a 40 GB machine: the
                # model's blocks were paged and a step took 47.5 s, not 29.5 s. The next video loads it again (15 s).
                release_encoder(torch)
                metrics['text_encoder']['released'] = True
        ram.mark('after_load')
        emit('loaded', seconds=metrics['timings']['load_seconds'], resident_cache_hit=hit,
             total=request['steps'], completed_steps=0)

        metrics['phase'] = 'sample'
        save(request['metrics'], metrics)
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
        steps = request['steps']
        progress = SamplingProgress(steps, len(pipe.transformer.transformer_blocks))
        last = [None]

        def on_step(pipeline, index, timestep, values):
            torch.cuda.synchronize()
            now = time.perf_counter()
            progress.complete(now - last[0])
            metrics['step_seconds'] = list(progress.completed)
            last[0] = now
            if index + 1 == steps:
                metrics['peak_vram_sampling_reserved_bytes'] = torch.cuda.max_memory_reserved()
                emit('sample_finalize', phase='transformer_release')
                metrics['phase'] = 'decode'
                emit('decode_phase', phase='Decoding the video and its sound')
            save(request['metrics'], metrics)
            return values

        extra = {}
        if keyframes(request) or request.get('context'):
            extra['conditions'], placed = keyframe_conditions(request, pipe)
            metrics['keyframes'] = dict(first=bool(request.get('image')), frames=placed)
            if request.get('context'):
                metrics['continued'] = dict(source=request['context'], context_frames=request['context_frames'])
        elif request.get('image'):
            extra['image'] = first_frame(request['image'], request['width'], request['height'])
            metrics['first_frame'] = dict(source_size=list(extra['image'].info.get('source_size', ())), fit='cover')
        if full_schedule(request):
            # The full model: its own schedule for any step count, and a guidance pass against the negative prompt.
            extra.update(FULL_GUIDANCE, negative_prompt_embeds=negative.to(device),
                         negative_prompt_attention_mask=negative_mask.to(device))
            metrics['schedule'] = dict(kind='full', **FULL_GUIDANCE)
        else:
            # The distilled model is trained for its 8 sigmas without any guidance pass.
            extra.update(DISTILLED_GUIDANCE, sigmas=DISTILLED_SIGMA_VALUES)
        generator = torch.Generator('cpu').manual_seed(int(request['seed']) % (1 << 63))
        progress.start()
        sampling_started = last[0] = time.perf_counter()
        with torch.inference_mode(), progress.layers(pipe.transformer.transformer_blocks):
            video, audio = pipe(
                prompt_embeds=positive.to(device), prompt_attention_mask=mask.to(device),
                width=request['width'], height=request['height'], num_frames=request['frames'],
                frame_rate=24.0, num_inference_steps=steps,
                generator=generator, output_type='np', return_dict=False, callback_on_step_end=on_step, **extra)
        torch.cuda.synchronize()
        ram.mark('after_decode')
        metrics['timings']['sampling_seconds'] = sum(progress.completed)
        metrics['timings']['decode_seconds'] = (time.perf_counter() - sampling_started
                                                - metrics['timings']['sampling_seconds'])
        metrics['peak_vram_allocated_bytes'] = torch.cuda.max_memory_allocated()
        metrics['peak_vram_reserved_bytes'] = torch.cuda.max_memory_reserved()
        if second is not None and 'second_gpu' in metrics:
            metrics['second_gpu']['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(second)
        rate = int(pipe.vocoder.config.output_sampling_rate)
        frames = video[0]
        sound = None if request.get('audio') == 'none' else audio[0].float().cpu().numpy()
        del pipe, video, audio
        gc.collect()
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                torch.cuda.empty_cache()

        import numpy as np
        emit('decode_phase', phase='Saving MP4 and sound' if sound is not None else 'Saving MP4')
        saved = time.perf_counter()
        pixels = (np.clip(frames, 0., 1.) * 255. + .5).astype(np.uint8)
        del frames
        context = int(request.get('context_frames') or 0) if request.get('context') else 0
        if context:
            # The previous video's frames this part started from, and the sound under them, are not saved again.
            pixels = pixels[context:]
            if sound is not None:
                sound = sound[..., round(context * rate / 24):]
        write_mp4(pixels, output, None if sound is None else stereo_at(sound, rate))
        metrics['timings']['save_seconds'] = time.perf_counter() - saved
        metrics.update(success=True, phase='complete', output=str(output), audio=request.get('audio', 'generated'),
                       audio_source_rate=rate, seconds=len(pixels) / 24)
    except BaseException as error:
        drop_kept(torch)  # a failed or cancelled run leaves nothing half-used behind
        metrics['error'] = repr(error)
        from .adaptive import classify_failure
        try:
            metrics['failure'] = classify_failure(error)
        except Exception:
            metrics['failure'] = {'kind': 'unknown'}
        if isinstance(error, torch.cuda.OutOfMemoryError):
            metrics['failure'].update(kind='gpu_oom', outcome='resource_failure', retryable=True,
                                      message='The GPU ran out of memory. Try a smaller size or a shorter video.')
        elif isinstance(error, MemoryError):
            metrics['failure'].update(kind='ram', outcome='resource_failure', retryable=True,
                                      message='The computer ran out of memory. Close other programs or try a '
                                              'smaller size or a shorter video.')
        elif isinstance(error, KeyboardInterrupt):
            metrics['failure'].update(kind='cancelled', message='Generation was cancelled.')
        elif isinstance(error, LtxUnsupported):
            metrics['failure'].update(kind='unsupported', message=str(error))
        else:
            metrics['failure'].setdefault('message', 'LTX-2.3 generation failed: %s. Details are in the engine log.'
                                          % type(error).__name__)
        save(request['metrics'], metrics)
        partial = output.with_name(output.stem + '.partial' + output.suffix)
        try:
            partial.unlink()
        except OSError:
            pass
        raise
    finally:
        ram.__exit__()
        metrics['peak_ram_bytes'] = ram.peak
        metrics['peak_private_bytes'] = ram.peak_private
        metrics['ram_by_phase'] = ram.marks
        metrics['work_seconds'] = time.perf_counter() - started
        save(request['metrics'], metrics)


def preload(request):
    """A kept worker loads what the next video needs before it is asked for (the Create panel's warm-up,
    ltx_resident.Kept.preload): the ready-made text encoder and the video model. Generates nothing."""
    import torch
    started = time.perf_counter()
    metrics = {'timings': {}}
    emit('preload_start')
    try:
        device = torch.device('cuda')
        kept_encoder = encoder_choice(request, torch, True) == '4bit'
        if kept_encoder:
            ensure_encoder_cache(request, metrics)
        second = None
        if request.get('second_gpu') and torch.cuda.device_count() > 1 and not kept_encoder:
            second = torch.device('cuda', 1)
        pipeline(request, torch, device, metrics, None, second, True, count=False)
        if kept_encoder:
            load_kept_encoder(request, torch, metrics)
    except BaseException:
        drop_kept(torch)
        raise
    emit('preload_complete', seconds=time.perf_counter() - started, **metrics['timings'])


def serve():
    """--serve: run requests from stdin (one JSON line each: request, log) and keep the video model between them.

    Each video's output goes to its own log (file descriptors 1 and 2 point there while it runs, so the text-encoding
    child and native code write there too); the answer, one JSON line, goes back on the original stdout. Each video
    holds the installation lock while it runs, as a one-shot worker does; between videos the worker holds none. A
    failed video ends the worker, so nothing half-used is ever kept. ltx_resident (in ComfyUI) owns this process."""
    from .locking import runtime_lock
    from .processes import worker_signals
    answers = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
    with worker_signals():
        for line in sys.stdin:
            command = json.loads(line)
            if command.get('stop'):
                break
            request = json.loads(Path(command['request']).read_text(encoding='utf-8'))
            sys.stdout.flush()
            sys.stderr.flush()
            saved = os.dup(1), os.dup(2)
            ok = False
            with open(command['log'], 'ab', buffering=0) as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                try:
                    with runtime_lock():
                        if command.get('preload'):
                            preload(request)
                        else:
                            generate(request, keep=True)
                    ok = True
                except BaseException:  # noqa: BLE001 -- the run's own report holds the failure
                    import traceback
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os.dup2(saved[0], 1)
                    os.dup2(saved[1], 2)
                    for item in saved:
                        os.close(item)
            answers.write(json.dumps(dict(request=command['request'], ok=ok, kept=bool(KEPT))) + chr(10))
            if not ok:
                break


def main():
    from .locking import runtime_lock
    from .processes import worker_signals
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request')
    parser.add_argument('--serve', action='store_true', help='Keep the video model between requests from stdin')
    parser.add_argument('--encode-to', help=argparse.SUPPRESS)  # internal: the text-encoding child
    parser.add_argument('--build-encoder-cache', action='store_true', help=argparse.SUPPRESS)  # internal: once
    args = parser.parse_args()
    if args.serve:
        serve()
        return
    if not args.request:
        parser.error('--request or --serve is needed')
    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    if args.encode_to:
        with worker_signals():
            encode_here(request, args.encode_to)
        return
    if args.build_encoder_cache:
        with worker_signals():
            build_encoder_cache(request)
        return
    with worker_signals(), runtime_lock():
        generate(request)


if __name__ == '__main__':
    main()
