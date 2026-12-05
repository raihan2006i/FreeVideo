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


class LtxUnsupported(ValueError):
    """A request LTX-2.3 mode cannot make; the message is shown to the user as is."""


def sampling_plan(request):
    """A single-pass receipt; comfy_bridge labels it 'Single-pass · N steps'."""
    shape = {key: request[key] for key in ('width', 'height', 'frames')}
    return dict(version=1, video_model='ltx23', mode='ltx23', requested=False, enabled=False,
                base_steps=request['steps'], refine_steps=0, total_steps=request['steps'],
                first=shape, second=None, reason='LTX-2.3 Distilled makes video and sound in one 8-step pass.')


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
    if request['steps'] != DISTILLED_STEPS:
        raise LtxUnsupported('LTX-2.3 Distilled runs %d steps.' % DISTILLED_STEPS)
    if request.get('audio', 'generated') not in ('generated', 'none'):
        raise LtxUnsupported('Audio must be "generated" or "none" in LTX-2.3 mode.')
    for flag in ('continuation', 'two_pass', 'lora', 'original_audio', 'voice_reference', 'reference_video'):
        if request.get(flag):
            raise LtxUnsupported('LTX-2.3 mode does not support %s.' % flag.replace('_', ' '))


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
    return saved['positive'], saved['mask']


def encode_here(request, out):
    """The encode child: Gemma 3 12B -> prompt embeddings file. Holds no lock: the parent does."""
    import torch
    from diffusers import LTX2Pipeline
    from diffusers.hooks import apply_group_offloading
    device = torch.device('cuda')
    timings = {}
    emit('model_load_phase', phase='Loading text encoder', stage='text_encoder')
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
        positive, mask, _, _ = text.encode_prompt(request['prompt'], do_classifier_free_guidance=False, device=device)
    timings['encode_seconds'] = time.perf_counter() - started
    torch.save(dict(positive=positive.cpu(), mask=mask.cpu(), timings=timings), out)
    emit('encoder_complete')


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
    tokens = (request['width'] // 32) * (request['height'] // 32) * ((request['frames'] - 1) // 8 + 1)
    return int(2 ** 30 + tokens * 384 * 1024)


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
    kind = LTX2ImageToVideoPipeline if request.get('image') else LTX2Pipeline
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


def generate(request):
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
        positive, mask = encode(request, torch, metrics, ram)

        metrics['phase'] = 'load'
        save(request['metrics'], metrics)
        second = None
        if request.get('second_gpu') and torch.cuda.device_count() > 1:
            second = torch.device('cuda', 1)
            torch.cuda.reset_peak_memory_stats(second)
        pipe = load(request, torch, device, metrics, ram, second)
        ram.mark('after_load')
        emit('loaded', seconds=metrics['timings']['load_seconds'], resident_cache_hit=False,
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
        if request.get('image'):
            extra['image'] = first_frame(request['image'], request['width'], request['height'])
            metrics['first_frame'] = dict(source_size=list(extra['image'].info.get('source_size', ())), fit='cover')
        generator = torch.Generator('cpu').manual_seed(int(request['seed']) % (1 << 63))
        progress.start()
        sampling_started = last[0] = time.perf_counter()
        with torch.inference_mode(), progress.layers(pipe.transformer.transformer_blocks):
            video, audio = pipe(
                prompt_embeds=positive.to(device), prompt_attention_mask=mask.to(device),
                width=request['width'], height=request['height'], num_frames=request['frames'],
                frame_rate=24.0, num_inference_steps=steps, sigmas=DISTILLED_SIGMA_VALUES,
                # The distilled model is trained to run without any guidance pass.
                guidance_scale=1.0, audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0,
                modality_scale=1.0, audio_modality_scale=1.0,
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
        torch.cuda.empty_cache()

        import numpy as np
        emit('decode_phase', phase='Saving MP4 and sound' if sound is not None else 'Saving MP4')
        saved = time.perf_counter()
        pixels = (np.clip(frames, 0., 1.) * 255. + .5).astype(np.uint8)
        del frames
        write_mp4(pixels, output, None if sound is None else stereo_at(sound, rate))
        metrics['timings']['save_seconds'] = time.perf_counter() - saved
        metrics.update(success=True, phase='complete', output=str(output), audio=request.get('audio', 'generated'),
                       audio_source_rate=rate, seconds=request['frames'] / 24)
    except BaseException as error:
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


def main():
    from .locking import runtime_lock
    from .processes import worker_signals
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--encode-to', help=argparse.SUPPRESS)  # internal: the text-encoding child
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    if args.encode_to:
        with worker_signals():
            encode_here(request, args.encode_to)
        return
    with worker_signals(), runtime_lock():
        generate(request)


if __name__ == '__main__':
    main()
