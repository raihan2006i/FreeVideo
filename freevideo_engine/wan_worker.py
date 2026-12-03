"""Isolated Wan 2.2 TI2V-5B sampling and decode worker for one request.

The Wan counterpart of worker.py: it reads one request JSON, prints the same
JSON-line progress events (worker_start, model_load_phase, sampling_plan,
loaded, sampling_start/progress/step, sample_finalize, decode_phase), keeps a
metrics file in the same shape (success, phase, geometry, step_seconds,
sampling_plan, failure) and writes one MP4. It never imports or reads MiniMax
H3 / VDN code or weights.

Request keys:
  model     Wan2.2-TI2V-5B-Diffusers folder
  prompt    text; negative_prompt optional (Wan's default when absent)
  width, height, frames   already on Wan's grid (see wan_geometry)
  steps, guidance, seed
  image     optional first-frame picture (image-to-video)
  output    the .mp4 to write; metrics: the metrics JSON path
  audio     'silent' (default: a silent AAC track) or 'none'
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time

if __name__ == '__main__' and '--encode-to' not in sys.argv:
    print(json.dumps({'event': 'worker_start', 'pid': os.getpid(), 'epoch': time.time(),
                      'video_model': 'wan22'}), flush=True)

from .monitoring import save
from .sampling_progress import SamplingProgress, emit_event

MODEL_NAME = 'wan22-ti2v-5b'
BF16_TRANSFORMER = 'transformer-bf16'
# Wan's published default negative prompt.
DEFAULT_NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，'
                    'JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，'
                    '手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走')
AUDIO_RATE = 32000        # FreeVideo's editor and exports use 32 kHz stereo AAC
VIDEO_OPTIONS = {'crf': '18', 'preset': 'fast'}
REQUIRED = ('model', 'prompt', 'width', 'height', 'frames', 'steps', 'guidance', 'seed', 'output', 'metrics')


class WanUnsupported(ValueError):
    """A request Wan 2.2 cannot make; the message is shown to the user as is."""


def emit(event, **fields):
    emit_event(dict(event=event, **fields))


def sampling_plan(request):
    """A single-pass receipt; comfy_bridge labels it 'Single-pass · N steps'."""
    shape = {key: request[key] for key in ('width', 'height', 'frames')}
    return dict(version=1, video_model='wan22', mode='wan22', requested=False, enabled=False,
                base_steps=request['steps'], refine_steps=0, total_steps=request['steps'],
                first=shape, second=None, reason='Wan 2.2 makes video in one pass.')


def validate(request):
    from .wan_geometry import MAX_FRAMES, MAX_PIXELS, FRAME_STEP, SIDE_STEP
    missing = [key for key in REQUIRED if key not in request]
    if missing:
        raise WanUnsupported('Wan request is missing: ' + ', '.join(missing))
    w, h, f = request['width'], request['height'], request['frames']
    if w % SIDE_STEP or h % SIDE_STEP or w * h > MAX_PIXELS:
        raise WanUnsupported('Wan 2.2 needs width and height in multiples of 32, up to 1280 x 704.')
    if (f - 1) % FRAME_STEP or not 1 < f <= MAX_FRAMES:
        raise WanUnsupported('Wan 2.2 needs 4n+1 frames, at most %d (5 s).' % MAX_FRAMES)
    if request.get('audio', 'silent') not in ('silent', 'none'):
        raise WanUnsupported('Wan 2.2 does not make sound; audio must be "silent" or "none".')
    for flag in ('continuation', 'two_pass', 'lora', 'original_audio', 'voice_reference', 'reference_video'):
        if request.get(flag):
            raise WanUnsupported('Wan 2.2 mode does not support %s.' % flag.replace('_', ' '))


class RamPeak:
    """Peak resident memory of this process, sampled every quarter second."""
    def __init__(self):
        import psutil
        self.process, self.peak, self.peak_private = psutil.Process(), 0, 0
        self.marks = {}   # phase -> (resident bytes now, peak so far)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name='wan-ram-peak', daemon=True)

    def mark(self, name):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss)
        self.peak_private = max(self.peak_private, getattr(info, 'private', 0))
        # rss counts mapped model files the OS can drop; private is memory actually committed.
        self.marks[name] = dict(rss_bytes=info.rss, peak_bytes=self.peak,
                                private_bytes=getattr(info, 'private', None), peak_private_bytes=self.peak_private)

    def run(self):
        while not self.stopped.is_set():
            info = self.process.memory_info()
            self.peak = max(self.peak, info.rss)
            self.peak_private = max(self.peak_private, getattr(info, 'private', 0))
            self.stopped.wait(.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.)


class BlockProgress:
    """Layer progress across Wan's two transformer passes per step (with and without
    the prompt when guidance > 1), reported as one run of blocks per step."""
    def __init__(self, progress, blocks, passes):
        self.progress, self.blocks, self.passes, self.pass_index = progress, blocks, passes, -1

    def entered(self, index):
        if index == 1:
            self.pass_index = min(self.pass_index + 1, self.passes - 1)
        self.progress.layer(self.pass_index * self.blocks + index)

    def step_done(self):
        self.pass_index = -1


def encode(request, torch, device, metrics, ram=None):
    """Load only the text encoder, encode, and free it before the video model loads:
    keeping both in RAM peaked near 35 GB on a 40 GB machine."""
    # In its own short-lived process: deleting the 11 GB encoder inside this one
    # left ~12 GB resident, which pushed the peak near 35 GB on a 40 GB machine.
    import subprocess
    import sys
    out = Path(request['metrics']).with_suffix('.conditioning.pt')
    staged = Path(request['metrics']).with_suffix('.encode-request.json')
    staged.write_text(json.dumps(request), encoding='utf-8')
    started = time.perf_counter()
    try:
        # stdout is inherited, so the child's JSON-line events reach the same reader.
        code = subprocess.run([sys.executable, '-m', 'freevideo_engine.wan_worker', '--request', str(staged),
                               '--encode-to', str(out)], stdout=sys.stdout, stderr=sys.stderr).returncode
        if code != 0:
            raise RuntimeError('Wan text encoding stopped (exit code %d).' % code)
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
    return saved['positive'], saved.get('negative')


def encode_here(request, out):
    """The encode child: text encoder -> embeddings file. Holds no lock: the parent does."""
    import torch
    from diffusers import WanPipeline
    from diffusers.hooks import apply_group_offloading
    device = torch.device('cuda')
    timings = {}
    emit('model_load_phase', phase='Loading text encoder', stage='text_encoder')
    started = time.perf_counter()
    text = WanPipeline.from_pretrained(request['model'], transformer=None, vae=None, torch_dtype=torch.bfloat16)
    # 11 GB in bf16: stream it to the GPU layer by layer.
    apply_group_offloading(text.text_encoder, onload_device=device, offload_device=torch.device('cpu'),
                           offload_type='leaf_level')
    timings['text_encoder_load_seconds'] = time.perf_counter() - started
    emit('encoder_compute_start')
    started = time.perf_counter()
    with torch.inference_mode():
        positive, negative = text.encode_prompt(
            request['prompt'], request.get('negative_prompt') or DEFAULT_NEGATIVE,
            do_classifier_free_guidance=request['guidance'] > 1, device=device)
    timings['encode_seconds'] = time.perf_counter() - started
    value = dict(positive=positive.cpu(), timings=timings)
    if negative is not None:
        value['negative'] = negative.cpu()
    torch.save(value, out)
    emit('encoder_complete')


def load(request, torch, device, metrics, ram=None):
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
    emit('model_load_phase', phase='Loading video model', stage='engine')
    started = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(request['model'], subfolder='vae', torch_dtype=torch.float32)
    kind = WanImageToVideoPipeline if request.get('image') else WanPipeline
    extra = {}
    if (Path(request['model']) / BF16_TRANSFORMER).is_dir():
        # The published transformer is fp32 (20 GB). Reading it and casting held
        # ~51 GB committed at peak; a one-time bf16 copy (wan_provision) avoids that.
        from diffusers import WanTransformer3DModel
        extra['transformer'] = WanTransformer3DModel.from_pretrained(
            request['model'], subfolder=BF16_TRANSFORMER, torch_dtype=torch.bfloat16)
    pipe = kind.from_pretrained(request['model'], vae=vae, text_encoder=None, tokenizer=None,
                                torch_dtype=torch.bfloat16, **extra)
    if ram is not None:
        ram.mark('video_model_read')
    # Measured on an RTX 3060 12 GB at 1280x704x121: whole-model offload spills
    # past 12 GB (~12 min/step); streaming 4 transformer blocks at a time keeps
    # sampling near 6 GB (~60-70 s/step).
    pipe.transformer.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                          offload_type='block_level', num_blocks_per_group=4, use_stream=True,
                                          low_cpu_mem_usage=os.environ.get('FREEVIDEO_WAN_LOW_RAM') == '1')
    # The VAE is small (2.8 GB fp32); kept whole on the GPU and decoded in tiles.
    pipe.vae.to(device)
    pipe.vae.enable_tiling()
    metrics['timings']['load_seconds'] = time.perf_counter() - started
    return pipe


def first_frame(path, width, height):
    """The first-frame picture at the video's size: scaled to cover it and cropped at the centre, never stretched."""
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as opened:
            picture = ImageOps.exif_transpose(opened).convert('RGB')
    except (OSError, ValueError) as error:
        raise WanUnsupported('The first-frame picture could not be read. Use a PNG, JPEG or WebP image.') from error
    source = picture.size
    fitted = ImageOps.fit(picture, (int(width), int(height)), method=Image.LANCZOS, centering=(.5, .5))
    fitted.info['source_size'] = source
    return fitted


def write_mp4(frames, path, audio):
    """uint8 frames (F, H, W, 3) to H.264 MP4 with an optional silent stereo track."""
    import av
    import numpy as np
    from .wan_geometry import FPS
    partial = path.with_name(path.stem + '.partial' + path.suffix)
    partial.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = frames.shape[:3]
    with av.open(str(partial), 'w', format='mp4') as container:
        video = container.add_stream('libx264', rate=FPS)
        video.width, video.height, video.pix_fmt = width, height, 'yuv420p'
        video.options = dict(VIDEO_OPTIONS)
        sound = container.add_stream('aac', rate=AUDIO_RATE, layout='stereo') if audio == 'silent' else None
        for frame in frames:
            for packet in video.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        if sound is not None:
            total, chunk = round(count / FPS * AUDIO_RATE), 1024
            silence = np.zeros((2, chunk), dtype=np.float32)
            for start in range(0, total, chunk):
                block = silence[:, :min(chunk, total - start)]
                piece = av.AudioFrame.from_ndarray(np.ascontiguousarray(block), format='fltp', layout='stereo')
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
    plan = None
    metrics = {'success': False, 'phase': 'load', 'video_model': 'wan22', 'model': MODEL_NAME,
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
            raise RuntimeError('Wan 2.2 mode needs an NVIDIA GPU with CUDA.')
        device = torch.device('cuda')
        metrics['gpu'] = torch.cuda.get_device_name(device)
        budget = request.get('gpu_budget_bytes')
        if budget:
            # FreeVideo's per-request GPU budget, as worker.py honours it.
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., budget / total), torch.cuda.current_device())
            metrics['gpu_budget_bytes'] = budget
        torch.cuda.reset_peak_memory_stats()
        ram.__enter__()

        metrics['phase'] = 'encode'
        save(request['metrics'], metrics)
        positive, negative = encode(request, torch, device, metrics, ram)

        metrics['phase'] = 'load'
        save(request['metrics'], metrics)
        pipe = load(request, torch, device, metrics, ram)
        ram.mark('after_load')
        # total/completed_steps: progress_message otherwise assumes H3's 8 steps.
        emit('loaded', seconds=metrics['timings']['load_seconds'], resident_cache_hit=False,
             total=request['steps'], completed_steps=0)

        metrics['phase'] = 'sample'
        save(request['metrics'], metrics)
        steps, blocks = request['steps'], len(pipe.transformer.blocks)
        guided = request['guidance'] > 1 and negative is not None
        progress = SamplingProgress(steps, blocks * (2 if guided else 1))
        layers = BlockProgress(progress, blocks, 2 if guided else 1)
        handles = [block.register_forward_pre_hook(lambda module, inputs, index=index: layers.entered(index))
                   for index, block in enumerate(pipe.transformer.blocks, 1)]
        last = [None]

        def on_step(pipeline, index, timestep, values):
            torch.cuda.synchronize()
            now = time.perf_counter()
            progress.complete(now - last[0])
            layers.step_done()
            metrics['step_seconds'] = list(progress.completed)
            last[0] = now
            if index + 1 == steps:
                emit('sample_finalize', phase='transformer_release')
                metrics['phase'] = 'decode'
                emit('decode_phase', phase='Decoding the video')
            save(request['metrics'], metrics)
            return values

        extra = {}
        if request.get('image'):
            extra['image'] = first_frame(request['image'], request['width'], request['height'])
            metrics['first_frame'] = dict(source_size=list(extra['image'].info.get('source_size', ())), fit='cover')
        generator = torch.Generator('cpu').manual_seed(int(request['seed']) % (1 << 63))
        progress.start()
        sampling_started = last[0] = time.perf_counter()
        try:
            frames = pipe(prompt_embeds=positive.to(device), negative_prompt_embeds=None if negative is None else negative.to(device),
                          width=request['width'], height=request['height'], num_frames=request['frames'],
                          num_inference_steps=steps, guidance_scale=request['guidance'], generator=generator,
                          output_type='np', callback_on_step_end=on_step, **extra).frames[0]
        finally:
            for handle in handles:
                handle.remove()
        torch.cuda.synchronize()
        ram.mark('after_decode')
        metrics['timings']['sampling_seconds'] = sum(progress.completed)
        metrics['timings']['decode_seconds'] = time.perf_counter() - sampling_started - metrics['timings']['sampling_seconds']
        metrics['peak_vram_allocated_bytes'] = torch.cuda.max_memory_allocated()
        metrics['peak_vram_reserved_bytes'] = torch.cuda.max_memory_reserved()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

        import numpy as np
        emit('decode_phase', phase='Saving MP4 and audio' if request.get('audio', 'silent') == 'silent' else 'Saving MP4')
        saved = time.perf_counter()
        pixels = (np.clip(frames, 0., 1.) * 255. + .5).astype(np.uint8)
        del frames
        write_mp4(pixels, output, request.get('audio', 'silent'))
        metrics['timings']['save_seconds'] = time.perf_counter() - saved
        metrics.update(success=True, phase='complete', output=str(output),
                       audio=request.get('audio', 'silent'), seconds=request['frames'] / 24)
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
        elif isinstance(error, KeyboardInterrupt):
            metrics['failure'].update(kind='cancelled', message='Generation was cancelled.')
        elif isinstance(error, WanUnsupported):
            metrics['failure'].update(kind='unsupported', message=str(error))
        else:
            metrics['failure'].setdefault('message', 'Wan 2.2 generation failed: %s. Details are in the engine log.'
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
