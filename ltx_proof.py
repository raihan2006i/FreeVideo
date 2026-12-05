"""LTX proof: one LTX-2.3 Distilled clip with sound, with timings and peak memory, on a 12 GB GPU and 40 GB of RAM.

Standalone: imports nothing from FreeVideo and touches no FreeVideo files. Runs in the Wan Python (.venv), whose
diffusers 0.43 has the LTX-2 pipelines.

    .venv\\Scripts\\python ltx_proof.py --model LTX-2.3-Distilled-Diffusers --out ltx-proof [--image first.png]
    .venv\\Scripts\\python ltx_proof.py --model LTX-2.3-Distilled-Diffusers --download     (about 88 GB)

The weights are under the LTX-2 Community License Agreement (Lightricks, 5 January 2026), not Apache-2.0: free
below USD 10M annual revenue, with use restrictions (Attachment A), including disclosing that output is machine
generated. Read it before publishing anything made with it.

How it fits:
- The Gemma 3 12B text encoder (45 GB in fp32 on disk, 23 GB in bf16) runs first in a child process, which exits
  before the video model loads, so the two never share RAM.
- The 22B transformer (35 GB in bf16) is read one shard at a time straight into fp8 storage (about 18 GB), computing
  in bf16, and streamed to the GPU one block at a time.
- The distilled model needs 8 steps and no guidance, so each step is one transformer pass.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Pick the RTX 3060 12 GB by PCI order before torch initialises CUDA.
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import psutil
import torch

REPO = 'diffusers/LTX-2.3-Distilled-Diffusers'
FPS = 24
PROMPT = ('A red fox trots through fresh snow in a quiet pine forest at golden hour, breath visible in the cold air, '
          'soft backlight, the camera tracks slowly beside it. Snow crunches under its paws, a light wind moves '
          'through the pines, and a distant crow calls once.')


class RamPeak:
    """Sample this process's resident and committed memory; on Windows RSS is the working set."""
    def __init__(self, interval=.25):
        self.process, self.interval = psutil.Process(), interval
        self.peak = self.peak_private = 0
        self.marks = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss)
        self.peak_private = max(self.peak_private, getattr(info, 'private', 0))
        return info

    def run(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.interval)

    def mark(self, name):
        info = self.sample()
        self.marks[name] = dict(rss_gib=gib(info.rss), private_gib=gib(getattr(info, 'private', 0)),
                                peak_rss_gib=gib(self.peak), peak_private_gib=gib(self.peak_private))
        print('[ram] %s: %s' % (name, self.marks[name]), flush=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def gib(value):
    return round(value / 2**30, 2)


def frame_count(seconds):
    """LTX makes 8n+1 frames."""
    return max(1, round(seconds * FPS / 8)) * 8 + 1


def encode_child(args):
    """Text encoder only: prompt -> embeddings file, then exit so its RAM is returned."""
    from diffusers import LTX2Pipeline
    from diffusers.hooks import apply_group_offloading
    device = torch.device('cuda')
    with RamPeak() as ram:
        started = time.perf_counter()
        text = LTX2Pipeline.from_pretrained(args.model, transformer=None, connectors=None, vae=None, audio_vae=None,
                                            vocoder=None, torch_dtype=torch.bfloat16)
        ram.mark('text_encoder_read')
        # 23 GB in bf16: stream it to the GPU layer by layer.
        apply_group_offloading(text.text_encoder, onload_device=device, offload_device=torch.device('cpu'),
                               offload_type='leaf_level')
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        with torch.inference_mode():
            positive, mask, _, _ = text.encode_prompt(args.prompt, do_classifier_free_guidance=False, device=device)
        encode_seconds = time.perf_counter() - started
        torch.save(dict(positive=positive.cpu(), mask=mask.cpu(),
                        timings=dict(text_encoder_load_seconds=load_seconds, encode_seconds=encode_seconds)),
                   args.encode_to)
        ram.mark('encoded')
    print('[encode] peak RSS %.2f GiB, committed %.2f GiB' % (gib(ram.peak), gib(ram.peak_private)), flush=True)


def load_transformer_fp8(folder):
    """LTX2VideoTransformer3DModel with fp8 storage, read tensor by tensor so the bf16 copy never sits in RAM whole."""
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
        raise SystemExit('No transformer weights in %s' % folder)
    for shard in shards:
        # Read the 5 GB shard whole rather than through safe_open: Windows charges a memory-mapped file to committed
        # memory and the mapped shards added up, measured 66 GB committed for the 18 GB model against 34 GB this way.
        tensors = load_safetensors(shard.read_bytes())
        for name in list(tensors):
            value = tensors.pop(name)
            if name not in wanted:
                print('[load] skipping unexpected weight %s' % name, flush=True)
                continue
            target = wanted[name].dtype
            set_module_tensor_to_device(model, name, 'cpu', value=value.to(target if target.is_floating_point
                                                                                else value.dtype))
            loaded.add(name)
            del value
        del tensors
        gc.collect()
    missing = sorted(set(dict(model.named_parameters())) - loaded)
    if missing:
        raise SystemExit('Transformer weights missing from the checkpoint: %s' % ', '.join(missing[:10]))
    return model.eval()


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=Path('LTX-2.3-Distilled-Diffusers'))
    parser.add_argument('--out', type=Path, default=Path('ltx-proof'))
    parser.add_argument('--download', action='store_true', help='download %s (about 88 GB) into --model' % REPO)
    parser.add_argument('--prompt', default=PROMPT)
    parser.add_argument('--image', type=Path, help='first frame (image to video)')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=544)
    parser.add_argument('--seconds', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--encode-to', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, local_dir=str(args.model))
        print('Downloaded %s to %s' % (REPO, args.model))
        return
    if not (args.model / 'model_index.json').is_file():
        raise SystemExit('No LTX model at %s. Run with --download first (about 88 GB).' % args.model)
    if args.encode_to:
        encode_child(args)
        return
    if args.width % 32 or args.height % 32:
        raise SystemExit('Width and height must be multiples of 32.')
    if not torch.cuda.is_available():
        raise SystemExit('Needs an NVIDIA GPU with CUDA.')

    from diffusers import LTX2ImageToVideoPipeline, LTX2Pipeline
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    from diffusers.utils import encode_video

    args.out.mkdir(parents=True, exist_ok=True)
    frames = frame_count(args.seconds)
    report = dict(model=REPO, width=args.width, height=args.height, frames=frames, seconds=frames / FPS,
                  steps=len(DISTILLED_SIGMA_VALUES), image=str(args.image) if args.image else None,
                  prompt=args.prompt, timings={}, step_seconds=[], gpu=torch.cuda.get_device_name(0))
    report_path = args.out / 'report.json'
    started = time.perf_counter()
    device = torch.device('cuda')

    # 1. Text encoder in its own process.
    embeds = args.out / 'conditioning.pt'
    t = time.perf_counter()
    code = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--model', str(args.model),
                           '--prompt', args.prompt, '--encode-to', str(embeds)]).returncode
    if code:
        raise SystemExit('Text encoding stopped (exit code %d).' % code)
    saved = torch.load(embeds, map_location='cpu', weights_only=True)
    embeds.unlink()
    report['timings']['encode_process_seconds'] = time.perf_counter() - t
    report['timings'].update(saved['timings'])

    with RamPeak() as ram:
        # 2. Video model: fp8 transformer, the rest in bf16.
        t = time.perf_counter()
        transformer = load_transformer_fp8(args.model / 'transformer')
        ram.mark('transformer_read')
        kind = LTX2ImageToVideoPipeline if args.image else LTX2Pipeline
        pipe = kind.from_pretrained(args.model, transformer=transformer, text_encoder=None, tokenizer=None,
                                    torch_dtype=torch.bfloat16)
        ram.mark('pipeline_read')
        pipe.transformer.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                              offload_type='block_level', num_blocks_per_group=1,
                                              use_stream=True)
        pipe.connectors.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                             offload_type='leaf_level')
        for part in (pipe.vae, pipe.audio_vae, pipe.vocoder):
            part.to(device)
        pipe.vae.enable_tiling()
        report['timings']['load_seconds'] = time.perf_counter() - t
        print('[load] %.0f s' % report['timings']['load_seconds'], flush=True)

        # 3. Sample and decode.
        last = [time.perf_counter()]

        def on_step(pipeline, index, timestep, values):
            torch.cuda.synchronize()
            now = time.perf_counter()
            report['step_seconds'].append(round(now - last[0], 2))
            print('[step] %d/%d %.1f s' % (index + 1, len(DISTILLED_SIGMA_VALUES), now - last[0]), flush=True)
            last[0] = now
            return values

        extra = {}
        if args.image:
            from PIL import Image, ImageOps
            with Image.open(args.image) as opened:
                picture = ImageOps.exif_transpose(opened).convert('RGB')
            extra['image'] = ImageOps.fit(picture, (args.width, args.height), method=Image.LANCZOS)
        torch.cuda.reset_peak_memory_stats()
        t = last[0] = time.perf_counter()
        with torch.inference_mode():
            video, audio = pipe(
                prompt_embeds=saved['positive'].to(device), prompt_attention_mask=saved['mask'].to(device),
                width=args.width, height=args.height, num_frames=frames, frame_rate=float(FPS),
                num_inference_steps=len(DISTILLED_SIGMA_VALUES), sigmas=DISTILLED_SIGMA_VALUES,
                # The distilled model is trained to run without any guidance pass.
                guidance_scale=1.0, audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0,
                modality_scale=1.0, audio_modality_scale=1.0,
                generator=torch.Generator('cpu').manual_seed(args.seed), output_type='np', return_dict=False,
                callback_on_step_end=on_step, **extra)
        torch.cuda.synchronize()
        sampling = sum(report['step_seconds'])
        report['timings']['sampling_seconds'] = sampling
        report['timings']['decode_seconds'] = time.perf_counter() - t - sampling
        report['peak_vram_allocated_gib'] = gib(torch.cuda.max_memory_allocated())
        report['peak_vram_reserved_gib'] = gib(torch.cuda.max_memory_reserved())
        ram.mark('decoded')

        # 4. MP4 with the generated sound.
        output = args.out / ('ltx23-%dx%d-%df%s.mp4' % (args.width, args.height, frames, '-i2v' if args.image else ''))
        encode_video(video[0], fps=FPS, audio=audio[0].float().cpu(),
                     audio_sample_rate=pipe.vocoder.config.output_sampling_rate, output_path=str(output))
        report['output'] = str(output)
    report['peak_ram_gib'] = gib(ram.peak)
    report['peak_committed_gib'] = gib(ram.peak_private)
    report['ram_by_phase'] = ram.marks
    report['timings']['total_seconds'] = time.perf_counter() - started
    write_report(report_path, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
