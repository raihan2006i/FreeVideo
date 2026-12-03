"""Phase 1 proof: one Wan 2.2 TI2V-5B text-to-video clip, with timings and peak memory.

Standalone: imports nothing from FreeVideo and touches no FreeVideo files.

    .venv\\Scripts\\python wan22_proof.py --out wan22-proof
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

# Pick the RTX 3060 12 GB by PCI order before torch initialises CUDA.
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import psutil
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

# Wan's published default negative prompt.
NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，'
            'JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，'
            '手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走')
PROMPT = ('A red fox trots through fresh snow in a quiet pine forest at golden hour, '
          'breath visible in the cold air, soft backlight, the camera tracks slowly beside it.')


class RamPeak:
    """Sample this process's resident memory; Windows RSS is the working set."""
    def __init__(self, interval=.25):
        self.process, self.interval, self.peak = psutil.Process(), interval, 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.stop.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def gib(value):
    return round(value / 2**30, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Wan2.2-TI2V-5B-Diffusers')
    parser.add_argument('--out', type=Path, default=Path('wan22-proof'))
    parser.add_argument('--prompt', default=PROMPT)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=704)
    parser.add_argument('--frames', type=int, default=121, help='4n+1; 121 = 5.04 s at 24 fps')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--guidance', type=float, default=5.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--offload', choices=('model', 'group', 'sequential'), default='model')
    parser.add_argument('--name', default='wan22_proof')
    parser.add_argument('--no-vae-tiling', dest='vae_tiling', action='store_false',
                        help='Decode whole frames at once (spills past 12 GB at 1280x704)')
    args = parser.parse_args()
    if (args.frames - 1) % 4:
        parser.error('--frames must be 4n+1')
    if args.width % 32 or args.height % 32:
        parser.error('--width and --height must be multiples of 32')
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda')
    timings, steps = {}, []
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    with RamPeak() as ram:
        started = time.perf_counter()
        vae = AutoencoderKLWan.from_pretrained(args.model, subfolder='vae', torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
        if args.offload == 'model':
            pipe.enable_model_cpu_offload()
        elif args.offload == 'sequential':
            pipe.enable_sequential_cpu_offload()
        else:
            # Stream transformer blocks between CPU and GPU; other parts move whole.
            pipe.transformer.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                                  offload_type='block_level', num_blocks_per_group=4,
                                                  use_stream=True)
            from diffusers.hooks import apply_group_offloading
            apply_group_offloading(pipe.text_encoder, onload_device=device,
                                   offload_device=torch.device('cpu'), offload_type='leaf_level')
            # The VAE is small (2.8 GB fp32); per-layer streaming made tiled decode ~16x slower.
            pipe.vae.to(device)
        if args.vae_tiling:
            pipe.vae.enable_tiling()
        timings['load_seconds'] = time.perf_counter() - started
        print('loaded in %.1fs' % timings['load_seconds'], flush=True)

        last = [None]

        def on_step(pipeline, index, timestep, kwargs):
            torch.cuda.synchronize()
            now = time.perf_counter()
            steps.append(now - last[0])
            last[0] = now
            print('step %d/%d %.2fs' % (index + 1, args.steps, steps[-1]), flush=True)
            return kwargs

        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator('cpu').manual_seed(args.seed)
        started = time.perf_counter()
        # Text encoding happens inside the call; measure it as time before step 1 starts.
        with torch.inference_mode():
            prompt_embeds, negative_embeds = pipe.encode_prompt(args.prompt, NEGATIVE, device=device)
        torch.cuda.synchronize()
        timings['encode_seconds'] = time.perf_counter() - started
        # The text encoder (~11 GB) is not needed once the prompt is encoded; on a
        # 40 GB machine keeping it pushes RAM near the limit during sampling.
        import gc
        if args.offload == 'model':
            pipe.remove_all_hooks()
        pipe.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
        if args.offload == 'model':
            pipe.enable_model_cpu_offload()
        last[0] = time.perf_counter()
        frames = pipe(prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_embeds,
                      width=args.width, height=args.height, num_frames=args.frames,
                      num_inference_steps=args.steps, guidance_scale=args.guidance,
                      generator=generator, callback_on_step_end=on_step).frames[0]
        torch.cuda.synchronize()
        timings['decode_seconds'] = time.perf_counter() - last[0]
        timings['sampling_seconds'] = sum(steps)
        timings['generate_seconds'] = time.perf_counter() - started
        video = args.out / (args.name + '.mp4')
        started = time.perf_counter()
        export_to_video(frames, str(video), fps=24)
        timings['save_seconds'] = time.perf_counter() - started

    metrics = dict(
        model=args.model, prompt=args.prompt, width=args.width, height=args.height, frames=args.frames,
        seconds=args.frames / 24, steps=args.steps, guidance=args.guidance, seed=args.seed,
        offload=args.offload, vae_tiling=args.vae_tiling, gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__, timings={k: round(v, 2) for k, v in timings.items()},
        step_seconds=[round(s, 2) for s in steps],
        mean_warm_step_seconds=round(sum(steps[1:]) / max(1, len(steps) - 1), 2),
        peak_vram_allocated_gib=gib(torch.cuda.max_memory_allocated()),
        peak_vram_reserved_gib=gib(torch.cuda.max_memory_reserved()),
        peak_ram_gib=gib(ram.peak), output=str(video))
    (args.out / (args.name + '.json')).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in metrics.items() if k != 'step_seconds'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
