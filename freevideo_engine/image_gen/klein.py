"""FLUX.2 [klein] 4B: LTX-2.3 mode's picture model for cards (Apache-2.0, black-forest-labs/FLUX.2-klein-4B).

LTX-2.3 mode hides MiniMax H3 Image (its licence excludes the UK, EU, US and South Korea), Qwen-Image 2.1 is
non-commercial, and MOSS-Image takes no reference pictures. klein draws from text and from up to four reference
pictures, so a card's pictures can be made from a photo or a description and a person kept in a new scene.

Only the diffusers folders of the pinned revision are used (about 16 GB; the repo's single-file copy of the transformer
is not). They sit beside the other picture models, in ``image_gen/flux2-klein-4b``. On a 12 GB card the pipeline moves
each part to the card while it works (``enable_model_cpu_offload``): about 16-20 s a picture on an RTX 3060, 8.8 GB
of card memory at most and about 18 GB of RAM.

The service offers this model in LTX-2.3 mode only (service.wan_license_rows); in every other mode a request that
names it is refused, and nothing here is imported.
"""
import secrets
from pathlib import Path

from . import image_pack

KLEIN = 'flux2-klein-4b'
LABEL = 'FLUX.2 [klein] 4B'
REPO = 'black-forest-labs/FLUX.2-klein-4B'
REVISION = 'e7b7dc27f91deacad38e78976d1f2b499d76a294'
LICENSE = 'Apache-2.0'
FOLDER = 'flux2-klein-4b'
STEPS = 4
GUIDANCE = 1.0
MAX_SIDE = 2048
MAX_IMAGES = 4
INFERENCE_TIMEOUT = 600.

# (file, bytes, sha256) of the pinned revision's diffusers layout.
FILES = (
    ('LICENSE.md', 9584, 'ca02bc51900ab07789d1b70283329e7137f5af98f5161c23a1c81fc38a4af1fe'),
    ('model_index.json', 446, '51a76cb1cf3ed37423a1128c79c22faee8e6fbe7f5aaeb737f0a258930dbaac0'),
    ('scheduler/scheduler_config.json', 486, '067afb012cef64553a763447d1efd93daeffcc0123ca7e25b09f8de20b90762e'),
    ('text_encoder/config.json', 1536, '214b4c29a0d975e9fddf9994a5673f22cb2c4c5750352f9227c2c3251ebeab40'),
    ('text_encoder/generation_config.json', 214, '4347b1aeed2b2b78bc059920a0b7f5fec71482e1344952b76d7665d638d71f13'),
    ('text_encoder/model-00001-of-00002.safetensors', 4967215360, '8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea'),
    ('text_encoder/model-00002-of-00002.safetensors', 3077766632, '82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07'),
    ('text_encoder/model.safetensors.index.json', 32855, '06b3d5319b6d76d1a4a2433419180016cfd54ed62d086a5e6567a809f8c82634'),
    ('tokenizer/added_tokens.json', 707, 'c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680'),
    ('tokenizer/chat_template.jinja', 4168, 'a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8'),
    ('tokenizer/merges.txt', 1671853, '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'),
    ('tokenizer/special_tokens_map.json', 613, '76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd'),
    ('tokenizer/tokenizer.json', 11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    ('tokenizer/tokenizer_config.json', 5404, '443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0'),
    ('tokenizer/vocab.json', 2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    ('transformer/config.json', 541, '09733c74a3da6d17dd0a0472a091a8950c7c6935889c32c16cc800ede05029de'),
    ('transformer/diffusion_pytorch_model.safetensors', 7751109744, '9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e'),
    ('vae/config.json', 821, '0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948'),
    ('vae/diffusion_pytorch_model.safetensors', 168120878, 'ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04'),
)
TOTAL_BYTES = sum(size for _, size, _ in FILES)


def folder(model_root=None):
    """Where klein's files are: beside the other picture models."""
    return image_pack.base(model_root) / FOLDER


def missing(model_root=None):
    """The files not there at their pinned size (a cheap check; the hashes are checked when it is installed)."""
    where = folder(model_root)
    out = []
    for name, size, _ in FILES:
        try:
            if (where / name).stat().st_size != size:
                out.append(name)
        except OSError:
            out.append(name)
    return out


def ready(model_root=None):
    return not missing(model_root)


def row(model_root=None, *, downloading=False, bytes_done=0, blocked_by=None, install=None):
    """klein's line in the service's model list (service.wan_license_rows adds it in LTX-2.3 mode). The download's
    state comes from the image service, which fetches the files as image_pack's KLEIN_GROUP (image_models.json)."""
    try:
        gone = missing(model_root)
    except Exception:  # noqa: BLE001 - an unreadable folder only reads as not installed
        gone = [name for name, _, _ in FILES]
    left = sum(size for name, size, _ in FILES if name in gone)
    return dict(id=KLEIN, label=LABEL, available=True, ready=not gone, downloading=bool(downloading) and bool(gone),
                sizes=['standard', 'high'], max_images=MAX_IMAGES, bytes_total=TOTAL_BYTES, bytes=left,
                bytes_done=bytes_done, bytes_needed=left, shared_bytes=0, blocked_by=blocked_by,
                install=None if not gone else install, license=LICENSE,
                **({} if not gone else dict(unavailable_reason='not_installed')))


def words(prompt):
    """FreeVideo's card prompts as klein reads them: their pictures are named <Picture N> (H3 Image's way), klein reads
    "image N"; and the card prompts' checklist mention of glasses ("hairstyle, glasses and accessories match image 1",
    "bare eyes, no glasses") is left out, because naming glasses at all made klein draw them on a person without
    (a description that says someone wears glasses keeps its words)."""
    import re
    prompt = re.sub(r'<\s*Picture\s+(\d+)\s*>', r'image \1', prompt)
    prompt = re.sub(r'\bglasses(?:,| and)\s+(?=accessories\b)', '', prompt)
    return re.sub(r',\s*no glasses\b', '', prompt)


def check_request(value, dimensions):
    """The service's checks for a klein request (service.request): sizes from 256 to 2048 and no boxes or LoRAs."""
    if any(type(size) is not int or not 256 <= size <= MAX_SIDE for size in dimensions):
        raise ValueError('invalid_dimensions')
    if value.get('loras') or value.get('layout') is not None:
        raise ValueError('invalid_request')
    if len(value.get('images') or []) > MAX_IMAGES:
        raise ValueError('too_many_images')


def short_of_memory(error):
    """An error that a nearly full card gives: out of memory, or cuDNN failing to run (or to find room for) a kernel."""
    text = str(error)
    return (type(error).__name__ == 'OutOfMemoryError' or 'out of memory' in text.lower()
            or 'CUDNN_STATUS_EXECUTION_FAILED' in text or 'CUDNN_STATUS_ALLOC_FAILED' in text
            or 'CUDNN_STATUS_INTERNAL_ERROR' in text)


class KleinRunner:
    """The image worker's runner for `flux2-klein-4b`; the same surface as MossRunner."""
    full_card = False

    def __init__(self, pack_dir, *, device='cuda', progress=None, where=None):
        import torch
        from diffusers import Flux2KleinPipeline
        progress = progress or (lambda stage, fraction: None)
        self.folder = Path(where) if where else folder(Path(pack_dir).parent)
        self.device = device
        self.last_plan = self.last_stats = None
        progress('load', 0.)
        self.pipe = Flux2KleinPipeline.from_pretrained(str(self.folder), torch_dtype=torch.bfloat16)
        # Each part goes to the card while it works: the text encoder (8 GB) and the transformer (7.8 GB) do not fit
        # a 12 GB card together.
        self.pipe.enable_model_cpu_offload(device=device)
        # Reference pictures and the result go through the VAE in tiles: three references at 832 x 1472 beside the
        # transformer filled a 12 GB card that also draws the desktop (a cuDNN failure while encoding them).
        self.pipe.vae.enable_tiling()
        self.pipe.set_progress_bar_config(disable=True)
        progress('load', 1.)

    def generate(self, prompt, *, width, height, seed=None, reference_images=None, edit_mask=None, progress=None,
                 cancel=None, **_):
        import torch
        progress = progress or (lambda stage, fraction: None)
        seed = secrets.randbits(32) if seed is None else seed
        self.last_plan = dict(seed=seed, steps=STEPS, references=len(reference_images or []))
        references = [picture.convert('RGB') for picture in reference_images or []]
        if edit_mask is not None and not references:
            raise ValueError('edit_mask needs a reference image: the first one is the picture being edited')

        def step_end(pipe, index, timestep, values):
            if cancel and cancel():
                raise InterruptedError('cancelled')
            progress('denoise', (index + 1) / STEPS)
            return values

        def run():
            return self.pipe(prompt=words(prompt), image=references or None, width=width, height=height,
                             guidance_scale=GUIDANCE, num_inference_steps=STEPS,
                             generator=torch.Generator('cpu').manual_seed(seed % 2**63),
                             callback_on_step_end=step_end).images[0]

        progress('text', 0.)
        if cancel and cancel():
            raise InterruptedError('cancelled')
        try:
            image = run()
        except (torch.OutOfMemoryError, RuntimeError) as error:
            # A card that is nearly full (the desktop and other programs use it too) can fail once with out of
            # memory or a cuDNN execution failure; the same picture is drawn once more after the cache is emptied.
            if not short_of_memory(error):
                raise
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            self.last_plan['retried'] = type(error).__name__
            image = run()
        if edit_mask is not None:
            # klein edits the whole picture; only the drawn region is kept, as Qwen-Image's masked edits do.
            from . import region_edit
            original = references[0]
            image = region_edit.composite(original, image.resize(original.size),
                                          region_edit.blend_alpha(edit_mask, original.size))
        progress('decode', 1.)
        return image

    def idle(self, should_stop):
        """Nothing to prepare between pictures."""

    def at_boundary(self):
        return True

    def stats(self):
        return dict(plan=self.last_plan, **(self.last_stats or {}))

    def close(self):
        self.pipe = None
        self.last_plan = self.last_stats = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
