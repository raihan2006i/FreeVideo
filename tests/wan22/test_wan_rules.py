"""Wan 2.2 mode's own rules: sizes and lengths, plain refusals, the prompt it is given, the agent API's answers, and
the hard rule that nothing in Wan mode reads a MiniMax H3 / VDN file.

Run from the repository root:  python -B -m unittest discover -s tests/wan22
"""
import ast
from pathlib import Path
import unittest

from freevideo_engine import wan_bridge, wan_geometry as wg, wan_prompt

PACKAGE = Path(wan_bridge.__file__).parent


class Geometry(unittest.TestCase):
    def test_frames_are_4n_plus_1_within_limits(self):
        self.assertEqual(wg.frames_for(seconds=2), 49)
        self.assertEqual(wg.frames_for(seconds=5), 121)
        self.assertEqual(wg.frames_for(seconds=10), 121)
        self.assertEqual(wg.frames_for(seconds=.1), 17)
        self.assertEqual(wg.frames_for(frames=56), 57)
        for frames in range(1, 300):
            count = wg.frames_for(frames=frames)
            self.assertEqual((count - 1) % 4, 0)
            self.assertTrue(wg.MIN_FRAMES <= count <= wg.MAX_FRAMES)
        with self.assertRaises(wg.WanGeometryError):
            wg.frames_for(seconds=0)

    def test_sizes_fit_the_grid_and_the_pixel_limit(self):
        self.assertEqual(wg.fit(832, 480), (832, 480))
        self.assertEqual(wg.fit(1344, 768), (1280, 704))
        self.assertEqual(wg.fit(768, 1344), (704, 1280))
        self.assertEqual(wg.fit(1536, 1536), (928, 928))
        for width, height in ((1920, 1080), (2048, 858), (1000, 1500), (1408, 1056), (500, 300), (4096, 512)):
            w, h = wg.fit(width, height)
            with self.subTest(size=(width, height)):
                self.assertEqual((w % 32, h % 32), (0, 0))
                self.assertLessEqual(w * h, wg.MAX_PIXELS)
                self.assertLess(abs(w / h / (width / height) - 1), .15)

    def test_geometry_says_when_it_adjusted(self):
        shape = wg.geometry(1344, 768, seconds=10)
        self.assertTrue(shape['adjusted'])
        self.assertEqual(wan_bridge.adjustment_note(shape),
                         'Wan 2.2 makes 1280 × 704 instead of 1344 × 768 and 5.04 s instead of 10.0 s')
        self.assertFalse(wg.geometry(832, 480, frames=49)['adjusted'])

    def test_levels(self):
        self.assertEqual(wg.steps_for('light'), 20)
        self.assertEqual(wg.steps_for(), 30)
        self.assertEqual(wg.steps_for('max'), 50)
        with self.assertRaises(wg.WanGeometryError):
            wg.steps_for(steps=0)


class Refusals(unittest.TestCase):
    """What Wan cannot make is refused with a message naming it, never dropped or sent to H3."""

    def assertRefused(self, call, words):
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertIn(words, str(caught.exception))
        self.assertIn('not available with Wan 2.2', str(caught.exception))

    def test_request_options(self):
        for option, words in (('preview', 'Preview'), ('fast_mode', 'Fastest mode'), ('voice_reference', 'voice'),
                              ('hide_tail', 'Hide tail'), ('first_frame_reference', 'first frame')):
            with self.subTest(option=option):
                self.assertRefused(lambda: wan_bridge.check_request(**{option: 1}), words)
        self.assertRefused(lambda: wan_bridge.check_request(continue_from='x.mp4'), 'Continuing a video')
        self.assertRefused(lambda: wan_bridge.check_request(refine_from='x.mp4'), 'Upscaling a preview')
        self.assertRefused(lambda: wan_bridge.check_request(upscale_from='x.mp4'), '1.5x upscale')
        wan_bridge.check_request()  # nothing asked: nothing refused

    def test_media(self):
        self.assertEqual(wan_bridge.check_media({'first': 'a.png'}), 'a.png')
        self.assertIsNone(wan_bridge.check_media({}))
        for key, words in (('last', 'A last frame'), ('middle', 'middle keyframes'), ('references', 'reference'),
                           ('loras', 'LoRAs'), ('audio', 'audio'), ('depth', 'depth')):
            with self.subTest(key=key):
                self.assertRefused(lambda: wan_bridge.check_media({key: ['x']}), words)

    def test_continuing_is_refused_by_validation(self):
        self.assertRefused(lambda: wan_bridge.validate_request(832, 480, 2, continue_from='x.mp4'), 'Continuing')


class Prompt(unittest.TestCase):
    def test_plain_prompt_is_kept(self):
        self.assertEqual(wan_prompt.flatten('A red fox trots across a snowy field.'),
                         'A red fox trots across a snowy field.')

    def test_structured_prompt_loses_sound_and_timestamps(self):
        text = ('summary: A fox in snow.\nintegrated_multimodal_description: [Shot 1] At 00:00.000, a red fox trots '
                'across a snowy field. At 00:03.000, it stops and looks up.\n'
                'overall_soundscape: wind and crunching snow\nnon_diegetic_music: N/A\n')
        self.assertEqual(wan_prompt.flatten(text), 'A red fox trots across a snowy field. It stops and looks up.')


class AgentApi(unittest.TestCase):
    def spec(self, **extra):
        return dict(dict(kind='generate', width=1344, height=768, seconds=10.0, frames=243, quality='max',
                         two_pass=False, base_steps=20, refine_steps=0, preview=False, media={}, loras=[]), **extra)

    def test_plan_reports_what_wan_makes(self):
        result = wan_bridge.agent_plan(dict(warnings=['Longer than 15 s is experimental']), self.spec())
        self.assertEqual((result['geometry']['width'], result['geometry']['height'], result['geometry']['frames']),
                         (1280, 704, 121))
        self.assertEqual(result['sampling']['total_steps'], 50)
        self.assertTrue(result['chain_plan']['single'])
        self.assertTrue(any('5.04 s instead of' in w for w in result['warnings']))
        self.assertFalse(any(w.startswith('Longer than 15 s') for w in result['warnings']))

    def test_submit_problems(self):
        self.assertEqual(wan_bridge.agent_problems(self.spec()), [])
        self.assertEqual(wan_bridge.agent_problems(self.spec(media={'first': {'file': 'a.png'}})), [])
        paths = [p['path'] for p in wan_bridge.agent_problems(
            self.spec(preview=True, loras=[{'name': 'x'}], media={'last': {'file': 'b.png'}}), '/jobs/0')]
        self.assertEqual(paths, ['/jobs/0/preview', '/jobs/0/loras', '/jobs/0/media/last'])
        self.assertEqual(wan_bridge.agent_problems(dict(kind='prompt')), [])


class HardRule(unittest.TestCase):
    """In Wan mode FreeVideo must not download, load or run MiniMax H3 / VDN weights.

    The Wan modules may use only these FreeVideo modules, none of which reads an H3 / VDN file: plumbing (processes,
    locks, progress, reports, metadata, the input-file register) and the bridge's lease and event helpers. A new
    import has to be checked and added here.
    """
    ALLOWED = {
        'adaptive', 'agent.schema', 'capabilities', 'comfy_bridge', 'comfy_capabilities', 'comfy_continuation',
        'comfy_environment', 'comfy_metadata', 'comfy_progress', 'locking', 'monitoring', 'private_refs', 'processes',
        'prompt_vlm.receipt', 'sampling_progress', 'tiers', 'video_model', 'wan_bridge', 'wan_generate',
        'wan_geometry', 'wan_prompt', 'wan_capabilities',
        # video_model reads setup's recorded mode from machine.json in the engine folder (system.install_root).
        'system',
    }
    MODULES = ('wan_bridge.py', 'wan_generate.py', 'wan_worker.py', 'wan_geometry.py', 'wan_prompt.py',
               'wan_capabilities.py', 'wan_provision.py', 'video_model.py')

    def imports(self, name):
        found = set()
        for node in ast.walk(ast.parse((PACKAGE / name).read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    found.add(node.module)
                else:
                    found.update(alias.name for alias in node.names)
        return found

    def test_wan_modules_import_only_reviewed_freevideo_modules(self):
        for name in self.MODULES:
            with self.subTest(module=name):
                self.assertEqual(self.imports(name) - self.ALLOWED, set())

    def test_comfy_bridge_names_it_imports_read_no_weights(self):
        # wan_bridge borrows these from comfy_bridge; each is plumbing, not an H3 model loader. upscale_frames is the
        # 4K / fast upscale of a finished video with Real-ESRGAN (frame_upscale.py, BSD-3-Clause), not H3.
        source = (PACKAGE / 'wan_bridge.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        borrowed = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    and node.module == 'comfy_bridge' for alias in node.names}
        self.assertLessEqual(borrowed, {'EventTail', '_SafeProgress', '_PlainProgress', '_device_generation_lease',
                                        'engine_environment', 'installation', 'request_level', 'progress_message',
                                        'source_root', 'upscale_frames'})

    def test_upscale_frames_never_uses_h3_for_wan(self):
        # The 1.5x detailed upscale is H3's own second pass; Wan mode refuses it (Refusals.test_request_options).
        source = (PACKAGE / 'frame_upscale.py').read_text(encoding='utf-8')
        self.assertIn('realesr-general-x4v3', source)

    def test_provisioning_downloads_only_wan(self):
        from freevideo_engine import wan_provision
        self.assertEqual(wan_provision.REPOSITORY, 'Wan-AI/Wan2.2-TI2V-5B-Diffusers')
        self.assertNotIn('MiniMax', (PACKAGE / 'wan_provision.py').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
