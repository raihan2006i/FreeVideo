"""FREEVIDEO_VIDEO_MODEL=ltx23: generation goes to the LTX-2.3 bridge, the H3-only paths are off as in Wan mode, and
neither H3 nor Wan is reached. H3 and Wan modes stay as they were (tests/wan22).

Run from the repository root, with FreeVideo's own Python (no GPU, model or network needed):
    python -B -m unittest discover -s tests/ltx23
"""
import ast
import os
from pathlib import Path
import unittest
from unittest import mock

from freevideo_engine import ltx_bridge, ltx_capabilities, ltx_geometry as lg, video_model

LTX = {video_model.ENV: 'ltx23'}
PACKAGE = Path(ltx_bridge.__file__).parent


def environment(values):
    """os.environ with these values, and without the video-model switches unless given."""
    clean = {k: v for k, v in os.environ.items() if k not in (video_model.ENV, video_model.NONCOMMERCIAL_ENV)}
    return mock.patch.dict(os.environ, dict(clean, **values), clear=True)


class Switch(unittest.TestCase):
    def test_values(self):
        for value, model in (('', 'h3'), ('h3', 'h3'), ('bogus', 'h3'), ('wan22', 'wan22'), ('ltx23', 'ltx23'),
                             (' LTX23 ', 'ltx23')):
            with self.subTest(value=value):
                env = {video_model.ENV: value}
                self.assertEqual(video_model.current(env), model)
                self.assertIs(video_model.ltx_mode(env), model == 'ltx23')
                self.assertIs(video_model.wan_mode(env), model == 'wan22')
                self.assertIs(video_model.open_mode(env), model != 'h3')

    def test_engine_modules(self):
        self.assertIsNone(video_model.engine(environ={}))
        self.assertTrue(video_model.engine(environ=LTX).__name__.endswith('freevideo_engine.ltx_bridge'))
        self.assertTrue(video_model.engine('capabilities', LTX).__name__.endswith('.ltx_capabilities'))
        self.assertTrue(video_model.engine('cli', LTX).__name__.endswith('.ltx_generate'))
        self.assertTrue(video_model.engine(environ={video_model.ENV: 'wan22'}).__name__.endswith('.wan_bridge'))

    def test_noncommercial_message_names_the_mode(self):
        self.assertIn('LTX-2.3 mode', video_model.noncommercial_blocked('X', LTX))
        self.assertIn('Wan 2.2 mode', video_model.noncommercial_blocked('X', {video_model.ENV: 'wan22'}))
        self.assertIsNone(video_model.noncommercial_blocked('X', {}))


class LtxMode(unittest.TestCase):
    def setUp(self):
        self.env = environment(LTX)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_generate_goes_to_ltx_before_any_h3_or_wan_code(self):
        from freevideo_engine import comfy_bridge, comfy_environment, wan_bridge
        with mock.patch.object(ltx_bridge, 'generate', return_value='ltx') as ltx, \
                mock.patch.object(wan_bridge, 'generate', side_effect=AssertionError('Wan reached')), \
                mock.patch.object(comfy_environment, 'control_process', side_effect=AssertionError('H3 reached')):
            self.assertEqual(comfy_bridge.generate('A fox.', 1344, 768, 5, 1, 'out', base_steps=8), 'ltx')
        self.assertEqual(ltx.call_args.kwargs['prompt'], 'A fox.')

    def test_missing_model_is_a_plain_message_before_any_run(self):
        from freevideo_engine import ltx_generate
        with self.assertRaises(ltx_generate.LtxSetupError) as caught:
            ltx_generate.ltx_model(None, {})
        self.assertIn('LTX-2.3 model folder', str(caught.exception))
        with self.assertRaises(ltx_generate.LtxSetupError) as caught:
            ltx_generate.ltx_model(None, {ltx_generate.LTX_MODEL_ENV: str(PACKAGE / 'nowhere')})
        self.assertIn('missing or incomplete', str(caught.exception))

    def test_command_line_refuses_h3_options_and_step_counts(self):
        from freevideo_engine import ltx_generate
        for argument, words in (('--preview', 'Preview'), ('--steps=30', 'runs 8 steps'),
                                ('--continue-from=x.mp4', 'Continuing')):
            with self.subTest(argument=argument):
                with self.assertRaises(ValueError) as caught:
                    ltx_generate.main(['--prompt-file', 'p.txt', '--out', 'o.mp4', argument])
                self.assertIn(words, str(caught.exception))

    def test_worker_request(self):
        from freevideo_engine import ltx_generate
        shape = lg.geometry(544, 960, seconds=5)
        request = ltx_generate.worker_request('A fox.', shape, 8, 3, 'o.mp4', 'o.engine.json', 'm', image='a.png')
        self.assertEqual((request['frames'], request['steps'], request['audio'], request['image']),
                         (121, 8, 'generated', 'a.png'))
        from freevideo_engine import ltx_worker
        ltx_worker.validate(request)
        for change, words in ((dict(steps=30), '8 steps'), (dict(frames=120), '8n+1'), (dict(width=1000), '32'),
                              (dict(audio='silent'), 'Audio')):
            with self.subTest(change=change):
                with self.assertRaises(ltx_worker.LtxUnsupported) as caught:
                    ltx_worker.validate(dict(request, **change))
                self.assertIn(words, str(caught.exception))

    def test_request_uses_ltx_grid(self):
        from freevideo_engine.comfy_bridge import validate_request
        shape = validate_request('A fox.', 1344, 768, 10, 1)
        self.assertEqual((shape['width'], shape['height'], shape['frames']), (1280, 704, 241))
        shape = validate_request('A fox.', 544, 960, 5, 1)
        self.assertEqual((shape['width'], shape['height'], shape['frames']), (544, 960, 121))
        self.assertEqual(ltx_bridge.adjustment_note(shape), '')  # 120 frames snap to 121: no note
        self.assertEqual(validate_request('A fox.', 960, 544, 2, 1)['frames'], 49)

    def test_h3_preloads_and_compiles_are_off(self):
        from freevideo_engine import background_compile, continuation, encoder_prewarm, video_warm
        self.assertEqual(continuation.supported(), (False, 'ltx23'))
        self.assertEqual(encoder_prewarm.startup_files({'encoder': 'x', 'checkpoint': 'y'}, 'rerun'), [])
        compile_ = background_compile.BackgroundCompile()
        self.assertFalse(compile_.start(['never-run'], environment={}, cwd='.', log='x.log', lock='x.lock',
                                        busy=lambda: False))
        warmer = video_warm.VideoWarmer(lambda: self.fail('installation read'), busy=lambda: False)
        self.assertEqual(warmer.warm({}), video_warm.skipped('ltx23'))

    def test_page_settings(self):
        page = ltx_capabilities.page_settings()
        self.assertEqual((page['model'], page['label']), ('ltx23', 'LTX-2.3'))
        self.assertEqual((page['min_seconds'], page['max_seconds']), (1, 10))
        self.assertTrue(page['audio'])
        self.assertLessEqual(max(page['presets']) * 1e6, lg.MAX_PIXELS)
        from freevideo_engine import wan_capabilities
        self.assertEqual(wan_capabilities.page_settings(), {'model': 'h3'})  # Wan's own answer is not the page's

    def test_capability_grid(self):
        from freevideo_engine.comfy_capabilities import open_grid
        grid = open_grid({'aspect': '9:16'})
        self.assertEqual((grid['status'], grid['video_model']), ('ready', 'ltx23'))
        self.assertEqual({row['wan_steps'] for row in grid['tiers'].values()}, {8})
        made = [(s['wan_size']['width'], s['wan_size']['height']) for s in grid['sizes']]
        self.assertIn((544, 960), made)
        self.assertEqual(grid['lengths'][-1], dict(seconds=10, frames=241))
        # The measured 5 s portrait clip took 306 s; the estimate is in that range.
        at = made.index((544, 960))
        five = [l['seconds'] for l in grid['lengths']].index(5)
        self.assertTrue(250 <= grid['tiers']['medium']['estimate_seconds'][at][five] <= 380)
        self.assertEqual(open_grid({'task': 'r2v'})['video_model'], 'ltx23')

    def test_licences_as_in_wan_mode(self):
        from freevideo_engine.image_gen import image_model, service
        rows = [dict(id=image_model.H3, ready=True), dict(id=image_model.QWEN, ready=True),
                dict(id=image_model.MOSS, ready=True)]
        shown = service.wan_license_rows(rows)
        self.assertNotIn(image_model.H3, [r['id'] for r in shown])
        self.assertEqual(service.wan_license_refusal(image_model.H3), 'model_license')
        self.assertEqual(image_model.choose(dict(models=shown)), image_model.MOSS)


class Refusals(unittest.TestCase):
    def assertRefused(self, call, words):
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertIn(words, str(caught.exception))
        self.assertIn('LTX-2.3', str(caught.exception))

    def test_request_options(self):
        for option, words in (('preview', 'Preview'), ('fast_mode', 'Fastest mode'), ('hide_tail', 'Hide tail'),
                              ('voice_reference', 'voice reference'), ('first_frame_reference', 'first frame')):
            with self.subTest(option=option):
                self.assertRefused(lambda: ltx_bridge.check_request(**{option: 1}), words)
        self.assertRefused(lambda: ltx_bridge.check_request(continue_from='x.mp4'), 'Continuing a video')
        ltx_bridge.check_request()

    def test_media(self):
        self.assertEqual(ltx_bridge.check_media({'first': 'a.png'}), 'a.png')
        for key, words in (('last', 'last frame'), ('middle', 'keyframes'), ('references', 'reference'),
                           ('audio', 'audio')):
            with self.subTest(key=key):
                self.assertRefused(lambda: ltx_bridge.check_media({key: ['x']}), words)

    def test_steps(self):
        self.assertEqual(lg.steps_for('high'), 8)
        with self.assertRaises(ValueError):
            lg.steps_for(steps=30)

    def test_agent_plan(self):
        spec = dict(kind='generate', width=1344, height=768, seconds=10, quality='medium', base_steps=8,
                    two_pass=True, refine_steps=3, upscale=2)
        result = ltx_bridge.agent_plan(dict(warnings=['Longer than 15 s is experimental']), spec)
        self.assertEqual(result['geometry']['video_model'], 'ltx23')
        self.assertEqual((result['geometry']['width'], result['geometry']['frames']), (1280, 241))
        self.assertEqual(result['sampling']['total_steps'], 8)
        self.assertFalse(any('silent' in w for w in result['warnings']))  # LTX makes sound
        self.assertEqual(ltx_bridge.agent_problems(dict(spec, media={'first': {'file': 'a.png'}})), [])
        self.assertEqual([p['path'] for p in ltx_bridge.agent_problems(dict(spec, media={'last': {'file': 'b'}}))],
                         ['/media/last'])


class Prompt(unittest.TestCase):
    def test_sound_sections_are_kept(self):
        from freevideo_engine.ltx_prompt import flatten
        text = ('integrated_multimodal_description: [Shot 1] At 0:00, a tram crosses a bridge.\n'
                'overall_soundscape: A soft bell and wheels on rails.\nnon_diegetic_music: N/A')
        self.assertEqual(flatten(text), 'A tram crosses a bridge. Sound: A soft bell and wheels on rails.')
        self.assertEqual(flatten('A fox in snow.'), 'A fox in snow.')


class Sound(unittest.TestCase):
    def test_stereo_at_32k(self):
        import numpy as np
        from freevideo_engine import ltx_worker
        mono = np.sin(np.linspace(0, 100, 48000)).astype(np.float32)[None]
        out = ltx_worker.stereo_at(mono, 48000)
        self.assertEqual(out.shape, (2, 32000))
        self.assertLessEqual(float(np.abs(out).max()), 1.)

    def test_mp4_has_video_and_sound(self):
        import tempfile
        import numpy as np
        try:
            import av
        except ImportError:
            self.skipTest('PyAV is not in this Python')
        from freevideo_engine import ltx_worker
        frames = np.zeros((25, 64, 64, 3), np.uint8)
        audio = ltx_worker.stereo_at(np.zeros((2, 48000), np.float32), 48000)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'v.mp4'
            ltx_worker.write_mp4(frames, path, audio)
            with av.open(str(path)) as container:
                kinds = sorted(stream.type for stream in container.streams)
                self.assertEqual(kinds, ['audio', 'video'])
                self.assertEqual(container.streams.audio[0].codec_context.sample_rate, 32000)


class NoH3Weights(unittest.TestCase):
    """The LTX modules use only reviewed FreeVideo modules, none of which reads an H3 / VDN file: plumbing
    (processes, locks, the GPU list, progress, reports, metadata, the input-file register), the bridge's lease and event helpers,
    and Wan mode's own reviewed helpers (wan_worker's memory sampler and first-frame fit, wan_prompt's sections)."""
    ALLOWED = {'adaptive', 'agent.schema', 'comfy_bridge', 'comfy_capabilities', 'comfy_continuation',
               'comfy_environment', 'comfy_metadata', 'comfy_progress', 'gpu_pool', 'locking', 'ltx_bridge',
               'ltx_devices', 'ltx_generate',
               'ltx_geometry', 'ltx_prompt', 'monitoring', 'private_refs', 'processes', 'prompt_vlm.receipt',
               'sampling_progress', 'video_model', 'wan_capabilities', 'wan_generate', 'wan_prompt', 'wan_worker'}
    MODULES = ('ltx_bridge.py', 'ltx_generate.py', 'ltx_geometry.py', 'ltx_capabilities.py', 'ltx_prompt.py',
               'ltx_worker.py', 'ltx_devices.py')

    def test_imports(self):
        for name in self.MODULES:
            with self.subTest(module=name):
                found = set()
                for node in ast.walk(ast.parse((PACKAGE / name).read_text(encoding='utf-8'))):
                    if isinstance(node, ast.ImportFrom) and node.level == 1:
                        found.update([node.module] if node.module else [a.name for a in node.names])
                self.assertEqual(found - self.ALLOWED, set())

    def test_comfy_bridge_names_borrowed(self):
        tree = ast.parse((PACKAGE / 'ltx_bridge.py').read_text(encoding='utf-8'))
        borrowed = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    and node.module == 'comfy_bridge' for alias in node.names}
        self.assertLessEqual(borrowed, {'EventTail', '_SafeProgress', '_PlainProgress', '_device_generation_lease',
                                        'engine_environment', 'installation', 'request_level', 'progress_message',
                                        'source_root', 'upscale_frames'})

    def test_worker_loads_only_ltx_weights(self):
        tree = ast.parse((PACKAGE / 'ltx_worker.py').read_text(encoding='utf-8'))
        modules = {node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertFalse([m for m in modules if 'vdn' in m.lower() or 'minimax' in m.lower()])
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'diffusers'
                 for alias in node.names}
        self.assertLessEqual(names, {'LTX2Pipeline', 'LTX2ImageToVideoPipeline', 'LTX2VideoTransformer3DModel'})


if __name__ == '__main__':
    unittest.main()


class SecondCard(unittest.TestCase):
    """Phase 3: one LTX video uses a second card (ltx_devices), and the one-video-per-card pool is off."""
    MAIN = 'GPU-aaaa'

    def devices(self):
        from freevideo_engine.gpu_pool import Device
        return [Device(0, 'GPU-bbbb', 'RTX 3060 Ti', 8 * 2 ** 30, (8, 6)),
                Device(1, self.MAIN, 'RTX 3060', 12 * 2 ** 30, (8, 6)),
                Device(2, 'GPU-cccc', 'GTX 1080', 8 * 2 ** 30, (6, 1)),
                Device(3, 'GPU-dddd', 'Small', 4 * 2 ** 30, (8, 9))]

    def pick(self, **env):
        from freevideo_engine.ltx_devices import second_gpu
        card = second_gpu(env.pop('main', self.MAIN), env, self.devices())
        return card and card.uuid

    def test_auto_takes_a_large_enough_ampere_card(self):
        self.assertEqual(self.pick(), 'GPU-bbbb')

    def test_off_explicit_and_unreadable(self):
        self.assertIsNone(self.pick(FREEVIDEO_LTX_SECOND_GPU='off'))
        self.assertEqual(self.pick(FREEVIDEO_LTX_SECOND_GPU='3'), 'GPU-dddd')
        self.assertIsNone(self.pick(FREEVIDEO_LTX_SECOND_GPU='GPU-nope'))
        self.assertIsNone(self.pick(main=''))
        self.assertIsNone(self.pick(main='0'))
        self.assertIsNone(self.pick(main='GPU-aaaa,GPU-bbbb'))

    def test_users_visibility_and_allow_list_but_not_freevideos_own_pin(self):
        self.assertIsNone(self.pick(CUDA_VISIBLE_DEVICES=self.MAIN))  # the user's own choice: one card
        self.assertEqual(self.pick(CUDA_VISIBLE_DEVICES=self.MAIN, FREEVIDEO_OWN_VISIBLE_DEVICES=self.MAIN),
                         'GPU-bbbb')
        self.assertIsNone(self.pick(FREEVIDEO_GPU_ALLOW='1'))
        self.assertEqual(self.pick(FREEVIDEO_GPU_ALLOW='0,1'), 'GPU-bbbb')

    def test_pool_is_off_in_ltx_mode_only(self):
        from freevideo_engine.gpu_pool import pool_allowed
        self.assertFalse(pool_allowed(dict(LTX)))
        self.assertTrue(pool_allowed({video_model.ENV: 'wan22'}))
        self.assertTrue(pool_allowed({}))

    def test_blocks_on_the_second_card(self):
        from freevideo_engine.ltx_worker import resident_count, second_card_reserve
        gib = 2 ** 30
        small = second_card_reserve(dict(width=544, height=960, frames=121))
        large = second_card_reserve(dict(width=704, height=1280, frames=241))
        self.assertLess(small, large)
        self.assertEqual(resident_count(48, .37 * gib, 7.7 * gib, small), int((7.7 * gib - small) // (.37 * gib)))
        self.assertEqual(resident_count(48, .37 * gib, 1 * gib, large), 0)
        self.assertEqual(resident_count(48, .01 * gib, 80 * gib, small), 47)
        self.assertEqual(resident_count(48, 0, 8 * gib, small), 0)

    def test_worker_request_names_the_card(self):
        from freevideo_engine.ltx_generate import worker_request
        shape = dict(width=544, height=960, frames=121)
        self.assertNotIn('second_gpu', worker_request('a cat', shape, 8, 1, 'o.mp4', 'm.json', 'model'))
        self.assertEqual(worker_request('a cat', shape, 8, 1, 'o.mp4', 'm.json', 'model',
                                        second_gpu='RTX 3060 Ti')['second_gpu'], 'RTX 3060 Ti')
