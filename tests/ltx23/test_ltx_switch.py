"""FREEVIDEO_VIDEO_MODEL=ltx23: generation goes to the LTX-2.3 bridge, the H3-only paths are off as in Wan mode, and
neither H3 nor Wan is reached. H3 and Wan modes stay as they were (tests/wan22).

Run from the repository root, with FreeVideo's own Python (no GPU, model or network needed):
    python -B -m unittest discover -s tests/ltx23
"""
import ast
import json
import os
from pathlib import Path
import tempfile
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
        # LTX-2.3 continues a video from its last frames (ltx_bridge); H3's part previews stay off.
        self.assertEqual(continuation.supported(), (True, None))
        self.assertFalse(continuation.previews_supported('cuda'))
        self.assertEqual(encoder_prewarm.startup_files({'encoder': 'x', 'checkpoint': 'y'}, 'rerun'), [])
        compile_ = background_compile.BackgroundCompile()
        self.assertFalse(compile_.start(['never-run'], environment={}, cwd='.', log='x.log', lock='x.lock',
                                        busy=lambda: False))
        warmer = video_warm.VideoWarmer(lambda: self.fail('installation read'), busy=lambda: False)
        # The engine's own warm-ups (startup, rewarm) load nothing; the page's light one only reports.
        self.assertEqual(warmer.warm({}, origin='startup'), video_warm.skipped('ltx23'))
        self.assertEqual(warmer.warm({})['warm'], 'skipped')
        self.assertIsNone(warmer.thread)

    def test_the_pages_full_warm_up_goes_to_the_ltx_worker(self):
        from freevideo_engine import video_warm
        warmer = video_warm.VideoWarmer(lambda: self.fail('installation read'), busy=lambda: False)
        with mock.patch('freevideo_engine.ltx_bridge.warm', return_value=dict(warm='loading')) as warm:
            self.assertEqual(warmer.warm(dict(level='full')), dict(warm='loading'))
        warm.assert_called_once_with('full', 'eager')
        busy = video_warm.VideoWarmer(lambda: None, busy=lambda: True)
        self.assertEqual(busy.warm(dict(level='full')), video_warm.skipped('busy'))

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
        # Light, Medium and High run the distilled 8 steps; Max the full model's 30 (ltx_geometry.LEVELS).
        self.assertEqual({name: row['wan_steps'] for name, row in grid['tiers'].items()},
                         dict(light=8, medium=8, high=8, max=30))
        self.assertTrue(grid['tiers']['max']['full_model'])
        self.assertNotIn('full_model', grid['tiers']['high'])
        made = [(s['wan_size']['width'], s['wan_size']['height']) for s in grid['sizes']]
        self.assertIn((544, 960), made)
        self.assertEqual(grid['lengths'][-1], dict(seconds=10, frames=241))
        # The measured 5 s portrait clip took 306 s; the estimate is in that range.
        at = made.index((544, 960))
        five = [l['seconds'] for l in grid['lengths']].index(5)
        self.assertTrue(250 <= grid['tiers']['medium']['estimate_seconds'][at][five] <= 380)
        self.assertEqual(open_grid({'task': 'r2v'})['video_model'], 'ltx23')

    def test_estimate_with_the_worker_kept(self):
        # Measured: 960 x 544 x 121 with the worker kept on two cards took 157 s; a fresh start adds the loading.
        from freevideo_engine import ltx_capabilities as lc
        kept, one_card, fresh = (lc.estimate_seconds(960, 544, 121, 8, cards=n) for n in (2, 1, 0))
        self.assertTrue(135 <= kept <= 175, kept)
        self.assertAlmostEqual(one_card - kept, lc.ENCODER_SECONDS)
        self.assertAlmostEqual(fresh - kept, lc.FIXED_SECONDS - lc.KEPT_SECONDS)
        from freevideo_engine.ltx_resident import Kept
        worker = Kept()
        self.assertEqual(worker.cards(), 0)
        worker.process = mock.Mock(poll=mock.Mock(return_value=None))
        worker.key = ('GPU-a,GPU-b', 'home', 'model', 'alloc', 'python')
        self.assertEqual(worker.cards(), 2)
        worker.key = ('GPU-a', 'home', 'model', 'alloc', 'python')
        self.assertEqual(worker.cards(), 1)

    def test_card_frame_switch(self):
        # The Create panel's switch: the node passes it on only when off and only in LTX-2.3 mode, comfy_bridge passes
        # it to the open model's bridge only when off, and the page times a card request without klein when it is off.
        import json
        import shutil
        import subprocess
        from freevideo_engine import comfy_bridge, ltx_capabilities
        # comfy_nodes imports ComfyUI itself: its one function is read from the source.
        source = (PACKAGE / 'comfy_nodes.py').read_text(encoding='utf-8')
        found = next(node for node in ast.parse(source).body if getattr(node, 'name', '') == 'card_frame_option')
        space = {}
        exec(ast.get_source_segment(source, found).replace('from .video_model import', 'from freevideo_engine.video_model import'), space)
        option, off = space['card_frame_option'], {'freevideo_ltx_card_frame': False}
        with environment({video_model.ENV: 'ltx23'}):
            self.assertEqual(option(off), {'card_frame': False})
            self.assertEqual(option({}), {})
            # An Agent job's own card_frame false rides in its run notes (agent/jobs.py).
            self.assertEqual(option({}, {'freevideo_agent': {'job': 'j1', 'card_frame': False}}), {'card_frame': False})
            self.assertEqual(option({}, {'freevideo_agent': {'job': 'j1'}}), {})
            with mock.patch('freevideo_engine.ltx_cast.klein_frames', return_value=True):
                self.assertIs(ltx_capabilities.page_settings()['card_frame'], True)
        with environment({}):
            self.assertEqual(option(off), {})
        seen = []
        engine = mock.Mock(generate=lambda **kw: seen.append(kw))
        with mock.patch('freevideo_engine.video_model.engine', return_value=engine):
            comfy_bridge.generate('x', 960, 544, 5, 1, '.')
            comfy_bridge.generate('x', 960, 544, 5, 1, '.', card_frame=False)
        self.assertNotIn('card_frame', seen[0])  # Wan 2.2's bridge has no such keyword
        self.assertIs(seen[1]['card_frame'], False)
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        code = '\n'.join(line for line in script.splitlines() if not line.startswith('import ')).replace('export ', '') + (
            '\nconsole.log(JSON.stringify([ltxTask("ref2va", {properties: {}}, false), ltxTask("ref2va", {}, true),'
            ' ltxTask("ref2va", {properties: {freevideo_ltx_card_frame: false}}, false), ltxTask("i2va", {}, false)]));')
        self.assertEqual(json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout),
                         ['ref2va', 't2va', 't2va', 'i2va'])

    def test_estimate_counts_the_card_frame(self):
        # Measured with two cards kept: klein's step took 76 and 87 s and the video after it 237 and 286 s.
        from freevideo_engine import ltx_capabilities as lc
        from freevideo_engine.agent import spec as specs
        from freevideo_engine.chain_plan import plan as chain_plan
        drawn = lc.estimate_seconds(960, 544, 121, 8, cards=2, card_frame=True)
        self.assertTrue(330 <= drawn <= 400, drawn)
        self.assertAlmostEqual(lc.estimate_seconds(960, 544, 121, 8, cards=0, card_frame=True),
                               lc.estimate_seconds(960, 544, 121, 8, cards=0) + lc.CARD_FRAME_SECONDS)
        cards = [{'file': 'a.png', 'cast': 'c0123456789ab'}]
        with environment({video_model.ENV: 'ltx23'}), mock.patch('freevideo_engine.ltx_cast.klein_frames', return_value=True):
            spec = specs.normalize({'kind': 'generate', 'prompt': 'x', 'aspect': '16:9', 'megapixels': .5, 'seconds': 5,
                                    'quality': 'light', 'media': {'references': cards}})
            self.assertEqual(spec['media']['references'][0]['cast'], 'c0123456789ab')
            chain = chain_plan(5, max_frames=241, continued=False)
            words, waited = lc.agent_estimate(dict(spec, media={}), chain, cards=2)
            seconds, wait = lc.agent_estimate(spec, chain, cards=2)
            self.assertEqual(wait, 0)  # the models load again after klein: nothing a film saves
            self.assertAlmostEqual(seconds - words, lc.CARD_FRAME_SECONDS + lc.RELOAD_SECONDS - lc.KEPT_SECONDS, delta=1)
            first = dict(spec, media=dict(spec['media'], first={'file': 'f.png'}))
            self.assertEqual(lc.agent_estimate(first, chain, cards=2)[0], words)  # its own first frame: no klein
            panel = lambda task: lc.build(None, size=(960, 544), task=task)['tiers']
            self.assertNotEqual(panel('ref2va'), panel('t2va'))
            # card_frame false: the cards' words only, timed so.
            quick = specs.normalize({'kind': 'generate', 'prompt': 'x', 'aspect': '16:9', 'megapixels': .5, 'seconds': 5,
                                     'quality': 'light', 'media': {'references': cards}, 'card_frame': False})
            self.assertIs(quick['card_frame'], False)
            self.assertNotIn('card_frame', spec)
            self.assertEqual(lc.agent_estimate(quick, chain, cards=2), (words, waited))
        with environment({video_model.ENV: 'ltx23'}), mock.patch('freevideo_engine.ltx_cast.klein_frames', return_value=False):
            self.assertEqual(lc.agent_estimate(spec, chain, cards=2)[0], words)

    def test_agent_gets_ltx_times(self):
        # The agent API reads LTX's own table (the H3 cache is empty in this mode) and times a plan as LTX makes it:
        # FreeVideo's plan counts 124 frames for 5 s, LTX makes 121; a shot with a first frame is timed too.
        import asyncio
        from freevideo_engine import ltx_capabilities as lc
        from freevideo_engine.agent import comfy, forecast, length, spec as specs
        from freevideo_engine.chain_plan import plan as chain_plan
        port = comfy.ComfyPort.__new__(comfy.ComfyPort)
        port.server = None
        self.assertEqual(asyncio.run(port.capability_view({'width': '960', 'height': '544', 'task': 't2va'}))['status'], 'ready')
        spec = specs.normalize({'kind': 'generate', 'prompt': 'x', 'aspect': '16:9', 'megapixels': .5, 'seconds': 5,
                                'quality': 'light'})
        chain = chain_plan(spec['seconds'], max_frames=length.single_frame_limit(spec), continued=False)
        estimate, _ = forecast.generation_estimate(port, spec, chain)
        self.assertEqual((estimate['status'], estimate['seconds']), ('ready', round(lc.estimate_seconds(960, 544, 121, 8))))
        shot = dict(spec, media={'first': {'from_job': 'j1', 'frame': 'last'}})
        self.assertEqual(forecast.generation_estimate(port, shot, chain)[0]['status'], 'ready')
        # Two parts: only the first waits for the models.
        long = {'single': False, 'blocks': [{'frames': 217, 'new_frames': 217}, {'frames': 120, 'new_frames': 120}]}
        self.assertEqual(lc.agent_estimate(spec, long, cards=0),
                         (round(lc.estimate_seconds(960, 544, 217, 8, cards=0) + lc.estimate_seconds(960, 544, 137, 8, cards=1)),
                          round(lc.FIXED_SECONDS - lc.KEPT_SECONDS - lc.ENCODER_SECONDS)))
        self.assertEqual(lc.agent_estimate(spec, long, cards=2)[1], 0)  # nothing to load

    def test_licences_as_in_wan_mode(self):
        from freevideo_engine.image_gen import image_model, service
        rows = [dict(id=image_model.H3, ready=True), dict(id=image_model.QWEN, ready=True),
                dict(id=image_model.MOSS, ready=True)]
        shown = service.wan_license_rows(rows)
        self.assertNotIn(image_model.H3, [r['id'] for r in shown])
        self.assertNotIn(image_model.QWEN, [r['id'] for r in shown])
        self.assertEqual(service.wan_license_refusal(image_model.H3), 'model_license')
        self.assertEqual(image_model.choose(dict(models=shown)), image_model.MOSS)


class Refusals(unittest.TestCase):
    def assertRefused(self, call, words):
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertIn(words, str(caught.exception))
        self.assertIn('LTX-2.3', str(caught.exception))

    def test_request_options(self):
        for option, words in (('preview', 'Preview'), ('fast_mode', 'Fastest mode'),
                              ('voice_reference', 'voice reference'), ('first_frame_reference', 'first frame')):
            with self.subTest(option=option):
                self.assertRefused(lambda: ltx_bridge.check_request(**{option: 1}), words)
        ltx_bridge.check_request()
        # A part of a long video: the chain runner's hide_tail and voice_reference are not refused there.
        ltx_bridge.check_request(continue_from='x.mp4', hide_tail=True, voice_reference=True)
        ltx_bridge.check_request(hide_tail=True)

    def test_media(self):
        self.assertEqual(ltx_bridge.check_media({'first': 'a.png'}), {'first': 'a.png'})
        self.assertEqual(ltx_bridge.check_media({'last': 'b.png'}), {'last': 'b.png'})
        both = {'first': 'a.png', 'last': 'b.png', 'middle': [{'path': 'm.png', 'frame': 60}]}
        self.assertEqual(ltx_bridge.check_media(both), both)
        self.assertEqual([ltx_bridge.task_name(m) for m in ({}, {'first': 1}, {'last': 1}, both)],
                         ['t2v', 'i2v', 'l2v', 'fl2v'])
        with self.assertRaises(ValueError):
            ltx_bridge.check_media({'first': 'a.png', 'middle': [{'path': 'm.png', 'frame': 60}]})
        loras = [{'path': 'x.safetensors', 'strength': 1}]
        self.assertEqual(ltx_bridge.check_media({'loras': loras}), {'loras': loras})  # checked in generate (ltx_lora)
        for key, words in (('references', 'reference'), ('audio', 'audio')):
            with self.subTest(key=key):
                self.assertRefused(lambda: ltx_bridge.check_media({key: ['x']}), words)

    def test_continued_canvas(self):
        part = lg.continued(544, 960, seconds=5)
        self.assertEqual((part['frames'], part['worker_frames'], part['context_frames']), (120, 137, 17))
        self.assertEqual(part['frames'] % 8, 0)
        self.assertEqual(lg.continued(544, 960, seconds=20)['frames'], lg.MAX_FRAMES - lg.CONTEXT_FRAMES)
        with mock.patch.object(ltx_bridge, 'check_continued', lambda *a: (544, 960)):
            # A part of a long video names MiniMax H3's overlap (22 frames) in its frame count.
            self.assertEqual(ltx_bridge.validate_request(544, 960, None, frames=22 + 120, continue_from='x.mp4')['frames'], 120)

    def test_steps(self):
        self.assertEqual(lg.steps_for('high'), 8)
        self.assertEqual(lg.steps_for('max'), lg.FULL_STEPS)
        self.assertEqual([name for name in lg.LEVELS if lg.full_level(name)], ['max'])
        with self.assertRaises(ValueError):
            lg.steps_for(steps=20)

    def test_max_runs_the_full_model(self):
        # Measured: the full model at 30 steps, 960 x 544 x 121 on the RTX 3060 alone, from a fresh start: 1078 s.
        import tempfile
        from freevideo_engine import ltx_capabilities as lc
        from freevideo_engine import ltx_generate as lgen
        full = lc.estimate_seconds(960, 544, 121, lg.FULL_STEPS, cards=0)
        self.assertTrue(950 <= full <= 1250, full)
        # With the distilled model kept, Max loads the full one: never the kept start's few seconds.
        self.assertGreater(lc.estimate_seconds(960, 544, 121, lg.FULL_STEPS, cards=2),
                           lc.RELOAD_SECONDS + lg.FULL_STEPS * 25)
        with tempfile.TemporaryDirectory() as folder:
            distilled = Path(folder) / lgen.MODEL_FOLDER
            with self.assertRaises(lgen.LtxSetupError) as said:
                lgen.ltx_full_model(distilled, {})
            self.assertIn('Choose High or lower', str(said.exception))
            dev = Path(folder) / lgen.FULL_MODEL_FOLDER
            # Ready only when every file of the pinned full model is there at its size (ltx_pack_full.json).
            from freevideo_engine import ltx_pack
            tiny = dict(files=[dict(file='transformer/a.safetensors', bytes=3, sha256='0' * 64)])
            with mock.patch.object(ltx_pack, 'catalog', return_value=tiny):
                (dev / 'transformer').mkdir(parents=True)
                self.assertFalse(lgen.full_model_ready(distilled, {}))   # a download stopped halfway
                (dev / 'transformer' / 'a.safetensors').write_bytes(b'abc')
                self.assertEqual(lgen.ltx_full_model(distilled, {}), dev)
            self.assertEqual(lgen.full_model_folder(distilled, {lgen.LTX_FULL_MODEL_ENV: folder}), Path(folder))
            shape = lg.geometry(960, 544, seconds=5)
            request = lgen.worker_request('x', shape, lg.FULL_STEPS, 1, 'o.mp4', 'm.json', distilled, full_model=dev)
            self.assertEqual((request['model'], request['schedule'], request['encoder_model'], request['steps']),
                             (str(dev), 'full', str(distilled), 30))
            self.assertNotIn('schedule', lgen.worker_request('x', shape, 8, 1, 'o.mp4', 'm.json', distilled))
            # The 4-bit text encoder copy is the distilled folder's, not made again for the full model.
            from freevideo_engine import ltx_worker
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(ltx_worker.CACHE_ENV, None)
                self.assertEqual(ltx_worker.encoder_cache(request).name, lgen.MODEL_FOLDER + '-text-encoder-nf4')
            ltx_worker.validate(dict(request, prompt='x'))
            with self.assertRaises(ltx_worker.LtxUnsupported):
                ltx_worker.validate(dict(request, schedule=None))

    def test_agent_plan(self):
        spec = dict(kind='generate', width=1344, height=768, seconds=10, quality='medium', base_steps=8,
                    two_pass=True, refine_steps=3, upscale=2)
        result = ltx_bridge.agent_plan(dict(warnings=['Longer than 15 s is experimental']), spec)
        self.assertEqual(result['geometry']['video_model'], 'ltx23')
        self.assertEqual((result['geometry']['width'], result['geometry']['frames']), (1280, 241))
        self.assertEqual(result['sampling']['total_steps'], 8)
        self.assertFalse(any('silent' in w for w in result['warnings']))  # LTX makes sound
        self.assertEqual(ltx_bridge.agent_problems(dict(spec, media={'first': {'file': 'a.png'}})), [])
        self.assertEqual(ltx_bridge.agent_problems(dict(spec, media={'last': {'file': 'b'}})), [])
        self.assertEqual([p['path'] for p in ltx_bridge.agent_problems(dict(spec, media={'references': [{'file': 'b'}]}))],
                         ['/media/references'])
        # Card pictures marked with their card (Autopilot) are taken: klein draws the first frame from them.
        cards = [{'file': 'a', 'cast': 'c0123456789ab'}, {'file': 'b', 'cast': 'c0123456789ab'}]
        self.assertEqual(ltx_bridge.agent_problems(dict(spec, media={'references': cards})), [])
        self.assertEqual([p['path'] for p in ltx_bridge.agent_problems(dict(spec, media={'references': cards + [{'file': 'c'}]}))],
                         ['/media/references'])


class Cards(unittest.TestCase):
    """Character, scene and prop cards: their words go into the prompt, their pictures and voices are not used."""

    def definitions(self):
        from freevideo_engine.agent.drama import subject_definitions
        return subject_definitions([dict(name='Maya', description='a woman with short red hair.', pictures=(1, 2), audio=1),
                                    dict(name='Leo', description='', pictures=(3, 3))])

    def test_page_prompt(self):
        from freevideo_engine.ltx_prompt import flatten
        text = (self.definitions() + ' setting: Harbour cafe: tables by the water. <Picture 4> shows the place.'
                ' prop: Red umbrella. <Picture 5> shows the object.\n\n<Subject 1> waves at <Subject 2> in the Harbour cafe.')
        # The action first, then how people, places and things look (LTX-2.3 reads the main action best first).
        self.assertEqual(flatten(text), 'Maya waves at Leo in the Harbour cafe. Maya: a woman with short red hair. '
                                        'Harbour cafe: tables by the water. Red umbrella.')

    def test_sectioned_prompt(self):
        from freevideo_engine.ltx_prompt import flatten
        text = (self.definitions() + '\ndetailed_description: [Shot 1] At 0:00, <Subject 1> laughs.\n'
                'overall_soundscape: gulls and waves.')
        self.assertEqual(flatten(text), 'Maya laughs. Maya: a woman with short red hair. Sound: Gulls and waves.')

    def test_mention_spaces_tidied(self):
        from freevideo_engine.ltx_prompt import flatten
        self.assertEqual(flatten('Mia sits in Harbour Cafe , then smiles . Rain falls.'),
                         'Mia sits in Harbour Cafe, then smiles. Rain falls.')
        self.assertTrue(flatten('He waits ... then waves.').startswith('He waits ... '))  # an ellipsis keeps its space

    def test_plain_prompts_unchanged(self):
        from freevideo_engine import ltx_cast
        from freevideo_engine.ltx_prompt import flatten
        for text in ('A tram crosses a bridge: at night.', 'The setting: a quiet street.', ''):
            self.assertEqual(ltx_cast.plain(text), ('', text))
        self.assertEqual(flatten('A tram crosses a bridge.'), 'A tram crosses a bridge.')

    def test_media(self):
        cards = [dict(kind='image', path='a.png', cast='c1'), dict(kind='image', path='b.png', cast='c1'),
                 dict(kind='audio', path='v.wav', cast='c1'), dict(kind='image', path='s.png', cast='c2', scene=True)]
        self.assertEqual(ltx_bridge.check_media({'references': cards, 'first': 'f.png'}),
                         {'first': 'f.png', 'cards': {'pictures': 3, 'voices': 1}})
        # One reference that is not from a card refuses the request, by name.
        Refusals.assertRefused(self, lambda: ltx_bridge.check_media({'references': cards + [dict(kind='image', path='x.png')]}),
                           'reference')

    def test_long_video_parts_keep_cards(self):
        from freevideo_engine.ltx_cast import without_cards
        value = dict(text='subject_definitions: <Subject 1> is Sam: a man in a navy blazer. <Picture 1> shows its '
                          'appearance.\n\n<Subject 1> walks along a beach. <Subject 1> smiles.', seconds=[9., 5.])
        with environment({video_model.ENV: 'ltx23'}):
            story, restore = without_cards(value)
            self.assertEqual(story['text'], 'Sam walks along a beach. Sam smiles.')
            self.assertEqual(story['seconds'], [9., 5.])
            parts = restore(['Sam walks along a beach.', 'Continuing from the previous moment. Sam smiles.'])
            from freevideo_engine.ltx_prompt import flatten
            self.assertEqual([flatten(part) for part in parts],
                             ['Sam walks along a beach. Sam: a man in a navy blazer.',
                              'Continuing from the previous moment. Sam: a man in a navy blazer. Sam smiles.'])
            self.assertIsNone(restore(None))
            plain = dict(text='A fox in snow.', seconds=[9., 5.])
            self.assertIs(without_cards(plain)[0], plain)
        with environment({}):  # H3 mode: the prompt model gets the prompt as before
            self.assertIs(without_cards(value)[0], value)
            self.assertEqual(without_cards(value)[1](['a']), ['a'])

    def test_autopilot_carries_cards_in_words(self):
        from freevideo_engine.agent import drama
        from freevideo_engine.ltx_cast import autopilot_shot
        from freevideo_engine.ltx_prompt import flatten
        play = {'characters': {'sam': {'name': 'Sam', 'card': 'c1'}}}
        shot = {'cast': ['sam'], 'lines': []}
        cards = {'c1': dict(id='c1', revision=1, description='a man in a navy blazer', voice=None,
                            images=[dict(label='front', media=dict(file='a.png'))])}
        text = 'integrated_multimodal_description: [Shot 1] Sam walks.\n\noverall_soundscape: Waves.'
        with environment({video_model.ENV: 'ltx23'}):
            resolved = drama.cast_references(play, autopilot_shot(shot), cards)
            self.assertEqual(resolved['references'], [])
            self.assertEqual(flatten(drama.with_cast(text, resolved)),
                             'Sam walks. Sam: a man in a navy blazer. Sound: Waves.')
            self.assertNotIn('first', shot)  # the shot itself is not changed
        with environment({}):  # H3 mode: the card's picture is a reference, as before
            self.assertIs(autopilot_shot(shot), shot)
            self.assertEqual(drama.cast_references(play, shot, cards)['references'][0]['file'], 'a.png')

    def test_autopilot_shot_brings_card_pictures_for_klein(self):
        # A fresh shot carries its people's card pictures, marked with the card, so klein draws its first frame.
        from unittest import mock
        from freevideo_engine import ltx_cast
        from freevideo_engine.agent import drama
        from freevideo_engine.ltx_prompt import flatten
        play = {'characters': {'sam': {'name': 'Sam', 'card': 'c1'}, 'mia': {'name': 'Mia', 'card': 'c2'}}}
        shot = {'cast': ['sam', 'mia'], 'lines': [dict(who='mia', text='Hi.')]}
        card = lambda identity, words: dict(id=identity, revision=1, description=words, voice=dict(clip=dict(file='v.wav')),
                                            images=[dict(label='front', media=dict(file=identity + '-front.png')),
                                                    dict(label='face', media=dict(file=identity + '-face.png'))])
        cards = {'c1': card('c1', 'a man in a navy blazer'), 'c2': card('c2', 'a woman with red hair')}
        text = 'integrated_multimodal_description: [Shot 1] Sam waves at Mia.\n\noverall_soundscape: Waves.'
        with environment({video_model.ENV: 'ltx23'}), mock.patch.object(ltx_cast, 'klein_frames', return_value=True):
            resolved = ltx_cast.autopilot_cast(drama.cast_references, play, shot, cards)
            self.assertEqual({row['cast'] for row in resolved['references']}, {'c1', 'c2'})
            self.assertTrue(all(row['file'].startswith(row['cast']) for row in resolved['references']))
            self.assertFalse(any(row['file'].endswith('.wav') for row in resolved['references']))  # no voices
            prompt = flatten(drama.ref2va(drama.with_cast(text, resolved), resolved))
            self.assertIn('a man in a navy blazer', prompt)
            self.assertIn('Sam waves at Mia', prompt)
            self.assertNotIn('<Subject', prompt)
            # Its own first frame, a continued shot, or no klein: words only, as before.
            for other, continues in ((dict(shot, first=dict(file='f.png')), False), (shot, True)):
                self.assertEqual(ltx_cast.autopilot_cast(drama.cast_references, play, other, cards, continues=continues)['references'], [])
            # A screenplay with card_frame false: every shot in words; the screenplay check takes only true or false.
            def paths(value):
                try:
                    drama.check(dict(play, shots=[dict(shot, id='a', action='x')], card_frame=value))
                except drama.Screenplay as error:
                    return [row['path'] for row in error.problems]
                return []
            self.assertNotIn('/card_frame', paths(False))
            self.assertIn('/card_frame', paths('no'))
            self.assertEqual(ltx_cast.autopilot_cast(drama.cast_references, dict(play, card_frame=False), shot, cards)['references'], [])
        with environment({video_model.ENV: 'ltx23'}), mock.patch.object(ltx_cast, 'klein_frames', return_value=False):
            self.assertEqual(ltx_cast.autopilot_cast(drama.cast_references, play, shot, cards)['references'], [])
        with environment({}):  # H3 mode: drama.cast_references unchanged, voices and all
            self.assertEqual(ltx_cast.autopilot_cast(drama.cast_references, play, shot, cards), drama.cast_references(play, shot, cards))

    def test_kept_pipeline_switches_kind(self):
        # Extend (keyframe pipeline, which has an audio scheduler) then a text-to-video request, and back.
        from freevideo_engine.ltx_worker import switch

        class Text:
            def __init__(self, scheduler, vae):
                self.components = dict(scheduler=scheduler, vae=vae)

        class Keyframes:
            def __init__(self, scheduler, vae, audio_scheduler=None):
                self.components = dict(scheduler=scheduler, vae=vae, audio_scheduler=audio_scheduler)

        text = switch(Keyframes('s', 'v', 'a'), Text)
        self.assertEqual((type(text), text.components), (Text, dict(scheduler='s', vae='v')))
        self.assertEqual(switch(text, Keyframes).components, dict(scheduler='s', vae='v', audio_scheduler=None))

    def test_card_requests_have_text_lengths(self):
        with environment({video_model.ENV: 'ltx23'}):
            cards, text = (ltx_capabilities.build(task=task, size=(960, 544)) for task in ('ref2va', 't2va'))
            self.assertEqual(cards['status'], 'ready')
            self.assertEqual(cards['tiers'], text['tiers'])

    def test_export_keeps_card_marks(self):
        import tempfile
        from freevideo_engine.comfy_media import export
        assets = {'references': [dict(kind='image', path='a.png', cast='c1', scene=True)]}
        with tempfile.TemporaryDirectory() as run:
            with environment({video_model.ENV: 'ltx23'}):
                self.assertEqual(export(run, {'frames': 73}, assets=assets)['media']['references'],
                                 [dict(kind='image', path='a.png', cast='c1', scene=True)])
            with environment({}):  # H3 mode: the engine's request carries no marks, as before
                self.assertEqual(export(run, {'frames': 73}, assets=assets)['media']['references'],
                                 [dict(kind='image', path='a.png')])

    def test_page_settings(self):
        with environment({video_model.ENV: 'ltx23'}):
            self.assertIs(ltx_capabilities.page_settings()['cards'], True)
        with environment({}):
            self.assertNotIn('cards', ltx_capabilities.page_settings())

    def test_first_frame_button(self):
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        script = '\n'.join(line for line in script.split('\n') if not line.startswith('import '))
        code = script.split('// The button a card')[0].replace('export ', '') + '\nconsole.log(JSON.stringify(%s))' % (
            '[firstFramePicture({images: [{label: "sheet", media: {file: "s.png"}}, {label: "face", media: {file: "f.png"}},'
            ' {label: "front", media: {file: "w.png"}}]}), firstFramePicture({images: [{label: "face", media: {file: "f.png"}}]}),'
            ' firstFramePicture({images: [{label: "sheet", media: {file: "s.png"}}]}), firstFramePicture(null),'
            ' withFirstFrame([{file: "a.png", role: "first"}, {file: "c.png", role: "reference", cast: {id: "c1"}}], "w.png")]')
        result = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(result, ['w.png', 'f.png', None, None,
                                  [{'file': 'c.png', 'role': 'reference', 'cast': {'id': 'c1'}},
                                   {'file': 'w.png', 'role': 'first', 'enabled': True}]])

    def test_edited_card_words(self):
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        mention = (PACKAGE.parent / 'web' / 'cast_mention.js').read_text(encoding='utf-8')
        code = mention.replace('export ', '') + script.split('// The media list with each card')[1].split('\n', 1)[1].replace('export ', '') + (
            '\nconst cards = {c1: {name: "Sam", description: "a man in a blazer"}, c2: {name: "Bo", description: ""}};'
            '\nconst library = () => ({get: async id => { if (!cards[id]) throw new Error("gone"); return cards[id]; }});'
            '\nconst rows = [{file: "a.png", role: "reference", cast: {id: "c1", name: "Sam", description: ""}},'
            ' {file: "b.png", role: "reference", cast: {id: "c3", name: "Al"}}, {file: "f.png", role: "first"}];'
            '\nPromise.all([withCardWords(rows, library), withCardWords([{file: "b", role: "reference",'
            ' cast: {id: "c2", name: "Bo"}}], library)]).then(r => console.log(JSON.stringify(r)));')
        result = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(result, [[{'file': 'a.png', 'role': 'reference', 'cast': {'id': 'c1', 'name': 'Sam', 'description': 'a man in a blazer'}},
                                   {'file': 'b.png', 'role': 'reference', 'cast': {'id': 'c3', 'name': 'Al'}},
                                   {'file': 'f.png', 'role': 'first'}], None])

    def test_edited_card_pictures(self):
        # An umbrella card given a closed picture still sent the open one: the mention had copied the old picture.
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        mention = (PACKAGE.parent / 'web' / 'cast_mention.js').read_text(encoding='utf-8')
        code = mention.replace('export ', '') + script.split('// The media list with each card')[1].split('\n', 1)[1].replace('export ', '') + (
            '\nconst picture = (file, label = "front") => ({label, media: {file}});'
            '\nconst cards = {u: {id: "u", kind: "prop", name: "Umbrella", description: "closed", images: [picture("closed.png", "other")]},'
            ' m: {id: "m", name: "Mia", description: "red hair", images: [picture("sheet2.png", "sheet"), picture("front2.png")]},'
            ' k: {id: "k", name: "Kit", description: "", images: [picture("kit.png")]}};'
            '\nconst library = () => ({get: async id => cards[id]});'
            '\nconst umbrella = withPictureRecord(withCharacter([], {...cards.u, description: "open", images: [picture("open.png", "other")]}), "u");'
            '\nconst mia = withPictureRecord(withCharacter([], {...cards.m, images: [picture("sheet1.png", "sheet"), picture("front1.png")]}), "m")'
            '.map((row, index) => index ? {...row, enabled: false} : row);'
            '\nconst kit = withPictureRecord(withCharacter([], cards.k), "k").map(row => ({...row, file: "kit-cropped.png"}));'
            '\nconst old = [{file: "old.png", role: "reference", cast: {id: "k", name: "Kit", description: ""}}];'
            '\nPromise.all([withCardWords([{file: "f.png", role: "first"}, ...umbrella], library),'
            ' withCardWords(mia, library), withCardWords(kit, library), withCardWords(old, library)])'
            '.then(r => console.log(JSON.stringify(r)));')
        umbrella, mia, kit, old = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        self.assertEqual([row['file'] for row in umbrella], ['f.png', 'closed.png'])
        self.assertEqual(umbrella[1]['cast'], {'id': 'u', 'name': 'Umbrella', 'description': 'closed', 'prop': True,
                                               'pictures': ['closed.png']})
        # The first picture row's settings are kept for the card's new pictures.
        self.assertEqual([(row['file'], row['enabled']) for row in mia], [('sheet2.png', True), ('front2.png', True)])
        self.assertIsNone(kit)  # cropped here, the card's pictures unchanged: kept
        self.assertEqual([row['file'] for row in old], ['kit.png'])  # from before the record: follows the card

    def test_unmentioned_cards_leave_the_media_list(self):
        # Rows of cards whose @ mention was deleted counted toward "Up to 3 characters" and are not used in LTX mode.
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        mention = (PACKAGE.parent / 'web' / 'cast_mention.js').read_text(encoding='utf-8')
        code = mention.replace('export ', '') + script.split('// The media list with each card')[1].split('\n', 1)[1].replace('export ', '') + (
            '\nconst card = (id, name, extra = {}) => ({file: id + ".png", role: "reference", cast: {id, name}, ...extra});'
            '\nconst rows = [{file: "first.png", role: "first"}, card("m", "Mia"), card("m", "Mia"), card("t", "Theo"),'
            ' card("s", "Sam"), card("o", "Bo", {enabled: false}), card("p", "Pip"), {file: "up.png", role: "reference"}];'
            '\nconsole.log(JSON.stringify([withoutUnmentioned(rows, "@Mia waves.", new Map([["p", "Pip"]])),'
            ' withoutUnmentioned(rows, "@Mia and @Theo and @Sam and @Pip."), withoutUnmentioned([], "")]));')
        kept, none, empty = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        # Theo and Sam go; Mia (mentioned), Pip (being typed), Bo (turned off), the first frame and the upload stay.
        self.assertEqual([row['file'] for row in kept], ['first.png', 'm.png', 'm.png', 'o.png', 'p.png', 'up.png'])
        self.assertIsNone(none)
        self.assertIsNone(empty)

    def test_renamed_card_renames_its_mentions(self):
        # A card renamed after its @ mention: the rows take the new name, and the prompt's @Photo Test becomes @Daniel,
        # or "@Daniel (2)" when another card in the list is already Daniel.
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        mention = (PACKAGE.parent / 'web' / 'cast_mention.js').read_text(encoding='utf-8')
        code = mention.replace('export ', '') + script.split('// The media list with each card')[1].split('\n', 1)[1].replace('export ', '') + (
            '\nconst cards = {c1: {name: "Daniel", description: "a man"}, c2: {name: "Daniel", description: "a boy"},'
            ' c3: {name: "Mia", description: "a woman"}};'
            '\nconst library = () => ({get: async id => cards[id]});'
            '\nconst alone = [{file: "a.png", role: "reference", cast: {id: "c1", name: "Photo Test", description: "a man"}},'
            ' {file: "a2.png", role: "reference", cast: {id: "c1", name: "Photo Test", description: "a man"}},'
            ' {file: "m.png", role: "reference", cast: {id: "c3", name: "Mia", description: "a woman"}}];'
            '\nconst both = [...alone, {file: "d.png", role: "reference", cast: {id: "c2", name: "Daniel", description: "a boy"}}];'
            '\nconst text = "@Photo Test waves at @Mia. Photo Test smiles. @Daniel runs.";'
            '\nPromise.all([withCardWords(alone, library), withCardWords(both, library)]).then(([one, two]) => console.log('
            'JSON.stringify([one.map(row => row.cast), renamedMentions(text, alone, one), renamedMentions(text, both, two),'
            ' renamedMentions("No mention.", alone, one)])));')
        result = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        rows, alone, both, plain = result
        self.assertEqual(rows, [{'id': 'c1', 'name': 'Daniel', 'description': 'a man'}] * 2
                         + [{'id': 'c3', 'name': 'Mia', 'description': 'a woman'}])
        # The words "Photo Test" outside a mention are the user's own and stay.
        self.assertEqual(alone, '@Daniel waves at @Mia. Photo Test smiles. @Daniel runs.')
        self.assertEqual(both, '@Daniel (2) waves at @Mia. Photo Test smiles. @Daniel runs.')
        self.assertEqual(plain, 'No mention.')

    def test_title_of_a_card_prompt(self):
        # The library's title for a work: the scene's words, not "subject_definitions: <Su…".
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (PACKAGE.parent / 'web' / 'ltx_cards.js').read_text(encoding='utf-8')
        code = script.split('// A saved prompt as the title')[1].split('\n', 1)[1].split('// The media list')[0].replace('export ', '')
        prompts = ['subject_definitions: <Subject 1> is sam: a man in a blazer. <Subject 2> is Bo: a dog.\n\n'
                   'integrated_multimodal_description: [Shot 1] <Subject 1> walks <Subject 2> by the sea.\n\n'
                   'overall_soundscape: Waves.',
                   'subject_definitions: <Subject 1> is Sam: a man.\n\n<Subject 1> waves.',
                   'A fox in snow.', None]
        code += '\nconsole.log(JSON.stringify(%s.map(readablePrompt)))' % json.dumps(prompts)
        result = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(result, ['Sam walks Bo by the sea.', 'Sam waves.', 'A fox in snow.', ''])


class Prompt(unittest.TestCase):
    def test_sound_sections_are_kept(self):
        from freevideo_engine.ltx_prompt import flatten
        text = ('integrated_multimodal_description: [Shot 1] At 0:00, a tram crosses a bridge.\n'
                'overall_soundscape: A soft bell and wheels on rails.\nnon_diegetic_music: N/A')
        self.assertEqual(flatten(text), 'A tram crosses a bridge. Sound: A soft bell and wheels on rails.')
        self.assertEqual(flatten('A fox in snow.'), 'A fox in snow.')

    def test_words_forbidding_text_are_taken_out(self):
        # Naming subtitles, even to forbid them, makes LTX-2.3 Distilled draw garbled captions.
        from freevideo_engine.ltx_prompt import flatten
        autopilot = ('integrated_multimodal_description: [Shot 1] Sam walks toward the door. Slow pan following Sam to the '
                     'right No subtitles, no on-screen text.\n\noverall_soundscape: Footsteps, café ambience\n\nnon_diegetic_music: N/A')
        self.assertEqual(flatten(autopilot), 'Sam walks toward the door. Slow pan following Sam to the right. '
                                             'Sound: Footsteps, café ambience.')
        self.assertEqual(flatten('A neon sign. No subtitles or captions.'), 'A neon sign.')
        self.assertEqual(flatten('The logo fades. Hold the last frame; no subtitles, no glitches, no extra text.'),
                         'The logo fades. Hold the last frame.')
        self.assertEqual(flatten('A clean frame with no subtitles or captions, the sea at dawn.'), 'A clean frame, the sea at dawn.')
        # Text the picture should show, and other "no" sentences, stay.
        self.assertEqual(flatten('A neon sign reads "OPEN". No people. No words are spoken.'),
                         'A neon sign reads "OPEN". No people. No words are spoken.')


class AssistantWords(unittest.TestCase):
    """The MCP server tells an assistant about LTX-2.3, not MiniMax H3, when the server's status says LTX-2.3."""

    def server(self, status):
        import io
        from freevideo_engine.agent import mcp

        class Client:
            root = None
            name = None

            def capabilities(self):
                if isinstance(status, Exception):
                    raise status
                return status

            def hello(self, via):
                return {}
        return mcp.Server(Client(), out=io.StringIO())

    def talk(self, status):
        import json
        server = self.server(status)
        hello = server.dispatch(None, 'initialize', {'protocolVersion': '2025-06-18', 'clientInfo': {'name': 'test'}})
        tools = server.dispatch(None, 'tools/list', {})['tools']
        resources = server.dispatch(None, 'resources/list', {})['resources']
        return hello['instructions'], json.dumps(tools), json.dumps(resources)

    def test_ltx_mode_words(self):
        instructions, tools, resources = self.talk({'ready': True, 'video_model': 'ltx23'})
        self.assertIn('LTX-2.3', instructions)
        self.assertNotIn('MiniMax H3)', instructions)
        self.assertNotIn('H3 prompt', tools)
        self.assertNotIn('H3', resources)
        self.assertIn('LTX-2.3', tools)
        # H3 is named only where the picture tool says H3 Image is off.
        import json
        for tool in json.loads(tools):
            text = json.dumps(tool)
            if tool['name'] != 'freevideo_generate_image':
                self.assertNotIn('H3', text, tool['name'])
        picture = next(t for t in json.loads(tools) if t['name'] == 'freevideo_generate_image')
        self.assertIn('off in this mode', picture['inputSchema']['properties']['model']['description'])
        self.assertNotIn('H3', picture['inputSchema']['properties']['tier']['description'])
        # Cards: klein's first frame from pictures that name their card, and how to turn it off.
        for words in ('FLUX.2 [klein]', '"cast": card ID', 'card_frame false', '"card_frame": false'):
            self.assertIn(words, instructions)
        generate = next(t for t in json.loads(tools) if t['name'] == 'freevideo_generate')
        self.assertIn('card_frame', json.dumps(generate))
        self.assertNotIn('no reference pictures, clips or voices:', instructions)

    def test_h3_words_stay_without_the_field(self):
        from freevideo_engine.agent import mcp
        for status in ({'ready': True}, RuntimeError('server down')):
            instructions, tools, _ = self.talk(status)
            self.assertTrue(instructions.startswith(mcp.INSTRUCTIONS))
            self.assertIn('an H3 prompt', tools)

    def test_guide_caption_tip(self):
        from freevideo_engine.agent.guide import GUIDE
        from freevideo_engine.agent.open_words import guide
        with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': 'ltx23'}):
            tips = ' '.join(guide(GUIDE)['dialogue'])
            self.assertNotIn('end the description with', tips)
            self.assertIn('do not write "No subtitles"', tips)
        with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': ''}):
            self.assertIs(guide(GUIDE), GUIDE)

    def test_status_names_the_open_model(self):
        from freevideo_engine.agent import routes
        with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': 'ltx23'}):
            self.assertEqual(routes._open_model(), {'video_model': 'ltx23'})
        with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': ''}):
            self.assertEqual(routes._open_model(), {})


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
    ALLOWED = {'adaptive', 'agent.schema', 'chain_plan', 'comfy_bridge', 'comfy_capabilities', 'comfy_continuation',
               'comfy_environment', 'comfy_metadata', 'comfy_progress', 'gpu_pool', 'locking', 'ltx_bridge',
               'ltx_cast', 'ltx_devices', 'ltx_generate', 'ltx_lora', 'ltx_resident', 'ltx_worker', 'lora_check', 'lora_triggers',
               'ltx_geometry', 'ltx_prompt', 'monitoring', 'private_refs', 'processes', 'prompt_vlm.receipt',
               'sampling_progress', 'video_model', 'wan_capabilities', 'wan_generate', 'wan_prompt', 'wan_worker',
               # The card first frame: klein (its own checks are in Klein) and the vendored diffusers' folder name.
               'ltx_card_frame', 'image_gen', 'image_gen.klein', 'paths',
               # Setup's LTX-2.3 download (ltx_pack): the picture models' transfer and its plumbing, given only
               # LTX's own catalog (ltx_pack.json; LtxSetup checks it names no H3 / VDN file).
               'ltx_pack', 'network', 'disk_space', 'depth_reference', 'image_gen.image_pack',
               # The installation folder, where ltx_devices keeps the second card chosen in Settings (standard library only).
               'system',
               # LTX's own time estimate, for the page's percent (ltx_bridge.LtxProgress).
               'ltx_capabilities',
               # Only its file name: klein's opening frame is shown as the page's frame preview.
               'frame_preview'}
    MODULES = ('ltx_bridge.py', 'ltx_generate.py', 'ltx_geometry.py', 'ltx_capabilities.py', 'ltx_prompt.py',
               'ltx_worker.py', 'ltx_devices.py', 'ltx_resident.py', 'ltx_provision.py', 'ltx_lora.py', 'ltx_cast.py',
               'ltx_card_frame.py', 'ltx_pack.py')

    def test_card_frame_adds_only_diffusers(self):
        # ltx_card_frame takes only paths.vdn_root (a folder) and puts only <it>/diffusers/src on the path, not the
        # VDN code.
        tree = ast.parse((PACKAGE / 'ltx_card_frame.py').read_text(encoding='utf-8'))
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'paths'
                 for alias in node.names}
        self.assertEqual(names, {'vdn_root'})
        self.assertIn("vdn_root().resolve() / 'diffusers' / 'src'", (PACKAGE / 'ltx_card_frame.py').read_text(encoding='utf-8'))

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
        self.assertLessEqual(names, {'LTX2Pipeline', 'LTX2ImageToVideoPipeline', 'LTX2ConditionPipeline',
                                      'LTX2VideoTransformer3DModel'})


class Klein(unittest.TestCase):
    """FLUX.2 [klein] 4B (Apache-2.0) makes card pictures in LTX-2.3 mode only; H3 and Wan modes never list or run it."""
    KLEIN = 'flux2-klein-4b'

    def test_installed_from_the_images_page(self):
        # FreeVideo's picture-model downloader fetches klein as its own group: the pinned files, both sources, the
        # hashes klein checks, a notice of its licence; the service starts it in LTX-2.3 mode only.
        from freevideo_engine.image_gen import image_pack, klein, service
        rows = image_pack.rows(group=image_pack.KLEIN_GROUP)
        self.assertEqual([(row['file'], row['bytes'], row['sha256']) for row in rows],
                         [(klein.FOLDER + '/' + name, size, sha) for name, size, sha in klein.FILES])
        for row in rows:
            self.assertEqual((row['repo'], row['revision'], row['model_id']), (klein.REPO, klein.REVISION, klein.KLEIN))
            self.assertEqual({source['id'] for source in row['sources']}, {'official', 'hf-mirror', 'modelscope'})
            self.assertIn(klein.REVISION, row['sources'][0]['url'])
        self.assertIn(b'Apache License', image_pack.NOTICES[image_pack.KLEIN_GROUP][1])
        # The Qwen-Image group (H3 mode's default download) does not take klein's files.
        self.assertFalse(any(row['file'].startswith(klein.FOLDER) for row in image_pack.rows()))
        engine = service.Service.__new__(service.Service)
        engine.installation = lambda: ('engine', {'model_root': '/nowhere'})
        for mode in ({}, {video_model.ENV: 'wan22'}):
            with environment(mode), self.assertRaises(ValueError):
                engine.pack_action('install', model=self.KLEIN)
        # Its row shows the download as the page draws it (image_view_models.js modelState).
        with environment(LTX):
            going = dict(state='running', done=5, total=10, bytes_per_second=1)
            row = service.wan_license_rows([], '/nowhere', klein_install=dict(downloading=True, bytes_done=5, install=going))[-1]
            self.assertEqual((row['downloading'], row['install'], row['bytes_done']), (True, going, 5))

    def test_listed_only_in_ltx_mode(self):
        from freevideo_engine.image_gen import service
        rows = [dict(id='minimax-h3-image', ready=True), dict(id='moss-image-sft', ready=True)]
        with environment(LTX):
            listed = service.wan_license_rows(list(rows), '/nowhere')
            self.assertEqual([row['id'] for row in listed], ['moss-image-sft', self.KLEIN])
            self.assertEqual(listed[-1]['license'], 'Apache-2.0')
            self.assertFalse(listed[-1]['ready'])
            self.assertEqual(listed[-1]['unavailable_reason'], 'not_installed')
        with environment({video_model.ENV: 'wan22'}):
            self.assertNotIn(self.KLEIN, [row['id'] for row in service.wan_license_rows(list(rows), '/nowhere')])
        with environment({}):
            self.assertEqual(service.wan_license_rows(list(rows), '/nowhere'), rows)

    def test_refused_outside_ltx_mode(self):
        from freevideo_engine.image_gen import image_model, service
        with environment(LTX):
            self.assertIsNone(service.wan_license_refusal(self.KLEIN))
            self.assertTrue(image_model.known(self.KLEIN))
        for values in ({}, {video_model.ENV: 'wan22'}):
            with environment(values):
                self.assertEqual(service.wan_license_refusal(self.KLEIN), 'model_unavailable')
                self.assertFalse(image_model.known(self.KLEIN))

    def test_chosen_when_ready_in_ltx_mode(self):
        from freevideo_engine.image_gen import image_model
        info = dict(models=[dict(id='moss-image-sft', ready=True), dict(id=self.KLEIN, ready=True)])
        with environment(LTX):
            self.assertEqual(image_model.choose(info, 'moss-image-sft'), self.KLEIN)
            self.assertEqual(image_model.choose(dict(models=[dict(id='moss-image-sft', ready=True),
                                                             dict(id=self.KLEIN, ready=False)])), 'moss-image-sft')
        with environment({}):
            self.assertEqual(image_model.choose(info), 'moss-image-sft')    # an unknown row is not chosen

    def test_request_checks_and_words(self):
        from freevideo_engine.image_gen import klein
        self.assertEqual(klein.words('<Picture 1> is the photo, < Picture 2 > the face.'), 'image 1 is the photo, image 2 the face.')
        self.assertEqual(klein.words('The age, hairstyle, glasses and accessories match image 1; hairline, glasses, accessories '
                                     'and the collar; bare eyes, no glasses. He wears round glasses.'),
                         'The age, hairstyle, accessories match image 1; hairline, accessories and the collar; bare eyes. '
                         'He wears round glasses.')
        klein.check_request(dict(images=['a', 'b']), [960, 544])
        for value, size, code in ((dict(), [128, 544], 'invalid_dimensions'), (dict(), [960, 4096], 'invalid_dimensions'),
                                  (dict(loras=[{'name': 'x'}]), [960, 544], 'invalid_request'),
                                  (dict(layout=[]), [960, 544], 'invalid_request'),
                                  (dict(images=list('abcde')), [960, 544], 'too_many_images')):
            with self.subTest(code=code), self.assertRaises(ValueError) as caught:
                klein.check_request(value, size)
            self.assertEqual(str(caught.exception), code)

    def test_retried_only_when_short_of_memory(self):
        from freevideo_engine.image_gen.klein import short_of_memory
        self.assertTrue(short_of_memory(RuntimeError('cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDART')))
        self.assertTrue(short_of_memory(RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')))
        self.assertFalse(short_of_memory(RuntimeError('mat1 and mat2 shapes cannot be multiplied')))

    def test_pinned_files(self):
        from freevideo_engine.image_gen import klein
        self.assertEqual(len(klein.REVISION), 40)
        self.assertEqual(klein.TOTAL_BYTES, 15980141329)
        self.assertNotIn('flux-2-klein-4b.safetensors', [name for name, _, _ in klein.FILES])   # the single-file copy
        self.assertTrue(all(len(sha) == 64 for _, _, sha in klein.FILES))

    def test_imports_no_h3(self):
        tree = ast.parse((PACKAGE / 'image_gen' / 'klein.py').read_text(encoding='utf-8'))
        modules = {node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertFalse([m for m in modules if 'vdn' in m.lower() or 'h3' in m.lower() or 'minimax' in m.lower()])
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'diffusers'
                 for alias in node.names}
        self.assertEqual(names, {'Flux2KleinPipeline'})

    def test_card_views_name_klein(self):
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        code = ("const m = await import(%s);"
                "const info = {models: [{id: 'flux2-klein-4b', ready: true}, {id: 'qwen-image-2.1-turbo', ready: true}]};"
                "const face = m.photoFaceModel(info);"
                "const photo = m.photoPlan([{view: 'front', width: 832, height: 1472}], '', {faceModel: face});"
                "const ai = m.aiPlan([], 'a man', {faceModel: face});"
                "console.log(JSON.stringify({face, photo: photo.map(v => v.model), ai: ai.map(v => v.model),"
                " h3words: photo.some(v => /[一-鿿]/.test(v.prompt)),"
                " qwen: m.photoFaceModel({models: [{id: 'qwen-image-2.1-turbo', ready: true}]})}));"
                ) % json.dumps((PACKAGE.parent / 'web' / 'cast_generate.js').as_uri())
        result = json.loads(subprocess.run([node, '--input-type=module', '-e', code], capture_output=True, text=True,
                                           check=True).stdout)
        self.assertEqual(result, dict(face=self.KLEIN, photo=[self.KLEIN] * 4, ai=[self.KLEIN] * 4, h3words=False,
                                      qwen='qwen-image-2.1-turbo'))


    def test_described_cards_name_nothing_absent(self):
        # A card saved with no words is described by Qwen3-VL (cast_describe.js); "no glasses" and the like are cut,
        # because naming something makes a video model draw it.
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        code = ("const m = await import(%s); console.log(JSON.stringify(["
                "'A man with short hair, stubble, and no glasses wears a navy suit.',"
                "'a woman with red hair, no facial hair, wearing a green coat.',"
                "'a man with no visible facial hair wearing a coat.'].map(m.cleanDescription)));"
                ) % json.dumps((PACKAGE.parent / 'web' / 'cast_describe.js').as_uri())
        out = subprocess.run([node, '--input-type=module', '-e', code], capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(out.stdout), ['A man with short hair, stubble, wears a navy suit.',
                                                  'a woman with red hair, wearing a green coat.', 'a man wearing a coat.'])

    def test_ai_views_keep_their_words(self):
        # The card dialog keeps the AI views' words as the card's description when it has none (cast_library.js).
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        code = ("const m = await import(%s); const states = [];"
                "const client = {castViews: async () => [{view: 'front', width: 832, height: 1472}],"
                " info: async () => ({models: [{id: 'flux2-klein-4b', ready: true}]}), generate: () => new Promise(() => {}),"
                " status: async () => ({}), cancel: async () => {}};"
                "const g = m.createCastGenerator({client, onChange: s => states.push(s)});"
                "g.start('a woman with red hair', {source: 'ai'}); await new Promise(r => setTimeout(r, 50));"
                "console.log(JSON.stringify(g.state().description)); process.exit(0);"
                ) % json.dumps((PACKAGE.parent / 'web' / 'cast_generate.js').as_uri())
        result = json.loads(subprocess.run([node, '--input-type=module', '-e', code], capture_output=True, text=True,
                                           check=True).stdout)
        self.assertEqual(result, 'a woman with red hair')


    def test_stop_keeps_finished_pictures(self):
        # Stop in the card dialog keeps the pictures already made; Generate again makes only the missing ones.
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        code = ("const m = await import(%s); const sent = [], discarded = []; let open = false;"
                "const client = {castViews: async () => [{view: 'other', width: 1024, height: 576, prompt: 'a harbour'}],"
                " info: async () => ({models: [{id: 'flux2-klein-4b', ready: true}]}),"
                " generate: async () => { sent.push(sent.length + 1); return {job: sent.length}; },"
                " status: async job => job === 1 || (open && job > 2) ? {state: 'done', file: 'pic' + job + '.jpg'} : {state: 'running', fraction: .3},"
                " cancel: async () => ({})};"
                "const g = m.createCastGenerator({client, kind: 'setting', schedule: f => setTimeout(f, 1), unschedule: clearTimeout,"
                " onDiscard: f => discarded.push(f)});"
                "const wait = () => new Promise(r => setTimeout(r, 400));"
                "g.start('a harbour'); await wait(); await g.stop();"
                "const stopped = g.state().pictures.map(r => r.file);"
                "open = true; g.start('a harbour'); await wait();"
                "console.log(JSON.stringify({stopped, after: g.state().pictures.map(r => r.file), sent: sent.length, discarded}));"
                "process.exit(0);"
                ) % json.dumps((PACKAGE.parent / 'web' / 'cast_generate.js').as_uri())
        result = json.loads(subprocess.run([node, '--input-type=module', '-e', code], capture_output=True, text=True,
                                           check=True).stdout)
        self.assertEqual(result['stopped'], ['pic1.jpg', '', ''])
        self.assertEqual(result['after'], ['pic1.jpg', 'pic3.jpg', 'pic4.jpg'])
        self.assertEqual((result['sent'], result['discarded']), (4, []))


class WarmLease(unittest.TestCase):
    """The LTX warm-up starts no worker while the picture worker (or anything else) holds engine.lock."""

    def test_lease_taken(self):
        import tempfile
        from freevideo_engine.locking import runtime_lock
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'engine.lock'
            self.assertFalse(ltx_bridge.lease_taken(path))
            with runtime_lock(path, inherit=False):
                self.assertTrue(ltx_bridge.lease_taken(path))
            self.assertFalse(ltx_bridge.lease_taken(path))

    def test_warm_skips_while_held(self):
        from freevideo_engine import ltx_resident
        setup = ('root', {}, 'python', 'model', {'FREEVIDEO_LOCK_PATH': 'x'}, None)
        with mock.patch.object(ltx_bridge, 'worker_setup', return_value=setup),                 mock.patch.object(ltx_bridge, 'lease_taken', return_value=True),                 mock.patch.object(ltx_resident, 'keep_seconds', return_value=600),                 mock.patch.object(ltx_resident.KEPT, 'alive', return_value=False),                 mock.patch.object(ltx_resident.KEPT, 'preload') as preload:
            self.assertEqual(ltx_bridge.warm(), dict(warm='skipped', reason='lease_busy'))
        preload.assert_not_called()


class StillProps(unittest.TestCase):
    """klein's opening still: objects the shot never names are dropped; a prop card the form left out is placed."""
    SHOT = 'Anna sits at a table in Harbour Cafe, then opens her Yellow Umbrella as rain begins to fall.'

    def form(self, things='an espresso cup on a saucer on the table', holds='nothing'):
        return {'place': 'Harbour Cafe table', 'things': things, 'others': 'nobody',
                'people': [{'name': 'Anna', 'pose': 'sitting', 'left hand': 'on the table', 'right hand': 'at the side',
                            'holds': holds}]}

    def test_unnamed_thing_dropped_and_prop_placed(self):
        from freevideo_engine.ltx_card_frame import still_sentence
        text = still_sentence(self.form(), shot=self.SHOT, props=['Yellow Umbrella'])
        self.assertNotIn('espresso', text)
        self.assertIn('Anna: sitting, left hand on the table, the two hands apart, holding the Yellow Umbrella, '
                      'not yet opened or used.', text)
        self.assertNotIn('at the side', text)

    def test_prop_on_the_table_when_hands_are_not_free(self):
        from freevideo_engine.ltx_card_frame import still_sentence
        busy = still_sentence(self.form(holds='a phone'), shot=self.SHOT, props=['Yellow Umbrella'])
        self.assertIn('In the scene: the Yellow Umbrella lying on the table, not yet opened or used.', busy)
        two = self.form()
        two['place'] = 'a beach'
        two['people'].append({'name': 'Tom', 'pose': 'standing', 'holds': 'nothing'})
        text = still_sentence(two, shot='Anna and Tom walk on a beach; she opens her Yellow Umbrella.',
                              props=['Yellow Umbrella'])
        self.assertIn('the Yellow Umbrella lying nearby', text)

    def test_prop_already_there_not_added_twice(self):
        from freevideo_engine.ltx_card_frame import still_sentence
        text = still_sentence(self.form('a closed yellow umbrella leaning on the chair'), shot=self.SHOT,
                              props=['Yellow Umbrella'])
        self.assertIn('a closed yellow umbrella leaning on the chair', text)
        self.assertNotIn('not yet opened', text)
        held = still_sentence(self.form('', holds='the yellow umbrella, closed'), shot=self.SHOT, props=['Yellow Umbrella'])
        self.assertNotIn('not yet opened', held)

    def test_without_shot_as_before(self):
        from freevideo_engine.ltx_card_frame import still_sentence
        self.assertIn('an espresso cup on a saucer on the table', still_sentence(self.form()))


class LtxPagePercent(unittest.TestCase):
    """The top bar's percent in LTX-2.3 mode: it was 0% to the end (no overall fraction in the messages)."""

    def test_rises_through_the_run(self):
        now = [0.]
        shape = lg.geometry(seconds=5)
        bar = ltx_bridge.LtxProgress(shape, 8, clock=lambda: now[0])
        seen = []

        def at(seconds, **message):
            now[0] = seconds
            value = bar.annotate(message)['overall']
            seen.append(value['fraction'])
            return value

        at(1, label='Preparing video')
        bar.configure(card_frame=True)
        at(60, label='Drawing the first frame from the cards (FLUX.2 [klein])')
        at(200, label='Loading video model')
        for step in range(9):
            at(260 + 15 * step, timing_phase='sampling', done=step, total=8)
        late = at(400, label='Decoding the video and its sound')
        self.assertEqual(seen, sorted(seen))  # never goes back
        self.assertTrue(0 < seen[0] < seen[1] < .99 and seen[-1] < 1)
        self.assertGreater(seen[-2], .8)
        self.assertGreaterEqual(late['remaining_seconds'], 2)
        self.assertEqual(at(420, phase='complete')['fraction'], 1.)


class OpeningFramePreview(unittest.TestCase):
    """klein's opening frame is shown in the player while the video is made (the page's frame preview)."""

    def test_written_as_one_frame_strip(self):
        from PIL import Image
        from freevideo_engine.comfy_bridge import preview_state
        from freevideo_engine.comfy_progress import REPORTS
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            Image.new('RGB', (1280, 720), (200, 180, 40)).save(run / 'card-first-frame.png')
            shown = ltx_bridge.opening_preview(run / 'card-first-frame.png', run, 8)
            self.assertEqual(preview_state(dict(shown)), shown)  # what the page accepts
            self.assertEqual((shown['frames'], shown['frame_width'], shown['frame_height']), (1, 640, 360))
            token = REPORTS.register(run / 'video.mp4')
            self.assertEqual(REPORTS.preview(token)[:2], bytes([0xFF, 0xD8]))  # a JPEG, served by /freevideo/frame-preview

    def test_missing_picture_gives_none(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(ltx_bridge.opening_preview(Path(folder) / 'none.png', folder, 8))

if __name__ == '__main__':
    unittest.main()


class CardFrame(unittest.TestCase):
    """klein draws a card video's first frame (ltx_card_frame)."""

    def card(self, root, identity, name, kind, files, description=''):
        import json
        folder = root / 'out' / 'FreeVideo' / '.agent' / 'jobs' / 'cast'
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        for label, file in files:
            path = root / 'in' / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')
            images.append(dict(label=label, media=dict(file=file)))
        (folder / (identity + '.json')).write_text(json.dumps(dict(card=dict(id=identity, name=name, kind=kind, description=description,
                                                                                images=images))), encoding='utf-8')

    def test_wanted_only_for_cards_without_a_frame(self):
        from freevideo_engine import ltx_card_frame as f
        cards = dict(cards=dict(pictures=2, voices=0))
        with mock.patch('freevideo_engine.image_gen.klein.ready', return_value=True):
            self.assertTrue(f.wanted(cards, None, {}))
            self.assertFalse(f.wanted(dict(cards, first='a.png'), None, {}))
            self.assertFalse(f.wanted(dict(cards, last='a.png'), None, {}))
            self.assertFalse(f.wanted(cards, 'previous.mp4', {}))
            self.assertFalse(f.wanted(cards, None, {f.ENV: '0'}))
            self.assertFalse(f.wanted({}, None, {}))
        with mock.patch('freevideo_engine.image_gen.klein.ready', return_value=False):
            self.assertFalse(f.wanted(cards, None, {}))

    def test_named_cards_front_then_face(self):
        import tempfile
        from freevideo_engine import ltx_card_frame as f
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Card uploads are all media.png, each in its own folder.
            self.card(root, 'cmia1', 'Mia', 'character', [('sheet', 'a1/media.png'), ('face', 'a2/media.png'),
                                                         ('front', 'a3/media.png'), ('back', 'a4/media.png')])
            self.card(root, 'csam1', 'Sam', 'character', [('front', 'b1/media.png')])
            self.card(root, 'cport', 'Harbour', 'setting', [('other', 'c1/media.png')])
            # The mention brought Mia's sheet and face; Sam's row is left from a deleted mention.
            rows = [dict(kind='image', path=str(root / 'in' / 'a1' / 'media.png'), cast='cmia1'),
                    dict(kind='image', path=str(root / 'in' / 'a2' / 'media.png'), cast='cmia1'),
                    dict(kind='image', path=str(root / 'in' / 'b1' / 'media.png'), cast='csam1'),
                    dict(kind='image', path=str(root / 'in' / 'c1' / 'media.png'), cast='cport')]
            prompt = ('subject_definitions: <Subject 1> is Mia: a woman. <Picture 1> shows its appearance. '
                      'setting: Harbour: boats.\n\n<Subject 1> waves. Sound of gulls.')
            chosen = f.pick(rows, root / 'out', prompt)
            self.assertEqual([(entry['name'], entry['label']) for entry in chosen],
                             [('Mia', 'front'), ('Harbour', 'other'), ('Mia', 'face')])
            self.assertEqual(Path(chosen[0]['path']), root / 'in' / 'a3' / 'media.png')
            words = f.prompt_for(prompt, chosen)
            self.assertIn('Mia is the person in image 1 and image 3', words)
            self.assertIn('The place is the one in image 2', words)
            self.assertIn('anyone else in the picture is a different person', words)
            self.assertNotIn('gulls', words)

    def test_renamed_card_found_by_its_description(self):
        # Renamed after its @ mention, the card is still "Photo Test" in the prompt; its description finds it.
        import tempfile
        from freevideo_engine import ltx_card_frame as f
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.card(root, 'cdan1', 'Daniel', 'character', [('front', 'd1/media.png')], 'A young man in a navy suit.')
            self.card(root, 'csam1', 'Sam', 'character', [('front', 'b1/media.png')], 'a man with a beard')
            rows = [dict(kind='image', path=str(root / 'in' / 'd1' / 'media.png'), cast='cdan1'),
                    dict(kind='image', path=str(root / 'in' / 'b1' / 'media.png'), cast='csam1')]
            prompt = ('subject_definitions: <Subject 1> is Photo Test: a young man in a navy suit. <Picture 1> shows '
                      'its appearance.\n\n<Subject 1> sits down. Samantha waves.')
            chosen = f.pick(rows, root / 'out', prompt)
            self.assertEqual([(entry['name'], entry['label']) for entry in chosen], [('Photo Test', 'front')])

    def test_still_moment_replaces_the_shot(self):
        # klein drew a whole shot's moments at once (three hands, a cup at the mouth and another on the saucer); it
        # draws the rest pose before the actions, made from a form, with no action verbs and each person named once.
        from freevideo_engine import ltx_card_frame as f
        chosen = [dict(name='Mia', kind='character', label='front')]
        prompt = 'subject_definitions: <Subject 1> is Mia: a woman in a green coat.\n\n<Subject 1> sips tea. Sound of rain.'
        self.assertEqual(f.picture_words(prompt), 'Mia: a woman in a green coat. Mia sips tea.')
        self.assertEqual(f.picture_words(prompt, cards=False), 'Mia sips tea.')
        self.assertEqual(f.descriptions(prompt), {'Mia': 'a woman in a green coat'})
        form = dict(place='a kitchen', things='a cup of tea on the table', others='nobody',
                    people=[dict(name='Mia', pose='sitting at the table', expression='calm', hands='on the table',
                                 holds='nothing')])
        still = f.still_sentence(form, f.descriptions(prompt))
        self.assertEqual(still, 'The place: a kitchen. In the scene: a cup of tea on the table. Mia (a woman in a green '
                                'coat): sitting at the table, calm, hands on the table, the two hands apart. Mia is alone in the foreground.')
        self.assertEqual(still.count('Mia ('), 1)
        words = f.prompt_for('', chosen, still=still)
        self.assertNotIn('sips', words)
        self.assertIn('A still moment', words)
        with_friend = f.still_sentence(dict(form, others='a passing friend'))
        self.assertIn('Also there: a passing friend, who looks nothing like Mia.', with_friend)
        self.assertEqual(f.still_sentence(dict(form, people=[])), '')
        self.assertEqual(f.still_sentence('not a form'), '')

    def test_still_hands_each_in_their_own_place_and_held_things_named_once(self):
        # Two people at a table: "both hands on the table, apart" was drawn clasped, and a cup on the table and in her
        # hand was drawn twice.
        from freevideo_engine import ltx_card_frame as f
        form = dict(place='a kitchen', things='a cup of tea on the table and a teapot on the counter', others='nobody',
                    people=[dict(name='Anna', pose='sitting', expression='friendly', **{'left hand': 'on the table',
                                 'right hand': 'holding the cup'}, holds='a cup of tea'),
                            dict(name='Dan', pose='sitting', expression='calm', **{'left hand': 'the left hand on the table',
                                 'right hand': 'on the knee'}, holds='nothing'),
                            dict(name='Bo', pose='standing', expression='calm', **{'left hand': 'at the side',
                                 'right hand': 'at the side'}, hands='at the sides, clasped together', holds='nothing')])
        self.assertEqual(f.still_sentence(form),
                         'The place: a kitchen. In the scene: a teapot on the counter. '
                         'Anna: sitting, friendly, left hand on the table, the two hands apart, holding a cup of tea. '
                         'Dan: sitting, calm, left hand on the table, right hand on the knee, the two hands apart. '
                         'Bo: standing, calm, hands at the sides, the two hands apart.')

    def test_people_get_plain_names_for_klein(self):
        from freevideo_engine import ltx_card_frame as f
        prompt = ('subject_definitions: <Subject 1> is Photo Test: a woman with red hair. <Subject 2> is Theo: an older '
                  'man with a grey beard. <Subject 3> is Bot 7: a robot.\n\nintegrated_multimodal_description: [Shot 1] '
                  'Anna waves; Photo Test hands Theo an umbrella near the Harbour; Bot 7 beeps.')
        chosen = [dict(name='Photo Test', kind='character', label='front', path='a'),
                  dict(name='Theo', kind='character', label='front', path='b'),
                  dict(name='Bot 7', kind='character', label=None, path='c'),
                  dict(name='Harbour', kind='setting', label=None, path='d'),
                  dict(name='Photo Test', kind='character', label='face', path='e')]
        words, named = f.stand_ins(prompt, chosen)
        # Anna is taken by the prompt; a description with no woman or man gets a neutral name; places keep theirs.
        self.assertEqual([entry['name'] for entry in named], ['Laura', 'Daniel', 'Alex', 'Harbour', 'Laura'])
        self.assertEqual([entry['path'] for entry in named], ['a', 'b', 'c', 'd', 'e'])
        self.assertIn('Anna waves; Laura hands Daniel an umbrella near the Harbour; Alex beeps.', words)
        self.assertIn('is Laura: a woman with red hair', words)
        self.assertNotIn('Photo Test', words)
        self.assertEqual(chosen[0]['name'], 'Photo Test')  # the caller's rows keep the real names

    def test_drawing_size(self):
        from freevideo_engine.ltx_card_frame import drawing_size
        self.assertEqual(drawing_size(960, 544), (1440, 816))
        self.assertEqual(drawing_size(544, 960), (816, 1440))
        self.assertEqual(drawing_size(1280, 704), (1280, 704))

    def test_bridge_falls_back_to_words(self):
        # A klein failure is said in the run and the video is made from the words, as before.
        source = (PACKAGE / 'ltx_bridge.py').read_text(encoding='utf-8')
        self.assertIn('ltx_card_frame.wanted(keys, continue_from, environment)', source)
        self.assertIn("state['card_frame'] = dict(error=str(error))", source)

    def test_references_share_a_pixel_budget(self):
        # Two cards' four pictures at full size beside the frame ran out of a 12 GB card.
        from freevideo_engine.ltx_card_frame import reference_pixels, REFERENCE_PIXELS
        frame = 1440 * 816
        self.assertEqual([reference_pixels(frame, count) for count in (0, 1, 2)], [REFERENCE_PIXELS] * 3)
        self.assertLess(reference_pixels(frame, 3), REFERENCE_PIXELS)
        self.assertLessEqual(frame + 4 * reference_pixels(frame, 4), 3.0e6)
        self.assertEqual(reference_pixels(3.5e6, 4), 256 * 256)

    def test_no_warm_up_while_klein_draws(self):
        # The Create panel's warm-up loaded the video model during a drawing and klein ran out of memory: a drawing
        # stops a warm-up that is loading, and new ones are skipped until klein is done, also when it fails.
        import tempfile
        from unittest import mock
        from freevideo_engine import ltx_bridge, ltx_card_frame as f, ltx_resident, processes
        seen = []

        class Klein:
            returncode = 1

            def poll(self):
                seen.append((f.DRAWING.is_set(), ltx_bridge.warm()))
                return 1

        with tempfile.TemporaryDirectory() as run, \
                mock.patch.object(f, 'pick', return_value=[dict(name='Mia', kind='character', label='front', path='a')]), \
                mock.patch.object(ltx_resident.KEPT, 'cancel_preload') as cancel, \
                mock.patch.object(ltx_resident, 'release') as release, \
                mock.patch.object(processes, 'popen', return_value=Klein()):
            with self.assertRaises(RuntimeError):
                f.draw('Mia waves.', [], dict(width=960, height=544), 1, run, output_directory=run, python='python',
                       source=run, environment={})
        cancel.assert_called_once_with('card first frame')
        release.assert_called_once_with('card first frame')
        self.assertEqual(seen[0], (True, dict(warm='skipped', reason='card_frame')))
        self.assertFalse(f.DRAWING.is_set())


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


    def test_max_quality_uses_setting(self):
        # Settings > Models "Max quality uses": the full model by default; the distilled one makes Max run like High.
        from freevideo_engine import ltx_devices as ld
        with tempfile.TemporaryDirectory() as folder:
            env = {'FREEVIDEO_HOME': folder}
            self.assertEqual(ld.max_model(env), 'full')
            ld.save_choice('off', env)
            ld.choose_max('distilled', env)
            self.assertEqual(ld.max_model(env), 'distilled')
            self.assertEqual(ld.saved_choice(env), 'off')  # the second card's choice is kept beside it
            self.assertEqual(ld.max_model(dict(env, FREEVIDEO_LTX_MAX_MODEL='full')), 'full')
            with self.assertRaises(ValueError):
                ld.choose_max('fast', env)
            self.assertEqual(lg.levels(ld.max_full(env)), dict(light=8, medium=8, high=8, max=8))
            self.assertFalse(lg.full_level('max', ld.max_full(env)))
            with mock.patch.dict(os.environ, env):
                os.environ.pop('FREEVIDEO_LTX_MAX_MODEL', None)
                self.assertEqual(ltx_capabilities._levels()['max'], 8)
                self.assertEqual(ltx_capabilities._full_levels(), [])
                ld.choose_max('full')
                self.assertEqual(ltx_capabilities._levels()['max'], lg.FULL_STEPS)
                self.assertEqual(ltx_capabilities._full_levels(), ['max'])


FAKE_WORKER = r'''
import json, sys
for line in sys.stdin:
    command = json.loads(line)
    if command.get('stop'):
        break
    request = json.loads(open(command['request'], encoding='utf-8').read())
    open(command['log'], 'a', encoding='utf-8').write('worker %d\n' % __import__('os').getpid())
    print(json.dumps(dict(request=command['request'], ok=request.get('ok', True))), flush=True)
    if not request.get('ok', True):
        break
'''


class KeptWorker(unittest.TestCase):
    """Phase 4: ltx_resident keeps one worker between videos and gives it up when it fails, idles or is asked to."""

    def setUp(self):
        import sys
        import tempfile
        from freevideo_engine import ltx_resident
        self.folder = Path(tempfile.mkdtemp())
        (self.folder / 'fake_worker.py').write_text(FAKE_WORKER, encoding='utf-8')
        patcher = mock.patch.object(ltx_resident, 'COMMAND', ('-B', str(self.folder / 'fake_worker.py')))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.kept = ltx_resident.Kept()
        self.addCleanup(self.kept.stop, 'test_end')
        self.python = sys.executable
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-x')

    def video(self, name, ok=True, env=None):
        import json
        request = self.folder / (name + '.json')
        request.write_text(json.dumps(dict(ok=ok)), encoding='utf-8')
        log = self.folder / (name + '.log')
        result = self.kept.run(self.python, self.folder, env or self.env, request, log, self.folder / 'worker.log',
                               lambda: None)
        return result, log.read_text(encoding='utf-8').split()[-1] if log.exists() else None

    def test_keeps_one_worker_between_videos(self):
        first, pid = self.video('a')
        second, again = self.video('b')
        self.assertTrue(first and second)
        self.assertEqual(pid, again)
        self.assertTrue(self.kept.status()['kept'])

    def test_failure_and_changed_settings_start_afresh(self):
        _, pid = self.video('a')
        ok, _ = self.video('b', ok=False)
        self.assertFalse(ok)
        self.assertFalse(self.kept.status()['kept'])
        _, after_failure = self.video('c')
        _, other_card = self.video('d', env=dict(self.env, CUDA_VISIBLE_DEVICES='GPU-y'))
        self.assertEqual(len({pid, after_failure, other_card}), 3)

    def test_release_when_idle_never_while_busy(self):
        self.assertEqual(self.kept.release()['reason'], 'nothing_held')
        self.video('a')
        self.kept.busy = True
        self.assertFalse(self.kept.release()['released'])
        self.kept.busy = False
        self.assertTrue(self.kept.release('picture')['released'])
        self.assertEqual(self.kept.status()['released'][-1]['reason'], 'picture')

    def preload(self, name='warm'):
        import json
        request = self.folder / (name + '.json')
        request.write_text(json.dumps(dict(ok=True)), encoding='utf-8')
        return self.kept.preload(self.python, self.folder, self.env, request, self.folder / (name + '.log'),
                                 self.folder / 'worker.log')

    def test_preload_starts_the_worker_a_video_then_uses(self):
        self.assertEqual(self.preload()['warm'], 'loading')
        process = self.kept.process
        ok, _ = self.video('a')
        self.assertTrue(ok)
        self.assertIs(self.kept.process, process)
        self.assertEqual(self.preload('again')['warm'], 'ready')

    def test_preload_never_in_the_way(self):
        self.kept.busy = 1
        self.assertEqual(self.preload()['reason'], 'busy')
        self.kept.busy = 0
        self.assertEqual(self.kept.cancel_preload()['warm'], 'none')

    def test_stop_ends_the_worker_at_once(self):
        self.video('a')
        process = self.kept.process
        self.kept.stop('cancelled')
        self.assertIsNotNone(process.poll())
        self.assertFalse(self.kept.status()['kept'])

    def test_a_videos_own_unload_keeps_the_worker(self):
        from types import SimpleNamespace
        from freevideo_engine import comfy_residency, ltx_resident
        calls = []
        memory = SimpleNamespace(free_memory=lambda required, device, *a, **k: None, get_free_memory=lambda d: 0)
        comfy_residency.install(memory)
        with environment(LTX), mock.patch.object(ltx_resident, 'release', lambda reason: calls.append(reason)),                 mock.patch.object(comfy_residency, 'release_image_worker', lambda: None):
            with comfy_residency.keep_engine_cache():
                memory.free_memory(1 << 30, 'cuda')
            self.assertEqual(calls, [])
            memory.free_memory(1 << 30, 'cuda')
            self.assertEqual(calls, ['comfy_model'])

    def test_keep_setting(self):
        from freevideo_engine.ltx_resident import keep_seconds
        self.assertEqual(keep_seconds({}), 900.)
        self.assertEqual(keep_seconds({'FREEVIDEO_LTX_KEEP_SECONDS': '0'}), 0.)
        self.assertEqual(keep_seconds({'FREEVIDEO_LTX_KEEP_SECONDS': 'soon'}), 900.)

    def test_release_hooks_only_in_ltx_mode(self):
        from freevideo_engine.comfy_residency import release_ltx
        with environment({}):
            self.assertIsNone(release_ltx('picture'))
        with environment(LTX):
            self.assertEqual(release_ltx('picture')['released'], False)


class KeptEncoder(unittest.TestCase):
    """Phase 4: a kept worker keeps Gemma in 4-bit on the second card when it can; otherwise the bf16 text encoder
    runs in its own process as before."""

    def choice(self, request=None, keep=True, cards=2, free=7 * 2 ** 30, env=None, bnb=True):
        from types import SimpleNamespace
        from freevideo_engine import ltx_worker
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: cards, mem_get_info=lambda i: (free, 8 << 30)))
        request = {'second_gpu': 'RTX 3060 Ti', 'model': 'models/ltx23/LTX'} if request is None else request
        with environment(env or {}), mock.patch.dict(ltx_worker.KEPT, clear=True), \
                mock.patch('importlib.util.find_spec', lambda name: object() if bnb else None):
            return ltx_worker.encoder_choice(request, torch, keep)

    def test_4bit_only_in_a_kept_worker_with_a_second_card_and_room(self):
        self.assertEqual(self.choice(), '4bit')
        self.assertEqual(self.choice(keep=False), 'full')
        self.assertEqual(self.choice(request={}), 'full')
        self.assertEqual(self.choice(cards=1), 'full')
        self.assertEqual(self.choice(free=5 * 2 ** 30), 'full')
        self.assertEqual(self.choice(bnb=False), 'full')
        self.assertEqual(self.choice(env={'FREEVIDEO_LTX_TEXT_ENCODER': 'full'}), 'full')

    def test_no_copy_yet_and_a_video_model_kept_uses_the_full_encoder(self):
        from freevideo_engine import ltx_worker
        with mock.patch.dict(ltx_worker.KEPT, {'pipe': object()}):
            from types import SimpleNamespace
            torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2,
                                                         mem_get_info=lambda i: (7 << 30, 8 << 30)))
            self.assertEqual(ltx_worker.encoder_choice({'second_gpu': 'x', 'model': 'nowhere/LTX'}, torch, True),
                             'full')

    def test_keyframes_sit_at_their_own_frames(self):
        from types import SimpleNamespace
        from freevideo_engine import ltx_worker
        calls = []

        class Pipe:
            def _prepare_keyframe_coords(self, **kwargs):
                calls.append(kwargs['pixel_frame_idx'])
        pipe = Pipe()
        request = dict(width=544, height=960, frames=121, image='a.png', last='z.png',
                       middle=[dict(path='m.png', frame=60), dict(path='n.png', frame=61)])
        with mock.patch.object(ltx_worker, 'first_frame', lambda path, w, h: path):
            conditions, placed = ltx_worker.keyframe_conditions(request, pipe)
        self.assertEqual(placed, [60, 61, 120])
        self.assertEqual([(c.frames, c.index) for c in conditions], [('a.png', 0), ('m.png', 8), ('n.png', 9), ('z.png', 15)])
        for _ in placed:
            pipe._prepare_keyframe_coords(pixel_frame_idx=None)
        self.assertEqual(calls, [60, 61, 120])
        self.assertEqual(ltx_worker.keyframes(request), 3)
        self.assertIs(ltx_worker.pipeline_kind(dict(image='a')).__name__, 'LTX2ImageToVideoPipeline')
        self.assertIs(ltx_worker.pipeline_kind(request).__name__, 'LTX2ConditionPipeline')

    def test_where_the_copy_lives(self):
        from freevideo_engine.ltx_worker import encoder_cache
        with environment({}):
            self.assertEqual(encoder_cache({'model': 'C:/models/ltx23/LTX-2.3-Distilled-Diffusers'}),
                             Path('C:/models/ltx23/LTX-2.3-Distilled-Diffusers-text-encoder-nf4'))
        with environment({'FREEVIDEO_LTX_ENCODER_CACHE': 'D:/cache/gemma'}):
            self.assertEqual(encoder_cache({'model': 'x'}), Path('D:/cache/gemma'))


class Loras(unittest.TestCase):
    """LTX-2.3 LoRAs: their own folder, a header check against the model's layers, hooks on the linear layers."""
    LAYOUT = {'transformer_blocks.0.attn1.to_q': (4096, 4096), 'transformer_blocks.3.audio_attn1.to_k': (2048, 2048),
              'proj_in': (4096, 128)}

    def setUp(self):
        import tempfile
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(__import__('shutil').rmtree, self.folder, True)

    def write(self, name, shapes):
        """A safetensors file with these tensor shapes (header and zero bytes only)."""
        import json, struct
        header, offset = {}, 0
        for key, shape in shapes.items():
            size = 2
            for n in shape:
                size *= n
            header[key] = dict(dtype='BF16', shape=list(shape), data_offsets=[offset, offset + size])
            offset += size
        text = json.dumps(header).encode()
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack('<Q', len(text)) + text + bytes(offset))
        return path

    def test_key_names(self):
        from freevideo_engine import ltx_lora
        self.assertEqual(ltx_lora.layer_name('diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight'),
                         ('transformer_blocks.0.attn1.to_q', 'A'))
        self.assertEqual(ltx_lora.layer_name('diffusion_model.transformer_blocks.1.attn1.q_norm.lora_up.weight'),
                         ('transformer_blocks.1.attn1.norm_q', 'B'))
        self.assertEqual(ltx_lora.layer_name('diffusion_model.patchify_proj.alpha'), ('proj_in', 'alpha'))
        self.assertEqual(ltx_lora.layer_name('diffusion_model.adaln_single.linear.lora_B.weight'),
                         ('time_embed.linear', 'B'))
        self.assertEqual(ltx_lora.layer_name('transformer.proj_in.lora_B.weight'), ('proj_in', 'B'))
        self.assertIsNone(ltx_lora.layer_name('lora_unet_blocks_0.lora_down.weight'))
        self.assertTrue(ltx_lora.in_folder('ltx23/style.safetensors'))
        self.assertTrue(ltx_lora.in_folder('LTX23\\style.safetensors'))
        self.assertFalse(ltx_lora.in_folder('style.safetensors'))
        self.assertFalse(ltx_lora.in_folder('other/ltx23/style.safetensors'))

    def test_assess(self):
        from freevideo_engine import ltx_lora
        good = {'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (8, 4096),
                'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight': (4096, 8),
                'diffusion_model.transformer_blocks.3.audio_attn1.to_k.lora_down.weight': (4, 2048),
                'diffusion_model.transformer_blocks.3.audio_attn1.to_k.lora_up.weight': (2048, 4),
                'diffusion_model.transformer_blocks.3.audio_attn1.to_k.alpha': ()}
        self.assertIsNone(ltx_lora.assess(good, self.LAYOUT))
        h3 = {'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (8, 5376),
              'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight': (7168, 8)}
        self.assertEqual(ltx_lora.assess(h3, self.LAYOUT),
                         dict(reason='shape', layer='transformer_blocks.0.attn1.to_q', count=1, expected=[4096, 4096],
                              actual=[7168, 5376], block=0))
        unknown = {'diffusion_model.transformer_blocks.99.attn1.to_q.lora_A.weight': (8, 4096),
                   'diffusion_model.transformer_blocks.99.attn1.to_q.lora_B.weight': (4096, 8)}
        self.assertEqual(ltx_lora.assess(unknown, self.LAYOUT)['reason'], 'shape')
        self.assertEqual(ltx_lora.assess({'lora_unet_x.lora_down.weight': (4, 64)}, self.LAYOUT)['reason'], 'format')
        half = {'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (8, 4096)}
        self.assertEqual(ltx_lora.assess(half, self.LAYOUT)['reason'], 'format')
        connector = dict(good, **{'text_embedding_projection.x.lora_A.weight': (4, 4)})
        self.assertEqual(ltx_lora.assess(connector, self.LAYOUT)['reason'], 'format')

    def test_check_file(self):
        from freevideo_engine import ltx_lora
        path = self.write('ltx23/style.safetensors', {
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (2, 4096),
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight': (4096, 2)})
        with mock.patch.object(ltx_lora, 'layout', return_value=self.LAYOUT):
            self.assertTrue(ltx_lora.check_file(path, 'model')['usable'])
            self.assertEqual(ltx_lora.check_file(path, 'model', name='style.safetensors')['reason'], 'ltx-folder')
            broken = self.folder / 'ltx23' / 'broken.safetensors'
            broken.write_bytes(b'not a safetensors file')
            self.assertEqual(ltx_lora.check_file(broken, 'model')['reason'], 'unreadable')

    def test_request_rows(self):
        from freevideo_engine import ltx_lora
        inside = self.write('ltx23/style.safetensors', {
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (2, 4096),
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight': (4096, 2)})
        outside = self.write('h3.safetensors', {
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight': (2, 4096),
            'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight': (4096, 2)})
        with mock.patch.object(ltx_lora, 'layout', return_value=self.LAYOUT):
            rows = ltx_lora.check_rows([dict(path=str(inside), strength=0.8), dict(path=str(outside), strength=0)],
                                       'model', [self.folder])
            self.assertEqual(rows, [dict(path=str(inside.resolve()), strength=0.8)])
            with self.assertRaisesRegex(ValueError, 'ltx23'):
                ltx_lora.check_rows([dict(path=str(outside), strength=1)], 'model', [self.folder])
            with self.assertRaisesRegex(ValueError, 'at most'):
                ltx_lora.check_rows([dict(path=str(inside), strength=1)] * 9, 'model', [self.folder])
            with self.assertRaises(ValueError):
                ltx_lora.check_rows([dict(path=str(inside), strength=True)], 'model', [self.folder])

    def test_lora_check_branches_on_switch(self):
        from freevideo_engine import lora_check, ltx_lora
        path = self.write('h3.safetensors', {'x.lora_A.weight': (2, 4)})
        with environment({video_model.ENV: 'ltx23'}), mock.patch.object(ltx_lora, 'lora_folders',
                                                                        return_value=[str(self.folder)]):
            self.assertEqual(lora_check.check_installed_file(path)['reason'], 'ltx-folder')
            with self.assertRaisesRegex(ValueError, 'ltx23'):
                lora_check.require_usable(path)
        with environment({}), mock.patch.object(ltx_lora, 'check_installed_file') as ltx_check:
            lora_check.check_installed_file(path)  # H3 mode: its own check, as before
            ltx_check.assert_not_called()

    def test_trigger_names(self):
        from freevideo_engine import lora_triggers
        names = ('ltx23\\a.safetensors', 'ltx23/a.safetensors', 'LTX23/a.safetensors')
        with environment({video_model.ENV: 'ltx23'}):
            for name in names:
                self.assertTrue(lora_triggers._valid_name(name), name)
            for name in ('h3/a.safetensors', 'ltx23/sub/a.safetensors', 'ltx23/../a.safetensors', 'ltx23/',
                         'ltx23/a.ckpt'):
                self.assertFalse(lora_triggers._valid_name(name), name)
            self.assertTrue(lora_triggers._valid_name('a.safetensors'))
        with environment({}):  # H3 mode: top-level names only, as before
            for name in names:
                self.assertFalse(lora_triggers._valid_name(name), name)
            self.assertTrue(lora_triggers._valid_name('a.safetensors'))

    def test_hooks(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest('torch and safetensors are not installed')
        from freevideo_engine import ltx_lora
        torch.manual_seed(0)
        layer = torch.nn.Linear(16, 8).to(torch.bfloat16)
        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        model.transformer_blocks[0].attn1 = torch.nn.Module()
        model.transformer_blocks[0].attn1.to_q = layer
        a, b = torch.randn(4, 16) * .1, torch.randn(8, 4) * .1
        path = self.folder / 'ltx23' / 'tiny.safetensors'
        path.parent.mkdir(parents=True)
        save_file({'diffusion_model.transformer_blocks.0.attn1.to_q.lora_down.weight': a.to(torch.bfloat16),
                   'diffusion_model.transformer_blocks.0.attn1.to_q.lora_up.weight': b.to(torch.bfloat16),
                   'diffusion_model.transformer_blocks.0.attn1.to_q.alpha': torch.tensor(2.)}, str(path))
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            base = layer(x).float()
        applied = ltx_lora.Applied()
        rows = [dict(path=str(path), strength=.5)]
        self.assertTrue(applied.apply(model, rows, torch))
        self.assertFalse(applied.apply(model, rows, torch))  # the same LoRAs: nothing to do
        with torch.no_grad():
            got = layer(x).float()
        want = base + .5 * (2 / 4) * (x.float() @ a.T @ b.T)
        self.assertLess((got - want).abs().max().item(), .02)
        self.assertGreater((got - base).abs().max().item(), .01)
        applied.apply(model, [], torch)
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x).float(), base))
        self.assertEqual(applied.layers(), 0)

    def test_page_settings(self):
        with environment({video_model.ENV: 'ltx23'}):
            self.assertIs(ltx_capabilities.page_settings()['loras'], True)
        script = (PACKAGE.parent / 'web' / 'video_engine.js').read_text(encoding='utf-8')
        self.assertIn("export const LORAS = LTX && VIDEO_ENGINE.loras === true;", script)
        # ComfyUI lists LoRAs with the system's separator: ltx23\name on Windows, ltx23/name elsewhere.
        import json
        import re
        import shutil
        import subprocess
        line = next(l for l in script.splitlines() if l.startswith('export const ltxLora'))
        node = shutil.which('node')
        if node:
            names = ['ltx23\\a.safetensors', 'ltx23/a.safetensors', 'LTX23\\b.safetensors', 'other\\ltx23.safetensors',
                     'ltx23.safetensors', 'h3\\ltx23\\a.safetensors']
            code = line.replace('export ', '') + '\nconsole.log(JSON.stringify(%s.map(ltxLora)))' % json.dumps(names)
            result = json.loads(subprocess.run([node, '-e', code], capture_output=True, text=True, check=True).stdout)
            self.assertEqual(result, [True, True, True, False, False, False])
        else:
            self.assertIsNotNone(re.search(r'\[\\\\/\]', line))
        studio = (PACKAGE.parent / 'web' / 'studio.js').read_text(encoding='utf-8')
        self.assertEqual(studio.count('WAN && !LORAS'), 2)
        self.assertIn("(chip.id === 'lora' && !LORAS)", studio)


class LtxSetup(unittest.TestCase):
    """Setup's LTX-2.3 choice (bootstrap --only ltx): LTX's pinned weights and its own environment, no H3 / VDN file,
    and the installation starts in LTX-2.3 mode by itself (machine.json video_engine)."""

    def test_catalog_is_ltx_only(self):
        from freevideo_engine import ltx_pack
        spec = ltx_pack.catalog()
        self.assertEqual(spec['repo'], 'diffusers/LTX-2.3-Distilled-Diffusers')
        self.assertRegex(spec['revision'], '^[0-9a-f]{40}$')
        text = (PACKAGE / 'ltx_pack.json').read_text(encoding='utf-8').lower()
        for word in ('h3', 'vdn', 'minimax', 'qwen-image'):
            self.assertNotIn(word, text)
        for row in spec['files']:
            self.assertRegex(row['sha256'], '^[0-9a-f]{64}$')
            sources = ltx_pack.remote(spec, row)['sources']
            self.assertEqual([s['id'] for s in sources], ['official', 'hf-mirror'])
            self.assertTrue(all('/%s/resolve/%s/' % (spec['repo'], spec['revision']) in s['url'] for s in sources))
        self.assertGreater(ltx_pack.total_bytes(spec), 90e9)

    def test_full_catalog_shares_the_distilled_files(self):
        # The full model Max runs (Settings > Models downloads it): LTX's own repository only, and the files it shares
        # with the distilled model (same name and sha256) are linked, so about 38 GB is downloaded.
        from freevideo_engine import ltx_pack
        spec = ltx_pack.catalog(ltx_pack.FULL_CATALOG)
        self.assertEqual(spec['repo'], 'diffusers/LTX-2.3-Diffusers')
        self.assertRegex(spec['revision'], '^[0-9a-f]{40}$')
        text = (PACKAGE / ltx_pack.FULL_CATALOG).read_text(encoding='utf-8').lower()
        for word in ('h3', 'vdn', 'minimax', 'qwen-image'):
            self.assertNotIn(word, text)
        for row in spec['files']:
            self.assertRegex(row['sha256'], '^[0-9a-f]{64}$')
        names = {row['file'] for row in spec['files']}
        self.assertEqual(names, {row['file'] for row in ltx_pack.catalog()['files']})  # the same layout
        distilled = {row['file']: row['sha256'] for row in ltx_pack.catalog()['files']}
        own = sum(row['bytes'] for row in spec['files'] if distilled.get(row['file']) != row['sha256'])
        self.assertTrue(35e9 < own < 41e9, own)
        self.assertTrue(any(name.startswith('transformer/') and distilled[name] != row['sha256']
                            for row in spec['files'] for name in [row['file']]))
        pyproject = (PACKAGE.parent / 'pyproject.toml').read_text(encoding='utf-8')
        self.assertIn('"%s"' % ltx_pack.FULL_CATALOG, pyproject)

    def test_full_model_links_checked_shared_files(self):
        import hashlib, tempfile
        from freevideo_engine import ltx_pack
        shared, own, unchecked = b'text encoder', b'full transformer', b'vae weights'
        row = lambda name, data: dict(file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        distilled_spec = dict(files=[row('text_encoder/a.safetensors', shared), row('vae/b.safetensors', unchecked),
                                     row('transformer/c.safetensors', b'distilled transformer')])
        full_spec = dict(files=[row('text_encoder/a.safetensors', shared), row('vae/b.safetensors', unchecked),
                                row('transformer/c.safetensors', own)])
        with tempfile.TemporaryDirectory() as folder:
            distilled, full = Path(folder) / 'distilled', Path(folder) / 'full'
            for item, data in zip(distilled_spec['files'], (shared, unchecked, b'distilled transformer')):
                (distilled / item['file']).parent.mkdir(parents=True, exist_ok=True)
                (distilled / item['file']).write_bytes(data)
            # Only a file the distilled folder has checked is linked.
            ltx_pack.install(distilled, spec=dict(files=distilled_spec['files'][:1]), engine_root=folder,
                             download=False)
            before = ltx_pack.status(full, full_spec, (distilled, distilled_spec))
            self.assertEqual((before['shared'], before['missing_bytes'], before['total_bytes']),
                             (1, len(unchecked) + len(own), len(unchecked) + len(own)))
            with self.assertRaises(ltx_pack.PackError) as caught:
                ltx_pack.install(full, spec=full_spec, engine_root=folder, download=False,
                                 shared=(distilled, distilled_spec))
            self.assertEqual(caught.exception.details['files'], ['vae/b.safetensors', 'transformer/c.safetensors'])
            self.assertTrue(os.path.samefile(full / 'text_encoder/a.safetensors', distilled / 'text_encoder/a.safetensors'))
            after = ltx_pack.status(full, full_spec)
            self.assertEqual((after['unchecked'], after['missing']), ([], ['vae/b.safetensors', 'transformer/c.safetensors']))
            # A link already there (made by hand) counts as checked without reading it again.
            (full / ltx_pack.RECEIPTS).unlink()
            receipts = {}
            self.assertEqual(ltx_pack.link_shared(full, (distilled, distilled_spec), full_spec, receipts), 1)
            self.assertIn('text_encoder/a.safetensors', receipts)

    def test_folder_checked_once_and_strangers_set_aside(self):
        import hashlib, tempfile
        from freevideo_engine import ltx_pack
        good, other = b'weights', b'something else'
        spec = dict(format=1, repo='diffusers/LTX-2.3-Distilled-Diffusers', revision='0' * 40, files=[
            dict(file='vae/a.safetensors', bytes=len(good), sha256=hashlib.sha256(good).hexdigest()),
            dict(file='b.json', bytes=len(other), sha256=hashlib.sha256(b'x' * len(other)).hexdigest())])
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / 'ltx'
            (model / 'vae').mkdir(parents=True)
            (model / 'vae' / 'a.safetensors').write_bytes(good)
            (model / 'b.json').write_bytes(other)
            self.assertEqual(ltx_pack.status(model, spec)['unchecked'], ['vae/a.safetensors', 'b.json'])
            with self.assertRaises(ltx_pack.PackError) as caught:
                ltx_pack.install(model, spec=spec, engine_root=folder, download=False)
            self.assertEqual((caught.exception.reason, caught.exception.details['files']), ('missing', ['b.json']))
            found = ltx_pack.status(model, spec)
            self.assertEqual((found['unchecked'], found['missing']), ([], ['b.json']))  # the good file is remembered
            self.assertFalse((model / 'b.json').exists())                                # the stranger set aside
            self.assertTrue(any(p.name.startswith('b.json') for p in model.iterdir()))

    def test_plan_and_recorded_mode(self):
        import argparse, json, tempfile
        from freevideo_engine import bootstrap
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            errors = []
            plan = bootstrap.ltx_plan(argparse.Namespace(ltx_model=None), root, root / 'models' / 'vdn', {}, errors)
            self.assertEqual(Path(plan['model']), root / 'models' / 'ltx23' / 'LTX-2.3-Distilled-Diffusers')
            self.assertEqual(plan['download_bytes'], plan['total_bytes'])
            self.assertFalse(plan['existing'])
            named = bootstrap.ltx_plan(argparse.Namespace(ltx_model=root / 'mine'), root, root, {}, errors)
            self.assertTrue(named['existing'])
            self.assertEqual(errors, [])
            bootstrap.ltx_plan(argparse.Namespace(ltx_model=None), root, root, {}, errors, mac_target=True)
            self.assertIn('NVIDIA', errors[0])
            self.assertIsNone(video_model.installed(root))
            (root / 'machine.json').write_text(json.dumps(dict(video_model=False, video_engine='ltx23')), encoding='utf-8')
            self.assertEqual(video_model.installed(root), 'ltx23')
            (root / 'machine.json').write_text(json.dumps(dict(video_engine='h3')), encoding='utf-8')
            self.assertIsNone(video_model.installed(root))   # only an open model is ever taken from the file
        source = (PACKAGE / 'bootstrap.py').read_text(encoding='utf-8')
        self.assertIn("getattr(args, 'only', 'all') != 'ltx'", source)  # no Qwen-Image download after an LTX setup


class LtxSettings(unittest.TestCase):
    """Settings > Models in LTX-2.3 mode: LTX's own card (/freevideo/ltx-model), and MiniMax H3's installer, Replace
    person, the Fast level and "add the video model" refused in open modes."""

    def test_model_card_status(self):
        import hashlib, tempfile
        from unittest import mock
        from freevideo_engine import ltx_pack
        good = b'weights'
        spec = dict(format=1, repo='diffusers/LTX-2.3-Distilled-Diffusers', revision='0' * 40, files=[
            dict(file='a.safetensors', bytes=len(good), sha256=hashlib.sha256(good).hexdigest()),
            dict(file='b.json', bytes=3, sha256='0' * 64)])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ltx_pack, 'catalog', return_value=spec):
            model = Path(folder) / 'ltx'
            model.mkdir()
            (model / 'a.safetensors').write_bytes(good)
            installer = ltx_pack.Installer(folder=lambda: (Path(folder), model))
            value = installer.status()
            self.assertEqual((value['folder'], value['ready'], value['missing'], value['unchecked']),
                             (str(model), False, ['b.json'], ['a.safetensors']))
            self.assertEqual((value['missing_bytes'], value['install']['state']), (3, 'idle'))

            def broken():
                raise ValueError('FreeVideo setup is missing.')
            value = ltx_pack.Installer(folder=broken).status()
            self.assertEqual((value['folder'], value['ready'], value['error']), (None, False, 'FreeVideo setup is missing.'))

    def test_no_h3_video_offered_in_open_modes(self):
        import tempfile
        from unittest import mock
        from freevideo_engine.comfy_launcher_api import video_model_installed
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'machine.json').write_text('{"video_model": false}', encoding='utf-8')
            with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': 'h3'}):
                self.assertFalse(video_model_installed(folder))
            with mock.patch.dict(os.environ, {'FREEVIDEO_VIDEO_MODEL': 'ltx23'}):
                self.assertTrue(video_model_installed(folder))

    def test_h3_installers_refused_in_open_modes(self):
        setup = (PACKAGE / 'comfy_setup.py').read_text(encoding='utf-8')
        self.assertIn("if name in ('inspect', 'install', 'use', 'calibrate') and open_mode():", setup)
        for name in ('swap_lora.py', 'fast_pack.py'):
            text = (PACKAGE / name).read_text(encoding='utf-8')
            self.assertIn("elif open_mode():\n", text)
            self.assertIn("return reply({'reason': 'open_model'}, 409)", text)
        launcher = (PACKAGE / 'comfy_launcher_api.py').read_text(encoding='utf-8')
        self.assertIn("MiniMax H3 is not used in this mode", launcher)
        page = (PACKAGE.parent / 'web' / 'settings_room.js').read_text(encoding='utf-8')
        self.assertIn('addHead.hidden = addCard.hidden = true;', page)
        self.assertIn("hero.hidden = kind === 'ready' || WAN;", page)


class ProductIdentity(unittest.TestCase):
    """FreeVideo LTX (product.json) next to upstream FreeVideo: its own launcher folder, taskbar identity, shortcut,
    install folder, port and releases; without product.json every value is upstream's."""

    def fresh(self, text=None):
        import tempfile
        from unittest import mock
        from freevideo_engine import product
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'product.json'
        if text is not None:
            path.write_text(text, encoding='utf-8')
        patches = [mock.patch.object(product, 'FILE', path), mock.patch.object(product, '_value', [])]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return product

    def test_upstream_without_file(self):
        product = self.fresh()
        self.assertTrue(product.upstream())
        self.assertEqual((product.get('launcher_folder'), product.get('port'), product.get('repository'), product.get('updates')),
                         ('FreeVideo-launcher', 8188, 'FlashML-org/FreeVideo', True))
        self.assertFalse(product.ltx_only())

    def test_shipped_file_is_apart_from_upstream(self):
        from freevideo_engine import product
        import json
        value = product._checked(json.loads(product.FILE.read_text(encoding='utf-8')))
        for key in ('name', 'app_id', 'launcher_folder', 'install_folder', 'shortcut', 'port', 'repository'):
            self.assertNotEqual(value[key], product.UPSTREAM[key], key)
        self.assertEqual((value['video_models'], value['updates'], value['mirror']), (('ltx23',), False, None))
        self.assertNotIn(value['port'], range(8188, 8188 + 12))   # upstream's first_free_port range

    def test_bad_values_refused(self):
        for text in ('{"format": 2}', '{"format": 1, "port": 80}', '{"format": 1, "launcher_folder": "a/b"}',
                     '{"format": 1, "video_models": ["wan22"]}', '{"format": 1, "updates": "no"}',
                     '{"format": 1, "mirror": "http://x"}'):
            with self.assertRaises(ValueError, msg=text):
                self.fresh(text).current()

    def test_places_follow_the_file(self):
        import os as _os
        from unittest import mock
        product = self.fresh('{"format": 1, "launcher_folder": "X-launcher", "port": 9300, "video_models": ["ltx23"]}')
        from freevideo_engine import desktop_runtime, startup_error, launcher_session
        with mock.patch.dict(_os.environ, {'LOCALAPPDATA': 'C:/L'}, clear=False):
            _os.environ.pop('FREEVIDEO_LAUNCHER_HOME', None)
            self.assertEqual(desktop_runtime.launcher_root().name, 'X-launcher')
            self.assertEqual(startup_error.launcher_folder().name, 'X-launcher')
        self.assertEqual(launcher_session.product_view()['ltx_only'], True)
        self.assertTrue(product.ltx_only())

    def test_updates_off_never_reach_upstream(self):
        from unittest import mock
        from freevideo_engine import launcher_update, product
        with mock.patch.object(product, '_value', [dict(product.UPSTREAM, updates=False, name='FreeVideo LTX')]), \
                mock.patch.object(launcher_update, '_github_release') as github:
            with self.assertRaisesRegex(ValueError, 'Automatic updates are off'):
                launcher_update.latest_release()
            github.assert_not_called()


class ProductBuild(unittest.TestCase):
    """The Windows build names its EXE and metadata after the product; upstream's build is unchanged."""

    def test_names(self):
        import importlib, json, sys as _sys
        from unittest import mock
        from freevideo_engine import product
        _sys.path.insert(0, str(PACKAGE.parent))
        try:
            build = importlib.import_module('scripts.build_windows')
            source = importlib.import_module('freevideo_source_bootstrap')
        except ImportError as error:
            self.skipTest('build tools not importable here: %s' % error)
        finally:
            _sys.path.remove(str(PACKAGE.parent))
        with mock.patch.object(product, '_value', [dict(product.UPSTREAM)]):
            self.assertEqual((build.distribution_name(), build.publisher()), ('FreeVideo.exe', ('FlashML', 'FreeVideo launcher')))
        with mock.patch.object(product, '_value', [dict(product.UPSTREAM, name='FreeVideo LTX', install_folder='FreeVideo-LTX',
                                                        repository='someone/FreeVideo')]):
            self.assertEqual((build.distribution_name(), build.publisher()),
                             ('FreeVideo-LTX.exe', ('someone', 'FreeVideo LTX launcher')))
        self.assertEqual(source.release_repository(), json.loads((PACKAGE / 'product.json').read_text(encoding='utf-8'))['repository'])


class ProductApart(unittest.TestCase):
    """FreeVideo LTX never reads or writes upstream's launcher settings, and never adopts a non-LTX installation."""

    def test_documents_settings_are_its_own(self):
        import tempfile
        from unittest import mock
        from freevideo_engine import launcher_settings, product
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(product, '_value', [dict(product.UPSTREAM)]):
                self.assertEqual(launcher_settings.Store(folder, documents=folder).primary.parent.name, 'FreeVideo')
            with mock.patch.object(product, '_value', [dict(product.UPSTREAM, install_folder='FreeVideo-LTX')]):
                self.assertEqual(launcher_settings.Store(folder, documents=folder).primary.parent.name, 'FreeVideo-LTX')

    def test_only_ltx_or_unfinished_installations_adopted(self):
        import tempfile
        from freevideo_engine.launcher_session import ltx_or_unfinished
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(ltx_or_unfinished(None))
            self.assertTrue(ltx_or_unfinished({'engine': folder}))   # not finished yet
            (Path(folder) / 'machine.json').write_text('{"ready": true}', encoding='utf-8')
            self.assertFalse(ltx_or_unfinished({'engine': folder}))  # upstream's MiniMax H3 installation
            (Path(folder) / 'machine.json').write_text('{"video_engine": "ltx23"}', encoding='utf-8')
            self.assertTrue(ltx_or_unfinished({'engine': folder}))


class LauncherLtxPlan(unittest.TestCase):
    """The launcher passes LTX-2.3 mode to setup, and names its licence."""

    def test_inspect_passes_only_ltx(self):
        source = (Path(__file__).resolve().parents[2] / 'freevideo_engine' / 'comfy_launcher_runtime.py').read_text(encoding='utf-8')
        self.assertIn("values.get('only') in ('image', 'ltx')", source)
        self.assertIn("'ltx_model': values['ltx_model']", source)

    def test_ltx_licence_named(self):
        from freevideo_engine.component_licenses import named
        value = named('https://huggingface.co/Lightricks/LTX-2.3/blob/main/LICENSE')
        self.assertEqual(value['license'][0], 'LTX-2 Community License')


class LtxExtras(unittest.TestCase):
    """Setup's picture model and LoRA reuse for LTX-2.3 mode (ltx_extras)."""

    def test_klein_found_only_with_matching_sizes(self):
        import tempfile
        from unittest import mock
        from freevideo_engine import ltx_extras
        rows = [dict(file='flux2-klein-4b/model_index.json', bytes=3), dict(file='flux2-klein-4b/vae/w.safetensors', bytes=5)]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ltx_extras, '_rows', return_value=rows):
            klein = Path(folder) / 'engine' / 'models' / 'image_gen' / 'flux2-klein-4b'
            (klein / 'vae').mkdir(parents=True)
            (klein / 'model_index.json').write_bytes(b'abc')
            (klein / 'vae' / 'w.safetensors').write_bytes(b'1234')
            self.assertIsNone(ltx_extras.klein_folder([folder]))       # a size differs
            (klein / 'vae' / 'w.safetensors').write_bytes(b'12345')
            self.assertEqual(Path(ltx_extras.klein_folder([folder])), klein.resolve())

    def test_loras_only_from_ltx23_folders(self):
        import tempfile
        from freevideo_engine import ltx_extras
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'other.safetensors').write_bytes(b'x')
            ltx = Path(folder) / 'ComfyUI' / 'models' / 'loras' / 'ltx23'
            ltx.mkdir(parents=True)
            (ltx / 'dolly.safetensors').write_bytes(b'x' * 10)
            (ltx / 'notes.txt').write_bytes(b'x')
            self.assertEqual([f['name'] for f in ltx_extras.lora_files([folder])], ['dolly.safetensors'])

    def test_setup_arguments(self):
        source = (Path(__file__).resolve().parents[2] / 'freevideo_engine' / 'comfy_setup.py').read_text(encoding='utf-8')
        self.assertIn("arguments.append('--ltx-picture')", source)
        self.assertIn("'--ltx-picture-from'", source)

    def test_klein_licence_named(self):
        from freevideo_engine.component_licenses import named
        from freevideo_engine.ltx_extras import KLEIN_LICENSE
        self.assertEqual(named(KLEIN_LICENSE)['license'][0], 'Apache License 2.0')


class LtxEnhanceRules(unittest.TestCase):
    """Enhance in LTX-2.3 mode writes one plain paragraph (prompt_vlm/ltx_rules.py)."""

    value = dict(text='A woman on a pier at dusk turns and says "We made it." Waves splash.', seconds=5.0, media=[], mode='t2va')

    def test_plain_paragraph_kept_and_cleaned(self):
        from freevideo_engine.prompt_vlm.ltx_rules import validate
        text = ('A woman in a red coat stands on a wooden pier at dusk, then turns to the camera and says warmly, '
                '"We made it." Waves splash against the posts. No subtitles, no on-screen text.')
        result = validate(text, self.value)
        self.assertIn('"We made it."', result)
        self.assertNotIn('subtitles', result.lower())

    def test_h3_sections_markup_and_lists_refused(self):
        from freevideo_engine.prompt_vlm.ltx_rules import validate
        from freevideo_engine.prompt_vlm.rules import InvalidOutput
        for text in ('detailed_description: A woman says "We made it."\noverall_soundscape: waves',
                     'A woman says (S1) <d>[English] We made it.</d>',
                     '- A woman on a pier\n- She says "We made it."'):
            with self.assertRaises(InvalidOutput) as caught:
                validate(text, self.value)
            self.assertEqual(caught.exception.details['condition'], 'headings')

    def test_lost_dialogue_refused(self):
        from freevideo_engine.prompt_vlm.ltx_rules import validate
        from freevideo_engine.prompt_vlm.rules import InvalidOutput
        with self.assertRaises(InvalidOutput) as caught:
            validate('A woman on a pier at dusk turns to the camera and smiles as waves splash.', self.value)
        self.assertEqual(caught.exception.details['condition'], 'missing_text')

    def test_picture_labels_removed_and_instruction_plain(self):
        from freevideo_engine.prompt_vlm.ltx_rules import instruction, validate
        value = dict(self.value, media=[dict(file='a.png', role='first', kind='image', number=1)])
        self.assertNotIn('<Picture', validate('A woman from <Picture 1> turns and says "We made it." Waves splash.', value))
        self.assertIn('opening frame', instruction(value))
        self.assertNotIn('MiniMax', instruction(value))

    def test_emphasis_marks_removed(self):
        from freevideo_engine.prompt_vlm.ltx_rules import clean
        self.assertEqual(clean('A mango falls with a soft *thud* and a __splash__.'), 'A mango falls with a soft thud and a splash.')


class MonitorCards(unittest.TestCase):
    """The Run status panel reads the cards FreeVideo works on, not NVML's card 0."""
    BIG, SMALL = 'GPU-bbbbbbbb-0000-0000-0000-000000000001', 'GPU-aaaaaaaa-0000-0000-0000-000000000000'

    def devices(self):
        from freevideo_engine.gpu_pool import Device
        return [Device(0, self.SMALL, 'Small card', 8 * 2**30, (8, 6)), Device(1, self.BIG, 'Big card', 12 * 2**30, (8, 6))]

    def environ(self, model):
        return {'CUDA_VISIBLE_DEVICES': self.BIG, 'FREEVIDEO_OWN_VISIBLE_DEVICES': self.BIG,
                'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'FREEVIDEO_VIDEO_MODEL': model}

    def test_main_card_is_the_pinned_one(self):
        from freevideo_engine.comfy_monitor import used_cards
        environ = self.environ('h3')
        with mock.patch.dict(os.environ, environ):
            self.assertEqual(used_cards(environ, self.devices()), [(self.BIG, 'main')])

    def test_ltx_adds_the_second_card(self):
        from freevideo_engine.comfy_monitor import used_cards
        environ = self.environ('ltx23')
        with mock.patch.dict(os.environ, environ):
            self.assertEqual(used_cards(environ, self.devices()), [(self.BIG, 'main'), (self.SMALL, 'second')])

    def test_queue_cards(self):
        from freevideo_engine.comfy_monitor import used_cards
        self.assertEqual(used_cards({}, [], pool=['GPU-1', 'GPU-2']), [('GPU-1', 'queue'), ('GPU-2', 'queue')])

    def test_reader_lists_cards_and_keeps_main_fields(self):
        from freevideo_engine.comfy_monitor import Reader
        opened = []

        class Lib:
            def nvmlDeviceGetName(self, handle, buffer, size):
                buffer.value = handle.encode()
                return 0

            def nvmlDeviceGetMemoryInfo(self, handle, memory):
                return 1

            def nvmlDeviceGetUtilizationRates(self, handle, load):
                return 1

            def nvmlDeviceGetTemperature(self, handle, sensor, degrees):
                return 1

        def open_device(device):
            opened.append(device)
            if device == 'broken':
                raise RuntimeError('no')
            return Lib(), device, device

        result = Reader(open_device, lambda: [('main-card', 'main'), ('broken', 'second'), ('helper', 'second')]).read()
        self.assertEqual(opened, ['main-card', 'broken', 'helper'])
        self.assertEqual(result['name'], 'main-card')
        self.assertEqual([(row['name'], row['role']) for row in result['cards']], [('main-card', 'main'), ('helper', 'second')])
        self.assertNotIn('cards', Reader(open_device, lambda: [('main-card', 'main')]).read())


class SecondCardChoice(unittest.TestCase):
    """Settings > Models: the second card is chosen on the page, even one the user's CUDA_VISIBLE_DEVICES hides."""
    BIG, SMALL, OLD = MonitorCards.BIG, MonitorCards.SMALL, 'GPU-cccccccc-0000-0000-0000-000000000002'

    def setUp(self):
        import tempfile
        from freevideo_engine.gpu_pool import Device, pin_visible_device
        self.home = tempfile.TemporaryDirectory()
        self.devices = [Device(0, self.SMALL, 'Small card', 8 * 2**30, (8, 6)),
                        Device(1, self.BIG, 'Big card', 12 * 2**30, (8, 6)),
                        Device(2, self.OLD, 'Old card', 4 * 2**30, (7, 5))]
        # As the installed launcher runs it: the user's own value (the big card only) kept beside FreeVideo's pin.
        self.environ = {'CUDA_VISIBLE_DEVICES': self.BIG, 'FREEVIDEO_HOME': self.home.name}
        pin_visible_device(self.environ, self.BIG)

    def tearDown(self):
        self.home.cleanup()

    def test_automatic_respects_the_users_setting(self):
        from freevideo_engine import ltx_devices
        self.assertIsNone(ltx_devices.second_gpu(self.BIG, self.environ, self.devices))
        value = ltx_devices.settings(self.environ, self.devices)
        self.assertEqual((value['main']['index'], value['choice'], value['auto'], value['active']), (1, 'auto', None, None))
        self.assertEqual([(c['index'], c['unusable']) for c in value['cards']], [(0, ''), (2, 'memory')])
        self.assertNotIn('GPU-', json.dumps(value))  # the page never sees a UUID

    def test_chosen_card_is_used_and_saved_by_uuid(self):
        from freevideo_engine import ltx_devices
        ltx_devices.choose(0, self.environ, self.devices)
        self.assertEqual(json.loads((Path(self.home.name) / 'ltx-settings.json').read_text())['second_gpu'], self.SMALL)
        self.assertEqual(ltx_devices.second_gpu(self.BIG, self.environ, self.devices).uuid, self.SMALL)
        self.assertEqual(ltx_devices.settings(self.environ, self.devices)['choice'], 0)
        ltx_devices.choose('off', self.environ, self.devices)
        self.assertIsNone(ltx_devices.second_gpu(self.BIG, self.environ, self.devices))

    def test_variable_wins_and_bad_choices_refused(self):
        from freevideo_engine import ltx_devices
        ltx_devices.choose(0, self.environ, self.devices)
        environ = dict(self.environ, FREEVIDEO_LTX_SECOND_GPU='off')
        self.assertIsNone(ltx_devices.second_gpu(self.BIG, environ, self.devices))
        self.assertTrue(ltx_devices.settings(environ, self.devices)['variable'])
        for bad in (1, 2, 9, '0', True, 'GPU-x' * 30):
            with self.assertRaises(ValueError):
                ltx_devices.choose(bad, self.environ, self.devices)
