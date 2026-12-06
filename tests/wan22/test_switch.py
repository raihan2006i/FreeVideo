"""The FREEVIDEO_VIDEO_MODEL switch: off (unset, 'h3' or an unreadable value) every H3 path is as upstream made it;
'wan22' sends generation to Wan 2.2 and turns the H3-only paths off.

Run from the repository root, with FreeVideo's own Python (no GPU, model or network needed):
    python -B -m unittest discover -s tests/wan22
"""
import os
import unittest
from unittest import mock

from freevideo_engine import video_model

OFF = {video_model.ENV: ''}
WAN = {video_model.ENV: 'wan22'}


def environment(values):
    """os.environ with these values, and without the two Wan switches unless given."""
    clean = {k: v for k, v in os.environ.items() if k not in (video_model.ENV, video_model.NONCOMMERCIAL_ENV)}
    return mock.patch.dict(os.environ, dict(clean, **values), clear=True)


class Switch(unittest.TestCase):
    def test_only_wan22_turns_it_on(self):
        for value, on in (('', False), ('h3', False), ('H3', False), ('bogus', False), ('wan22', True),
                          (' WAN22 ', True)):
            with self.subTest(value=value):
                self.assertIs(video_model.wan_mode({video_model.ENV: value}), on)
        self.assertFalse(video_model.wan_mode({}))

    def test_noncommercial_only_blocked_in_wan_mode_without_opt_in(self):
        self.assertIsNone(video_model.noncommercial_blocked('X', {}))
        self.assertIn('non-commercial', video_model.noncommercial_blocked('X', WAN))
        self.assertIsNone(video_model.noncommercial_blocked('X', dict(WAN, **{video_model.NONCOMMERCIAL_ENV: '1'})))


class H3Unchanged(unittest.TestCase):
    """With the switch off, each seam that branches returns what it returned before the port."""

    def setUp(self):
        self.env = environment(OFF)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_request_uses_h3_grid(self):
        from freevideo_engine.comfy_bridge import validate_request
        canvas = validate_request('A fox.', 1344, 768, 5, 1)
        self.assertEqual((canvas['width'], canvas['height'], canvas['frames']), (1344, 768, 124))
        with self.assertRaises(ValueError):
            validate_request('A fox.', 1344, 768, 5, 1, frames=121)  # 4n+1 is Wan's count, not H3's 17n+5

    def test_generate_does_not_reach_wan(self):
        from freevideo_engine import comfy_bridge, comfy_environment, wan_bridge

        class Reached(Exception):
            pass
        with mock.patch.object(wan_bridge, 'generate', side_effect=AssertionError('Wan reached in H3 mode')), \
                mock.patch.object(comfy_environment, 'control_process', side_effect=Reached):
            with self.assertRaises(Reached):
                comfy_bridge.generate('A fox.', 1344, 768, 5, 1, 'out')

    def test_continuation_and_engine_warmups_stay_on(self):
        from freevideo_engine import continuation, encoder_prewarm
        self.assertNotEqual(continuation.supported()[1], 'wan22')
        self.assertNotEqual(encoder_prewarm.startup_files({'encoder': 'x', 'encoder_model_root': 'm'}, None), [])

    def test_page_and_capabilities_get_h3(self):
        from freevideo_engine import wan_capabilities
        self.assertEqual(wan_capabilities.page_settings(), {'model': 'h3'})

    def test_picture_models_and_stems_untouched(self):
        from freevideo_engine.image_gen import image_model, service
        rows = [dict(id=image_model.H3, ready=True), dict(id=image_model.QWEN, ready=True),
                dict(id=image_model.MOSS, ready=True)]
        self.assertIs(service.wan_license_rows(rows), rows)
        self.assertIsNone(service.wan_license_refusal(image_model.H3))
        self.assertIsNone(service.wan_license_refusal(image_model.QWEN))
        self.assertEqual(image_model.choose(dict(models=rows)), image_model.H3)
        from freevideo_engine.stems import service as stems
        self.assertTrue(stems.supported(None, system='Windows', total=12))


class WanMode(unittest.TestCase):
    """With the switch on, generation goes to Wan 2.2 and the H3-only paths are off."""

    def setUp(self):
        self.env = environment(WAN)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_generate_goes_to_wan_before_any_h3_code(self):
        from freevideo_engine import comfy_bridge, comfy_environment, wan_bridge
        with mock.patch.object(wan_bridge, 'generate', return_value='wan') as wan, \
                mock.patch.object(comfy_environment, 'control_process', side_effect=AssertionError('H3 reached')):
            self.assertEqual(comfy_bridge.generate('A fox.', 1344, 768, 5, 1, 'out', base_steps=8), 'wan')
        self.assertEqual(wan.call_args.kwargs['base_steps'], 8)
        self.assertEqual(wan.call_args.kwargs['prompt'], 'A fox.')

    def test_request_uses_wan_grid(self):
        from freevideo_engine.comfy_bridge import validate_request
        shape = validate_request('A fox.', 1344, 768, 10, 1)
        self.assertEqual((shape['width'], shape['height'], shape['frames']), (1280, 704, 121))
        self.assertTrue(shape['adjusted'])

    def test_h3_preloads_and_compiles_are_off(self):
        from freevideo_engine import background_compile, continuation, encoder_prewarm, video_warm
        self.assertEqual(continuation.supported(), (False, 'wan22'))
        self.assertEqual(encoder_prewarm.startup_files({'encoder': 'x', 'checkpoint': 'y'}, 'rerun'), [])
        compile_ = background_compile.BackgroundCompile()
        self.assertFalse(compile_.start(['never-run'], environment={}, cwd='.', log='x.log', lock='x.lock',
                                        busy=lambda: False))
        self.assertIsNone(compile_.thread)
        warmer = video_warm.VideoWarmer(lambda: self.fail('installation read'), busy=lambda: False)
        self.assertEqual(warmer.warm({}), video_warm.skipped('wan22'))

    def test_page_gets_wan_settings(self):
        from freevideo_engine import wan_capabilities, wan_geometry
        page = wan_capabilities.page_settings()
        self.assertEqual(page['model'], 'wan22')
        self.assertEqual((page['min_seconds'], page['max_seconds']), (1, 5))
        self.assertLessEqual(max(page['presets']) * 1e6, wan_geometry.MAX_PIXELS)
        self.assertFalse(page['audio'])

    def test_licences(self):
        from freevideo_engine.image_gen import image_model, service
        rows = [dict(id=image_model.H3, ready=True), dict(id=image_model.QWEN, ready=True),
                dict(id=image_model.MOSS, ready=True)]
        shown = service.wan_license_rows(rows)
        self.assertNotIn(image_model.H3, [r['id'] for r in shown])
        self.assertEqual([r['id'] for r in shown], [image_model.MOSS])  # Qwen-Image's licence is non-commercial
        self.assertEqual(service.wan_license_refusal(image_model.H3), 'model_license')
        self.assertEqual(service.wan_license_refusal(image_model.QWEN), 'model_license')
        self.assertIsNone(service.wan_license_refusal(image_model.MOSS))
        self.assertEqual(image_model.choose(dict(models=shown)), image_model.MOSS)
        from freevideo_engine.stems import service as stems
        self.assertFalse(stems.supported(None, system='Windows', total=12))
        with environment(dict(WAN, **{video_model.NONCOMMERCIAL_ENV: '1'})):
            self.assertIsNone(service.wan_license_refusal(image_model.QWEN))
            self.assertEqual([r['label'] for r in service.wan_license_rows(rows) if r['id'] == image_model.QWEN],
                             ['Qwen-Image 2.1 (non-commercial)'])
            self.assertTrue(stems.supported(None, system='Windows', total=12))


if __name__ == '__main__':
    unittest.main()
