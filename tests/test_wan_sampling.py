"""Check the actual UniPC solver, the bridge direction and the frame anchor on CPU."""

import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import torch

from wan_sampling import (
    DEFAULT_INFERENCE_STEPS, configured_inference_steps, make_wan_scheduler,
    sample_wan_latents, validate_inference_steps,
)


class WanSamplingTests(unittest.TestCase):
    def test_native_sigma_schedule_has_fifty_steps_and_reaches_zero(self):
        scheduler = make_wan_scheduler(DEFAULT_INFERENCE_STEPS, 0.66, "cpu")
        self.assertEqual(len(scheduler.timesteps), 50)
        self.assertEqual(scheduler.config.prediction_type, "flow_prediction")
        self.assertAlmostEqual(scheduler.sigmas[0].item(), 0.66, places=6)
        self.assertAlmostEqual(scheduler.sigmas[25].item(), 0.66 * Fraction(5, 6), places=6)
        self.assertEqual(scheduler.sigmas[-1].item(), 0)
        self.assertTrue(torch.all(scheduler.sigmas[:-1] > scheduler.sigmas[1:]))

    def test_solver_integrates_wan_native_velocity_and_keeps_reference(self):
        source = torch.tensor([3.0, 2.0, 4.0]).view(1, 1, 3, 1, 1)
        reference = torch.tensor([10.0]).view(1, 1, 1, 1, 1)
        context = object()
        calls = []

        def predict(state, time, received_context, checkpoint):
            self.assertIs(received_context, context)
            self.assertFalse(checkpoint)
            torch.testing.assert_close(state[:, :, :1], reference)
            calls.append((time.item(), state[0, 0, 1, 0, 0].item()))
            return torch.full_like(state, 0.25)

        prediction = sample_wan_latents(predict, source, reference, context, bridge_start_time=0.66, steps=50)
        self.assertEqual(len(calls), 50)
        self.assertAlmostEqual(calls[0][0], 660, places=3)
        self.assertTrue(all(left[0] > right[0] and left[1] > right[1] for left, right in zip(calls, calls[1:])))
        torch.testing.assert_close(prediction[:, :, 1:], source[:, :, 1:] - 0.66 * 0.25)
        torch.testing.assert_close(prediction[:, :, :1], reference)

    def test_bridge_keeps_bf16_model_input_and_output(self):
        source = torch.zeros(1, 1, 3, 1, 1, dtype=torch.bfloat16)
        reference = torch.ones_like(source[:, :, :1])
        predict = Mock(side_effect=lambda state, *_: torch.ones_like(state))
        prediction = sample_wan_latents(predict, source, reference, None, bridge_start_time=0.66, steps=3)
        self.assertEqual(predict.call_count, 3)
        self.assertTrue(all(call.args[0].dtype == torch.bfloat16 for call in predict.call_args_list))
        self.assertEqual(prediction.dtype, torch.bfloat16)
        torch.testing.assert_close(prediction[:, :, :1], reference)
        torch.testing.assert_close(
            prediction[:, :, 1:], torch.full_like(source[:, :, 1:], -0.66),
        )

    def test_step_count_rejects_non_multistep_values(self):
        self.assertEqual(configured_inference_steps({}), 50)
        for value in (0, 1, -2, True, 3.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_inference_steps(value)

    def test_both_curriculum_stages_render_all_validation_shapes_with_unipc(self):
        from large_dit import LargeBridge
        from pcflow_bridge import PCFlowBridge
        from train_bridge import ProxyBridge
        from validation import render_validation_frames

        for bridge in (LargeBridge, PCFlowBridge):
            self.assertIs(bridge.render, ProxyBridge.render)
        case = ("magpie/sample", Path("sample"), "prompt", "graybox")
        for frame_count in (31, 32, 158):
            proxy = [Mock(size=(1344, 768)) for _ in range(frame_count)]
            reference = Mock()
            model = Mock()
            model.render.return_value = proxy
            cfg = {"width": 1344, "height": 768, "inference_steps": 50}
            self.assertIs(render_validation_frames(model, cfg, case, proxy, reference), proxy)
            model.render.assert_called_once_with(proxy, reference, "prompt", steps=50, proxy_type="graybox")
