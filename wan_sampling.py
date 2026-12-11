"""Wan UniPC generation along the pretrained proxy-to-RGB bridge."""

import numpy as np
import torch


DEFAULT_INFERENCE_STEPS = 50
WAN_FLOW_SHIFT = 5.0
WAN_SOLVER = "unipc"


def validate_inference_steps(steps):
    if type(steps) is not int or steps < 2:
        raise ValueError("Wan sampling requires an integer of at least 2 denoiser steps")
    return steps


def configured_inference_steps(cfg):
    return validate_inference_steps(cfg.get("inference_steps", DEFAULT_INFERENCE_STEPS))


def make_wan_scheduler(steps, bridge_start_time, device):
    from diffusers import UniPCMultistepScheduler

    # Use Wan's shift on normalized bridge time, then scale to the trained interval.
    relative_sigmas = np.linspace(1.0, 0.0, validate_inference_steps(steps) + 1)[:-1]
    shifted = WAN_FLOW_SHIFT * relative_sigmas / (1 + (WAN_FLOW_SHIFT - 1) * relative_sigmas)
    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=1.0,
        predict_x0=True,
        solver_order=2,
        solver_type="bh2",
        lower_order_final=True,
        final_sigmas_type="zero",
    )
    scheduler.set_timesteps(device=device, sigmas=bridge_start_time * shifted)
    scheduler.set_begin_index(0)
    return scheduler


@torch.no_grad()
def sample_wan_latents(predict_velocity, source, reference, context, *, bridge_start_time, steps):
    scheduler = make_wan_scheduler(steps, bridge_start_time, source.device)
    anchor = reference.float()
    anchor_velocity = torch.zeros_like(anchor)
    state = torch.cat((anchor, source[:, :, 1:].float()), dim=2)
    for index, scheduler_timestep in enumerate(scheduler.timesteps):
        # Keep the floating-point Wan time for the BF16 model, and use the scheduler
        # index for UniPC updates. Each solver instance owns just one clip's history.
        native_time = 1000 * float(scheduler.sigmas[index])
        velocity = predict_velocity(
            state.to(dtype=source.dtype), source.new_tensor([native_time]), context, False,
        )
        velocity = torch.cat((anchor_velocity, velocity[:, :, 1:].float()), dim=2)
        state = scheduler.step(velocity, scheduler_timestep, state, return_dict=False)[0]
        state[:, :, :1] = anchor
    return state.to(dtype=source.dtype)
