"""Wan 2.2 → H3 v0.8. Compare coarse motion at matching times in FL2VA."""
import importlib.util
import logging
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F


def _load_v7():
    # Comfy imports standalone node files by path in arbitrary order.
    root = Path(__file__).resolve().parent
    name = "yaw_wan_h3_trajectory_v07.py"
    path = root / name
    if not path.is_file():
        path = root.parent / "wan_h3_trajectory_v07" / name
    if not path.is_file():
        raise ImportError(f"Install {name} alongside the v0.8 node.")
    spec = importlib.util.spec_from_file_location("_yaw_v07_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v7 = _load_v7()
TEMPORAL = "YAW_H3_TEMPORAL_V8"


class Temporal(NamedTuple):
    strength: float
    context_frames: int

    def label(self):
        if not self.strength:
            return "time-off"
        return f"time-{self.strength:.2f}-f{self.context_frames}"


class H3Temporal:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (TEMPORAL,)
    RETURN_NAMES = ("temporal",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": True, "tooltip":
                "Guide the timing of broad motion using the retimed Wan draft. Off uses the v0.7 sampler."}),
            "strength": ("FLOAT", {"default": .65, "min": 0., "max": 1., "step": .05, "tooltip":
                "Weight on the bounded motion correction before Euler integration. Zero disables it."}),
            "context_frames": ("INT", {"default": 24, "min": 6, "max": 72, "step": 1, "tooltip":
                "Width (Gaussian standard deviation) of the slower motion baseline in 24 fps frames. "
                "Try 12 for shorter gestures or 24 for a camera move. This never shifts frames."}),
        }}

    def build(self, enabled, strength, context_frames):
        if not 0 <= strength <= 1 or not 6 <= context_frames <= 72:
            raise ValueError("Use a temporal strength of 0–1 and a context of 6–72 frames.")
        return (Temporal(strength if enabled else 0., context_frames),)


def _clock(count, span):
    """Pixel frame centers and durations for H3's repeating 17-frame chunks."""
    widths = torch.full((count,), 4., dtype=torch.float32, device="cpu")
    widths[::5] = 1.
    centers = widths.cumsum(0) - (widths + 1.) / 2.
    # Slice after computing the clock so excluding the first group never
    # shifts the one-frame phase to a different group.
    return centers[span], widths[span]


def _filters(count, span, context_frames, device):
    centers, widths = _clock(count, span)
    dist = centers[:, None] - centers[None, :]

    def average(sigma):
        kernel = torch.exp(-.5 * (dist / sigma).square()) * widths[None, :]
        return kernel / kernel.sum(dim=1, keepdim=True)

    # A short average smooths cadence noise. Subtracting the broader baseline
    # discards stationary content while retaining sustained changes in framing.
    band = average(2.5) - average(context_frames)
    weights = (widths / widths.sum()).reshape(1, 1, -1, 1, 1)
    return band.to(device), weights.to(device)


def _motion(video, grid, band, weights):
    """Spatially coarse changes from a local baseline, in all 24 video channels."""
    cells = F.adaptive_avg_pool3d(video.float(), (video.shape[2], *grid))
    # Subtract a fixed image first for exact cancellation of static inputs.
    cells = cells - cells[:, :, :1]
    cells = cells - cells.mean(dim=(-2, -1), keepdim=True)
    changes = (cells.movedim(2, -1) @ band.T).movedim(-1, 2)
    # The truncated Gaussian near the boundaries is not doubly stochastic.
    # Recenter by duration so a change near an endpoint cannot bias the shot.
    return changes - (changes * weights).sum(dim=2, keepdim=True)


def _activity(target, weights):
    # A cell with little guide motion should leave room for H3 to introduce
    # gestures. Use the whole shot so a delayed gesture can still be suppressed.
    rms = (target.square().mean(1, keepdim=True) * weights).sum(2, keepdim=True).sqrt()
    return (rms - 1e-6).clamp_min(0.) / (rms + .03)


def _correction(video, target, activity, band, weights):
    motion = _motion(video, target.shape[-2:], band, weights)
    error = (target - motion) * activity
    # One gain per cell over the shot preserves temporal centering. Bound the
    # largest local channel RMS before lifting the correction back to the canvas.
    peak = error.square().mean(1, keepdim=True).amax(2, keepdim=True).sqrt()
    error = error * (.35 / peak.clamp_min(.35))
    # Interpolate only in space. No latent or pixel frames are resampled in time.
    b, c, t, h, w = video.shape
    lifted = F.interpolate(error.flatten(1, 2), size=(h, w), mode="bilinear", align_corners=False)
    lifted = lifted.reshape(b, c, t, h, w)
    return lifted - lifted.mean(dim=(-2, -1), keepdim=True)


def _temporal_euler(euler, guide, shape, audio_size, coverage, temporal, trace):
    """Wrap the denoiser presented to Euler, after any v0.7 color/layout correction."""
    size = math.prod(shape)
    first, last = coverage
    span = slice(None if first else 1, None if last else -1)

    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        if tuple(x.shape) != (1, 1, size + audio_size) or (extra_args or {}).get("denoise_mask") is not None:
            raise ValueError("Use the same unmasked H3 AV latent for sampling and temporal guidance.")
        count = len(sigmas) - 1
        source = guide[:, :, span]
        if count < 2 or source.shape[2] < 2 or not temporal.strength:
            return euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        grid = (min(6, shape[3], guide.shape[3]), min(10, shape[4], guide.shape[4]))
        band, weights = _filters(shape[2], span, temporal.context_frames, x.device)
        target = _motion(source.to(x.device), grid, band, weights)
        activity = _activity(target, weights)
        if trace:
            schedule = sigmas.detach().cpu().tolist()
            logging.info("YAW v0.8 temporal %s | %d groups, grid %d x %d, mean activity %.4f",
                         temporal.label(), source.shape[2], *grid, float(activity.mean()))
        index = 0

        def predict(current, sigma, **kwargs):
            nonlocal index
            prediction = model(current, sigma, **kwargs)
            step = index
            index += 1
            if step >= count - 1:
                return prediction
            result = prediction.clone()
            video = result[..., :size].view(shape)[:, :, span]
            delta = _correction(video, target, activity, band, weights)
            video.add_(delta.to(video.dtype), alpha=temporal.strength)
            if trace:
                fraction = 1. - schedule[step + 1] / schedule[step]
                logging.info("YAW v0.8 step %d | temporal RMS in next video state %.6g",
                             step + 1, float(delta.square().mean().sqrt()) * temporal.strength * fraction)
            return result

        return euler(predict, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

    return sample


class H3Guidance(v7.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["temporal"] = (TEMPORAL,)
        fields["required"]["trace_structure"][1]["tooltip"] = (
            "Log structure and temporal effects in the ComfyUI console. Reading GPU values may slow sampling.")
        return fields

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength,
                          coverage, standard_strength, standard_steps, trace_structure, temporal=None):
        # v0.7 build also calls this method internally without the new parameter.
        if temporal is not None and temporal.strength:
            return ["guide_latent"] if guide_latent is None else []
        return super().check_lazy_status(av_latent, guide_latent, color, structure, color_strength,
                                         coverage, standard_strength, standard_steps, trace_structure)

    def build(self, av_latent, guide_latent, color, structure, color_strength,
              coverage, standard_strength, standard_steps, trace_structure, temporal):
        args = (av_latent, guide_latent, color, structure, color_strength, coverage,
                standard_strength, standard_steps, trace_structure)
        if not temporal.strength:
            return super().build(*args)

        import comfy.samplers
        from comfy.k_diffusion.sampling import sample_euler
        from comfy.latent_formats import MiniMaxH3Video

        if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
            raise ValueError("Use the unmasked latent from MiniMax H3 Image to Video.")
        video, audio = av_latent["samples"].unbind()
        guide = guide_latent["samples"]
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or
                audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Expected a single H3 video and stereo audio pair.")
        if (guide.ndim != 5 or guide.shape[:3] != video.shape[:3] or
                guide.shape[3] * video.shape[4] != guide.shape[4] * video.shape[3]):
            raise ValueError("Encode the retimed draft with the H3 VAE at the same duration and aspect ratio.")

        shape = tuple(video.shape)
        fn = _temporal_euler(sample_euler, guide, shape, audio.numel(), coverage, temporal, trace_structure)
        # Compose the original v0.7 guide with the new Euler wrapper. Both use
        # one shared VAE encode, one H3 evaluation and one callback per step.
        if super().check_lazy_status(av_latent, None, *args[2:]):
            fn = v7._guide(fn, guide, shape, audio.numel(), MiniMaxH3Video.latent_rgb_factors,
                           color_strength if color else 0., structure, standard_strength,
                           standard_steps, coverage, trace_structure)
        return (comfy.samplers.KSAMPLER(fn),)


class H3TrialNames(v7.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["temporal"] = (TEMPORAL,)
        return fields

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage, temporal):
        original, _ = super().build(use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage)
        prefix = original.replace("WanH3_v07/", "WanH3_v08/", 1).removesuffix("_reference")
        if not use_ref:
            if temporal.strength and not color and structure == "Off":
                prefix += f"_guide{coverage[0]:d}{coverage[1]:d}"
            prefix += "_" + temporal.label()
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3TemporalV8": H3Temporal,
    "YAWH3GuidanceV8": H3Guidance,
    "YAWH3TrialNamesV8": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3TemporalV8": "H3 • Temporal guidance v0.8",
    "YAWH3GuidanceV8": "H3 • FL2VA guided Euler v0.8",
    "YAWH3TrialNamesV8": "H3 • Comparison filenames v0.8",
}
