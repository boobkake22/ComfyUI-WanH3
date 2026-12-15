"""Wan 2.2 → H3 v0.9. Short-lived native interior guides and early motion correction."""
import importlib.util
import logging
import math
from pathlib import Path
from typing import NamedTuple

import torch


def _load_v8():
    root = Path(__file__).resolve().parent
    name = "yaw_wan_h3_trajectory_v08.py"
    path = root / name
    if not path.is_file():
        path = root.parent / "wan_h3_trajectory_v08" / name
    if not path.is_file():
        raise ImportError(f"Install {name} alongside the v0.9 node.")
    spec = importlib.util.spec_from_file_location("_yaw_v08_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v8 = _load_v8()
v7 = v8.v7
TIMING = "YAW_H3_TIMING_V9"


class Timing(NamedTuple):
    intermediate: bool
    low_frequency: bool
    frames: tuple[int, ...]
    steps_per_stage: int
    spatial_factor: int
    early_gain: float
    early_steps: int

    def label(self):
        tag = f"i{int(self.intermediate)}e{int(bool(self.early_gain))}l{int(self.low_frequency)}"
        if self.frames:
            tag += "-f" + "-".join(map(str, self.frames)) + f"-s{self.steps_per_stage}"
            if self.low_frequency:
                tag += f"-x{self.spatial_factor}"
        if self.early_gain:
            tag += f"-g{self.early_gain:.3f}-n{self.early_steps}"
        return tag


class H3Timing:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (TIMING,)
    RETURN_NAMES = ("timing",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "intermediate": ("BOOLEAN", {"default": False, "tooltip":
                "Anchor the selected Wan stills in H3 for the first stage. Both anchor switches off leaves the endpoints alone."}),
            "early_temporal": ("BOOLEAN", {"default": False, "tooltip":
                "Add a bounded motion correction directly to the first Euler updates. Uses the Temporal context even when Temporal is off."}),
            "low_frequency": ("BOOLEAN", {"default": False, "tooltip":
                "Use spatially softened interior anchors. Alone, they start on prediction 1. With Intermediate on, they follow the full anchors."}),
            "frames": ("STRING", {"default": "68", "multiline": False, "tooltip":
                "One to four comma-separated frame numbers on the 24 fps H3 timeline, counted from zero. Exclude both endpoints."}),
            "steps_per_stage": ("INT", {"default": 1, "min": 1, "max": 2, "tooltip":
                "Predictions per enabled anchor stage. Both on at 1 gives full on 1, softened on 2, then release."}),
            "spatial_factor": ("INT", {"default": 4, "min": 2, "max": 16, "tooltip":
                "Spatial reduction per axis for low-frequency anchors only. A factor of 4 reduces 48 × 84 cells to 12 × 21."}),
            "early_gain": ("FLOAT", {"default": .05, "min": 0., "max": .15, "step": .005, "tooltip":
                "Extra fraction of the bounded motion correction added to the first video update. Fades to zero over the early steps."}),
            "early_steps": ("INT", {"default": 3, "min": 1, "max": 6, "tooltip":
                "Number of early updates. The final prediction and the audio slice receive no direct correction."}),
        }}

    def build(self, intermediate, early_temporal, low_frequency, frames, steps_per_stage,
              spatial_factor, early_gain, early_steps):
        if steps_per_stage not in (1, 2) or not 2 <= spatial_factor <= 16:
            raise ValueError("Choose 1–2 predictions per stage and a spatial factor of 2–16.")
        if not 0 <= early_gain <= .15 or not 1 <= early_steps <= 6:
            raise ValueError("Use an early gain of 0–0.15 and 1–6 early steps.")
        indices = ()
        if intermediate or low_frequency:
            parts = [s.strip() for s in frames.split(",")]
            if not 1 <= len(parts) <= 4 or not all(s.isdecimal() for s in parts):
                raise ValueError("Enter one to four interior frame numbers, for example 34,68.")
            indices = tuple(sorted(map(int, parts)))
            if not indices[0] or len(set(indices)) != len(indices):
                raise ValueError("Use distinct interior frames after frame 0.")
        return (Timing(intermediate, low_frequency, indices, steps_per_stage, spatial_factor,
                       early_gain if early_temporal else 0., early_steps),)


def _encode_still(vae, image, height, width):
    # Same canvas and crop as MiniMaxH3AddGuide. Each single image needs a separate
    # encode. A batch of images is interpreted as a video by this VAE.
    from comfy.utils import common_upscale
    pixels = common_upscale(image[..., :3].movedim(-1, 1), width, height, "lanczos", "center")
    return vae.encode(pixels.movedim(1, -1))


def _schedule(conditioning, stages, cuts):
    """Intersect the v0.7 endpoint windows with the interior guide windows."""
    bounds = [math.inf, *cuts, -math.inf]
    result = []
    for tokens, meta in conditioning:
        top = meta.get("timestep_start", math.inf)
        bottom = meta.get("timestep_end", -math.inf)
        for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
            hi, lo = min(start, top), max(end, bottom)
            if hi <= lo:
                continue
            row = meta.copy()
            if math.isfinite(hi):
                row["timestep_start"] = hi
            if math.isfinite(lo):
                row["timestep_end"] = lo
            if i < len(stages):
                row["minimax_keyframes"] = [*meta.get("minimax_keyframes", ()), *stages[i]]
            result.append([tokens, row])
    return result


class H3Endpoints(v7.H3Endpoints):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"].update({
            "timing": (TIMING,), "images": ("IMAGE", {"lazy": True}),
            "vae": ("VAE", {"lazy": True}), "av_latent": ("LATENT", {"lazy": True}),
        })
        return fields

    def check_lazy_status(self, positive, sigmas, anchors, length, timing, images, vae, av_latent):
        if not timing.frames:
            return []
        return [name for name, value in (("images", images), ("vae", vae), ("av_latent", av_latent))
                if value is None]

    def build(self, positive, sigmas, anchors, length, timing, images, vae, av_latent):
        endpoints, = super().build(positive, sigmas, anchors, length)
        if not timing.frames:
            return (endpoints,)
        if any(v7.TIMING.intersection(meta) for _, meta in positive):
            raise ValueError("Connect unscheduled H3 Image to Video conditioning to the v0.9 anchors.")
        if timing.frames[-1] >= length - 1:
            raise ValueError(f"Use interior indices 1–{length - 2} for this {length}-frame shot.")
        if images.ndim != 4 or images.shape[0] != length or images.shape[-1] < 3:
            raise ValueError("Use the full retimed Wan draft for interior frame selection.")
        for _, meta in positive:
            if any(k.get("latent") is not None and k["resolved_frame_index"] in timing.frames
                   for k in meta.get("minimax_keyframes", ())):
                raise ValueError("An existing visual guide already uses one of the selected frames.")
        video = av_latent["samples"].unbind()[0]
        if video.ndim != 5 or video.shape[:3] != (1, 24, (length - 5) // 17 * 5 + 2):
            raise ValueError("Use the matching joint latent from H3 Image to Video.")
        num_stages = int(timing.intermediate) + int(timing.low_frequency)
        cuts = [v7.v6._release_cut(sigmas, n * timing.steps_per_stage)
                for n in range(1, num_stages + 1)]
        h, w = video.shape[-2:]
        full = []
        for index in timing.frames:
            latent = _encode_still(vae, images[index:index + 1], h * 16, w * 16)
            if tuple(latent.shape) != (1, 24, 1, h, w):
                raise ValueError("Each interior guide needs one full-canvas H3 video latent.")
            full.append({"resolved_frame_index": index, "latent": latent})
        stages = [full] if timing.intermediate else []
        if timing.low_frequency:
            stages.append([{**kf, "latent": v7.v6._lowpass(kf["latent"], timing.spatial_factor)}
                           for kf in full])
        return (_schedule(endpoints, stages, cuts),)


def _early_euler(guide, shape, audio_size, coverage, temporal, timing, trace):
    """Standard Euler with one additional video-only update in the first steps."""
    from comfy.k_diffusion.sampling import sample_euler, to_d, trange

    size = math.prod(shape)
    first, last = coverage
    span = slice(None if first else 1, None if last else -1)

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        args = {} if extra_args is None else extra_args
        if tuple(x.shape) != (1, 1, size + audio_size) or args.get("denoise_mask") is not None:
            raise ValueError("Use the same unmasked H3 AV latent for sampling and early guidance.")
        count = len(sigmas) - 1
        source = guide[:, :, span]
        if count < 2 or source.shape[2] < 2:
            return sample_euler(model, x, sigmas, extra_args=args, callback=callback, disable=disable)
        grid = (min(6, shape[3], guide.shape[3]), min(10, shape[4], guide.shape[4]))
        band, weights = v8._filters(shape[2], span, temporal.context_frames, x.device)
        target = v8._motion(source.to(x.device), grid, band, weights)
        activity = v8._activity(target, weights)
        duration = min(timing.early_steps, count - 1)
        s_in = x.new_ones([x.shape[0]])
        if trace:
            schedule = sigmas.detach().cpu().tolist()
        for i in trange(count, disable=disable):
            sigma = sigmas[i]
            clean = model(x, sigma * s_in, **args)
            early = timing.early_gain * (1. - i / duration) if i < duration else 0.
            regular = temporal.strength if i < count - 1 else 0.
            # Take one measurement after v0.7 color/structure. Share it between
            # the ordinary x0 correction and a bounded early update to x_next.
            if regular or early:
                video = clean[..., :size].view(shape)[:, :, span]
                delta = v8._correction(video, target, activity, band, weights)
                if regular:
                    clean = clean.clone()
                    clean[..., :size].view(shape)[:, :, span].add_(delta.to(clean.dtype), alpha=regular)
                if trace:
                    fraction = 1. - schedule[i + 1] / schedule[i]
                    rms = float(delta.square().mean().sqrt())
                    logging.info("YAW v0.9 step %d | regular %.3f%% + early %.3f%% | video update RMS %.6g",
                                 i + 1, regular * fraction * 100, early * 100, rms * (regular * fraction + early))
            d = to_d(x, sigma, clean)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": clean})
            x = x + d * (sigmas[i + 1] - sigma)
            if early:
                # Applying the correction here avoids dividing by tiny early
                # sigma intervals and sending exaggerated x0 values to previews.
                x[..., :size].view(shape)[:, :, span].add_(delta.to(x.dtype), alpha=early)
        return x

    return sample


class H3Guidance(v8.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["timing"] = (TIMING,)
        return fields

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength,
                          coverage, standard_strength, standard_steps, trace_structure, temporal=None, timing=None):
        if timing is not None and timing.early_gain:
            return ["guide_latent"] if guide_latent is None else []
        return super().check_lazy_status(av_latent, guide_latent, color, structure, color_strength,
                                         coverage, standard_strength, standard_steps, trace_structure, temporal)

    def build(self, av_latent, guide_latent, color, structure, color_strength,
              coverage, standard_strength, standard_steps, trace_structure, temporal, timing):
        if not timing.early_gain:
            return super().build(av_latent, guide_latent, color, structure, color_strength, coverage,
                                 standard_strength, standard_steps, trace_structure, temporal)

        import comfy.samplers
        from comfy.latent_formats import MiniMaxH3Video

        if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
            raise ValueError("Use the unmasked joint H3 Image to Video latent.")
        video, audio = av_latent["samples"].unbind()
        guide = guide_latent["samples"]
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or
                audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Expected a single H3 video and stereo audio pair.")
        if (guide.ndim != 5 or guide.shape[:3] != video.shape[:3] or
                guide.shape[3] * video.shape[4] != guide.shape[4] * video.shape[3]):
            raise ValueError("Use the H3 VAE guide at matching duration and aspect ratio.")

        shape = tuple(video.shape)
        fn = _early_euler(guide, shape, audio.numel(), coverage, temporal, timing, trace_structure)
        if super().check_lazy_status(av_latent, None, color, structure, color_strength, coverage,
                                     standard_strength, standard_steps, trace_structure):
            fn = v7._guide(fn, guide, shape, audio.numel(), MiniMaxH3Video.latent_rgb_factors,
                           color_strength if color else 0., structure, standard_strength,
                           standard_steps, coverage, trace_structure)
        return (comfy.samplers.KSAMPLER(fn),)


class H3TrialNames(v8.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["timing"] = (TIMING,)
        return fields

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage, temporal, timing):
        original, _ = super().build(use_ref, low, rife, late, color, structure, motion, adaptive,
                                    anchors, coverage, temporal)
        prefix = original.replace("WanH3_v08/", "WanH3_v09/", 1).removesuffix("_reference")
        if not use_ref:
            prefix += "_" + timing.label()
            if timing.early_gain and not temporal.strength:
                prefix += f"-c{temporal.context_frames}"
                if not color and structure == "Off":
                    prefix += f"_guide{coverage[0]:d}{coverage[1]:d}"
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3TimingV9": H3Timing,
    "YAWH3EndpointsV9": H3Endpoints,
    "YAWH3GuidanceV9": H3Guidance,
    "YAWH3TrialNamesV9": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3TimingV9": "H3 • Interior anchors and early timing v0.9",
    "YAWH3EndpointsV9": "H3 • Apply scheduled anchors v0.9",
    "YAWH3GuidanceV9": "H3 • FL2VA guided Euler v0.9",
    "YAWH3TrialNamesV9": "H3 • Comparison filenames v0.9",
}
