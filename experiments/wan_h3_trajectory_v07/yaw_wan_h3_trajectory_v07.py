"""Wan 2.2 → H3 v0.7. Independent FL2VA anchors and sampler guide coverage."""
import importlib.util
import logging
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F


def _load_v6():
    # Standalone Comfy files can load in either order. The repository keeps
    # each version in its own directory, the install ZIP puts them together.
    root = Path(__file__).resolve().parent
    name = "yaw_wan_h3_trajectory_v06.py"
    path = root / name
    if not path.is_file():
        path = root.parent / "wan_h3_trajectory_v06" / name
    if not path.is_file():
        raise ImportError(f"Install {name} alongside the v0.7 node.")
    spec = importlib.util.spec_from_file_location("_yaw_v06_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v6 = _load_v6()
v5 = v6.v5
PLAN = "YAW_H3_ENDPOINTS_V7"
COVERAGE = "YAW_H3_COVERAGE_V7"
STRUCTURE = "YAW_H3_STRUCTURE_V7"
# (number of anchored predictions, spatial filter). None keeps the row.
MODES = {"Semantic only": (0, False), "Early 1": (1, False), "Early 2": (2, False),
         "Native": (None, False), "Low frequency": (None, True),
         "Low frequency + early 1": (1, True), "Low frequency + early 2": (2, True)}
PROFILES = ("Off", "Standard", "Strong", "Hold")
TIMING = {"start_percent", "end_percent", "clip_start_percent", "clip_end_percent",
          "timestep_start", "timestep_end"}


class Anchor(NamedTuple):
    steps: int | None
    factor: int

    def label(self):
        if self.steps == 0:
            return "semantic"
        timing = f"early{self.steps}" if self.steps else ""
        return (timing + (f"lf{self.factor}" if self.factor else "")) or "native"


class H3Experiment:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (PLAN,)
    RETURN_NAMES = ("anchors",)

    @classmethod
    def INPUT_TYPES(cls):
        def mode(default):
            return (list(MODES), {"default": default, "tooltip":
                "Semantic only keeps Qwen context. Early keeps the latent for 1 or 2 Euler predictions. "
                "Native and unqualified Low frequency keep it for the entire shot."})

        def factor():
            return ("INT", {"default": 4, "min": 2, "max": 16, "tooltip":
                "Only used for Low frequency. Larger factors remove more spatial detail from this anchor."})
        return {"required": {"first": mode("Semantic only"), "last": mode("Early 1"),
                             "first_factor": factor(), "last_factor": factor()}}

    def build(self, first, last, first_factor, last_factor):
        def side(mode, factor):
            if mode not in MODES or not 2 <= factor <= 16:
                raise ValueError("Choose a listed mode and a spatial factor of 2–16.")
            steps, filtered = MODES[mode]
            return Anchor(steps, factor if filtered else 0)
        return ((side(first, first_factor), side(last, last_factor)),)


class H3Endpoints:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "sigmas": ("SIGMAS",),
                             "anchors": (PLAN,), "length": ("INT", {"forceInput": True})}}

    def build(self, positive, sigmas, anchors, length):
        if length < 5 or length % 17 != 5:
            raise ValueError("Connect the aligned H3 frame count (17k + 5).")
        ends = {0: anchors[0], length - 1: anchors[1]}
        releases = sorted({a.steps for a in anchors if a.steps})
        cuts = [v6._release_cut(sigmas, n) for n in releases]
        result = []
        for tokens, meta in positive:
            if cuts and TIMING.intersection(meta):
                raise ValueError("Use the unscheduled MiniMax H3 Image to Video output.")
            # Index by pixel time. Never renumber a lone closing anchor or
            # change the paired Qwen tokens, audio guides or interior guides.
            prepared = []
            seen = set()
            for frame in meta.get("minimax_keyframes", ()):
                index = frame["resolved_frame_index"]
                side = ends.get(index) if frame.get("latent") is not None else None
                if side is not None:
                    seen.add(index)
                    if side.factor:
                        frame = {**frame, "latent": v6._lowpass(frame["latent"], side.factor)}
                prepared.append((frame, side))
            for index, side in ends.items():
                if side.steps != 0 and index not in seen:
                    raise ValueError(f"Missing H3 image anchor at frame {index}. Check both images and length.")

            for stage, step in enumerate([0, *releases]):
                rows = []
                for frame, side in prepared:
                    if side is None or side.steps is None or step < side.steps:
                        rows.append(frame)
                    elif frame.get("audio_latent") is not None:
                        rows.append({k: v for k, v in frame.items() if k != "latent"})
                item = meta.copy()
                if rows:
                    item["minimax_keyframes"] = rows
                else:
                    item.pop("minimax_keyframes", None)
                if not any(f.get("latent") is not None for f in rows):
                    item.pop("minimax_visual_cond_noise_aug", None)
                if stage:
                    item["timestep_start"] = cuts[stage - 1]
                if stage < len(cuts):
                    item["timestep_end"] = cuts[stage]
                result.append([tokens, item])
        return (result,)


class H3Coverage:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (COVERAGE,)
    RETURN_NAMES = ("coverage",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: ("BOOLEAN", {"default": True,
            "tooltip": "Include this latent group in any active color and structure guides. "
                       "This does not turn on the keyframe anchor."}) for name in ("guide_first", "guide_last")}}

    def build(self, guide_first, guide_last):
        return ((guide_first, guide_last),)


class H3Structure:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (STRUCTURE,)
    RETURN_NAMES = ("structure",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"profile": (list(PROFILES), {"default": "Off", "tooltip":
            "Standard uses the editable fade settings below. Strong reproduces v0.6 at 0.65 over six steps. "
            "Hold keeps 0.65 through the penultimate step. All leave the final prediction free."})}}

    def build(self, profile):
        if profile not in PROFILES:
            raise ValueError("Choose a listed structure profile.")
        return (profile,)


def _weights(profile, strength, duration, count):
    """One predicted-clean-sample weight per Euler evaluation, ending in zero."""
    if profile not in PROFILES:
        raise ValueError("Unknown structure profile.")
    if profile == "Off":
        return [0.] * count
    if profile == "Strong":
        strength, duration = .65, 6
    n = max(0, count - 1)
    if profile == "Hold":
        return [.65] * n + [0.] * (count - n)
    n = min(n, duration)
    return [strength * (1. - i / n) for i in range(n)] + [0.] * (count - n)


def _guide(euler, guide, shape, audio_size, rgb_factors, color_gain, profile, strength,
           duration, coverage, trace):
    """Correct predicted x0 in the H3 preview basis. Native Euler still integrates it."""
    forward, inverse = v5._projection(rgb_factors)
    size = math.prod(shape)
    first, last = coverage
    span = slice(None if first else 1, None if last else -1)

    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        if tuple(x.shape) != (1, 1, size + audio_size) or (extra_args or {}).get("denoise_mask") is not None:
            raise ValueError("Use the same unmasked H3 AV latent for sampling and guidance.")
        count = len(sigmas) - 1
        weights = _weights(profile, strength, duration, count)
        if count < 2 or not guide[:, :, span].shape[2]:
            return euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        project, lift = forward.to(x.device), inverse.to(x.device)
        target = v5._preview(guide[:, :, span].to(x.device), project)
        if color_gain:
            target_mean, target_spread = v5._palette(target)
        if any(weights):
            grid = (target.shape[2], min(6, guide.shape[3], shape[3]), min(10, guide.shape[4], shape[4]))
            target_layout, _ = v5._layout(target, grid)
        if trace:
            schedule = sigmas.detach().cpu().tolist()
            logging.info("YAW v0.7 %s | Euler structure coefficients per step: %s", profile,
                         " ".join(f"{w*(a-b)/a:.2%}" for w, a, b in zip(weights, schedule, schedule[1:])))
        index = 0

        def predict(current, sigma, **kwargs):
            nonlocal index
            raw = model(current, sigma, **kwargs)
            step = index
            index += 1
            if step >= count - 1 or not (weights[step] or color_gain):
                return raw
            result = raw.clone()
            video = result[..., :size].view(shape)[:, :, span]
            planes = v5._preview(video, project)
            delta = torch.zeros_like(planes)
            if color_gain:
                mean, spread = v5._palette(planes)
                gain = ((target_spread + .02) / (spread + .02)).clamp(.67, 1.5)
                color_weight = color_gain * (1. - .5 * step / (count - 1))
                delta = color_weight * (target_mean - mean + (gain - 1) * (planes - mean))
            if weights[step]:
                layout, contrast = v5._layout(planes, grid)
                diff = (target_layout - layout) * contrast.clamp_min(.03)
                smooth = F.interpolate(diff, size=planes.shape[2:], mode="trilinear", align_corners=False)
                smooth -= smooth.mean(dim=(-2, -1), keepdim=True)
                delta[:, :1].add_(smooth, alpha=weights[step])
                if trace:
                    # Mean absolute luma change from structure alone, before feedback through H3.
                    fraction = 1. - schedule[step + 1] / schedule[step]
                    logging.info("YAW v0.7 step %d | mean abs structure in next state (preview luma) %.6g",
                                 step + 1, float(smooth.abs().mean()) * weights[step] * fraction)
            correction = (delta.movedim(1, -1) @ lift).movedim(-1, 1)
            video.add_(correction.to(video.dtype))
            return result

        return euler(predict, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
    return sample


class H3Guidance(v5.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()["required"]
        fields["structure"] = (STRUCTURE,)
        del fields["extend_endpoints"]
        fields["coverage"] = (COVERAGE,)
        fields["standard_strength"] = fields.pop("structure_strength")
        fields["standard_steps"] = fields.pop("structure_steps")
        fields["trace_structure"] = ("BOOLEAN", {"default": False, "tooltip":
            "Log Euler coefficients and the per-step luma change in the ComfyUI console. "
            "Reading GPU values can slow sampling."})
        return {"required": fields}

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength,
                          coverage, standard_strength, standard_steps, trace_structure):
        active = (color and color_strength) or structure in ("Strong", "Hold") or (
            structure == "Standard" and standard_strength and standard_steps)
        return ["guide_latent"] if active and guide_latent is None else []

    def build(self, av_latent, guide_latent, color, structure, color_strength,
              coverage, standard_strength, standard_steps, trace_structure):
        import comfy.samplers
        if not self.check_lazy_status(av_latent, None, color, structure, color_strength, coverage,
                                      standard_strength, standard_steps, trace_structure):
            return (comfy.samplers.ksampler("euler"),)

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
            raise ValueError("Encode the retimed Wan draft with the H3 VAE using the same duration and aspect ratio.")
        fn = _guide(sample_euler, guide, tuple(video.shape), audio.numel(),
                    MiniMaxH3Video.latent_rgb_factors, color_strength if color else 0.,
                    structure, standard_strength, standard_steps, coverage, trace_structure)
        return (comfy.samplers.KSAMPLER(fn),)


class H3TrialNames(v5.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        fields = v6.H3TrialNames.INPUT_TYPES()["required"]
        fields["structure"] = (STRUCTURE,)
        fields["anchors"] = (PLAN,)
        del fields["strong_structure"], fields["extend_endpoints"]
        fields["coverage"] = (COVERAGE,)
        return {"required": fields}

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage):
        model = "REF2VA" if use_ref else "FL2VA"
        prefix = f"WanH3_v07/{model}_low{low:d}_rife{rife:d}_late{late:d}"
        if use_ref:
            prefix += f"_motion{motion:d}_adapt{adaptive:d}"
        else:
            prefix += f"_first-{anchors[0].label()}_last-{anchors[1].label()}"
            prefix += f"_color{color:d}_structure-{structure.lower()}"
            if color or structure != "Off":
                prefix += f"_guide{coverage[0]:d}{coverage[1]:d}"
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3ExperimentV7": H3Experiment, "YAWH3EndpointsV7": H3Endpoints,
    "YAWH3StructureV7": H3Structure, "YAWH3CoverageV7": H3Coverage,
    "YAWH3GuidanceV7": H3Guidance, "YAWH3TrialNamesV7": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3ExperimentV7": "H3 • First and last anchors v0.7",
    "YAWH3EndpointsV7": "H3 • Apply endpoint anchors v0.7",
    "YAWH3StructureV7": "H3 • Structure profile v0.7",
    "YAWH3CoverageV7": "H3 • Guide coverage v0.7",
    "YAWH3GuidanceV7": "H3 • FL2VA guided Euler v0.7",
    "YAWH3TrialNamesV7": "H3 • Comparison filenames v0.7",
}
