"""Wan 2.2 → H3 v0.5. Install beside yaw_wan_h3_trajectory_v03.py."""
import math
from pathlib import PurePath

import torch
import torch.nn.functional as F


ENDPOINT_MODES = ("Native", "Soft", "Scheduled", "Semantic only")
# One entry per Euler prediction in the eight-step Turbo workflow. None
# removes the visual rows from H3's packed layout, including their time tags.
RELEASE = (0.999, 0.999, 0.90, 0.75, 0.50, None, None, None)


class H3EndpointMode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (list(ENDPOINT_MODES), {"default": "Scheduled",
                "tooltip": "Semantic only retains the Qwen embeddings and removes the two visual latent anchors."}),
            "soft_signal": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Soft mode only. Linear weight of the clean keyframe in H3's conditioning noise mix."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("mode", "soft_signal")

    def build(self, mode, soft_signal):
        if mode not in ENDPOINT_MODES or not 0 <= soft_signal <= 1:
            raise ValueError("Choose a listed endpoint mode and a Soft signal in [0, 1].")
        return mode, soft_signal


def _endpoint_metadata(meta, signal):
    """Keep Qwen's image/text context and make a fresh H3 visual condition."""
    result = meta.copy()
    if signal is not None:
        result["minimax_visual_cond_noise_aug"] = signal
        return result
    # A zero noise-mix signal would still inject random visual tokens.
    # Remove the video rows entirely before Comfy prepares H3's packed layout.
    keyframes = result.pop("minimax_keyframes", ())
    audio = [{k: v for k, v in frame.items() if k != "latent"}
             for frame in keyframes if frame.get("audio_latent") is not None]
    if audio:
        result["minimax_keyframes"] = audio
    result.pop("minimax_visual_cond_noise_aug", None)
    return result


def _release_windows(sigmas):
    """Group adjacent equal signals, using the actual Euler evaluation sigmas."""
    if not torch.is_tensor(sigmas) or sigmas.ndim != 1 or len(sigmas) < 2:
        raise ValueError("Connect the H3 sampler's sigma schedule to Scheduled mode.")
    values = sigmas.detach().cpu().tolist()
    if (not all(math.isfinite(x) and x >= 0 for x in values)
            or any(a <= b for a, b in zip(values, values[1:]))):
        raise ValueError("Scheduled mode needs finite, nonnegative, strictly descending sigmas.")
    # The terminal sigma is an integration endpoint, never a prediction.
    points = values[:-1]
    count = len(points)
    scale = (len(RELEASE) - 1) / max(count - 1, 1)
    signal = RELEASE[0]
    bounds = {}
    for i in range(1, count):
        next_signal = RELEASE[round(i * scale)]
        if next_signal == signal:
            continue
        # Comfy tests both bounds inclusively. Cut between predictions so
        # exactly one condition is active at every step, even for shifted flows.
        cut = (points[i - 1] + points[i]) * 0.5
        if not points[i] < float(sigmas.new_tensor(cut)) < points[i - 1]:
            raise ValueError("The H3 sampler sigmas are too close to separate the endpoint stages.")
        yield signal, {**bounds, "timestep_end": cut}
        bounds = {"timestep_start": cut}
        signal = next_signal
    yield signal, bounds


class H3Endpoints:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "sigmas": ("SIGMAS",),
            "mode": ("STRING", {"forceInput": True}),
            "soft_signal": ("FLOAT", {"forceInput": True}),
        }}

    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)

    def build(self, positive, sigmas, mode, soft_signal):
        if mode == "Native":
            return (positive,)
        if mode == "Scheduled":
            timing_keys = {"start_percent", "end_percent", "clip_start_percent",
                           "clip_end_percent", "timestep_start", "timestep_end"}
            if any(timing_keys.intersection(meta) for _, meta in positive):
                raise ValueError("Connect unscheduled MiniMax H3 Image to Video conditioning.")
            windows = list(_release_windows(sigmas))
        elif mode == "Soft" and 0 <= soft_signal <= 1:
            windows = [(soft_signal, {})]
        elif mode == "Semantic only":
            windows = [(None, {})]
        else:
            raise ValueError("Choose a valid endpoint mode and Soft signal in [0, 1].")
        conditioned = []
        for tokens, meta in positive:
            for signal, bounds in windows:
                conditioned.append([tokens, {**_endpoint_metadata(meta, signal), **bounds}])
        return (conditioned,)


class H3Model:
    """Resolve only the active model. An inactive missing combo can fail graph validation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"use_ref": ("BOOLEAN", {"default": False})}}

    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL",)

    def load(self, use_ref):
        import folder_paths
        import nodes

        mode = "ref2va" if use_ref else "fl2va"
        filename = f"minimax_h3_{mode}_bf16.safetensors"
        choices = folder_paths.get_filename_list("diffusion_models")
        matches = [name for name in choices if PurePath(name).name == filename]
        if filename in matches:
            selected = filename
        elif len(matches) == 1:
            selected = matches[0]
        elif matches:
            raise ValueError(f"Multiple copies of {filename}. Select one by placing it at the diffusion_models root.")
        else:
            raise ValueError(f"{mode.upper()} needs {filename} in diffusion_models. "
                             "Choose the installed H3 mode or finish downloading that checkpoint.")
        return nodes.UNETLoader().load_unet(selected, weight_dtype="default")


class H3TrialNames:
    @classmethod
    def INPUT_TYPES(cls):
        flags = {
            name: ("BOOLEAN", {"forceInput": True})
            for name in ("use_ref", "low", "rife", "late", "color", "structure", "motion", "adaptive")
        }
        return {"required": {
            **flags,
            "mode": ("STRING", {"forceInput": True}),
            "soft_signal": ("FLOAT", {"forceInput": True}),
            "extend_endpoints": ("BOOLEAN", {"forceInput": True}),
        }}

    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("wan_prefix", "h3_prefix")

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive,
              mode, soft_signal, extend_endpoints):
        model = "REF2VA" if use_ref else "FL2VA"
        prefix = f"WanH3_v05/{model}_low{low:d}_rife{rife:d}_late{late:d}"
        if use_ref:
            prefix += f"_motion{motion:d}_adapt{adaptive:d}"
        else:
            label = {"Native": "native", "Soft": f"soft{soft_signal:.2f}",
                     "Scheduled": "scheduled", "Semantic only": "semantic"}[mode]
            prefix += f"_color{color:d}_structure{structure:d}_{label}"
            if color or structure:
                prefix += f"_ext{extend_endpoints:d}"
        return prefix + "_reference", prefix + "_H3"


def _projection(rgb_factors):
    """Use Comfy's H3 preview basis as a linear proxy for luma and two chroma channels."""
    rgb = torch.as_tensor(rgb_factors, dtype=torch.float32, device="cpu")
    if rgb.shape != (24, 3):
        raise ValueError("The H3 video preview basis must have 24 latent channels and 3 colors.")
    # Row-vector transform to Y, B-Y, R-Y. The preview bias cancels in
    # differences and centered statistics. Only the 3D preview subspace moves.
    y = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32)
    transform = torch.stack((y, torch.tensor([0., 0., 1.]) - y, torch.tensor([1., 0., 0.]) - y), dim=1)
    forward = rgb @ transform
    return forward, torch.linalg.pinv(forward)


def _preview(video, forward):
    return (video.float().movedim(1, -1) @ forward).movedim(-1, 1)


def _palette(planes):
    # Pool only over space. Each temporal group can have its own lighting.
    spread, mean = torch.std_mean(planes, dim=(-2, -1), correction=0, keepdim=True)
    return mean, spread


def _layout(planes, grid_size):
    """Coarse luma only. Discard overall exposure and normalize the spatial contrast."""
    y = planes[:, :1]
    grid = F.adaptive_avg_pool3d(y, grid_size)
    mean, spread = _palette(grid)
    return (grid - mean) / spread.clamp_min(0.03), spread


def _guided_euler(euler, guide, shape, audio_size, rgb_factors, color_strength,
                  structure_strength, structure_steps, extend_endpoints=False):
    """Guide H3's predicted video x0. Native Euler owns integration and callbacks."""
    forward, inverse = _projection(rgb_factors)
    video_size = math.prod(shape)

    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        if tuple(x.shape) != (1, 1, video_size + audio_size):
            raise ValueError("Use the same FL2VA latent for guidance and sampling.")
        if (extra_args or {}).get("denoise_mask") is not None:
            raise ValueError("FL2VA guidance requires the unmasked H3 audiovisual latent.")
        # Endpoint coverage is independent of keyframe conditioning. The final
        # Euler prediction always belongs to H3, even with full temporal coverage.
        steps = max(0, len(sigmas) - 2)
        early = min(steps, structure_steps)
        span = slice(None) if extend_endpoints else slice(1, -1)
        if steps == 0 or (not extend_endpoints and shape[2] <= 2):
            return euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        project, lift = forward.to(x.device), inverse.to(x.device)
        target = _preview(guide[:, :, span].to(x.device), project)
        if color_strength:
            target_mean, target_spread = _palette(target)
        if structure_strength:
            grid_size = (target.shape[2], min(6, guide.shape[3], shape[3]),
                         min(10, guide.shape[4], shape[4]))
            target_layout, _ = _layout(target, grid_size)
        index = 0

        def predict(current, sigma, **kwargs):
            nonlocal index
            raw = model(current, sigma, **kwargs)
            step = index
            index += 1
            use_structure = structure_strength and step < early
            if step >= steps or not (color_strength or use_structure):
                return raw
            result = raw.clone()
            video = result[..., :video_size].view(shape)[:, :, span]
            planes = _preview(video, project)
            delta = torch.zeros_like(planes)
            if color_strength:
                # A spatially uniform affine adjustment per channel and time.
                # A bounded gain avoids amplifying weak early chroma predictions.
                mean, spread = _palette(planes)
                gain = ((target_spread + 0.02) / (spread + 0.02)).clamp(0.67, 1.5)
                weight = color_strength * (1.0 - 0.5 * step / steps)
                delta = weight * (target_mean - mean + (gain - 1) * (planes - mean))
            if use_structure:
                layout, contrast = _layout(planes, grid_size)
                difference = (target_layout - layout) * contrast.clamp_min(0.03)
                smooth = F.interpolate(difference, size=planes.shape[2:], mode="trilinear",
                                       align_corners=False)
                smooth -= smooth.mean(dim=(-2, -1), keepdim=True)
                delta[:, :1].add_(smooth, alpha=structure_strength * (1.0 - step / early))
            correction = (delta.movedim(1, -1) @ lift).movedim(-1, 1)
            video.add_(correction.to(video.dtype))
            return result

        return euler(predict, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

    return sample


class H3Guidance:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "av_latent": ("LATENT",),
            "guide_latent": ("LATENT", {"lazy": True}),
            "color": ("BOOLEAN", {"default": True}),
            "structure": ("BOOLEAN", {"default": True}),
            "color_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Match the Wan shot's changing color, exposure and contrast in the H3 preview space."}),
            "structure_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Guide broad light and dark shapes on a grid of up to 6 × 10 cells."}),
            "structure_steps": ("INT", {"default": 4, "min": 0, "max": 100,
                "tooltip": "Fade structural guidance across these early predictions. The last prediction is free."}),
            "extend_endpoints": ("BOOLEAN", {"default": True,
                "tooltip": "Include the first and last latent groups in whichever guides are enabled."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("SAMPLER",)

    def check_lazy_status(self, av_latent, guide_latent, color, structure,
                          color_strength, structure_strength, structure_steps, extend_endpoints):
        active = (color and color_strength) or (structure and structure_strength and structure_steps)
        return ["guide_latent"] if active and guide_latent is None else []

    def build(self, av_latent, guide_latent, color, structure,
              color_strength, structure_strength, structure_steps, extend_endpoints):
        import comfy.samplers

        color_strength = color_strength if color else 0.0
        structure_strength = structure_strength if structure and structure_steps else 0.0
        if not (color_strength or structure_strength):
            return (comfy.samplers.ksampler("euler"),)

        from comfy.k_diffusion.sampling import sample_euler
        from comfy.latent_formats import MiniMaxH3Video

        if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
            raise ValueError("Use the unmasked latent from MiniMax H3 Image to Video.")
        video, audio = av_latent["samples"].unbind()
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or
                audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Expected a single H3 video and stereo audio pair.")
        guide = guide_latent["samples"]
        if guide.ndim != 5 or guide.shape[:3] != video.shape[:3]:
            raise ValueError("Encode the entire retimed Wan draft with the H3 video VAE.")
        if guide.shape[3] * video.shape[4] != guide.shape[4] * video.shape[3]:
            raise ValueError("Use matching aspect ratios for Wan and H3.")
        fn = _guided_euler(sample_euler, guide, tuple(video.shape), audio.numel(),
                           MiniMaxH3Video.latent_rgb_factors, color_strength,
                           structure_strength, structure_steps, extend_endpoints)
        return (comfy.samplers.KSAMPLER(fn),)


NODE_CLASS_MAPPINGS = {
    "YAWH3EndpointModeV5": H3EndpointMode,
    "YAWH3EndpointsV5": H3Endpoints,
    "YAWH3ModelV5": H3Model,
    "YAWH3GuidanceV5": H3Guidance,
    "YAWH3TrialNamesV5": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3EndpointModeV5": "H3 • Endpoint mode v0.5",
    "YAWH3EndpointsV5": "H3 • Apply endpoint conditioning v0.5",
    "YAWH3ModelV5": "H3 • Load selected checkpoint v0.5",
    "YAWH3GuidanceV5": "H3 • FL2VA color and structure v0.5",
    "YAWH3TrialNamesV5": "H3 • Comparison filenames v0.5",
}
