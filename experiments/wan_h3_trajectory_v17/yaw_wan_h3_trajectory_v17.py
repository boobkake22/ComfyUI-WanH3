"""Wan to H3 v0.17. Schedule one opening image prediction at full or partial strength."""
import importlib.util
import math
from pathlib import Path


def _load_v9():
    parent = Path(__file__).resolve().parent.parent
    name = "yaw_wan_h3_trajectory_v09.py"
    path = parent / name
    if not path.is_file():
        path = parent / "wan_h3_trajectory_v09" / name
    if not path.is_file():
        raise ImportError("Install the v0.9 dependency packaged with Wan to H3 v0.17.")
    spec = importlib.util.spec_from_file_location("_yaw_v17_endpoints_v9", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v9 = _load_v9()


def _without_first(meta):
    """Drop only frame zero's visual latent. Keep audio, visual tokens and other images."""
    frames = []
    for frame in meta.get("minimax_keyframes", ()):
        if frame["resolved_frame_index"] == 0 and frame.get("latent") is not None:
            if frame.get("audio_latent") is not None:
                frames.append({key: value for key, value in frame.items() if key != "latent"})
        else:
            frames.append(frame)
    result = meta.copy()
    if frames:
        result["minimax_keyframes"] = frames
    else:
        result.pop("minimax_keyframes", None)
    if not any(f.get("latent") is not None for f in frames):
        result.pop("minimax_visual_cond_noise_aug", None)
    return result


def _window(conditioning, sigmas, prediction, strength):
    # The v9 result already releases the first latent after the chosen prediction.
    # Split any earlier interval at a midpoint, off the sampled sigmas. ComfyUI
    # accepts both endpoints of a conditioning interval.
    cut = v9.v7.v6._release_cut(sigmas, 1) if prediction == 2 else math.inf
    result = []
    for tokens, meta in conditioning:
        if not any(f["resolved_frame_index"] == 0 and f.get("latent") is not None
                   for f in meta.get("minimax_keyframes", ())):
            result.append([tokens, meta])
            continue
        if meta.get("timestep_start", math.inf) > cut:
            earlier = _without_first(meta)
            if meta.get("timestep_end", -math.inf) >= cut:
                result.append([tokens, earlier])
                continue
            earlier["timestep_end"] = cut
            result.append([tokens, earlier])
            meta = dict(meta, timestep_start=cut)

        if strength == 1.:
            result.append([tokens, meta])
        else:
            # Weighted positives share a single noisy AV state. Comfy sums
            # predictions, then normalizes by the sum of the active strengths.
            # A single scaled row would cancel in that normalization.
            original = meta.get("strength", 1.)
            result.append([tokens, dict(meta, strength=original * strength)])
            result.append([tokens, dict(_without_first(meta), strength=original * (1. - strength))])
    return result


class H3Endpoints(v9.H3Endpoints):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"].update({
            "first_prediction": ("INT", {"default": 1, "min": 1, "max": 2, "tooltip":
                "With Early 1 or Low frequency + early 1 on the first image, use that image latent "
                "only at the selected schedule step. Tested with an Euler start."}),
            "first_strength": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .05,
                "tooltip": "For a one-step first image anchor, 0 keeps only its visual context, "
                "1 uses the full anchor. Intermediate weights mix joint video and audio predictions "
                "with and without that latent, costing one extra model evaluation."}),
        })
        return fields

    def check_lazy_status(self, positive, sigmas, anchors, length, timing, images, vae, av_latent,
                          first_prediction=1, first_strength=1.):
        return super().check_lazy_status(positive, sigmas, anchors, length, timing, images, vae, av_latent)

    def build(self, positive, sigmas, anchors, length, timing, images, vae, av_latent,
              first_prediction=1, first_strength=1.):
        if first_prediction not in (1, 2) or not 0. <= first_strength <= 1.:
            raise ValueError("Use prediction 1 or 2 and a strength from 0 to 1.")
        first, last = anchors
        if first.steps != 1 or (first_prediction == 1 and first_strength == 1.):
            return super().build(positive, sigmas, anchors, length, timing, images, vae, av_latent)
        if first_strength == 0.:
            semantic = v9.v7.Anchor(0, 0)
            return super().build(positive, sigmas, (semantic, last), length, timing, images, vae, av_latent)

        scheduled = v9.v7.Anchor(first_prediction, first.factor)
        rows, = super().build(positive, sigmas, (scheduled, last), length, timing, images, vae, av_latent)
        return (_window(rows, sigmas, first_prediction, first_strength),)


NODE_CLASS_MAPPINGS = {"YAWH3EndpointsV17": H3Endpoints}
NODE_DISPLAY_NAME_MAPPINGS = {"YAWH3EndpointsV17": "H3 • First image timing and strength v0.17"}
