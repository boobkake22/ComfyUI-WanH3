"""Experimental Wan 2.2 A14B T2V → MiniMax H3 REF2VA bridge for ComfyUI.

Install this file in ComfyUI/custom_nodes. No model patches or global hooks.
Only the Wan side uses Wan noise. H3 starts from its ordinary packed AV noise.
"""
import math

import torch
import torch.nn.functional as F


class _CapturedNoise:
    def __init__(self, seed, samples):
        self.seed = seed
        self.samples = samples

    def generate_noise(self, latent):
        if latent["samples"].shape != self.samples.shape:
            raise ValueError("Wan's starting canvas changed after capturing noise.")
        return self.samples.clone()


class CaptureWanNoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"noise": ("NOISE",), "empty_wan_latent": ("LATENT",)}}

    CATEGORY = "YAW/Wan to H3"
    RETURN_TYPES = ("NOISE", "YAW_WAN_EPSILON")
    RETURN_NAMES = ("wan_noise", "initial_noise")
    FUNCTION = "capture"

    def capture(self, noise, empty_wan_latent):
        x = empty_wan_latent["samples"]
        if x.ndim != 5 or x.shape[:2] != (1, 16) or empty_wan_latent.get("noise_mask") is not None:
            raise ValueError("Use an unmasked, single 16-channel Wan A14B T2V latent.")
        if torch.count_nonzero(x).item():
            raise ValueError("Start from the empty Wan T2V canvas, before the high sampler.")
        eps = noise.generate_noise(empty_wan_latent)
        if eps.shape != x.shape:
            raise ValueError("Wan noise and starting canvas must have the same shape.")
        return _CapturedNoise(noise.seed, eps), eps


def _trajectory(fmt, state, last, eps, sigma, mix):
    """Recover the Euler path mean in normalized Wan coordinates.

    CONST returns x_s / (1 - s) through process_out. For an unmasked Euler
    path starting at s=1, subtracting s/(1-s) times the *actual starting*
    noise leaves the average of the intermediate x0 predictions weighted by
    consecutive differences in 1/s. This is not another denoiser evaluation.
    """
    if not 0 < sigma < 1 or not 0 <= mix <= 1:
        raise ValueError("Expected a partial Wan pass with 0 < final sigma < 1 and mix in [0,1].")
    if state.shape != last.shape or last.shape != eps.shape:
        raise ValueError("Use the output, denoised_output and noise from the same Wan canvas.")
    latest = fmt.process_in(last.float())
    scaled_state = fmt.process_in(state.to(latest))
    mean = scaled_state - eps.to(latest) * (sigma / (1.0 - sigma))
    delta = mean - latest
    # A heuristic, not a calibrated probability. Larger disagreements make
    # a weaker additional H3 constraint. Measure in standardized Wan units.
    confidence = (1.0 + delta.square().mean(dim=1, keepdim=True) / 0.35**2).reciprocal()
    if not torch.isfinite(delta).all().item():
        raise ValueError("Non-finite Wan trajectory. Check sampling settings before decoding.")
    draft = last if mix == 0 else fmt.process_out(latest.lerp(mean, mix)).to(last)
    return draft, confidence


class WanTrajectory:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "wan_model": ("MODEL",),
            "initial_noise": ("YAW_WAN_EPSILON",),
            "state": ("LATENT",),
            "last_prediction": ("LATENT",),
            "used_sigmas": ("SIGMAS",),
            "trajectory_mix": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "0 keeps the last Wan x0. 1 takes only the Euler path mean. Higher can look softer."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    RETURN_TYPES = ("LATENT", "YAW_WAN_CONFIDENCE")
    RETURN_NAMES = ("draft", "confidence")
    FUNCTION = "estimate"

    def estimate(self, wan_model, initial_noise, state, last_prediction, used_sigmas, trajectory_mix):
        if len(used_sigmas) < 2:
            raise ValueError("Supply the schedule actually used by the last Wan sampler.")
        fmt = wan_model.get_model_object("latent_format")
        if fmt.latent_channels != 16:
            raise ValueError("This experiment is for Wan A14B with the 16-channel Wan 2.1 VAE.")
        draft, confidence = _trajectory(fmt, state["samples"], last_prediction["samples"],
                                        initial_noise, float(used_sigmas[-1]), trajectory_mix)
        return {**last_prediction, "samples": draft}, confidence


def _guide_tensors(positive, av_latent, confidence):
    if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
        raise ValueError("Use the unmasked AV latent from MiniMax H3 Reference to Video.")
    video, audio = av_latent["samples"].unbind()
    if (video.ndim != 5 or video.shape[:2] != (1, 24) or audio.ndim != 4
            or audio.shape[:3] != (1, 32, 2)):
        raise ValueError("Expected a single H3 video and stereo audio pair.")
    refs = positive[0][1].get("minimax_refs", [])
    refs = [r for r in refs if r.get("kind") in ("video", "video_audio")]
    if len(refs) != 1 or "latent" not in refs[0]:
        raise ValueError("Connect one Wan video as <Video 1> and the H3 video VAE to REF2VA.")
    guide = refs[0]["latent"]
    if guide.ndim != 5 or guide.shape[:3] != video.shape[:3]:
        raise ValueError("Fit the reference to the full H3 timeline before encoding it.")
    if confidence.ndim != 5 or confidence.shape[:2] != (1, 1):
        raise ValueError("Expected the confidence map from Wan Trajectory.")
    return guide, tuple(video.shape), audio.numel()


def _spatial_blur(x):
    # No temporal pooling. A moving hand should not be copied into adjacent frames.
    return F.avg_pool3d(x, (1, 3, 3), stride=1, padding=(0, 1, 1), count_include_pad=False)


def _align_confidence(confidence, target_t):
    """Map frame-group centers across the retimed shot, including H3's short groups."""
    # Wan groups frames as 1,4,4,..., while H3 repeats 1,4,4,4,4 every 17 frames.
    # Match on normalized shot time. The map is approximate at duplicated frames.
    source_t = confidence.shape[2]
    if source_t == 1:
        return confidence.expand(-1, -1, target_t, -1, -1)
    widths = [1 if i % 5 == 0 else 4 for i in range(target_t)]
    centers = []
    start = 0
    for width in widths:
        centers.append(start + (width - 1) / 2)
        start += width
    frame = torch.tensor(centers, device=confidence.device) * (4 * (source_t - 1) / max(1, start - 1))
    source = torch.where(frame < 2.5, frame / 2.5, (frame + 1.5) / 4).clamp(0, source_t - 1)
    lo, hi = source.floor().long(), source.ceil().long()
    return torch.lerp(confidence.index_select(2, lo), confidence.index_select(2, hi),
                      (source - lo).view(1, 1, -1, 1, 1))


def _guided_euler(euler, guide, video_shape, audio_count, confidence, strength, guide_steps):
    """Delegate all integration and callbacks to ComfyUI's stock Euler."""
    n_video = math.prod(video_shape)

    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        if not strength or not guide_steps:
            return euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        if tuple(x.shape) != (1, 1, n_video + audio_count):
            raise ValueError("The H3 sampler and Reference to Video node must share the same AV latent.")
        if (extra_args or {}).get("denoise_mask") is not None:
            raise ValueError("The experimental Euler guide does not support masked sampling.")
        # Always leave the last Euler step entirely to H3. No state survives this call.
        steps = min(guide_steps, len(sigmas) - 2)
        if steps < 1:
            return euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        def fit(t):
            t = t.to(device=x.device, dtype=torch.float32)
            return F.interpolate(t, size=video_shape[2:], mode="trilinear", align_corners=False)
        target = fit(guide)
        reliability = _spatial_blur(fit(_align_confidence(confidence, video_shape[2]))).clamp_(0, 1)
        index = 0

        def predict(current, sigma, **kwargs):
            nonlocal index
            raw = model(current, sigma, **kwargs)
            step = index
            index += 1
            if step >= steps:
                return raw
            weight = strength * (1.0 - step / steps)
            # Only the video prefix is in this VAE space. Never unpack, rescale
            # or re-noise the audio suffix on the model's shifted audio schedule.
            result = raw.clone()
            video = result[..., :n_video].view(video_shape)
            correction = _spatial_blur(target - video.float())
            video.add_((weight * reliability * correction).to(video.dtype))
            return result

        return euler(predict, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

    return sample


class H3TrajectoryEuler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "av_latent": ("LATENT",),
            "confidence": ("YAW_WAN_CONFIDENCE",),
            "strength": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Early spatial guidance. Zero selects native Euler."}),
            "guide_steps": ("INT", {"default": 4, "min": 0, "max": 100,
                "tooltip": "Linearly fade the extra guidance over this many Euler predictions."}),
            "reference_signal": ("FLOAT", {"default": 0.999, "min": 0.5, "max": 1.0, "step": 0.001,
                "tooltip": "H3 visual conditioning signal. Native 0.999. Lower values add reference noise throughout sampling."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    RETURN_TYPES = ("SAMPLER", "CONDITIONING")
    RETURN_NAMES = ("sampler", "positive")
    FUNCTION = "build"

    def build(self, positive, av_latent, confidence, strength, guide_steps, reference_signal):
        import comfy.samplers
        from comfy.k_diffusion.sampling import sample_euler

        # Do not mutate cached conditioning. This knob affects H3's visual
        # reference augmentation, independently of the extra Euler guidance.
        if reference_signal != 0.999:
            positive = [[tokens, {**meta, "minimax_visual_cond_noise_aug": reference_signal}]
                        for tokens, meta in positive]
        if not strength or not guide_steps:
            return comfy.samplers.ksampler("euler"), positive
        guide, shape, audio_count = _guide_tensors(positive, av_latent, confidence)
        fn = _guided_euler(sample_euler, guide, shape, audio_count, confidence, strength, guide_steps)
        return comfy.samplers.KSAMPLER(fn), positive


NODE_CLASS_MAPPINGS = {
    "YAWCaptureWanNoise": CaptureWanNoise,
    "YAWWanTrajectory": WanTrajectory,
    "YAWH3TrajectoryEuler": H3TrajectoryEuler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWCaptureWanNoise": "Wan • Capture initial noise",
    "YAWWanTrajectory": "Wan • Estimate trajectory",
    "YAWH3TrajectoryEuler": "H3 • Trajectory Euler",
}
