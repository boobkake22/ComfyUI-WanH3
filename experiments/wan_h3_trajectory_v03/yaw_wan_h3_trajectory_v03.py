"""Experimental Wan 2.2 A14B T2V → MiniMax H3 REF2VA bridge v0.3.

Install this file in ComfyUI/custom_nodes. No model patches or global hooks.
Only the Wan side uses Wan noise. H3 starts from its ordinary packed AV noise.
"""
import math

import torch
import torch.nn.functional as F


class LateHighSigma:
    """Give Wan A14B T2V one more Euler evaluation before the expert handoff."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sigmas_high": ("SIGMAS",),
            "enabled": ("BOOLEAN", {"default": True,
                "tooltip": "Add a high-noise evaluation near σ=0.876. Keep the original handoff. Skip if no high-noise interval remains."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas_high",)
    FUNCTION = "build"

    def build(self, sigmas_high, enabled=True):
        if not enabled:
            return (sigmas_high,)
        s = sigmas_high
        if (not torch.is_tensor(s) or s.ndim != 1 or s.numel() < 2
                or not s.is_floating_point() or not torch.isfinite(s).all().item()
                or not (s[1:] < s[:-1]).all().item() or float(s[0]) > 1 or float(s[-1]) <= 0):
            raise ValueError("Connect Wan T2V sigmas_high, a decreasing partial schedule in (0, 1].")

        # Euler evaluates at each interval's start. Its last endpoint belongs
        # to the next stage and must stay identical for a no-noise continuation.
        upper = float(s[-2])
        lower = max(0.875, float(s[-1]))
        if upper < 0.875:
            raise ValueError("Wan T2V high-noise evaluations must stay at or above σ=0.875.")
        # Compare after casting so short intervals and low-precision schedules
        # cannot produce a duplicate step or a call below the expert boundary.
        for candidate in (0.876, (lower + upper) / 2):
            extra = s.new_tensor([candidate])
            if lower < float(extra[0]) < upper:
                return (torch.cat((s[:-1], extra, s[-1:])),)
        return (s,)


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


def _frame_features(video):
    """One coarse appearance vector per H3 video latent, preserving spatial layout."""
    frames = video[0].transpose(0, 1).float()
    grid = F.adaptive_avg_pool2d(frames, (6, 10))
    return F.normalize(grid.flatten(1), dim=1)


def _motion_path(video, reference_features, radius):
    """Match output time to reference time with bounded, monotone sequence alignment."""
    count = video.shape[2]
    similarity = _frame_features(video) @ reference_features.T
    # One small matrix transfer per guided prediction. Avoid a device sync at
    # every cell of the path search. Weak matches favor the original timing.
    scores = similarity.clamp_min(0.12).cpu().tolist()
    previous = {}
    parents = []
    for i, row in enumerate(scores):
        current = {}
        back = {}
        for j in range(max(0, i - radius), min(count, i + radius + 1)):
            score = row[j] - 0.006 * abs(j - i)
            if i:
                # The source may pause or advance by one or two latent groups.
                # Prefer normal speed unless a different match improves the fit.
                best, parent = max(
                    (previous[k] - 0.025 * abs(j - k - 1), k)
                    for k in (j - 1, j, j - 2) if k in previous
                )
                score += best
                back[j] = parent
            current[j] = score
        parents.append(back)
        previous = current
    path = [max(previous, key=previous.get)]
    for back in reversed(parents[1:]):
        path.append(back[path[-1]])
    return torch.tensor(path[::-1], device=video.device, dtype=torch.long)


def _reference_aug(positive, guide, confidence, amount, seed):
    """Pre-noise only the encoded visual reference, in its own time and space."""
    aligned = _align_confidence(confidence, guide.shape[2]).to(guide.device, torch.float32)
    fitted = F.interpolate(aligned, size=guide.shape[2:], mode="trilinear", align_corners=False)
    weight = amount * (1 - _spatial_blur(fitted).clamp(0, 1))
    # A private stream keeps comparisons repeatable and independent of the
    # sampler's AV noise stream, including when the graph is partially cached.
    generator = torch.Generator(device="cpu").manual_seed(int(seed) ^ 0x59415703)
    noise = torch.randn(guide.shape, device="cpu", dtype=torch.float32, generator=generator)
    changed = torch.lerp(guide.float(), noise.to(guide.device), weight).to(guide.dtype)
    result = []
    for tokens, meta in positive:
        if "minimax_refs" in meta:
            refs = [
                {**ref, "latent": changed}
                if ref.get("kind") in ("video", "video_audio") and ref.get("latent") is guide
                else ref for ref in meta["minimax_refs"]
            ]
            meta = {**meta, "minimax_refs": refs}
        result.append([tokens, meta])
    return result


def _guided_euler(euler, guide, video_shape, audio_count, confidence, strength, guide_steps,
                  motion_radius=0):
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
        features = _frame_features(target) if motion_radius else None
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
            aligned, trust = target, reliability
            if features is not None:
                path = _motion_path(video, features, motion_radius)
                aligned = target.index_select(2, path)
                trust = reliability.index_select(2, path)
            correction = _spatial_blur(aligned - video.float())
            video.add_((weight * trust * correction).to(video.dtype))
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
            "h3_noise": ("NOISE",),
            "strength": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Early spatial guidance. Zero selects native Euler."}),
            "guide_steps": ("INT", {"default": 4, "min": 0, "max": 100,
                "tooltip": "Linearly fade the extra guidance over this many Euler predictions."}),
            "reference_signal": ("FLOAT", {"default": 0.999, "min": 0.5, "max": 1.0, "step": 0.001,
                "tooltip": "H3 visual conditioning signal. Native 0.999. Lower values add reference noise throughout sampling."}),
            "motion_align": ("BOOLEAN", {"default": True,
                "tooltip": "During early Euler guidance, match the reference to H3's predicted timing."}),
            "adaptive_reference": ("BOOLEAN", {"default": True,
                "tooltip": "Add local noise to H3's visual reference where Wan predictions disagree."}),
            "motion_window": ("INT", {"default": 9, "min": 1, "max": 24,
                "tooltip": "Search this many H3 latent groups in either direction. 9 is about 1.3 seconds."}),
            "adaptive_amount": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Maximum local noise mix at zero confidence. High-confidence areas receive less."}),
        }}

    CATEGORY = "YAW/Wan to H3"
    RETURN_TYPES = ("SAMPLER", "CONDITIONING")
    RETURN_NAMES = ("sampler", "positive")
    FUNCTION = "build"

    def build(self, positive, av_latent, confidence, h3_noise, strength, guide_steps, reference_signal,
              motion_align, adaptive_reference, motion_window, adaptive_amount):
        import comfy.samplers
        from comfy.k_diffusion.sampling import sample_euler

        # Do not mutate cached conditioning. This knob affects H3's visual
        # reference augmentation, independently of the extra Euler guidance.
        if reference_signal != 0.999:
            positive = [[tokens, {**meta, "minimax_visual_cond_noise_aug": reference_signal}]
                        for tokens, meta in positive]
        guided = strength > 0 and guide_steps > 0
        adaptive = adaptive_reference and adaptive_amount > 0
        if not (guided or adaptive):
            return comfy.samplers.ksampler("euler"), positive
        guide, shape, audio_count = _guide_tensors(positive, av_latent, confidence)
        if adaptive:
            positive = _reference_aug(positive, guide, confidence, adaptive_amount, h3_noise.seed)
        if not guided:
            return comfy.samplers.ksampler("euler"), positive
        # The additional Euler correction always sees the clean encoding.
        fn = _guided_euler(sample_euler, guide, shape, audio_count, confidence, strength,
                           guide_steps, motion_window if motion_align else 0)
        return comfy.samplers.KSAMPLER(fn), positive


NODE_CLASS_MAPPINGS = {
    "YAWCaptureWanNoiseV3": CaptureWanNoise,
    "YAWWanTrajectoryV3": WanTrajectory,
    "YAWH3TrajectoryEulerV3": H3TrajectoryEuler,
    "YAWLateHighSigmaV3": LateHighSigma,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWCaptureWanNoiseV3": "Wan • Capture initial noise v0.3",
    "YAWWanTrajectoryV3": "Wan • Estimate trajectory v0.3",
    "YAWH3TrajectoryEulerV3": "H3 • Trajectory Euler v0.3",
    "YAWLateHighSigmaV3": "Wan • Late high evaluation v0.3",
}
