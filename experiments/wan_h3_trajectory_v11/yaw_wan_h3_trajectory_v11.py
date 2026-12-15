"""Wan 2.2 → H3 v0.11. Continuous motion guidance for the FL2VA Euler sampler."""
import importlib.util
import logging
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# In the ZIP this file is the package's __init__.py. Earlier releases are
# standalone Comfy nodes, each in a sibling version folder in the repository.
_root = Path(__file__).resolve().parent
_base = _root.parent / "yaw_wan_h3_trajectory_v09.py"
if not _base.is_file():
    _base = _root.parent / "wan_h3_trajectory_v09" / _base.name
v9 = _load("_yaw_v09_base", _base)
v8, v7 = v9.v8, v9.v7
motion = _load("_yaw_motion_v11", _root / "wan_h3_motion.py")
diagnostics = _load("_yaw_diagnostics_v11", _root / "diagnostics.py")
MOTION = "YAW_H3_MOTION_V11"
PACES = ("Use switches", "H3 pace")


class MotionPlan(NamedTuple):
    flow: bool
    phase: bool
    activity: bool
    pace: str
    gain: float
    steps: int
    window_frames: int

    @property
    def enabled(self):
        return self.pace == PACES[0] and self.gain > 0 and (self.flow or self.phase or self.activity)

    def label(self):
        if self.pace == PACES[1]:
            return "h3pace"
        if not self.enabled:
            return "v09"
        return (f"f{int(self.flow)}p{int(self.phase)}a{int(self.activity)}"
                f"-g{self.gain:g}-n{self.steps}-w{self.window_frames}")


class H3Motion:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (MOTION, v7.STRUCTURE, v8.TEMPORAL, v9.TIMING)
    RETURN_NAMES = ("motion_plan", "structure", "temporal", "timing")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "structure": (v7.STRUCTURE,), "temporal": (v8.TEMPORAL,), "timing": (v9.TIMING,),
            "flow": ("BOOLEAN", {"default": False, "tooltip":
                "Steer broad H3 movement using local Wan displacement and direction."}),
            "phase": ("BOOLEAN", {"default": True, "tooltip":
                "Advance or delay H3's own coarse features where the two motion patterns match."}),
            "activity": ("BOOLEAN", {"default": True, "tooltip":
                "Strengthen or damp broad movement as the draft speeds up or settles."}),
            "pace": (list(PACES), {"default": PACES[0], "tooltip":
                "H3 pace bypasses all three controls, Structure, Temporal, early timing and interior "
                "anchors. First/last conditioning and optional color remain independent."}),
            "gain": ("FLOAT", {"default": .04, "min": 0., "max": .15, "step": .005, "tooltip":
                "First video update gain for the combined, bounded correction. Zero restores v0.9."}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 12, "tooltip":
                "Fade the correction over these Euler updates. The final prediction is always free."}),
            "window_frames": ("INT", {"default": 24, "min": 8, "max": 72, "tooltip":
                "Local context in H3 frames at 24 fps. Phase searches up to half this far either way."}),
        }}

    def build(self, structure, temporal, timing, flow, phase, activity, pace, gain, steps, window_frames):
        if pace not in PACES or not 0 <= gain <= .15 or not 1 <= steps <= 12 or not 8 <= window_frames <= 72:
            raise ValueError("Use a listed pace, gain 0–0.15, 1–12 steps and a window of 8–72 frames.")
        if pace == PACES[1]:
            flow = phase = activity = False
            structure = "Off"
            temporal = temporal._replace(strength=0.)
            timing = timing._replace(intermediate=False, low_frequency=False, frames=(), early_gain=0.)
        return MotionPlan(flow, phase, activity, pace, gain, steps, window_frames), structure, temporal, timing


def _average(value):
    """A small spatial neighborhood, never an average across temporal groups."""
    return F.avg_pool2d(value.movedim(-1, 1), 3, stride=1, padding=1,
                        count_include_pad=False).movedim(1, -1)


def _signal(field, dt):
    # Cells per four pixel frames. Take magnitudes before spatial averaging so
    # two people passing in opposite directions still register as active.
    displacement, confidence = field
    speed = displacement * (4. / dt[:, None, None, None])
    magnitude = speed.norm(dim=-1, keepdim=True)
    speed = speed * (2. / magnitude.clamp_min(2.))
    c = confidence.unsqueeze(-1)
    weight = _average(c)
    data = torch.cat((speed, magnitude.clamp_max(2.)), -1)
    return _average(data * c) / weight.clamp_min(.05), weight


def _mix_time(kernel, frames):
    return (kernel @ frames.flatten(1)).reshape(len(kernel), *frames.shape[1:])


def _time_sample(data, clock, when):
    """Linear interpolation at pixel times, including H3's one-frame groups."""
    right = torch.searchsorted(clock, when.contiguous()).clamp(1, len(clock) - 1)
    left = right - 1
    amount = ((when - clock[left]) / (clock[right] - clock[left])).clamp(0., 1.)
    if when.ndim == 1:
        return torch.lerp(data[left], data[right], amount[:, None, None, None])
    def gather(index):
        return data.gather(0, index[..., None].expand(*index.shape, data.shape[-1]))
    return torch.lerp(gather(left), gather(right), amount[..., None])


def _phase_lag(source, current, clock, window, probe=None):
    """Estimate signed local lag from direction and activity, with zero as the null hypothesis."""
    mid = (clock[1:] + clock[:-1]) * .5
    if len(mid) < 3:
        return clock.new_zeros(len(clock), *source[0].shape[1:3])
    target, tc = source
    own, oc = current
    # Compare lag hypotheses on the actual group clock. Normalized covariance
    # rejects stationary or unchanging motion and ignores constant speed scale.
    radius = window / 2
    distance = clock[:, None] - mid[None, :]
    kernel = torch.exp(-.5 * (distance / (window * .25)).square()) * clock.diff()[None, :]
    kernel *= (distance.abs() <= radius)
    kernel /= kernel.sum(1, keepdim=True).clamp_min(1e-6)
    samples = torch.cat((own, oc), -1)
    scores, support = [], []
    stride = 3
    offsets = list(range(-int(radius // stride) * stride, int(radius) + 1, stride))
    for shift in offsets:
        when = mid + shift
        sampled = _time_sample(samples, mid, when)
        test = sampled[..., :3]
        valid = ((when >= mid[0]) & (when <= mid[-1]))[:, None, None, None]
        w = (tc * sampled[..., 3:]).clamp_min(0.).sqrt() * valid
        products = torch.cat((w, w * target, w * test, w * (target * test).sum(-1, True),
                              w * target.square().sum(-1, True), w * test.square().sum(-1, True)), -1)
        moments = _mix_time(kernel, products)
        mass = moments[..., 0]
        moments = moments / mass[..., None].clamp_min(.001)
        a, b = moments[..., 1:4], moments[..., 4:7]
        cov = moments[..., 7] - (a * b).sum(-1)
        va = (moments[..., 8] - a.square().sum(-1)).clamp_min(0.)
        vb = (moments[..., 9] - b.square().sum(-1)).clamp_min(0.)
        # A ridge inside the correlation score favors higher-amplitude offsets
        # even for two identical ramps. Gate flat windows *after* ranking.
        corr = (cov / (va * vb).clamp_min(1e-10).sqrt()).clamp(-1., 1.)
        reliable = ((mass - .08) / .32).clamp(0., 1.)
        energy = (torch.minimum(va, vb) / .01).clamp(0., 1.)
        scores.append(corr - .12 * abs(shift) / radius - .15 * (1. - reliable))
        support.append(reliable * energy)
    scores = torch.stack(scores)
    best, index = scores.max(0)
    advantage = best - scores[offsets.index(0)]
    confidence = ((best - .25) / .45).clamp(0., 1.) * (advantage / .25).clamp(0., 1.)
    quality = torch.stack(support).gather(0, index[None]).squeeze(0)
    # Do not shift aligned motion, even at the edge of a near-flat window
    # where an ill-conditioned correlation can favor a neighboring pulse.
    mismatch = (target - own).square().sum(-1, keepdim=True) * tc * oc
    disagreement = _mix_time(kernel, mismatch).squeeze(-1)
    winner = clock.new_tensor(offsets)[index]
    gate = (disagreement / .005).clamp_max(1.)
    lag = winner * confidence * quality * gate
    smoothed = _average(lag[..., None]).squeeze(-1)
    if probe is not None:
        probe.update(winner=winner, best=best, advantage=advantage, confidence=confidence,
                     quality=quality, disagreement_gate=gate, gated=lag, smoothed=smoothed)
    return smoothed


def _warp(cells, offset):
    """Move coarse H3 features in space. A zero offset returns exactly zero correction."""
    _, rows, cols, _ = cells.shape
    y, x = torch.meshgrid(torch.arange(rows, device=cells.device),
                          torch.arange(cols, device=cells.device), indexing="ij")
    coords = torch.stack((x, y), -1).float() + .5
    scale = cells.new_tensor([2. / cols, 2. / rows])
    positions = (coords - offset) * scale - 1.
    warped = F.grid_sample(cells.movedim(-1, 1), positions, align_corners=False,
                           padding_mode="border").movedim(1, -1)
    return torch.where(offset.abs().sum(-1, keepdim=True) > 1e-6, warped - cells, 0.)


def _motion_delta(cells, source, current, clock, plan, probe=None):
    """Return [T,H,W,C] using H3's own features and two motion measurements only."""
    target, tc = source
    own, oc = current
    dt = clock.diff()
    delta = torch.zeros_like(cells)
    if plan.flow or plan.activity:
        # Integrate a short, decaying history of displacement errors. Unreliable
        # matches have little influence. No drift is carried across the shot.
        age = clock[:, None] - clock[None, 1:]
        memory = torch.exp(-age.clamp_min(0.) / (plan.window_frames * .25))
        memory *= (age >= 0) & (age <= plan.window_frames * .5)
        trust = (tc * oc).clamp_min(0.).sqrt()
        error = torch.zeros_like(own[..., :2])
        if plan.flow:
            error += target[..., :2] - own[..., :2]
        if plan.activity:
            # Change speed along H3's own direction. A static, textured target
            # can brake motion, while an unknown target produces zero weight.
            diff = target[..., 2:] - own[..., 2:]
            speed_error = diff.sign() * (diff.abs() - .055).clamp_min(0.)
            error += own[..., :2] * (speed_error / (own[..., 2:] + .08)).clamp(-1., 1.)
        offset = _mix_time(memory, error * trust * (dt[:, None, None, None] / 4.))
        offset *= .85 / offset.norm(dim=-1, keepdim=True).clamp_min(.85)
        delta += _warp(cells, offset)
        if probe is not None:
            probe["spatial"] = diagnostics.cell_rms(delta)
    if plan.phase:
        lag = _phase_lag(source, current, clock, plan.window_frames, probe)
        # Only borrow coarse features from H3's own prediction. A large lag is
        # corrected gradually to avoid copying an entire gesture into one step.
        when = clock[:, None, None] + lag.clamp(-6., 6.)
        phase_delta = _time_sample(cells, clock, when) - cells
        delta += phase_delta
        if probe is not None:
            probe["phase"] = diagnostics.cell_rms(phase_delta)
    # Center only over moving cells. A match on one side of the canvas should
    # leave unrelated, untracked regions alone. Bound all controls together.
    known = (tc * oc) > .0025
    visible = torch.cat((known[:1], known), 0) | torch.cat((known, known[-1:]), 0)
    active = visible & (delta.abs().amax(-1, keepdim=True) > 1e-6)
    if probe is not None:
        probe.update(active=active[..., 0], combined=diagnostics.cell_rms(delta))
    delta = torch.where(active, delta, 0.)
    mean = delta.sum((1, 2), keepdim=True) / active.sum((1, 2), keepdim=True).clamp_min(1)
    delta -= mean * active
    rms = delta.square().mean(-1, keepdim=True).amax((1, 2), keepdim=True).sqrt()
    scale = .35 / rms.clamp_min(.35)
    bounded = delta * scale
    if probe is not None:
        probe.update(centered=diagnostics.cell_rms(delta), bounded=diagnostics.cell_rms(bounded),
                     scale=scale.flatten())
    return bounded


def _measure(video, basis, grid):
    # Use the built-in H3 preview luminance so the matcher need not decode the
    # VAE or retain the transformer's activations for any of the predictions.
    frames = video[0].movedim(1, 0).float()
    luma = (frames.movedim(1, -1) @ basis).unsqueeze(1)
    fields = motion.match(luma, grid)
    return F.adaptive_avg_pool2d(frames, grid).movedim(1, -1), fields


def _lift(delta, size):
    planes = F.interpolate(delta.movedim(-1, 1), size=size, mode="bilinear", align_corners=False)
    return planes.transpose(0, 1).unsqueeze(0)


def _motion_euler(images, plan, guide, shape, audio_size, coverage, temporal, timing, basis, trace):
    """Compose the v0.8/v0.9 updates with one video-only increment after Euler."""
    from comfy.k_diffusion.sampling import sample_euler, to_d, trange

    size = math.prod(shape)
    span = slice(None if coverage[0] else 1, None if coverage[1] else -1)
    grid = (min(12, max(2, shape[3] // 4)), min(21, max(2, shape[4] // 4)))

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        args = {} if extra_args is None else extra_args
        if tuple(x.shape) != (1, 1, size + audio_size) or args.get("denoise_mask") is not None:
            raise ValueError("Use the unmasked H3 AV latent connected to the motion sampler.")
        count = len(sigmas) - 1
        if count < 2:
            return sample_euler(model, x, sigmas, extra_args=args, callback=callback, disable=disable)
        clock = v8._clock(shape[2], slice(None))[0].to(x.device)
        dt = clock.diff()
        source = _signal(motion.extract(images, clock, grid), dt)
        luma = basis.to(x.device)
        legacy = (temporal.strength or timing.early_gain) and len(clock[span]) >= 2
        if legacy:
            coarse = (min(6, shape[3], guide.shape[3]), min(10, shape[4], guide.shape[4]))
            band, weights = v8._filters(shape[2], span, temporal.context_frames, x.device)
            target = v8._motion(guide[:, :, span].to(x.device), coarse, band, weights)
            activity = v8._activity(target, weights)
        duration = min(plan.steps, count - 1)
        early_duration = min(timing.early_steps, count - 1)
        report = None
        if trace:
            report = diagnostics.start(plan, timing, temporal, coverage, clock, grid, len(images),
                                       sigmas, args.get("seed"), x.dtype)
        s_in = x.new_ones([x.shape[0]])
        for i in trange(count, disable=disable):
            sigma = sigmas[i]
            clean = model(x, sigma * s_in, **args)
            video = clean[..., :size].view(shape)
            probe = {} if report is not None else None
            gain = 0.
            if i < duration or probe is not None:
                cells, measured = _measure(video, luma, grid)
                own = _signal(measured, dt)
            if i < duration:
                delta = _motion_delta(cells, source, own, clock, plan, probe)
                gain = plan.gain * (1. - i / duration)
            # Also measure the residual delay AFTER motion guidance has stopped.
            # These predictions already exist. Never request another model evaluation.
            if probe is not None and (not plan.phase or i >= duration):
                _phase_lag(source, own, clock, plan.window_frames, probe)
            early = timing.early_gain * (1. - i / early_duration) if i < early_duration else 0.
            regular = temporal.strength if i < count - 1 else 0.
            if legacy and (early or regular):
                old = v8._correction(video[:, :, span], target, activity, band, weights)
                if regular:
                    clean = clean.clone()
                    clean[..., :size].view(shape)[:, :, span].add_(old.to(clean.dtype), alpha=regular)
            d = to_d(x, sigma, clean)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": clean})
            if probe is not None:
                previous = x[..., :size].view(shape)[:, :, span]
            x = x + d * (sigmas[i + 1] - sigma)
            state = x[..., :size].view(shape)[:, :, span]
            if probe is not None:
                euler_state = state.clone() if gain or (legacy and early) else state
                before_motion = euler_state
            if legacy and early:
                state.add_(old.to(x.dtype), alpha=early)
                if probe is not None:
                    before_motion = state.clone() if gain else state
            if i < duration:
                update = _lift(delta, shape[-2:])[:, :, span]
                state.add_(update.to(x.dtype), alpha=gain)
            if probe is not None:
                try:
                    diagnostics.record(report, probe, source, own, clock, span, gain,
                                       early if legacy else 0., regular if legacy else 0.,
                                       previous, euler_state, before_motion, state,
                                       update if gain else None)
                except Exception:
                    logging.exception("YAW v0.11 trace failed at step %d. Continuing render.", i + 1)
                    report = None
                del previous, before_motion, euler_state, probe
        if report is not None:
            diagnostics.write_report(report)
        return x

    return sample


class H3Guidance(v9.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"].update({"motion_plan": (MOTION,), "wan_images": ("IMAGE", {"lazy": True})})
        fields["required"]["trace_structure"][1]["tooltip"] = (
            "With motion enabled, save per-step lag, gating and actual video updates in "
            "output/WanH3_v11. Includes measurements after guidance ends. Adds GPU work.")
        return fields

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength, coverage,
                          standard_strength, standard_steps, trace_structure, temporal, timing,
                          motion_plan, wan_images):
        needs = super().check_lazy_status(av_latent, guide_latent, color, structure, color_strength,
                                          coverage, standard_strength, standard_steps, trace_structure,
                                          temporal, timing)
        if motion_plan.enabled and wan_images is None:
            needs.append("wan_images")
        return needs

    def build(self, av_latent, guide_latent, color, structure, color_strength, coverage, standard_strength,
              standard_steps, trace_structure, temporal, timing, motion_plan, wan_images):
        args = (av_latent, guide_latent, color, structure, color_strength, coverage, standard_strength,
                standard_steps, trace_structure, temporal, timing)
        if not motion_plan.enabled:
            # Keep the original lazy dispatch and Euler implementation intact.
            return v9.H3Guidance().build(*args)

        import comfy.samplers
        from comfy.latent_formats import MiniMaxH3Video

        if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
            raise ValueError("Connect the unmasked joint H3 video and audio latent.")
        video, audio = av_latent["samples"].unbind()
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or video.shape[2] < 2 or (video.shape[2] - 2) % 5
                or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Expected a single H3 FL2VA video and stereo audio pair on its native clock.")
        if (wan_images is None or wan_images.ndim != 4 or len(wan_images) < 2 or wan_images.shape[-1] < 3
                or wan_images.shape[1] * video.shape[4] != wan_images.shape[2] * video.shape[3]):
            raise ValueError("Use the native decoded Wan images at the H3 aspect ratio, before RIFE.")
        guide = None
        if super().check_lazy_status(av_latent, None, *args[2:]):
            guide = guide_latent["samples"]
            if (guide.ndim != 5 or guide.shape[:3] != video.shape[:3] or
                    guide.shape[3] * video.shape[4] != guide.shape[4] * video.shape[3]):
                raise ValueError("Use a matching retimed H3 VAE guide for the older sampler controls.")
        rgb = MiniMaxH3Video.latent_rgb_factors
        with torch.autocast(device_type="cpu", enabled=False):
            factors = torch.as_tensor(rgb, dtype=torch.float32, device="cpu")
            luma = factors @ factors.new_tensor([.2126, .7152, .0722])
        shape = tuple(video.shape)
        fn = _motion_euler(wan_images, motion_plan, guide, shape, audio.numel(), coverage, temporal,
                           timing, luma, trace_structure)
        if v7.H3Guidance().check_lazy_status(av_latent, None, *args[2:9]):
            fn = v7._guide(fn, guide, shape, audio.numel(), rgb, color_strength if color else 0.,
                           structure, standard_strength, standard_steps, coverage, trace_structure)
        return (comfy.samplers.KSAMPLER(fn),)


class H3TrialNames(v9.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["motion_plan"] = (MOTION,)
        return fields

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage,
              temporal, timing, motion_plan):
        name, _ = super().build(use_ref, low, rife, late, color, structure, motion, adaptive,
                                anchors, coverage, temporal, timing)
        prefix = name.replace("WanH3_v09/", "WanH3_v11/", 1).removesuffix("_reference")
        if not use_ref:
            if motion_plan.enabled and "_guide" not in prefix:
                prefix += f"_guide{coverage[0]:d}{coverage[1]:d}"
            prefix += "_" + motion_plan.label()
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3MotionV11": H3Motion,
    "YAWH3GuidanceV11": H3Guidance,
    "YAWH3TrialNamesV11": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3MotionV11": "H3 • Motion guidance v0.11",
    "YAWH3GuidanceV11": "H3 • FL2VA guided Euler v0.11",
    "YAWH3TrialNamesV11": "H3 • Comparison filenames v0.11",
}
