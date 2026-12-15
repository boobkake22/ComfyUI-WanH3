"""Wan 2.2 → H3 v0.15. Continuous motion guidance for the FL2VA Euler sampler."""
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
motion = _load("_yaw_motion_v15", _root / "wan_h3_motion.py")
diagnostics = _load("_yaw_diagnostics_v15", _root / "diagnostics.py")
controls = _load("_yaw_timing_v15", _root / "timing_controls.py")
MOTION = "YAW_H3_MOTION_V15"
PACES = ("Use switches", "H3 pace")


class MotionPlan(NamedTuple):
    flow: bool
    phase: bool
    activity: bool
    pace: str
    gain: float
    steps: int
    window_frames: int
    wide_lookup: bool = True
    higher_limit: bool = True
    extend_guidance: bool = False
    lookup_frames: int = 12
    correction_limit: float = .85
    extra_steps: int = 3
    event_order: bool = False
    conflict_filter: bool = False
    motion_release: bool = False
    deceleration: bool = False
    gesture: bool = False
    adaptive_release: bool = False
    release_strength: float = 1.

    @property
    def lookup_cap(self):
        return self.lookup_frames if self.wide_lookup and self.phase else 6

    @property
    def rms_cap(self):
        return self.correction_limit if self.higher_limit else .35

    @property
    def extension(self):
        return self.extra_steps if self.extend_guidance else 0

    @property
    def switches(self):
        return f"{int(self.wide_lookup)}{int(self.higher_limit)}{int(self.extend_guidance)}"

    @property
    def enabled(self):
        return self.pace == PACES[0] and self.gain > 0 and (
            self.flow or self.phase or self.activity or self.deceleration or self.gesture)

    def label(self):
        if self.pace == PACES[1]:
            return "h3pace"
        if not self.enabled:
            return "v09"
        return (f"f{int(self.flow)}p{int(self.phase)}a{int(self.activity)}"
                f"-g{self.gain:g}-n{self.steps}-w{self.window_frames}"
                f"-x{self.switches}-k{self.lookup_cap}-r{self.rms_cap:g}-t{self.extension}"
                f"-e{int(self.event_order)}c{int(self.conflict_filter)}"
                f"-r{int(self.motion_release)}d{int(self.deceleration)}g{int(self.gesture)}"
                f"-a{int(self.adaptive_release)}s{self.release_strength:g}")

    def schedule(self, sigmas):
        """Preserve each v0.11 base update, then optionally guide later Euler intervals."""
        count = len(sigmas) - 1
        if count < 2 or not self.enabled:
            return [0.] * count
        base = min(self.steps, count - 1)
        gains = [self.gain * (1. - i / base) for i in range(base)]
        end = min(base + self.extension, count - 1)
        if end > base:
            # The last H3 intervals can be much wider than the first. Continue the
            # final base gain per unit sigma, capped at the first update's gain.
            values = sigmas[base - 1:end + 1].detach().cpu().tolist()
            widths = [abs(a - b) for a, b in zip(values, values[1:])]
            last = gains[-1]
            if widths[0] > 0:
                gains.extend(min(self.gain, last * w / widths[0]) for w in widths[1:])
        # No post-Euler additions on the final prediction, even on short schedules.
        return gains + [0.] * (count - len(gains))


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
            "activity": ("BOOLEAN", {"default": False, "tooltip":
                "Strengthen or damp broad movement as the draft speeds up or settles."}),
            "pace": (list(PACES), {"default": PACES[0], "tooltip":
                "H3 pace bypasses motion controls, Structure, Temporal, early timing and interior "
                "anchors. First/last conditioning and optional color remain independent."}),
            "gain": ("FLOAT", {"default": .04, "min": 0., "max": .15, "step": .005, "tooltip":
                "First video update gain for the combined, bounded correction. Zero restores v0.9."}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 12, "tooltip":
                "Fade the correction over these Euler updates. The final prediction is always free."}),
            "window_frames": ("INT", {"default": 60, "min": 8, "max": 72, "tooltip":
                "Local context in H3 frames at 24 fps. Phase searches up to half this far either way."}),
            "wide_lookup": ("BOOLEAN", {"default": True, "tooltip":
                "Use lookup_frames in place of the six-frame Phase limit. The search window stays fixed."}),
            "higher_limit": ("BOOLEAN", {"default": True, "tooltip":
                "Use correction_limit in place of the 0.35 ceiling on each group's peak cell RMS."}),
            "extend_guidance": ("BOOLEAN", {"default": False, "tooltip":
                "Add up to extra_steps after the usual fade. Scale the last gain by the sigma interval, "
                "up to the initial gain. The final prediction stays free."}),
            "lookup_frames": ("INT", {"default": 12, "min": 7, "max": 36, "tooltip":
                "Maximum Phase lookup in either direction on the 24 fps H3 clock when wide_lookup is on."}),
            "correction_limit": ("FLOAT", {"default": .85, "min": .36, "max": 1.4, "step": .01,
                "tooltip": "Peak cell RMS after centering the combined motion correction, before gain."}),
            "extra_steps": ("INT", {"default": 3, "min": 1, "max": 12, "tooltip":
                "Additional motion updates when extend_guidance is on. Does not add denoising steps."}),
            "event_order": ("BOOLEAN", {"default": False, "tooltip":
                "Phase compares local travel before and after each candidate to separate repeated passes."}),
            "conflict_filter": ("BOOLEAN", {"default": False, "tooltip":
                "Phase pools opposite timing votes separately and skips corrections with no clear majority."}),
            "motion_release": ("BOOLEAN", {"default": False, "tooltip":
                "Fade Phase as broad Wan travel slows. A new pan can reengage it. Requires Phase."}),
            "deceleration": ("BOOLEAN", {"default": False, "tooltip":
                "Guide the rate of a slowdown using recent Wan and H3 motion, without a frame anchor."}),
            "gesture": ("BOOLEAN", {"default": False, "tooltip":
                "Guide small local movements near the end after removing broad travel. No face tracking."}),
            "adaptive_release": ("BOOLEAN", {"default": False, "tooltip":
                "As Wan slows, fade Phase in proportion to the area where H3 motion occurs earlier. "
                "Requires Phase. Overrides motion_release."}),
            "release_strength": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .05,
                "tooltip": "Maximum fraction to release with either mode. Zero leaves Phase unchanged."}),
        }}

    def build(self, structure, temporal, timing, flow, phase, activity, pace, gain, steps, window_frames,
              wide_lookup=True, higher_limit=True, extend_guidance=False, lookup_frames=12,
              correction_limit=.85, extra_steps=3, event_order=False, conflict_filter=False,
              motion_release=False, deceleration=False, gesture=False,
              adaptive_release=False, release_strength=1.):
        if not 0. <= release_strength <= 1.:
            raise ValueError("Release strength must be in [0, 1].")
        if pace not in PACES or not 0 <= gain <= .15 or not 1 <= steps <= 12 or not 8 <= window_frames <= 72:
            raise ValueError("Use a listed pace, gain 0–0.15, 1–12 steps and a window of 8–72 frames.")
        if not (7 <= lookup_frames <= 36 and .36 <= correction_limit <= 1.4 and 1 <= extra_steps <= 12):
            raise ValueError("Use 7–36 lookup frames, a 0.36–1.40 correction limit and 1–12 extra steps.")
        if pace == PACES[1]:
            flow = phase = activity = motion_release = adaptive_release = deceleration = gesture = False
            structure = "Off"
            temporal = temporal._replace(strength=0.)
            timing = timing._replace(intermediate=False, low_frequency=False, frames=(), early_gain=0.)
        plan = MotionPlan(flow, phase, activity, pace, gain, steps, window_frames, wide_lookup,
                          higher_limit, extend_guidance, lookup_frames, correction_limit, extra_steps,
                          event_order, conflict_filter, motion_release, deceleration, gesture,
                          adaptive_release, release_strength)
        return plan, structure, temporal, timing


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


def _activity_path(signal, clock):
    """Integrated local travel on the irregular VAE clock, in coarse grid cells."""
    field, confidence = signal
    rate = _average(field[..., 2:] * confidence.clamp(0., 1.).sqrt())
    travel = rate * (clock.diff()[:, None, None, None] / 4.)
    return torch.cat((torch.zeros_like(travel[:1]), travel.cumsum(0)))


def _order_matches(scores, support, source, current, clock, offsets, window, index):
    """Break ties between distinct peaks by progress through the surrounding motion.

    A similar pulse one person earlier can win the short correlation search.
    Compare the fraction of travel completed in a wider neighborhood shared
    by both streams. Integrating speed keeps the evidence independent of color,
    appearance and absolute speed scale. No global event count is assumed.
    """
    start, end = clock - window, clock + window
    def relative(signal):
        path = _activity_path(signal, clock)
        origin = _time_sample(path, clock, start)
        total = _time_sample(path, clock, end) - origin
        return path, origin, total

    wan, w0, wt = relative(source)
    h3, h0, ht = relative(current)
    # One cell of local travel provides full support. Quiet areas fall back
    # continuously to the original matcher. A shift beyond the clip cannot
    # gain evidence from a held endpoint.
    reliability = torch.minimum(wt, ht).clamp(0., 1.)[..., 0]
    progress = (wan - w0) / wt.clamp_min(1.e-5)
    times = clock[None] + clock.new_tensor(offsets)[:, None]
    shifted = _time_sample(h3, clock, times.flatten()).reshape(len(offsets), *h3.shape)
    fraction = (shifted - h0) / ht.clamp_min(1.e-5)
    gap = (fraction - progress).abs()[..., 0]
    valid = ((times >= clock[0]) & (times <= clock[-1]))[..., None, None]
    # Rank only distinct, supported correlation peaks. A lone peak keeps
    # exactly its v0.12 lag, even when it implies a large genuine delay.
    peaks = torch.ones_like(scores, dtype=torch.bool)
    peaks[1:] &= scores[1:] >= scores[:-1]
    peaks[:-1] &= scores[:-1] >= scores[1:]
    peaks &= valid & (support > .1) & (scores > .25)
    bins = torch.arange(len(offsets), device=index.device)[:, None, None, None]
    original = bins == index
    separated = (bins - index).abs() >= 3
    candidates = original | (peaks & separated)
    penalty = .30 * reliability * (gap / .22).clamp_max(1.)
    ranked = (scores - penalty).masked_fill(~candidates, -torch.inf)
    choice = ranked.argmax(0)
    # Never replace the winner with a weak or invalid boundary alternative.
    choose = valid.expand_as(scores).gather(0, index[None])[0]
    return torch.where(choose, choice, index)


def _resolve_conflicts(lag, weight, original):
    """Pool each sign separately. Resolve decisive votes and abstain on ties."""
    positive, negative = lag > 0., lag < 0.
    ballots = torch.stack((weight * positive, weight * negative,
                           lag.clamp_min(0.), lag.clamp_max(0.)), -1)
    pos, neg, advances, delays = _average(ballots).unbind(-1)
    mixed = (pos > 0.) & (neg > 0.)
    total = pos + neg
    margin = (pos - neg).abs() / total.clamp_min(1.e-8)
    # Below 57.5% agreement there is no clear sign. At 75% or more, use
    # the winning side's offset at the original neighborhood confidence.
    trust = ((margin - .15) / .35).clamp(0., 1.)
    dominant = torch.where(pos > neg, advances, delays)
    resolved = dominant * (total / torch.maximum(pos, neg).clamp_min(1.e-8)) * trust
    return torch.where(mixed, resolved, original), mixed, mixed & (trust == 0.)


def _phase_lag(source, current, clock, window, probe=None, event_order=False, conflict_filter=False):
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
    support = torch.stack(support)
    raw_index = index
    raw_best = best
    if event_order:
        index = _order_matches(scores, support, source, current, clock, offsets, window, index)
        best = scores.gather(0, index[None])[0]
    advantage = best - scores[offsets.index(0)]
    confidence = ((best - .25) / .45).clamp(0., 1.) * (advantage / .25).clamp(0., 1.)
    quality = support.gather(0, index[None]).squeeze(0)
    # Do not shift aligned motion, even at the edge of a near-flat window
    # where an ill-conditioned correlation can favor a neighboring pulse.
    mismatch = (target - own).square().sum(-1, keepdim=True) * tc * oc
    disagreement = _mix_time(kernel, mismatch).squeeze(-1)
    winner = clock.new_tensor(offsets)[index]
    gate = (disagreement / .005).clamp_max(1.)
    lag = winner * confidence * quality * gate
    smoothed = _average(lag[..., None]).squeeze(-1)
    original = smoothed
    if conflict_filter or probe is not None:
        resolved, mixed, abstained = _resolve_conflicts(lag, confidence * quality * gate, original)
        if conflict_filter:
            smoothed = resolved
    if probe is not None:
        raw_conf = ((raw_best - .25) / .45).clamp(0., 1.) * (
            (raw_best - scores[offsets.index(0)]) / .25).clamp(0., 1.)
        raw_weight = raw_conf * support.gather(0, raw_index[None])[0] * gate
        probe.update(raw_winner=clock.new_tensor(offsets)[raw_index], raw_weight=raw_weight,
                     reranked=index != raw_index, mixed=mixed, abstained=abstained & conflict_filter,
                     original=original)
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


def _center(delta, visible):
    active = visible & (delta.abs().amax(-1, keepdim=True) > 1e-6)
    delta = torch.where(active, delta, 0.)
    mean = delta.sum((1, 2), keepdim=True) / active.sum((1, 2), keepdim=True).clamp_min(1)
    delta -= mean * active
    return delta, active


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
    release = plan.phase and plan.release_strength > 0 and (plan.motion_release or plan.adaptive_release)
    selective = release and plan.adaptive_release
    if release or plan.deceleration or plan.gesture:
        keep, brake, local, speed = controls.offsets(
            source, current, clock, plan.window_frames, release,
            plan.deceleration, plan.gesture)
        if selective:
            ahead, lead, support = controls.progress(source, current, clock, plan.window_frames)
            if probe is not None:
                for key, value in (("wan_keep", keep), ("ahead_fraction", ahead),
                                   ("lead_f", lead), ("lead_support", support)):
                    probe[key] = value[..., 0].expand(cells.shape[:3])
            keep = 1. - (1. - keep) * ahead * plan.release_strength
        elif release and plan.release_strength != 1.:
            keep = 1. - (1. - keep) * plan.release_strength
        if probe is not None:
            probe["phase_keep"] = keep[..., 0].expand(cells.shape[:3])
            probe["wan_pan"] = speed[..., 0].expand(cells.shape[:3])
        for name, offset in (("deceleration", brake), ("gesture", local)):
            if offset is not None:
                change = _warp(cells, offset)
                delta += change
                if probe is not None:
                    probe[name] = diagnostics.cell_rms(change)
                    probe[name + "_cells"] = offset.norm(dim=-1).expand(cells.shape[:3])
    if plan.phase:
        lag = _phase_lag(source, current, clock, plan.window_frames, probe,
                         plan.event_order, plan.conflict_filter)
        # Only borrow coarse features from H3's own prediction. A large lag is
        # corrected gradually to avoid copying an entire gesture into one step.
        when = clock[:, None, None] + lag.clamp(-plan.lookup_cap, plan.lookup_cap)
        phase_delta = _time_sample(cells, clock, when) - cells
        if selective:
            spatial_only = delta
            delta = delta + phase_delta
        elif release:
            # Preserve the Phase-only limit before fading. Otherwise the
            # per-group normalization below could undo the requested fade.
            known = (tc * oc) > .0025
            mask = torch.cat((known[:1], known), 0) | torch.cat((known, known[-1:]), 0)
            panel, _ = _center(phase_delta, mask)
            peak = panel.square().mean(-1, keepdim=True).amax((1, 2), keepdim=True).sqrt()
            phase_delta = phase_delta * (plan.rms_cap / peak.clamp_min(plan.rms_cap)) * keep
        if not selective:
            delta += phase_delta
        if probe is not None:
            probe["phase"] = diagnostics.cell_rms(phase_delta)
    # Center only over moving cells. A match on one side of the canvas should
    # leave unrelated, untracked regions alone. Bound all controls together.
    known = (tc * oc) > .0025
    visible = torch.cat((known[:1], known), 0) | torch.cat((known, known[-1:]), 0)
    if probe is not None:
        probe["combined"] = diagnostics.cell_rms(delta)
    delta, active = _center(delta, visible)
    if probe is not None:
        probe["active"] = active[..., 0]
    rms = delta.square().mean(-1, keepdim=True).amax((1, 2), keepdim=True).sqrt()
    scale = plan.rms_cap / rms.clamp_min(plan.rms_cap)
    bounded = delta * scale
    if selective:
        # Blend two bounded corrections, so the RMS cap cannot amplify a
        # partial release back to full strength. A dormant gate reproduces
        # the unmodified joint path exactly, including gesture and braking.
        spatial_only, _ = _center(spatial_only, visible)
        peak = spatial_only.square().mean(-1, keepdim=True).amax((1, 2), keepdim=True).sqrt()
        spatial_only = spatial_only * (plan.rms_cap / peak.clamp_min(plan.rms_cap))
        bounded = torch.lerp(bounded, spatial_only, 1. - keep)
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
        gains = plan.schedule(sigmas)
        early_duration = min(timing.early_steps, count - 1)
        report = None
        if trace:
            report = diagnostics.start(plan, timing, temporal, coverage, clock, grid, len(images),
                                       sigmas, args.get("seed"), x.dtype, gains)
        s_in = x.new_ones([x.shape[0]])
        for i in trange(count, disable=disable):
            sigma = sigmas[i]
            clean = model(x, sigma * s_in, **args)
            video = clean[..., :size].view(shape)
            probe = {} if report is not None else None
            gain = gains[i]
            if gain or probe is not None:
                cells, measured = _measure(video, luma, grid)
                own = _signal(measured, dt)
            if gain:
                delta = _motion_delta(cells, source, own, clock, plan, probe)
            # Also measure the residual delay AFTER motion guidance has stopped.
            # These predictions already exist. Never request another model evaluation.
            if probe is not None and (not plan.phase or not gain):
                _phase_lag(source, own, clock, plan.window_frames, probe,
                           plan.phase and plan.event_order, plan.phase and plan.conflict_filter)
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
            if gain:
                update = _lift(delta, shape[-2:])[:, :, span]
                state.add_(update.to(x.dtype), alpha=gain)
            if probe is not None:
                try:
                    diagnostics.record(report, probe, source, own, clock, span, gain,
                                       early if legacy else 0., regular if legacy else 0.,
                                       previous, euler_state, before_motion, state,
                                       update if gain else None)
                except Exception:
                    logging.exception("YAW v0.15 trace failed at step %d. Continuing render.", i + 1)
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
            "output/WanH3_v15. Includes measurements after guidance ends. Adds GPU work.")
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
        prefix = name.replace("WanH3_v09/", "WanH3_v15/", 1).removesuffix("_reference")
        if not use_ref:
            if motion_plan.enabled and "_guide" not in prefix:
                prefix += f"_guide{coverage[0]:d}{coverage[1]:d}"
            prefix += "_" + motion_plan.label()
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3MotionV15": H3Motion,
    "YAWH3GuidanceV15": H3Guidance,
    "YAWH3TrialNamesV15": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3MotionV15": "H3 • Motion guidance v0.15",
    "YAWH3GuidanceV15": "H3 • FL2VA guided Euler v0.15",
    "YAWH3TrialNamesV15": "H3 • Comparison filenames v0.15",
}
