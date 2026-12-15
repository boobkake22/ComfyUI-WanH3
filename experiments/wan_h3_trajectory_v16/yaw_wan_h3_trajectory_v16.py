"""Wan 2.2 → H3 v0.16. Select the H3 solver independently of the Wan draft."""
import hashlib
import importlib.util
import json
import logging
import math
from pathlib import Path
from uuid import uuid4

import torch


def _load(name, path):
    if not path.is_file():
        raise ImportError(f"Missing {path.name}. Install the complete Wan → H3 v0.16 ZIP.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Standalone in the repository and a package in custom_nodes. The v15
# algorithms remain shared, independent of the order Comfy imports the nodes.
_root = Path(__file__).resolve().parent
_previous = _root.parent / "yaw_wan_h3_trajectory_v15" / "__init__.py"
if not _previous.is_file():
    _previous = _root.parent / "wan_h3_trajectory_v15" / "yaw_wan_h3_trajectory_v15.py"
v15 = _load("_yaw_v16_base", _previous)
solver = _load("_yaw_v16_sampler", _root / "sampler_bridge.py")
v7, v8, v9 = v15.v7, v15.v8, v15.v9
diagnostics = v15.diagnostics
SAMPLING = "YAW_H3_SAMPLING_V16"


class H3Sampling:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (SAMPLING, "INT")
    RETURN_NAMES = ("sampling", "steps")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "H3 only. Use plain Euler for full guidance."}),
            "use_ref": ("BOOLEAN", {"forceInput": True}),
            "steps": ("INT", {"default": 8, "min": 1, "max": 10000,
                              "tooltip": "Total H3 intervals, including any Euler prefix."}),
            "euler_prefix": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip":
                "0 keeps one solver. For the handoff experiment, run this many Euler updates "
                "before native res_multistep or Euler. Cover every motion update and leave "
                "at least three steps for res_multistep. No extra noise or denoising intervals."}),
        }}

    def build(self, sampler, use_ref, steps, euler_prefix):
        return solver.select(sampler, use_ref, steps, euler_prefix), steps


def write_report(report):
    """Keep versioned traces separate, even with v0.15 loaded in the same process."""
    try:
        import folder_paths
        folder = Path(folder_paths.get_output_directory()) / "WanH3_v16"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"trace_{report['sampling']['label']}_{uuid4().hex}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
        logging.info("YAW v0.16 | trace saved for %s at %s", report["prompt_id"], path)
    except Exception:
        logging.exception("YAW v0.16 could not save diagnostics. Continuing render.")


class MotionGuide:
    """Per-run state. Read H3 predictions, then correct only the video slice of accepted Euler steps."""

    def __init__(self, x, sigmas, args, *, images, plan, guide, shape, audio_size, coverage,
                 temporal, timing, basis, trace, sampling):
        self.shape = shape
        self.size = math.prod(shape)
        if tuple(x.shape) != (1, 1, self.size + audio_size):
            raise ValueError("Use the same joint H3 audiovisual latent for sampling and guidance.")
        self.span = slice(None if coverage[0] else 1, None if coverage[1] else -1)
        self.grid = (min(12, max(2, shape[3] // 4)), min(21, max(2, shape[4] // 4)))
        self.clock = v8._clock(shape[2], slice(None))[0].to(x.device)
        self.dt = self.clock.diff()
        self.source = v15._signal(v15.motion.extract(images, self.clock, self.grid), self.dt)
        self.luma = basis.to(x.device)
        self.plan = plan
        self.gains = plan.schedule(sigmas)
        self.legacy = None
        if (temporal.strength or timing.early_gain) and len(self.clock[self.span]) >= 2:
            grid = (min(6, shape[3], guide.shape[3]), min(10, shape[4], guide.shape[4]))
            band, weights = v8._filters(shape[2], self.span, temporal.context_frames, x.device)
            target = v8._motion(guide[:, :, self.span].to(x.device), grid, band, weights)
            self.legacy = target, v8._activity(target, weights), band, weights
        self.temporal, self.timing = temporal, timing
        self.early_steps = min(timing.early_steps, len(self.gains) - 1)
        self.report = None
        if trace:
            try:
                self.report = diagnostics.start(plan, timing, temporal, coverage, self.clock,
                                                self.grid, len(images), sigmas, args.get("seed"),
                                                x.dtype, self.gains)
                self.report.update(schema="yaw.motion.v16.1", native_predictions=[],
                                   sampling=dict(label=sampling.label, sampler=sampling.name,
                                                 steps=sampling.steps, euler_prefix=sampling.euler_prefix))
            except Exception:
                self.report = None
                logging.exception("YAW v0.16 could not start diagnostics. Continuing render.")

    def video(self, state):
        return state[..., :self.size].view(self.shape)[:, :, self.span]

    def measure(self, clean):
        cells, fields = v15._measure(clean[..., :self.size].view(self.shape), self.luma, self.grid)
        return cells, v15._signal(fields, self.dt)

    def lag(self, own, probe):
        plan = self.plan
        v15._phase_lag(self.source, own, self.clock, plan.window_frames, probe,
                       plan.phase and plan.event_order, plan.phase and plan.conflict_filter)

    def predict(self, i, clean):
        # The motion estimate uses the prediction before the older temporal correction.
        self.gain = self.gains[i]
        self.probe = {} if self.report is not None else None
        self.delta = None
        if self.gain or self.probe is not None:
            cells, self.own = self.measure(clean)
            if self.gain:
                self.delta = v15._motion_delta(cells, self.source, self.own, self.clock,
                                               self.plan, self.probe)
            if self.probe is not None and (not self.plan.phase or not self.gain):
                self.lag(self.own, self.probe)
        self.early = self.regular = 0.
        if self.legacy:
            if i < self.early_steps:
                self.early = self.timing.early_gain * (1. - i / self.early_steps)
            if i < len(self.gains) - 1:
                self.regular = self.temporal.strength
            if self.early or self.regular:
                self.old = v8._correction(self.video(clean), *self.legacy)
                if self.regular:
                    clean = clean.clone()
                    self.video(clean).add_(self.old.to(clean.dtype), alpha=self.regular)
        return clean

    def apply(self, previous, current):
        state = self.video(current)
        if self.probe is not None:
            euler = state.clone() if self.gain or self.early else state
            before = euler
        if self.early:
            state.add_(self.old.to(current.dtype), alpha=self.early)
            if self.probe is not None:
                before = state.clone() if self.gain else state
        update = None
        if self.gain:
            update = v15._lift(self.delta, self.shape[-2:])[:, :, self.span]
            state.add_(update.to(current.dtype), alpha=self.gain)
        if self.probe is not None:
            try:
                diagnostics.record(self.report, self.probe, self.source, self.own, self.clock,
                                   self.span, self.gain, self.early, self.regular,
                                   self.video(previous), euler, before, state, update)
            except Exception:
                logging.exception("YAW v0.16 trace failed. Continuing render.")
                self.report = None
            self.probe = None

    def observe(self, index, clean):
        """Lag from an existing solver callback. No invented Euler update or extra model call."""
        try:
            _, own = self.measure(clean)
            probe = {}
            self.lag(own, probe)
            visible = self.source[1][..., 0] * own[1][..., 0] > .0025
            speed = torch.maximum(self.source[0][..., 2], own[0][..., 2])
            moving = diagnostics._adjacent(visible & (speed > .055))
            cap = self.plan.lookup_cap
            if "winner" in probe:
                centers = self.clock[:, None, None]
                lookup = centers + probe["smoothed"].clamp(-cap, cap)
                probe["sample"] = lookup.clamp(self.clock[0], self.clock[-1]) - centers
                probe["edge_clipped"] = (lookup < self.clock[0]) | (lookup > self.clock[-1])
            # Transfer all small maps together, as in the v0.15 Euler trace.
            maps = torch.stack([moving[self.span].float()] +
                               [v[self.span].float() for v in probe.values()]).cpu().numpy()
            fields = dict(zip(probe, maps[1:]))
            phase = diagnostics._phase(fields, maps[0].astype(bool), self.report["offset_bins_f"], cap)
            self.report["native_predictions"].append(dict(step=index + 1, phase=phase))
        except Exception:
            logging.exception("YAW v0.16 native trace failed. Continuing render.")
            self.report["native_trace_incomplete"] = True

    def finish(self):
        if self.report is not None:
            write_report(self.report)


class H3Guidance(v15.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["sampling"] = (SAMPLING,)
        fields["required"]["trace_structure"][1]["tooltip"] = (
            "Motion traces go to output/WanH3_v16. Native finish callbacks measure residual lag "
            "without additional model evaluations. Structure logging uses the console.")
        return fields

    @staticmethod
    def _legacy(args):
        # Ask with a missing guide even if a cached one arrived. The older nodes
        # already handle disabled profiles and zero strengths correctly.
        return bool(v9.H3Guidance().check_lazy_status(args[0], None, *args[2:]))

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength, coverage,
                          standard_strength, standard_steps, trace_structure, temporal, timing,
                          motion_plan, wan_images, sampling):
        args = (av_latent, guide_latent, color, structure, color_strength, coverage,
                standard_strength, standard_steps, trace_structure, temporal, timing)
        sampling.check_guidance(motion_plan, self._legacy(args))
        return super().check_lazy_status(*args, motion_plan, wan_images)

    def build(self, av_latent, guide_latent, color, structure, color_strength, coverage,
              standard_strength, standard_steps, trace_structure, temporal, timing,
              motion_plan, wan_images, sampling):
        args = (av_latent, guide_latent, color, structure, color_strength, coverage,
                standard_strength, standard_steps, trace_structure, temporal, timing)
        legacy = self._legacy(args)
        sampling.check_guidance(motion_plan, legacy)
        if not motion_plan.enabled:
            if legacy:
                return v9.H3Guidance().build(*args)
            if not sampling.euler_prefix:
                return (sampling.sampler,)  # preserve even custom SAMPLER objects by identity
            from comfy.samplers import KSAMPLER
            return (KSAMPLER(solver.integrate(sampling)),)  # unguided handoff control

        from comfy.latent_formats import MiniMaxH3Video
        from comfy.samplers import KSAMPLER

        if av_latent.get("noise_mask") is not None or not av_latent["samples"].is_nested:
            raise ValueError("Connect the unmasked joint H3 video and audio latent.")
        video, audio = av_latent["samples"].unbind()
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or video.shape[2] < 2 or (video.shape[2] - 2) % 5
                or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Expected a single H3 FL2VA video and stereo audio pair on its native clock.")
        if (wan_images is None or wan_images.ndim != 4 or len(wan_images) < 2 or wan_images.shape[-1] < 3
                or wan_images.shape[1] * video.shape[4] != wan_images.shape[2] * video.shape[3]):
            raise ValueError("Use the native decoded Wan images at the H3 aspect ratio, before RIFE.")
        guide = guide_latent["samples"] if legacy else None
        if legacy and (guide.ndim != 5 or guide.shape[:3] != video.shape[:3] or
                       guide.shape[3] * video.shape[4] != guide.shape[4] * video.shape[3]):
            raise ValueError("Use a matching retimed H3 VAE guide for the older sampler controls.")
        rgb = MiniMaxH3Video.latent_rgb_factors
        with torch.autocast(device_type="cpu", enabled=False):
            factors = torch.as_tensor(rgb, dtype=torch.float32, device="cpu")
            luma = factors @ factors.new_tensor([.2126, .7152, .0722])
        shape, audio_size = tuple(video.shape), audio.numel()

        def prepare(x, sigmas, extra_args):
            return MotionGuide(x, sigmas, extra_args, images=wan_images, plan=motion_plan,
                               guide=guide, shape=shape, audio_size=audio_size, coverage=coverage,
                               temporal=temporal, timing=timing, basis=luma,
                               trace=trace_structure, sampling=sampling)

        fn = solver.integrate(sampling, prepare)
        if v7.H3Guidance().check_lazy_status(av_latent, None, *args[2:9]):
            fn = v7._guide(fn, guide, shape, audio_size, rgb, color_strength if color else 0.,
                           structure, standard_strength, standard_steps, coverage, trace_structure)
        return (KSAMPLER(fn),)


class H3TrialNames(v15.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["sampling"] = (SAMPLING,)
        return fields

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive, anchors, coverage,
              temporal, timing, motion_plan, sampling):
        if use_ref != sampling.use_ref:
            raise ValueError("Connect the same REF2VA selector to H3 sampling and result names.")
        name, _ = super().build(use_ref, low, rife, late, color, structure, motion, adaptive,
                                anchors, coverage, temporal, timing, motion_plan)
        prefix = name.replace("WanH3_v15/", "WanH3_v16/", 1).removesuffix("_reference")
        # Reserve space for the sampler and the video writer's counter and suffix.
        if len(prefix) > 174:
            digest = hashlib.sha256(prefix.encode()).hexdigest()[:12]
            prefix = prefix[:160] + "-" + digest
        prefix += "_" + sampling.label
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3SamplingV16": H3Sampling,
    "YAWH3GuidanceV16": H3Guidance,
    "YAWH3TrialNamesV16": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3SamplingV16": "H3 • Steps and Euler handoff v0.16",
    "YAWH3GuidanceV16": "H3 • FL2VA sampler and guidance v0.16",
    "YAWH3TrialNamesV16": "H3 • Comparison filenames v0.16",
}
