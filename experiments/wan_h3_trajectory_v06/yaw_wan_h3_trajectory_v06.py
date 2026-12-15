"""Wan 2.2 → H3 v0.6. Install alongside the v0.3 and v0.5 node files."""
import importlib.util
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F


def _load_v5():
    # Comfy loads standalone custom nodes by path, in no guaranteed order.
    root = Path(__file__).resolve().parent
    name = "yaw_wan_h3_trajectory_v05.py"
    path = root / name
    if not path.is_file():
        path = root.parent / "wan_h3_trajectory_v05" / name
    if not path.is_file():
        raise ImportError(f"Install {name} next to the v0.6 node.")
    spec = importlib.util.spec_from_file_location("_yaw_v05_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v5 = _load_v5()
PLAN = "YAW_H3_ENDPOINTS_V6"


class Anchors(NamedTuple):
    steps: int
    factor: int

    def label(self):
        names = []
        if self.steps:
            names.append(f"early{self.steps}")
        if self.factor:
            names.append(f"lf{self.factor}")
        return "_".join(names) or "semantic"


class H3Experiment:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = (PLAN, "BOOLEAN")
    RETURN_NAMES = ("anchors", "strong_structure")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "early_release": ("BOOLEAN", {"default": False,
                "tooltip": "Use Wan latent anchors only for the first one or two Euler predictions."}),
            "anchor_steps": ("INT", {"default": 1, "min": 1, "max": 2}),
            "low_frequency": ("BOOLEAN", {"default": False,
                "tooltip": "Spatially filter the anchors. Combine with early release to limit their duration."}),
            "spatial_factor": ("INT", {"default": 4, "min": 2, "max": 16,
                "tooltip": "4 reduces 48 × 84 latent cells to 12 × 21 before restoring their size."}),
            "strong_structure": ("BOOLEAN", {"default": False,
                "tooltip": "Enable the coarse layout guide at 0.65 for six steps, overriding ordinary Structure."}),
        }}

    def build(self, early_release, anchor_steps, low_frequency, spatial_factor, strong_structure):
        if anchor_steps not in (1, 2) or not 2 <= spatial_factor <= 16:
            raise ValueError("Choose 1–2 anchor steps and a spatial factor of 2–16.")
        return Anchors(anchor_steps if early_release else 0, spatial_factor if low_frequency else 0), strong_structure


def _lowpass(latent, factor):
    """Filter each spatial plane independently, preserving batch, channel and time."""
    if latent.ndim != 5 or latent.shape[1] != 24:
        raise ValueError("Expected H3 video keyframes shaped [batch, 24, time, height, width].")
    h, w = latent.shape[-2:]
    grid = (max(1, h // factor), max(1, w // factor))
    small = F.interpolate(latent.reshape(-1, 1, h, w).float(), size=grid, mode="area")
    restored = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return restored.reshape_as(latent).to(latent.dtype)


def _release_cut(sigmas, steps):
    if not torch.is_tensor(sigmas) or sigmas.ndim != 1 or len(sigmas) < steps + 2:
        raise ValueError("Early release needs at least one Euler prediction after the anchor steps.")
    values = sigmas.detach().cpu().tolist()
    if any(not math.isfinite(v) or v < 0 for v in values) or any(
            a <= b for a, b in zip(values, values[1:])):
        raise ValueError("Connect finite, nonnegative, strictly descending Euler sigmas.")
    # Both timestep bounds are inclusive. Place the cut between actual evaluations.
    hi, lo = values[steps - 1:steps + 1]
    cut = float(sigmas.new_tensor((hi + lo) / 2))
    if not lo < cut < hi:
        raise ValueError("The selected Euler sigmas are too close to separate.")
    return cut


class H3Endpoints:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "sigmas": ("SIGMAS",), "anchors": (PLAN,)}}

    def build(self, positive, sigmas, anchors):
        if not (anchors.steps or anchors.factor):
            return v5.H3Endpoints().build(positive, sigmas, "Semantic only", .85)
        cut = _release_cut(sigmas, anchors.steps) if anchors.steps else None
        result = []
        for tokens, meta in positive:
            if cut is not None and any(k in meta for k in (
                    "start_percent", "end_percent", "clip_start_percent", "clip_end_percent",
                    "timestep_start", "timestep_end")):
                raise ValueError("Use unscheduled MiniMax H3 Image to Video conditioning.")
            frames = meta.get("minimax_keyframes", ())
            if not any(f.get("latent") is not None for f in frames):
                raise ValueError("Enable first and last images on MiniMax H3 Image to Video.")
            active = meta.copy()
            if anchors.factor:
                active["minimax_keyframes"] = [
                    {**f, "latent": _lowpass(f["latent"], anchors.factor)}
                    if f.get("latent") is not None else f.copy() for f in frames
                ]
            if cut is None:
                result.append([tokens, active])
            else:
                result.append([tokens, {**active, "timestep_end": cut}])
                result.append([tokens, {**v5._endpoint_metadata(meta, None), "timestep_start": cut}])
        return (result,)


class H3Guidance(v5.H3Guidance):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["strong_structure"] = ("BOOLEAN", {"forceInput": True})
        return fields

    @staticmethod
    def _settings(structure, structure_strength, structure_steps, strong_structure):
        return (True, .65, 6) if strong_structure else (structure, structure_strength, structure_steps)

    def check_lazy_status(self, av_latent, guide_latent, color, structure, color_strength,
                          structure_strength, structure_steps, extend_endpoints, strong_structure):
        enabled, strength, steps = self._settings(structure, structure_strength, structure_steps, strong_structure)
        return super().check_lazy_status(av_latent, guide_latent, color, enabled, color_strength,
                                         strength, steps, extend_endpoints)

    def build(self, av_latent, guide_latent, color, structure, color_strength,
              structure_strength, structure_steps, extend_endpoints, strong_structure):
        enabled, strength, steps = self._settings(structure, structure_strength, structure_steps, strong_structure)
        return super().build(av_latent, guide_latent, color, enabled, color_strength,
                             strength, steps, extend_endpoints)


class H3TrialNames(v5.H3TrialNames):
    @classmethod
    def INPUT_TYPES(cls):
        flags = {name: ("BOOLEAN", {"forceInput": True}) for name in (
            "use_ref", "low", "rife", "late", "color", "structure", "motion", "adaptive")}
        return {"required": {**flags, "anchors": (PLAN,),
            "strong_structure": ("BOOLEAN", {"forceInput": True}),
            "extend_endpoints": ("BOOLEAN", {"forceInput": True})}}

    def build(self, use_ref, low, rife, late, color, structure, motion, adaptive,
              anchors, strong_structure, extend_endpoints):
        model = "REF2VA" if use_ref else "FL2VA"
        prefix = f"WanH3_v06/{model}_low{low:d}_rife{rife:d}_late{late:d}"
        if use_ref:
            prefix += f"_motion{motion:d}_adapt{adaptive:d}"
        else:
            level = "strong" if strong_structure else str(int(structure))
            prefix += f"_{anchors.label()}_color{color:d}_structure{level}"
            if color or structure or strong_structure:
                prefix += f"_ext{extend_endpoints:d}"
        return prefix + "_reference", prefix + "_H3"


NODE_CLASS_MAPPINGS = {
    "YAWH3ExperimentV6": H3Experiment,
    "YAWH3EndpointsV6": H3Endpoints,
    "YAWH3GuidanceV6": H3Guidance,
    "YAWH3TrialNamesV6": H3TrialNames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWH3ExperimentV6": "H3 • FL2VA experiments v0.6",
    "YAWH3EndpointsV6": "H3 • Apply endpoint anchors v0.6",
    "YAWH3GuidanceV6": "H3 • Color and structure v0.6",
    "YAWH3TrialNamesV6": "H3 • Comparison filenames v0.6",
}
