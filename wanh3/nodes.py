"""Wan 2.2 T2V → MiniMax H3 FL2VA. Two creative controls for Wan, three for H3."""

import logging
import re
from typing import NamedTuple

import torch

from . import conditioning, phase

CATEGORY = "WanH3"
BUNDLE = "YAW_WAN_REFERENCES_V20"
FINISHES = ("High estimate", "One low step", "Finished window")
ADHERENCE = ("No reference", "Semantic only", "Partial", "Native")
MOTION = ("H3 pace", "Phase")
_PHASE_ASPECT_TOLERANCE_PERCENT = 6


class References(NamedTuple):
    """Keep each picture and its sampling history on the same ComfyUI wire."""

    opening: torch.Tensor
    closing: torch.Tensor
    opening_finish: str
    closing_finish: str
    draft: torch.Tensor


def _outputs(output):
    # V3 nodes return io.NodeOutput. Legacy nodes return tuples.
    return getattr(output, "result", output)


def _decode(vae, latent):
    from nodes import VAEDecode

    return VAEDecode().decode(vae, latent)[0]


def _continue(guider, sampler, sigmas, latent, estimate=False):
    from comfy_extras.nodes_custom_sampler import DisableNoise, SamplerCustomAdvanced

    (noise,) = _outputs(DisableNoise.execute())
    state, clean = _outputs(SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent))
    if estimate and clean is state and sigmas[-1].item() != 0:
        raise ValueError(
            "Wan did not return a clean estimate. Use the standard low sampler with its preview callback."
        )
    return clean if estimate else state


def _rgb(images, label, count=None):
    if (
        not torch.is_tensor(images)
        or images.ndim != 4
        or images.shape[-1] != 3
        or not images.is_floating_point()
        or min(images.shape) < 1
        or (count is not None and len(images) != count)
    ):
        raise ValueError(f"Check {label}. Expected a matching batch of decoded RGB frames.")


def _finish_choice(name):
    if name not in FINISHES:
        raise ValueError("Choose High estimate, One low step or Finished window at each Wan endpoint.")


def _finish_report(finishes, sigmas, frames, groups):
    """Describe the completed sampling work without changing the H3 inputs."""

    def describe(side, finish):
        if finish == "High estimate":
            return f"{side} · high estimate\n0 low steps · draft prediction"
        if finish == "One low step":
            return (
                f"{side} · full clip ({frames} frames)\n"
                f"1 low step · σ {sigmas[0]:.6g} → {sigmas[1]:.6g} · prediction"
            )
        return (
            f"{side} · finished window ({4 * groups - 3} frames)\n"
            f"{len(sigmas) - 1} low steps · σ {sigmas[0]:.6g} → 0"
        )

    if finishes == ("One low step", "One low step"):
        return describe("Opening + closing · shared", finishes[0])
    return "\n\n".join(describe(side, finish) for side, finish in zip(("Opening", "Closing"), finishes))


class WanReferencePreparation:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = (BUNDLE, "IMAGE", "STRING")
    RETURN_NAMES = ("references", "prepared_pair", "finish_report")
    DESCRIPTION = (
        "Prepare each end of the same high-noise draft independently. Only windows "
        "completed to zero can serve as partial or native H3 anchors."
    )

    @classmethod
    def INPUT_TYPES(cls):
        def finish(default):
            return (
                list(FINISHES),
                {
                    "default": default,
                    "tooltip": "High estimate skips the low sampler. One low step uses the first interval on the "
                    "whole clip and keeps the clean prediction. Finished window uses every low interval "
                    "on this end's crop, down to zero. Keep the same full low schedule connected.",
                },
            )

        return {
            "required": {
                "handoff": ("LATENT", {"tooltip": "Wan high sampler output (the still-noisy state)."}),
                "draft": ("IMAGE", {"tooltip": "Decode the high sampler’s denoised_output at 16 fps."}),
                "vae": ("VAE", {"tooltip": "Same Wan VAE as the draft."}),
                "low_guider": (
                    "GUIDER",
                    {"lazy": True, "tooltip": "Low expert. Skipped when both ends use High estimate."},
                ),
                "low_sampler": (
                    "SAMPLER",
                    {"tooltip": "Wan low solver. Use Euler for a one-evaluation low step."},
                ),
                "low_sigmas": (
                    "SIGMAS",
                    {
                        "tooltip": "Connect the complete schedule from the Wan split to zero. "
                        "Opening and closing finish select how much to use internally."
                    },
                ),
                "opening_finish": finish("Finished window"),
                "closing_finish": finish("One low step"),
            }
        }

    def check_lazy_status(self, opening_finish, closing_finish, low_guider=None, **kwargs):
        if low_guider is None and (opening_finish, closing_finish) != ("High estimate", "High estimate"):
            return ["low_guider"]
        return []

    def prepare(
        self, handoff, draft, vae, low_guider, low_sampler, low_sigmas, opening_finish, closing_finish
    ):
        finishes = (opening_finish, closing_finish)
        for name in finishes:
            _finish_choice(name)
        x = handoff.get("samples") if isinstance(handoff, dict) else None
        if (
            not torch.is_tensor(x)
            or x.is_nested
            or x.ndim != 5
            or x.shape[:2] != (1, 16)
            or not x.is_floating_point()
            or min(x.shape[2:]) < 1
            or handoff.get("noise_mask") is not None
        ):
            raise ValueError("Connect one unmasked Wan 2.2 A14B T2V high sampler output.")
        _rgb(draft, "the high estimate", 4 * (x.shape[2] - 1) + 1)
        if draft.shape[1:3] != (8 * x.shape[3], 8 * x.shape[4]):
            raise ValueError("The draft must be the original Wan decode at the handoff resolution.")
        if any(name != "High estimate" for name in finishes):
            if low_guider is None or low_sampler is None:
                raise ValueError("Connect the low expert guider and sampler for these Wan references.")
            s = low_sigmas
            if (
                not torch.is_tensor(s)
                or s.ndim != 1
                or len(s) < 2
                or not s.is_floating_point()
                or not torch.isfinite(s).all().item()
                or not (s[1:] < s[:-1]).all().item()
                or s[-1].item() != 0
                or s[0].item() > 1
            ):
                raise ValueError("Connect the full decreasing Wan low schedule ending at zero.")
            if "Finished window" in finishes and len(s) < 3:
                raise ValueError(
                    "A single low interval cannot certify a finished window. Use One low step or increase the Wan budget."
                )

        # Run all requested low continuations before swapping to the Wan VAE.
        # Never advance a window from a one-step estimate or from the draft.
        groups = min(4, (x.shape[2] - 1) // 2)
        latents = {}
        if "Finished window" in finishes and groups < 2:
            raise ValueError("Finished window needs at least 17 decoded Wan frames.")
        if "One low step" in finishes:
            step = low_sigmas[:2]
            latents["one"] = _continue(low_guider, low_sampler, step, handoff, estimate=True)
        for i, name in enumerate(finishes):
            if name == "Finished window":
                # Clone only the requested end. Never let an in-place sampler
                # modify the full handoff or the opposite end.
                window = x[:, :, :groups] if i == 0 else x[:, :, -groups:]
                cropped = {**handoff, "samples": window.clone(memory_format=torch.contiguous_format)}
                latents[i] = _continue(low_guider, low_sampler, low_sigmas, cropped)

        # Retain only one frame from each decode, including a shared one-step pass.
        ends = [None, None]

        def take(key, images):
            for i, finish in enumerate(finishes):
                source = {"High estimate": "draft", "One low step": "one", "Finished window": i}[finish]
                if source == key:
                    edge = images[:1] if i == 0 else images[-1:]
                    if edge.shape != draft[:1].shape or not torch.isfinite(edge).all().item():
                        raise ValueError("Wan reference dimensions or values are invalid. Check the Wan VAE.")
                    ends[i] = edge.clone()

        take("draft", draft)
        for key, latent in latents.items():
            images = _decode(vae, latent)
            _rgb(images, "the Wan low decode", len(draft) if key == "one" else 4 * (groups - 1) + 1)
            take(key, images)
            del images
        report = _finish_report(finishes, low_sigmas, len(draft), groups)
        return References(*ends, *finishes, draft), torch.cat(ends, dim=0), report


def _encode(clip, vae, prompt, width, height, length, first_frame, last_frame):
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

    return _outputs(
        MiniMaxH3ImageToVideo.execute(
            clip=clip,
            vae=vae,
            prompt=prompt,
            width=width,
            height=height,
            length=length,
            first_frame=first_frame,
            last_frame=last_frame,
        )
    )


def _check_phase_aspect(wan_width, wan_height, h3_width, h3_height):
    # Phase compares normalized motion grids. Allow for rounding to Wan's
    # 16-pixel and H3's 32-pixel grids, including the 4:3 and 3:4 presets.
    # Cross products keep the boundary exact and symmetric in both orientations.
    smaller, larger = sorted((wan_width * h3_height, h3_width * wan_height))
    if 100 * (larger - smaller) > _PHASE_ASPECT_TOLERANCE_PERCENT * smaller:
        raise ValueError(
            f"Phase needs aspect ratios within {_PHASE_ASPECT_TOLERANCE_PERCENT}% of each other. "
            f"Wan is {wan_width}×{wan_height} and H3 is {h3_width}×{h3_height}. "
            "Choose the same aspect preset on both models or use H3 pace."
        )


def _final_shot(prompt):
    """Read the last visual shot marker without editing the body sent to H3."""
    # Dialogue and sound notes may refer to other shots.
    visual = re.sub(r"<d>.*?</d>", "", prompt, flags=re.IGNORECASE | re.DOTALL)
    visual = re.split(
        r"\b(?:overall_soundscape|non_diegetic_music)\s*:", visual, maxsplit=1, flags=re.IGNORECASE
    )[0]
    shots = re.findall(r"\[Shot\s+([1-9][0-9]*)\]", visual, re.IGNORECASE)
    return shots[-1] if shots else "1"


def _aligned_prompt(prompt, first, last, length):
    """MiniMax H3 base guide §2.1 uses a distinct first line for each picture layout."""
    if not first and not last:
        return prompt
    if not last:
        header = (
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced."
        )
    else:
        # The closing time is the aligned video duration, not the last frame's timestamp.
        shot = _final_shot(prompt)
        if first:
            pictures = (
                "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                f"Picture 2 (from Shot {shot})"
            )
        else:
            pictures = f"<Picture 1> (from [Shot {shot}])"
        header = (
            f"How the reference pictures align with the target video — {pictures} "
            f"aligns with the {length / 24:.2f}-second mark of the target video."
        )
    return f"{header}\n\n{prompt}"


def _resolve(side, finish, requested, warnings):
    _finish_choice(finish)
    if requested not in ADHERENCE:
        raise ValueError(f"Unknown {side.lower()} adherence. Choose a listed setting.")
    if requested in ("Partial", "Native") and finish != "Finished window":
        warnings.append(
            f"{side} · {finish} uses Semantic only. Choose Finished window to enable {requested}."
        )
        return "Semantic only"
    return requested


class H3WanGuidance:
    CATEGORY = CATEGORY
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING", "LATENT", "SAMPLER", "STRING")
    RETURN_NAMES = ("positive", "av_latent", "sampler", "effective_settings")
    DESCRIPTION = (
        "Select which prepared images H3 reads, how long their latents are active "
        "and whether Wan motion influences the H3 sampler."
    )

    @classmethod
    def INPUT_TYPES(cls):
        def adherence():
            return (
                list(ADHERENCE),
                {
                    "default": "Semantic only",
                    "tooltip": "No reference omits this picture. Semantic only keeps visual context. Partial uses "
                    "the latent for the first interval. Native keeps it throughout. Both anchor modes "
                    "automatically use Semantic only unless this end is a Finished window.",
                },
            )

        return {
            "required": {
                "references": (BUNDLE, {"tooltip": "Connect WanH3 Reference Preparation directly."}),
                "clip": ("CLIP", {"tooltip": "H3 Qwen3-VL text and image encoder."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "prompt": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Supply the H3 prompt body with any shot labels and cut times. "
                        "Turn off auto_prompt_header to pass a complete prompt through unchanged.",
                    },
                ),
                "width": ("INT", {"forceInput": True, "min": 32}),
                "height": ("INT", {"forceInput": True, "min": 32}),
                "length": (
                    "INT",
                    {"forceInput": True, "min": 5, "max": 3600, "tooltip": "H3 frames at 24 fps."},
                ),
                "sigmas": ("SIGMAS", {"tooltip": "Same H3 schedule as SamplerCustomAdvanced."}),
                "sampler": ("SAMPLER", {"tooltip": "Use plain Euler for Phase."}),
                "opening_adherence": adherence(),
                "closing_adherence": adherence(),
                "motion": (
                    list(MOTION),
                    {
                        "default": "H3 pace",
                        "tooltip": "H3 pace leaves timing to H3. Phase follows the Wan draft during early Euler steps. "
                        f"Use plain Euler, equal durations and aspect ratios within {_PHASE_ASPECT_TOLERANCE_PERCENT}% for Phase.",
                    },
                ),
            },
            "optional": {
                "auto_prompt_header": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "On",
                        "label_off": "Off",
                        "tooltip": "On adds the picture alignment line for the enabled images. "
                        "Off sends your prompt unchanged and keeps the selected images and motion guidance.",
                    },
                ),
            },
        }

    def build(
        self,
        references,
        clip,
        vae,
        prompt,
        width,
        height,
        length,
        sigmas,
        sampler,
        opening_adherence,
        closing_adherence,
        motion,
        auto_prompt_header=True,
    ):
        if not isinstance(references, References):
            raise ValueError("Use the references output from WanH3 Reference Preparation.")
        if motion not in MOTION:
            raise ValueError("Choose H3 pace or Phase.")
        if any(type(d) is not int or d < 32 or d % 32 for d in (width, height)):
            raise ValueError("Set H3 width and height to positive multiples of 32.")
        if type(length) is not int or not 5 <= length <= 3600:
            raise ValueError("Set the H3 length to 5–3600 frames.")
        length += (5 - length) % 17
        if not torch.is_tensor(sigmas) or sigmas.ndim != 1 or len(sigmas) < 2:
            raise ValueError("Connect the H3 sigma schedule.")
        if motion == "Phase":
            _rgb(references.draft, "the original Wan draft")
            conditioning.check_draft(references.draft, length)
            wan_height, wan_width = references.draft.shape[1:3]
            _check_phase_aspect(wan_width, wan_height, width, height)
        warnings = []
        first = _resolve("Opening", references.opening_finish, opening_adherence, warnings)
        last = _resolve("Closing", references.closing_finish, closing_adherence, warnings)
        for msg in warnings:
            logging.warning("WanH3 Wan Guidance · %s", msg)
        # Omit disabled pictures BEFORE tokenization. Removing keyframes alone
        # would leave Qwen's joint text and image features in the conditioning.
        a = None if first == "No reference" else references.opening
        b = None if last == "No reference" else references.closing
        for img, mode in ((a, first), (b, last)):
            if mode != "No reference":
                _rgb(img, "the prepared reference", 1)
        if auto_prompt_header:
            prompt = _aligned_prompt(prompt, a is not None, b is not None, length)
        positive, latent = _encode(clip, vae, prompt, width, height, length, a, b)
        if conditioning.frame_count(latent) != length:
            raise ValueError("The H3 encoder returned a different frame count. Check the H3 frame grid.")
        conditioned = conditioning.condition_endpoints(positive, sigmas, length, first, last)
        selected = sampler
        if motion == "Phase":
            selected = phase.make_sampler(latent, sigmas, sampler, references.draft)
        status = f"Opening · {first}  |  Closing · {last}  |  Motion · {motion}"
        return {
            "result": (conditioned, latent, selected, status),
            "ui": {"yaw_v20_warnings": warnings, "yaw_v20_settings": [status]},
        }
