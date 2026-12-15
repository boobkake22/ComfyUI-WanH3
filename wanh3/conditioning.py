"""Schedule H3 image latents independently of the encoded text and image tokens."""

import math

import torch

_TIMING = {
    "start_percent",
    "end_percent",
    "clip_start_percent",
    "clip_end_percent",
    "timestep_start",
    "timestep_end",
}


def frame_count(av_latent):
    """Convert H3's 5k + 2 video latent groups to 17k + 5 decoded frames."""
    samples = av_latent.get("samples")
    if av_latent.get("noise_mask") is not None or not getattr(samples, "is_nested", False):
        raise ValueError("Connect the unmasked joint latent from MiniMax H3 Image to Video.")
    video, audio = samples.unbind()
    if (
        video.ndim != 5
        or video.shape[:2] != (1, 24)
        or video.shape[2] < 2
        or (video.shape[2] - 2) % 5
        or audio.ndim != 4
        or audio.shape[:3] != (1, 32, 2)
    ):
        raise ValueError("Expected one H3 video on the native clock and its stereo audio latent.")
    return 5 + 17 * ((video.shape[2] - 2) // 5)


def check_draft(wan_images, length):
    """Require the original Wan frame grid for Phase and the matching H3 duration."""
    if wan_images is None or wan_images.ndim != 4 or len(wan_images) < 17 or (len(wan_images) - 1) % 16:
        raise ValueError("Phase needs the original 16 fps Wan decode (16 × seconds + 1 frames).")
    seconds = (len(wan_images) - 1) // 16
    # Round 24 fps up to H3's next 17k + 5 frame count.
    expected = 5 + 17 * ((24 * seconds - 5 + 16) // 17)
    if length != expected:
        raise ValueError(
            f"Phase expects {expected} H3 frames for this {seconds}s Wan draft, "
            f"received {length}. Connect the original Wan decode before retiming."
        )


def _release_cut(sigmas):
    if len(sigmas) < 3:
        raise ValueError("Partial needs at least two H3 denoising intervals.")
    values = sigmas.detach().cpu().tolist()
    if any(not math.isfinite(v) or v < 0 for v in values) or any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError("Connect finite, nonnegative, strictly descending H3 sigmas.")
    # ComfyUI includes both bounds. Check the midpoint in the schedule's own
    # precision so neither sampled sigma can activate both rows.
    high, low = values[:2]
    cut = float(sigmas.new_tensor((high + low) / 2))
    if not low < cut < high:
        raise ValueError("The first two H3 sigmas are too close to separate.")
    return cut


def _with_anchors(meta, active):
    """Keep the original keyframe order and any audio paired with a released image."""
    frames = []
    for frame in meta.get("minimax_keyframes", ()):
        if frame.get("latent") is None or frame["resolved_frame_index"] in active:
            frames.append(frame)
        elif frame.get("audio_latent") is not None:
            frames.append({key: value for key, value in frame.items() if key != "latent"})
    result = meta.copy()
    if frames:
        result["minimax_keyframes"] = frames
    else:
        result.pop("minimax_keyframes", None)
    if not active:
        result.pop("minimax_visual_cond_noise_aug", None)
    return result


def condition_endpoints(positive, sigmas, length, opening, closing):
    """Apply resolved endpoint modes after the encoder has omitted disabled images."""
    if length < 5 or length % 17 != 5:
        raise ValueError("Connect the aligned H3 frame count (17k + 5).")
    if not torch.is_tensor(sigmas) or sigmas.ndim != 1 or len(sigmas) < 2:
        raise ValueError("Connect the H3 sigma schedule with at least one denoising interval.")
    modes = {0: opening, length - 1: closing}
    if any(mode not in ("No reference", "Semantic only", "Partial", "Native") for mode in modes.values()):
        raise ValueError("Choose a listed H3 endpoint mode.")
    native = {i for i, mode in modes.items() if mode == "Native"}
    partial = {i for i, mode in modes.items() if mode == "Partial"}
    initial = native | partial
    cut = _release_cut(sigmas) if partial else None
    rows = []
    for tokens, meta in positive:
        if partial and _TIMING.intersection(meta):
            raise ValueError("Use the unscheduled MiniMax H3 Image to Video output.")
        # A lone closing picture is still tagged with its absolute frame index.
        present = {
            frame["resolved_frame_index"]
            for frame in meta.get("minimax_keyframes", ())
            if frame.get("latent") is not None
        }
        if present.difference(modes):
            raise ValueError("Unexpected H3 image anchor. Check the FL2VA encoder and endpoint indices.")
        if missing := initial - present:
            raise ValueError(
                f"Missing H3 image anchor at frame {min(missing)}. Check both images and length."
            )

        first = _with_anchors(meta, initial)
        rows.append([tokens, first])
        if partial:
            first["timestep_end"] = cut
            rest = _with_anchors(meta, native)
            rest["timestep_start"] = cut
            rows.append([tokens, rest])
    return rows
