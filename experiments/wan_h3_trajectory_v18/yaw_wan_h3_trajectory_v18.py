"""Wan 2.2 → H3 FL2VA. A compact interface to the v0.17 endpoints and v0.16 sampler."""
import importlib.util
from pathlib import Path


def _load(version):
    # Installed ComfyUI packages and repository source files share the same parent.
    parent = Path(__file__).resolve().parent.parent
    name = f"yaw_wan_h3_trajectory_v{version}"
    path = parent / name / "__init__.py"
    if not path.is_file():
        path = parent / f"wan_h3_trajectory_v{version}" / f"{name}.py"
    if not path.is_file():
        raise ImportError(f"Missing {name}. Install the complete Wan → H3 v0.18 bundle.")
    spec = importlib.util.spec_from_file_location(f"_yaw_v18_base_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v16 = _load(16)
v17 = _load(17)
PACES = ("H3 pace", "Phase")


def _frame_count(av_latent):
    """Invert MiniMax H3's 5k + 2 video groups to get the actual last frame index plus one."""
    samples = av_latent.get("samples")
    if av_latent.get("noise_mask") is not None or not getattr(samples, "is_nested", False):
        raise ValueError("Connect the unmasked joint latent from MiniMax H3 Image to Video.")
    video, audio = samples.unbind()
    if (video.ndim != 5 or video.shape[:2] != (1, 24) or video.shape[2] < 2
            or (video.shape[2] - 2) % 5 or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
        raise ValueError("Expected one H3 video on the native clock and its stereo audio latent.")
    return 5 + 17 * ((video.shape[2] - 2) // 5)


def _check_draft(wan_images, length):
    if wan_images is None or wan_images.ndim != 4 or len(wan_images) < 17 or (len(wan_images) - 1) % 16:
        raise ValueError("Phase needs the original 16 fps Wan decode (16 × seconds + 1 frames).")
    seconds = (len(wan_images) - 1) // 16
    # Round up to H3's 17k + 5 frame grid, just like the workflow's duration expression.
    expected = 5 + 17 * ((24 * seconds - 5 + 16) // 17)
    if length != expected:
        raise ValueError(f"Phase expects {expected} H3 frames for this {seconds}s Wan draft, "
                         f"received {length}. Connect the original Wan decode before retiming.")


class YAWH3BridgeV18:
    CATEGORY = "YAW/Wan to H3"
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING", "SAMPLER")
    RETURN_NAMES = ("positive", "sampler")

    @classmethod
    def INPUT_TYPES(cls):
        def endpoint():
            return (list(v16.v7.MODES), {"default": "Semantic only", "tooltip":
                "Semantic only keeps visual context. Early keeps the image latent for the first "
                "one or two schedule intervals. Native keeps it throughout. Low frequency filters "
                "the latent at ¼ scale. Use Euler at the start for one evaluation per interval."})

        return {"required": {
            "positive": ("CONDITIONING", {"tooltip": "Positive output from MiniMax H3 Image to Video."}),
            "av_latent": ("LATENT", {"tooltip": "Joint video and audio latent from the same H3 node."}),
            "sigmas": ("SIGMAS", {"tooltip": "Connect the same H3 schedule to the sampler."}),
            "sampler": ("SAMPLER", {"tooltip": "H3 solver from KSamplerSelect."}),
            "wan_images": ("IMAGE", {"tooltip":
                "Original 16 fps Wan decode before retiming. Phase needs the same aspect ratio as H3."}),
            "pace": (list(PACES), {"default": PACES[0], "tooltip":
                "H3 pace lets H3 choose the motion. Phase uses Wan timing for up to four early "
                "Euler updates. The two image controls are independent of pace."}),
            "first": endpoint(),
            "last": endpoint(),
            "euler_prefix": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip":
                "0 uses the selected solver throughout. Phase needs plain Euler or at least four "
                "initial Euler steps. For res_multistep leave at least three steps after the prefix."}),
            "trace": ("BOOLEAN", {"default": False, "tooltip":
                "Write Phase diagnostics to output/WanH3_v16. H3 pace produces no motion trace."}),
        }}

    def build(self, positive, av_latent, sigmas, sampler, wan_images, pace, first, last, euler_prefix, trace):
        if pace not in PACES:
            raise ValueError("Choose H3 pace or Phase.")
        if getattr(sigmas, "ndim", None) != 1 or len(sigmas) < 2:
            raise ValueError("Connect the H3 sigma schedule with at least one denoising interval.")
        length = _frame_count(av_latent)
        phase = pace == "Phase"
        if phase:
            _check_draft(wan_images, length)

        sampling, _ = v16.H3Sampling().build(sampler, False, len(sigmas) - 1, euler_prefix)
        anchors, = v16.v7.H3Experiment().build(first, last, 4, 4)
        # These are the E9 T2 and E14 GB2 routes. No interior anchors or guide VAE encode.
        temporal, = v16.v8.H3Temporal().build(False, .65, 24)
        timing, = v16.v9.H3Timing().build(False, False, False, "", 1, 4, .015, 3)
        motion, structure, temporal, timing = v16.v15.H3Motion().build(
            "Off", temporal, timing, flow=False, phase=phase, activity=False,
            pace="Use switches" if phase else "H3 pace", gain=.04, steps=4, window_frames=60,
            wide_lookup=True, higher_limit=True, lookup_frames=12, correction_limit=.85)
        conditioned, = v17.H3Endpoints().build(
            positive, sigmas, anchors, length, timing, images=None, vae=None, av_latent=av_latent)
        selected, = v16.H3Guidance().build(
            av_latent, guide_latent=None, color=False, structure=structure, color_strength=.35,
            coverage=(True, True), standard_strength=.25, standard_steps=4, trace_structure=trace,
            temporal=temporal, timing=timing, motion_plan=motion, wan_images=wan_images, sampling=sampling)
        return conditioned, selected


NODE_CLASS_MAPPINGS = {"YAWH3BridgeV18": YAWH3BridgeV18}
NODE_DISPLAY_NAME_MAPPINGS = {"YAWH3BridgeV18": "Wan → H3 • FL2VA Bridge v0.18"}
