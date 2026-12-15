"""Short, independent low-noise continuations for Wan 2.2 T2V A14B."""

import torch

CATEGORY = "YAW/Wan to H3"
SOURCES = {
    "Finished window": ("opening", "closing"),
    "High estimate": ("draft", "draft"),
    "One low step": ("one_step", "one_step"),
    "Full Wan": ("full", "full"),
}


class EndpointWindows:
    """Cut along latent time, without resetting the state at the expert switch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("LATENT", {"tooltip": "Use output of the high sampler for continuation. Keep denoised_output for the draft."}),
            "groups": ("INT", {"default": 4, "min": 2, "max": 64,
                               "tooltip": "Latent time groups at each end. Four decode to 13 frames per window. Leave a gap between windows."}),
        }}

    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("opening", "closing")
    FUNCTION = "split"

    def split(self, video, groups=4):
        x = video.get("samples")
        if (not torch.is_tensor(x) or x.is_nested or x.ndim != 5 or x.shape[:2] != (1, 16)
                or not x.is_floating_point() or min(x.shape[-2:]) < 1):
            raise ValueError("Expected a single Wan A14B T2V latent [1, 16, time, height, width].")
        if video.get("noise_mask") is not None:
            raise ValueError("Endpoint windows require an unmasked T2V latent.")
        if type(groups) is not int or not 2 <= groups <= 64 or 2 * groups >= x.shape[2]:
            raise ValueError(f"Choose at least 2 groups per end and leave room for a middle. "
                             f"This clip has {x.shape[2]} latent groups. Reduce groups or extend Wan duration.")

        def crop(section):
            # Own the storage so either low sampler can run without modifying the draft.
            return {**video, "samples": x[:, :, section].clone(memory_format=torch.contiguous_format)}

        return crop(slice(groups)), crop(slice(-groups, None))


class EndpointPair:
    """Select each picture independently. Lazy sockets avoid running unused low branches."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "first": (list(SOURCES), {"default": "Finished window"}),
                "last": (list(SOURCES), {"default": "Finished window"}),
            },
            "optional": {k: ("IMAGE", {"lazy": True}) for k in
                         ("draft", "one_step", "opening", "closing", "full")},
        }

    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("first_frame", "last_frame", "pair")
    FUNCTION = "select"

    def check_lazy_status(self, first, last, **images):
        needed = dict.fromkeys((SOURCES[first][0], SOURCES[last][1]))
        return [k for k in needed if images.get(k) is None]

    def select(self, first, last, **images):
        def edge(key, start):
            batch = images.get(key)
            if not torch.is_tensor(batch) or batch.ndim != 4 or batch.shape[0] == 0 or batch.shape[-1] != 3:
                raise ValueError(f"Connect the Wan RGB decode to '{key}' for this endpoint setting.")
            # The independently decoded tail begins with a cold VAE cache. Only use its last image.
            return batch[:1] if start else batch[-1:]

        a, b = edge(SOURCES[first][0], True), edge(SOURCES[last][1], False)
        if a.shape != b.shape:
            raise ValueError("The opening and closing images must have matching resolutions.")
        return a, b, torch.cat((a, b), dim=0)


NODE_CLASS_MAPPINGS = {
    "YAWWanEndpointWindowsV19": EndpointWindows,
    "YAWWanEndpointPairV19": EndpointPair,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWWanEndpointWindowsV19": "Wan • Endpoint Windows (v0.19)",
    "YAWWanEndpointPairV19": "Wan • Endpoint Pair (v0.19)",
}
