"""H3 solver selection and integration. One ComfyUI noise lifecycle, one AV state."""
import logging
import re
from typing import NamedTuple

import torch


class Sampling(NamedTuple):
    sampler: object
    use_ref: bool
    steps: int
    euler_prefix: int
    name: str
    stock: bool

    @property
    def label(self):
        prefix = f"eu{self.euler_prefix}-" if self.euler_prefix else ""
        return f"{prefix}{self.name}-{self.steps}"

    def check_guidance(self, motion, legacy):
        if self.use_ref:
            raise ValueError("Use the REF2VA trajectory branch for REF2VA sampling.")
        if self.euler_prefix:
            if legacy:
                raise ValueError("A handoff cannot preserve color, structure, temporal or early "
                                 "timing guidance. Use Euler with euler_prefix = 0 or disable those guides.")
            required = motion.steps + motion.extension if motion.enabled else 0
            if self.euler_prefix < required:
                raise ValueError(f"Motion uses {required} updates. Set euler_prefix to at least "
                                 f"{required} and leave room for the finish, or use full Euler.")
        elif (motion.enabled or legacy) and not (self.stock and self.name == 'euler'):
            raise ValueError("Active FL2VA guidance needs plain Euler. For native sampling use H3 "
                             "pace with color off. For motion with res_multistep, set euler_prefix "
                             "to cover the guided steps and disable other sampler guides.")


def select(sampler, use_ref, steps, euler_prefix):
    """Identify supported solvers by identity. A name alone cannot certify a custom sampler."""
    from comfy.k_diffusion import sampling
    from comfy.samplers import KSAMPLER

    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("Set an H3 budget between 1 and 10000 steps.")
    if type(euler_prefix) is not int or not 0 <= euler_prefix <= 10000:
        raise ValueError("Use a nonnegative integer for euler_prefix.")
    fn = getattr(sampler, 'sampler_function', None)
    plain = (type(sampler) is KSAMPLER and not sampler.extra_options and not sampler.inpaint_options)
    supported = ('euler', 'res_multistep')
    stock = next((key for key in supported if plain and fn is not None and
                  fn is getattr(sampling, 'sample_' + key, None)), None)
    if use_ref and (stock != 'euler' or euler_prefix):
        raise ValueError("REF2VA uses its own trajectory sampler. Select Euler with euler_prefix = 0.")
    if euler_prefix:
        if stock is None:
            raise ValueError("For a handoff choose plain Euler or res_multistep from KSamplerSelect.")
        if steps <= euler_prefix:
            raise ValueError("The Euler prefix must leave room for the selected solver.")
        # Comfy's res_multistep starts with Euler and finishes with Euler
        # at sigma zero. A shorter suffix would never use its history.
        if stock == 'res_multistep' and steps - euler_prefix < 3:
            raise ValueError("Leave at least three steps for res_multistep so its second-order "
                             "update actually runs.")
    name = stock
    if not name:
        name = getattr(fn, '__name__', type(sampler).__name__).removeprefix('sample_')
        name = re.sub(r'[^a-zA-Z0-9_-]', '_', name).strip('_')[:30] or 'custom'
        if name in supported:
            name = 'custom-' + name
        if (type(sampler) is KSAMPLER and fn is sampling.sample_euler and
                sampler.inpaint_options == {'random': True} and not sampler.extra_options):
            name = 'ddim'
    return Sampling(sampler, use_ref, steps, euler_prefix, name, stock is not None)


def integrate(sampling, make_guide=None):
    """Run an Euler segment and, optionally, finish via the unmodified native solver.

    The outer KSAMPLER owns initial noise scaling, AV packing and final unscaling.
    Only call the inner sampler function at the boundary. Calling .sample() again
    would initialize the latent a second time.
    """
    from comfy.k_diffusion.sampling import to_d, trange

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        args = {} if extra_args is None else extra_args
        count = len(sigmas) - 1
        if count != sampling.steps:
            raise ValueError(f"Received {count} H3 intervals for {sampling.steps} steps. "
                             "Connect the H3 sampling steps output to BasicScheduler.")
        if args.get("denoise_mask") is not None:
            raise ValueError("Use an unmasked H3 audiovisual latent.")
        prefix = sampling.euler_prefix
        stop = prefix or count
        if prefix:
            if not (torch.isfinite(sigmas).all() and sigmas[-1] == 0 and
                    (sigmas[:-1] > sigmas[1:]).all()):
                raise ValueError("Use a strictly decreasing H3 schedule ending at zero for a handoff.")
            logging.info("YAW v0.16 | %d Euler intervals then %d %s intervals at sigma %.6g",
                         stop, count - stop, sampling.name, float(sigmas[stop]))
        # Motion is planned on the complete schedule. Treating the prefix as a
        # short generation would remove the last correction before the handoff.
        guide = make_guide(x, sigmas, args) if make_guide and count > 1 else None
        s_in = x.new_ones([x.shape[0]])
        for i in trange(stop, disable=disable):
            sigma = sigmas[i]
            clean = model(x, sigma * s_in, **args)
            if guide:
                clean = guide.predict(i, clean)
            d = to_d(x, sigma, clean)
            if callback is not None:
                callback(dict(x=x, i=i, sigma=sigma, sigma_hat=sigma, denoised=clean))
            next_x = x + d * (sigmas[i + 1] - sigma)
            if guide:
                guide.apply(x, next_x)
            x = next_x
            del clean, d, next_x

        if prefix:
            def on_step(event):
                index = stop + event['i']
                if guide and guide.report is not None:
                    guide.observe(index, event['denoised'])
                if callback is not None:
                    callback(dict(event, i=index))

            tail_callback = on_step if callback is not None or (guide and guide.report is not None) else None
            # Keep the boundary sigma exactly once in the model evaluations.
            # The native multistep solver builds its own history on this suffix.
            x = sampling.sampler.sampler_function(
                model, x, sigmas[stop:], extra_args=args, callback=tail_callback, disable=disable)
        if guide:
            guide.finish()
        return x

    return sample
