"""Phase guidance for H3 FL2VA. Wan supplies timing, H3 supplies the features."""

import math

import torch
import torch.nn.functional as F

from . import motion

_WINDOW = 60  # H3 output frames used to estimate local timing
_LOOKUP = 12  # maximum shift when sampling H3's own prediction
_RMS_LIMIT = 0.85  # peak per-cell RMS before applying the update gain
_STEPS = 4
_GAIN = 0.04


def _clock(count, device):
    """Frame centers for H3's repeating 1, 4, 4, 4, 4 frame groups."""
    widths = torch.full((count,), 4.0, dtype=torch.float32, device="cpu")
    widths[::5] = 1.0
    centers = widths.cumsum(0) - (widths + 1.0) / 2.0
    return centers.to(device)


def _average(value):
    """A small spatial neighborhood, never an average across temporal groups."""
    return F.avg_pool2d(value.movedim(-1, 1), 3, stride=1, padding=1, count_include_pad=False).movedim(1, -1)


def _signal(field, dt):
    # Cells per four pixel frames. Take magnitudes before spatial averaging so
    # two people passing in opposite directions still register as active.
    displacement, confidence = field
    speed = displacement * (4.0 / dt[:, None, None, None])
    magnitude = speed.norm(dim=-1, keepdim=True)
    speed = speed * (2.0 / magnitude.clamp_min(2.0))
    c = confidence.unsqueeze(-1)
    weight = _average(c)
    data = torch.cat((speed, magnitude.clamp_max(2.0)), -1)
    return _average(data * c) / weight.clamp_min(0.05), weight


def _mix_time(kernel, frames):
    return (kernel @ frames.flatten(1)).reshape(len(kernel), *frames.shape[1:])


def _time_sample(data, clock, when):
    """Linear interpolation at pixel times, including H3's one-frame groups."""
    right = torch.searchsorted(clock, when.contiguous()).clamp(1, len(clock) - 1)
    left = right - 1
    amount = ((when - clock[left]) / (clock[right] - clock[left])).clamp(0.0, 1.0)
    if when.ndim == 1:
        return torch.lerp(data[left], data[right], amount[:, None, None, None])

    def gather(index):
        return data.gather(0, index[..., None].expand(*index.shape, data.shape[-1]))

    return torch.lerp(gather(left), gather(right), amount[..., None])


def _phase_lag(source, current, clock):
    """Estimate signed local lag from direction and activity, with zero as the null hypothesis."""
    window = _WINDOW
    mid = (clock[1:] + clock[:-1]) * 0.5
    if len(mid) < 3:
        return clock.new_zeros(len(clock), *source[0].shape[1:3])
    target, tc = source
    own, oc = current
    # Compare lag hypotheses on the actual group clock. Normalized covariance
    # rejects stationary or unchanging motion and ignores constant speed scale.
    radius = window / 2
    distance = clock[:, None] - mid[None, :]
    kernel = torch.exp(-0.5 * (distance / (window * 0.25)).square()) * clock.diff()[None, :]
    kernel *= distance.abs() <= radius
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
        w = (tc * sampled[..., 3:]).clamp_min(0.0).sqrt() * valid
        products = torch.cat(
            (
                w,
                w * target,
                w * test,
                w * (target * test).sum(-1, True),
                w * target.square().sum(-1, True),
                w * test.square().sum(-1, True),
            ),
            -1,
        )
        moments = _mix_time(kernel, products)
        mass = moments[..., 0]
        moments = moments / mass[..., None].clamp_min(0.001)
        a, b = moments[..., 1:4], moments[..., 4:7]
        cov = moments[..., 7] - (a * b).sum(-1)
        va = (moments[..., 8] - a.square().sum(-1)).clamp_min(0.0)
        vb = (moments[..., 9] - b.square().sum(-1)).clamp_min(0.0)
        # A ridge inside the correlation score favors higher-amplitude offsets
        # even for two identical ramps. Gate flat windows *after* ranking.
        corr = (cov / (va * vb).clamp_min(1e-10).sqrt()).clamp(-1.0, 1.0)
        reliable = ((mass - 0.08) / 0.32).clamp(0.0, 1.0)
        energy = (torch.minimum(va, vb) / 0.01).clamp(0.0, 1.0)
        scores.append(corr - 0.12 * abs(shift) / radius - 0.15 * (1.0 - reliable))
        support.append(reliable * energy)
    scores = torch.stack(scores)
    best, index = scores.max(0)
    support = torch.stack(support)
    advantage = best - scores[offsets.index(0)]
    confidence = ((best - 0.25) / 0.45).clamp(0.0, 1.0) * (advantage / 0.25).clamp(0.0, 1.0)
    quality = support.gather(0, index[None]).squeeze(0)
    # Do not shift aligned motion, even at the edge of a near-flat window
    # where an ill-conditioned correlation can favor a neighboring pulse.
    mismatch = (target - own).square().sum(-1, keepdim=True) * tc * oc
    disagreement = _mix_time(kernel, mismatch).squeeze(-1)
    winner = clock.new_tensor(offsets)[index]
    gate = (disagreement / 0.005).clamp_max(1.0)
    lag = winner * confidence * quality * gate
    return _average(lag[..., None]).squeeze(-1)


def _motion_delta(cells, source, current, clock):
    """Borrow coarse H3 features from nearby times only where both tracks are reliable."""
    lag = _phase_lag(source, current, clock)
    when = clock[:, None, None] + lag.clamp(-_LOOKUP, _LOOKUP)
    delta = torch.zeros_like(cells)
    delta += _time_sample(cells, clock, when) - cells

    # The confidence maps describe intervals. A group is visible if either of
    # its neighbors matches. Center over moving cells to leave still areas alone.
    known = (source[1] * current[1]) > 0.0025
    visible = torch.cat((known[:1], known), 0) | torch.cat((known, known[-1:]), 0)
    active = visible & (delta.abs().amax(-1, keepdim=True) > 1e-6)
    delta = torch.where(active, delta, 0.0)
    mean = delta.sum((1, 2), keepdim=True) / active.sum((1, 2), keepdim=True).clamp_min(1)
    delta -= mean * active
    rms = delta.square().mean(-1, keepdim=True).amax((1, 2), keepdim=True).sqrt()
    return delta * (_RMS_LIMIT / rms.clamp_min(_RMS_LIMIT))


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


def make_sampler(av_latent, sigmas, sampler, wan_images):
    """Wrap plain Euler after the bridge has validated the paired H3 and Wan inputs."""
    from comfy.k_diffusion import sampling
    from comfy.latent_formats import MiniMaxH3Video
    from comfy.samplers import KSAMPLER

    # Check identity as well as options. Other solvers can share Euler's function.
    if (
        type(sampler) is not KSAMPLER
        or sampler.extra_options
        or sampler.inpaint_options
        or sampler.sampler_function is not sampling.sample_euler
    ):
        raise ValueError("Phase requires plain Euler. Select Euler or use H3 pace.")
    steps = len(sigmas) - 1
    if not 1 <= steps <= 10000:
        raise ValueError("Set an H3 budget between 1 and 10000 steps.")
    video, audio = av_latent["samples"].unbind()
    shape, audio_size = tuple(video.shape), audio.numel()
    size = math.prod(shape)
    grid = (min(12, max(2, shape[3] // 4)), min(21, max(2, shape[4] // 4)))
    with torch.autocast(device_type="cpu", enabled=False):
        factors = torch.as_tensor(MiniMaxH3Video.latent_rgb_factors, dtype=torch.float32, device="cpu")
        luma = factors @ factors.new_tensor([0.2126, 0.7152, 0.0722])

    # Fade over up to four intervals, always leaving the final prediction free.
    guided = min(_STEPS, steps - 1)
    gains = [_GAIN * (1.0 - i / guided) for i in range(guided)]

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        args = {} if extra_args is None else extra_args
        if len(sigmas) - 1 != steps:
            raise ValueError("Connect the same H3 sigma schedule to Phase and the sampler.")
        if args.get("denoise_mask") is not None:
            raise ValueError("Use an unmasked H3 audiovisual latent.")
        if guided:
            if tuple(x.shape) != (1, 1, size + audio_size):
                raise ValueError("Use the same joint H3 audiovisual latent for sampling and guidance.")
            clock = _clock(shape[2], x.device)
            dt = clock.diff()
            source = _signal(motion.extract(wan_images, clock, grid), dt)
            basis = luma.to(x.device)

        s_in = x.new_ones([x.shape[0]])
        for i in sampling.trange(steps, disable=disable):
            sigma = sigmas[i]
            clean = model(x, sigma * s_in, **args)
            if i < guided:
                cells, fields = _measure(clean[..., :size].view(shape), basis, grid)
                delta = _motion_delta(cells, source, _signal(fields, dt), clock)

            d = sampling.to_d(x, sigma, clean)
            if callback is not None:
                callback(dict(x=x, i=i, sigma=sigma, sigma_hat=sigma, denoised=clean))
            next_x = x + d * (sigmas[i + 1] - sigma)
            if i < guided:
                # H3 packs the video first. Audio receives only the Euler update.
                update = _lift(delta, shape[-2:])
                next_x[..., :size].view(shape).add_(update.to(next_x.dtype), alpha=gains[i])
                del update, delta, cells, fields
            x = next_x
            del clean, d, next_x
        return x

    return KSAMPLER(sample)
