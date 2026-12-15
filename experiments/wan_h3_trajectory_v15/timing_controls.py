"""Wan motion envelopes and local displacements. Never uses Wan appearance."""
import torch


def _smoothstep(x):
    x = x.clamp(0., 1.)
    return x.square() * (3. - 2. * x)


def _limit(offset, radius):
    return offset * (radius / offset.norm(dim=-1, keepdim=True).clamp_min(radius))


def _pool(kernel, values):
    return (kernel @ values.flatten(1)).reshape(len(kernel), *values.shape[1:])


def _translation(signal):
    # Broad translation is a proxy for camera travel, not a pose estimate.
    # Motion that is spatially balanced (e.g. a zoom) cancels here.
    velocity, confidence = signal
    weight = confidence.mean((1, 2), keepdim=True)
    broad = (velocity[..., :2] * confidence).mean((1, 2), keepdim=True)
    return broad / weight.clamp_min(.05), weight


def _profile(broad, confidence, kernel, history):
    support = _pool(kernel, confidence)
    pan = _pool(kernel, broad * confidence) / support.clamp_min(.05)
    speed = pan.norm(dim=-1, keepdim=True)
    # Local peak over the recent past. A new pan can build up after a stop.
    peak = (history * speed.flatten()[None, :]).amax(1)[:, None, None, None]
    relative = speed / peak.clamp_min(.20)
    return pan, speed, peak, relative, support


def offsets(source, current, clock, window, release, decel, gesture):
    """Inputs are interval velocities in cells per four frames on the native clock.

    Returns one multiplier and two independent spatial offsets per *group*.
    Either offset may be None. Integrate using actual time, not token count.
    """
    dt = clock.diff()
    mid = .5 * (clock[1:] + clock[:-1])
    dist = clock[:, None] - mid[None, :]
    kernel = torch.exp(-.5 * (dist / 4.).square()) * dt[None]
    kernel = kernel / kernel.sum(1, keepdim=True).clamp_min(1.e-6)
    age = clock[:, None] - clock[None, :]
    history = ((age >= 0.) & (age <= window)).float()
    wan, wc = _translation(source)
    wp, ws, peak, fraction, support = _profile(wan, wc, kernel, history)
    # A nearly static but textured shot should release Phase. Missing motion
    # evidence alone is not a reason to infer that a camera has stopped.
    amount = _smoothstep((fraction - .12) / .52)
    reliable = _smoothstep((support - .025) / .18)
    keep = 1. - reliable * (1. - amount) if release else torch.ones_like(ws)
    brake = local = None
    if decel or gesture:
        h3, hc = _translation(current)
        # A short, decaying integral avoids dragging an old error into a new shot.
        memory = torch.exp(-dist.clamp_min(0.) / 6.) * dt[None, :] / 4.
        memory *= (dist >= 0.) & (dist <= 18.)
    if decel:
        hp, hs, hpeak, hf, hsupport = _profile(h3, hc, kernel, history)
        # Compare normalized speed profiles. Both accelerating and braking
        # corrections are possible, but only during a Wan slowdown. Avoid
        # amplifying a camera reversal or carrying a correction into a hold.
        slowdown = (1. - _smoothstep((fraction - .45) / .48))
        slowdown *= _smoothstep((peak - .12) / .25)
        slowdown *= _smoothstep((torch.maximum(ws, hs) - .025) / .12)
        direction = wp / ws.clamp_min(.07)
        heading = hp / hs.clamp_min(.07)
        agree = (direction * heading).sum(-1, keepdim=True).clamp(0., 1.)
        diff = fraction - hf
        # Follow H3's own direction when braking. If it has already stopped,
        # allow the still-moving reference to continue the pan in its direction.
        advance = diff.clamp_min(0.) * direction * (1. - (1. - agree) * _smoothstep(hs / .15))
        retard = diff.clamp_max(0.) * heading
        change = (advance + retard) * torch.minimum(peak, hpeak.clamp_min(.25))
        change *= slowdown * reliable * _smoothstep((hsupport - .025) / .18)
        # Return from group velocities to intervals for integration.
        brake = _limit(.80 * _pool(memory, .5 * (change[:-1] + change[1:])), .46)
    if gesture:
        # Subtract each shot's broad translation *before* comparing residuals.
        # The tail is a gradual, duration-relative window capped at 48 frames.
        # This is a coarse motion cue, with no face model or mouth landmarks.
        start = clock[-1] - (.38 * (clock[-1] - clock[0])).clamp_max(48.)
        tail = _smoothstep((mid - start) / ((clock[-1] - start) * .40).clamp_min(1.))
        src = source[0][..., :2] - wan
        own = current[0][..., :2] - h3
        residual = src.norm(dim=-1, keepdim=True)
        # Keep supported small gestures, rejecting static patches and fast passes.
        band = _smoothstep((residual - .025) / .10) * (1. - _smoothstep((residual - .42) / .60))
        confidence = (source[1] * current[1]).clamp_min(0.).sqrt()
        error = _limit(src - own, .33) * band * confidence * tail[:, None, None, None]
        local = _limit(.90 * _pool(memory, error), .30)
    return keep, brake, local, ws


def progress(source, current, clock, window):
    """Measure how early H3 travel occurs in each local time window.

    Each matched patch votes using the difference between the temporal
    centroids of its two travel profiles. Constant speed scaling cancels.
    A positive lead means H3 spent more of its travel earlier in the window.
    Shared support prevents a missing observation from masquerading as a stop.
    """
    dt = clock.diff()
    mid = (clock[1:] + clock[:-1]) * .5
    age = clock[:, None] - mid[None, :]
    half = window * .5
    kernel = (1. - (age / half).square()).clamp_min(0.) * dt[None, :]
    kernel = kernel / kernel.sum(1, keepdim=True).clamp_min(1.e-6)
    common = (source[1] * current[1]).clamp_min(0.).sqrt()
    support = _pool(kernel, common)

    def profile(signal):
        vector = signal[0][..., :2] * common
        speed = vector.norm(dim=-1, keepdim=True)
        mass = _pool(kernel, speed)
        # Time relative to each group avoids bias on long video clocks.
        center = _pool(-age * kernel, speed) / mass.clamp_min(1.e-6)
        # Back-and-forth or incoherent motion has little net displacement.
        direction = _pool(kernel, vector) / mass.clamp_min(1.e-6)
        return center, direction, mass / support.clamp_min(.05)

    wan, wd, ws = profile(source)
    h3, hd, hs = profile(current)
    coherence = (wd * hd).sum(-1, keepdim=True)
    weight = _smoothstep((support - .035) / .15)
    weight *= _smoothstep((coherence - .10) / .55)
    weight *= _smoothstep((torch.minimum(ws, hs) - .04) / .18)
    # Average the evidence over space to keep Phase continuous across subjects.
    # No release for missing data, stationary patches, or reversed motion.
    lead = wan - h3
    lead_vote = _smoothstep((lead - .5) / 4.)
    coverage = weight.mean((1, 2), keepdim=True)
    denom = coverage.clamp_min(1.e-6)
    mean_lead = (weight * lead).mean((1, 2), keepdim=True) / denom
    ahead = (weight * lead_vote).mean((1, 2), keepdim=True) / denom
    return ahead * _smoothstep(coverage / .15), mean_lead, coverage
