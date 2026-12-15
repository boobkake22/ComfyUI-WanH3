"""Estimate coarse forward displacement on the native Wan timeline, then retime vectors."""

import math

import torch
import torch.nn.functional as F

# Four samples per guidance cell. A normalized 7-pixel patch spans just under
# two cells, so we track large structures without trying to copy lip motion.
_SCALE = 4
_RADIUS = 6
_PATCH = 7


def _descriptors(images, size, device):
    # Reduce before transferring the decoded draft to the sampler device.
    gray = images if images.shape[1] == 1 else images[..., :3].mean(-1, dtype=torch.float32).unsqueeze(1)
    gray = F.interpolate(gray, size=size, mode="area").to(device)
    pad = _PATCH // 2
    patches = F.unfold(F.pad(gray, (pad,) * 4, mode="replicate"), _PATCH).transpose(1, 2)
    patches = patches - patches.mean(-1, keepdim=True)
    norm = patches.norm(dim=-1, keepdim=True)
    texture = ((norm.squeeze(-1) / _PATCH - 0.004) / 0.025).clamp(0.0, 1.0)
    return patches / norm.clamp_min(1e-6), texture


def _match(source, target, origin, candidates, penalty, refine=False):
    query = source.gather(1, origin[..., None].expand(-1, -1, source.shape[-1]))
    # Batched matrix multiply avoids materializing an entire patch per hypothesis.
    local = candidates[origin]
    # Mixed precision can turn an exact still match into a subpixel drift.
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = torch.bmm(query, target.transpose(1, 2)).gather(2, local.clamp_min(0))
    scores.masked_fill_(local < 0, -2.0)
    best = (scores - penalty).argmax(2, keepdim=True)
    index = local.gather(2, best).squeeze(2)
    if not refine:
        return index

    # Interpolate the normalized correlation peak at low speeds. Keep exact
    # matches and peaks on the search boundary at their integer displacement.
    peak = scores.gather(2, best)
    side = 2 * _RADIUS + 1
    offset = best.new_tensor([side, 1])
    a = scores.gather(2, (best - offset).clamp_min(0))
    b = scores.gather(2, (best + offset).clamp_max(side * side - 1))
    position = torch.cat((best // side, best % side), -1)
    valid = (position > 0) & (position < side - 1) & (a > -2) & (b > -2) & (peak < 0.999)
    shift = 0.5 * (b - a) / (2 * peak - a - b).clamp_min(1e-6)
    return index, peak.squeeze(2), shift.clamp(-0.5, 0.5).masked_fill_(~valid, 0.0)


def _native(images, grid, device):
    rows, cols = grid
    h, w = rows * _SCALE, cols * _SCALE
    indices = torch.arange(h * w, device=device)
    xy = torch.stack((indices % w, indices // w), -1)
    origin = indices.view(h, w)[_SCALE // 2 :: _SCALE, _SCALE // 2 :: _SCALE].reshape(1, -1)
    d = torch.arange(-_RADIUS, _RADIUS + 1, device=device)
    offsets = torch.cartesian_prod(d, d)
    # Penalize longer displacements slightly to break ties on repeating textures.
    penalty = 0.002 * offsets.float().square().sum(-1)
    x, y = (xy[:, None] + offsets).unbind(-1)
    candidates = (x + y * w).masked_fill((x < 0) | (x >= w) | (y < 0) | (y >= h), -1)

    chunks = []
    # Bound the correlation matrix independently of the duration.
    batch = max(1, min(12, 8_000_000 // (rows * cols * h * w)))
    for start in range(0, len(images) - 1, batch):
        patches, texture = _descriptors(images[start : start + batch + 1], (h, w), device)
        first = origin.expand(len(patches) - 1, -1)
        to, similarity, subpixel = _match(patches[:-1], patches[1:], first, candidates, penalty, True)
        back = _match(patches[1:], patches[:-1], to, candidates, penalty)
        # A point that disappears or changes identity tends not to map back.
        error = (xy[back] - xy[first]).float().square().sum(-1)
        confidence = torch.minimum(texture[:-1].gather(1, first), texture[1:].gather(1, to))
        confidence *= ((similarity - 0.5) / 0.43).clamp(0.0, 1.0) * torch.exp(-0.5 * error)
        flow = (xy[to] - xy[first] + subpixel) / _SCALE
        flow.masked_fill_(confidence[..., None] < 0.01, 0.0)
        chunks.append(torch.cat((flow, confidence[..., None]), -1).view(-1, rows, cols, 3))
    return torch.cat(chunks)


def _retime(native, centers):
    """Integrate native flow along each trajectory across fractional frame intervals."""
    n, rows, cols, _ = native.shape
    length = (len(centers) - 2) // 5 * 17 + 5
    times = centers.float() * (n / (length - 1))
    start, stop = times[:-1], times[1:]
    batch = len(start)
    y, x = torch.meshgrid(
        torch.arange(rows, device=native.device), torch.arange(cols, device=native.device), indexing="ij"
    )
    grid = torch.stack((x, y), -1).float() + 0.5
    scale = native.new_tensor([2.0 / cols, 2.0 / rows])
    displacement = native.new_zeros(batch, rows, cols, 2)
    reliability = native.new_zeros(batch, rows, cols)
    data = native.movedim(-1, 1)
    # H3 centers are at most four output frames apart, including chunk boundaries.
    for k in range(math.ceil(4 * n / (length - 1)) + 1):
        index = start.floor() + k
        fraction = (torch.minimum(stop, index + 1) - torch.maximum(start, index)).clamp_min(0.0)
        field = data[index.long().clamp(0, n - 1)]
        coords = (grid + displacement) * scale - 1.0
        sample = F.grid_sample(field, coords, align_corners=False, padding_mode="border").movedim(1, -1)
        visible = (coords.abs() <= 1.0).all(-1)
        reliability += fraction[:, None, None] * sample[..., 2] * visible
        displacement += fraction[:, None, None, None] * sample[..., :2]
    confidence = reliability / (stop - start)[:, None, None].clamp_min(1e-6)
    return displacement, confidence.clamp_(0.0, 1.0)


@torch.no_grad()
def extract(images, centers, grid):
    """Return only (dx, dy) in guidance cells and confidence per H3 interval."""
    if images.ndim != 4 or min(images.shape[:3]) < 2 or images.shape[-1] < 3:
        raise ValueError("Use a decoded Wan video with at least two native RGB frames.")
    if centers.ndim != 1 or len(centers) < 2 or (len(centers) - 2) % 5:
        raise ValueError("Pass the full H3 frame clock (5k + 2 latent groups).")
    if len(grid) != 2 or min(grid) < 1:
        raise ValueError("Choose a positive guidance grid height and width.")
    return _retime(_native(images, grid, centers.device), centers)


@torch.no_grad()
def match(pixels, grid):
    """Match consecutive signed H3 preview planes [T,1,H,W] without retiming."""
    if pixels.ndim != 4 or pixels.shape[1] != 1 or pixels.shape[0] < 2:
        raise ValueError("Pass one H3 preview plane per group in [T,1,H,W] order.")
    values = _native(pixels.float(), grid, pixels.device)
    return values[..., :2], values[..., 2]
