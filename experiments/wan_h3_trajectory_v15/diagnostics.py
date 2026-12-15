"""Read-only measurements for the v0.15 joint sampler. No images or prompt text."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


def cell_rms(tensor):
    return tensor.float().square().mean(-1).sqrt()


def start(plan, timing, temporal, coverage, clock, grid, native_frames, sigmas, seed, dtype, gains=None):
    try:
        from comfy_execution.utils import get_executing_context
        prompt_id = getattr(get_executing_context(), "prompt_id", None)
    except ImportError:  # Local CPU probes and Comfy versions without an execution context.
        prompt_id = None
    offsets = list(range(-3 * (plan.window_frames // 6), plan.window_frames // 2 + 1, 3))
    if gains is None:
        gains = plan.schedule(sigmas)
    return {
        "schema": "yaw.motion.v15.1", "started_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_id": prompt_id, "seed": int(seed) if seed is not None else None,
        "motion": plan._asdict(), "label": plan.label(), "timing": timing._asdict(),
        "effective": {"event_order": bool(plan.phase and plan.event_order),
                      "conflict_filter": bool(plan.phase and plan.conflict_filter),
                      "motion_release": bool(plan.phase and plan.motion_release),
                      "adaptive_release": bool(plan.phase and plan.adaptive_release),
                      "release_strength": plan.release_strength,
                      "deceleration": plan.deceleration, "gesture": plan.gesture,
                      "switches": plan.switches, "lookup_frames": plan.lookup_cap,
                      "correction_limit": plan.rms_cap, "gains": gains,
                      "base_steps": min(plan.steps, max(0, len(gains) - 1)),
                      "extra_steps": sum(g > 0 for g in gains[plan.steps:])},
        "temporal": temporal._asdict(), "guide_endpoints": list(coverage),
        "native_wan_frames": native_frames, "centers_f": clock.tolist(), "grid_yx": list(grid),
        "offset_bins_f": offsets, "sigmas": sigmas.tolist(), "state_dtype": str(dtype),
        "units": {
            "adaptive": "Positive lead_f means earlier H3 motion within the local window, weighted by shared travel support. ahead_fraction counts soft local leads, attenuated for sparse support. wan_keep precedes the adaptive gate. phase_keep blends the bounded joint correction with the spatial-only correction. For adaptive mode scale and phase_rms precede that blend, bounded_rms and motion_rms follow it.",
            "controls": "phase_keep is the fraction retained after the Phase-only bound. Lag lookup is measured before release. wan_pan is broad speed in cells per four frames. Offsets are grid cells before warping. Component RMS precedes the joint mask and bound.",
            "lag": "H3 output frames. Positive means H3 is behind Wan. Each group uses its own center.",
            "raw": "raw_weight_bins is the v0.12 vote histogram on this prediction before event ordering. reranked_frac counts changed winners.",
            "conflicts": "mixed_frac counts neighborhoods with votes in both directions. abstained_frac counts skipped mixed votes. filter_change_abs_f measures mean absolute change before lookup clipping. Released steps are hypothetical probes only.",
            "winner": "Selected 3-frame search bins before conflict filtering. winner_weight sums confidence times quality times disagreement gate per bin. A winner may carry zero weight.",
            "moving": "Either adjacent interval has confidence product > 0.0025 and speed > 0.055 in either clip.",
            "phase": "Moving cells only. Gated precedes smoothing. Sample includes the active lookup limit and clock edges. A probe-only step applies none of this shift.",
            "clipping": "clipped_frac uses the selected lookup limit. over_six_frac uses the v0.11 threshold on this prediction. edge_clipped_frac counts sample times outside the group clock after limiting.",
            "schedule": "Base follows the original fade. Extended steps scale the last base gain by the relative sigma interval, capped at the first gain. Released steps only measure motion.",
            "delta": "RMS in coarse H3 features before spatial upsampling. Spatial and phase are pre-mask. The per-group scale follows centering.",
            "applied": "RMS over covered video latent elements. Euler includes regular guidance. Early and motion are measured changes after each in-place add. Total excludes Euler. These values are not frame shifts.",
            "summary": "Each covered group has equal weight in video RMS. Lag summaries pool moving cells. Regions are equal-width thirds of the image. Interval speeds are grid cells per four frames.",
        },
        "steps": [],
    }


def _number(value):
    return float(f"{float(value):.7g}")


def _rms(values):
    return _number(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def _phase(data, moving, offsets, cap):
    """Keep signed histograms so neighboring motions cannot silently cancel."""
    n = int(moving.sum())
    result = {"cells": int(moving.size), "moving": n}
    if not n or "winner" not in data:
        return result
    raw = data["winner"][moving]
    bins = ((raw - offsets[0]) / 3).astype(np.intp)
    counts = np.bincount(bins, minlength=len(offsets))
    weight = data["confidence"][moving] * data["quality"][moving] * data["disagreement_gate"][moving]
    weighted = np.bincount(bins, weights=weight, minlength=len(offsets))
    if "raw_winner" in data:
        original_bins = ((data["raw_winner"][moving] - offsets[0]) / 3).astype(np.intp)
        pre = np.bincount(original_bins, weights=data["raw_weight"][moving], minlength=len(offsets))
        result["raw_weight_bins"] = [_number(v) for v in pre]
        for key in ("reranked", "mixed", "abstained"):
            result[key + "_frac"] = _number(data[key][moving].mean())
        change = (data["smoothed"][moving] - data["original"][moving])
        result["filter_change_abs_f"] = _number(np.abs(change).mean())
        result["filter_changed_frac"] = _number((np.abs(change) > 1.e-5).mean())
    result["winner_counts"] = counts.tolist()
    result["winner_weight"] = [_number(v) for v in weighted]
    result["winner_mode_f"] = offsets[int(counts.argmax())] if (counts == counts.max()).sum() == 1 else None
    result["winner_at_limit_frac"] = _number((np.abs(raw) == offsets[-1]).mean())
    result["winner_positive_frac"] = _number((raw > 0).mean())
    result["winner_ge_21_frac"] = _number((raw >= 21).mean())
    for key in ("best", "advantage", "confidence", "quality", "disagreement_gate"):
        result[key + "_mean"] = _number(data[key][moving].mean())
    for name in ("winner", "gated", "smoothed", "sample"):
        value = data[name][moving]
        result[name + "_mean_f"] = _number(value.mean())
        result[name + "_abs_mean_f"] = _number(np.abs(value).mean())
    result["gated_nonzero_frac"] = _number((np.abs(data["gated"][moving]) > 1e-6).mean())
    magnitude = np.abs(data["smoothed"][moving])
    result["clipped_frac"] = _number((magnitude > cap).mean())
    result["over_six_frac"] = _number((magnitude > 6).mean())
    result["edge_clipped_frac"] = _number(data["edge_clipped"][moving].mean())
    result["sample_abs_p90_f"] = _number(np.quantile(np.abs(data["sample"][moving]), .90))
    return result


def _video_rms(t):
    # One value per H3 group. Keep the full-resolution latents on their device.
    return t.float().square().mean(dim=(0, 1, 3, 4)).sqrt()


def _difference(a, b):
    return _video_rms(a.float() - b.float())


def _updates(previous, euler, before, state, update, gain):
    values = {"euler": _difference(euler, previous), "early": _difference(before, euler),
              "motion": _difference(state, before), "total": _difference(state, euler)}
    values["motion_requested"] = (_video_rms(update) * gain if update is not None
                                  else torch.zeros_like(values["euler"]))
    measured = torch.stack(list(values.values()), dim=1).cpu().numpy()
    return dict(zip(values, measured.T))


def _applied(values):
    if not np.size(values["euler"]):
        return {}
    stats = {key + "_rms": _rms(v) for key, v in values.items()}
    for key in ("motion", "total"):
        stats[key + "_to_euler"] = (_number(stats[key + "_rms"] / stats["euler_rms"])
                                     if stats["euler_rms"] else None)
    return stats


def _adjacent(x):
    return torch.maximum(torch.cat((x[:1], x), 0), torch.cat((x, x[-1:]), 0))


def record(report, probe, source, own, clock, span, gain, early, regular,
           previous, euler, before_motion, state, update):
    """Commit one step. No tensors, computation graphs or sampler objects are held by the report."""
    offsets = report["offset_bins_f"]
    cap = report["effective"]["lookup_frames"]
    tc, oc = source[1][..., 0], own[1][..., 0]
    ws, hs = source[0][..., 2], own[0][..., 2]
    trusted = tc * oc > .0025
    moving = _adjacent(trusted & (torch.maximum(ws, hs) > .055))
    fields = {"moving": moving, "visible": _adjacent(trusted)}
    if "winner" in probe:
        centers = clock[:, None, None]
        lookup = centers + probe["smoothed"].clamp(-cap, cap)
        fields["sample"] = lookup.clamp(clock[0], clock[-1]) - centers
        fields["edge_clipped"] = (lookup < clock[0]) | (lookup > clock[-1])
    fields.update({k: v for k, v in probe.items() if k != "scale"})
    host = torch.stack([v.float() for v in fields.values()]).cpu().numpy()
    maps = dict(zip(fields, host))
    scales = probe["scale"].tolist() if "scale" in probe else None
    mask = maps["moving"].astype(bool)
    applied = _updates(previous, euler, before_motion, state, update, gain)
    intervals = torch.stack([x.mean((1, 2)) for x in (ws, hs, tc, oc)], 1).cpu().tolist()
    index = len(report["steps"])
    stage = "base" if index < report["effective"]["base_steps"] else "extended"
    step = {
        "step": index + 1, "motion_gain": gain, "early_gain": early,
        "motion_stage": stage if gain else "released",
        "regular_gain": regular, "phase_applied": bool(gain and report["motion"]["phase"]),
        "intervals_wan_speed_h3_speed_wan_conf_h3_conf": intervals,
        "applied": _applied(applied), "groups": [],
    }
    covered = range(len(clock))[span]
    regions = {key: slice(int(cols[0]), int(cols[-1]) + 1)
               for key, cols in zip(("left", "center", "right"), np.array_split(np.arange(mask.shape[2]), 3))
               if len(cols)}
    for i, center in enumerate(report["centers_f"]):
        metrics = {k: v[i] for k, v in maps.items()}
        group = {"center_f": center, "visible": int(metrics["visible"].sum()),
                 "phase": _phase(metrics, mask[i], offsets, cap)}
        # Keep the left-edge pass timing distinguishable from activity in the crowd.
        group["regions"] = {
            name: _phase({k: v[:, cols] for k, v in metrics.items()}, mask[i, :, cols], offsets, cap)
            for name, cols in regions.items()
        }
        if scales is not None:
            group["delta"] = {k + "_rms": _rms(metrics[k]) for k in
                              ("phase", "spatial", "deceleration", "gesture", "combined", "centered", "bounded") if k in metrics}
            for key in ("phase_keep", "wan_pan", "deceleration_cells", "gesture_cells",
                        "wan_keep", "ahead_fraction", "lead_f", "lead_support"):
                if key in metrics:
                    group["delta"][key] = _number(metrics[key].mean())
            group["delta"].update(scale=_number(scales[i]), active=int(metrics["active"].sum()))
        if i in covered:
            group["applied"] = _applied({k: v[i - covered.start] for k, v in applied.items()})
        step["groups"].append(group)
    step["phase"] = _phase({k: v[span] for k, v in maps.items()}, mask[span], offsets, cap)
    step["regions"] = {
        name: _phase({k: v[span, :, cols] for k, v in maps.items()}, mask[span, :, cols], offsets, cap)
        for name, cols in regions.items()
    }
    report["steps"].append(step)
    phase = step["phase"]
    logging.info("YAW v0.15 step %d | %s gain %.5g | %s | moving %d/%d | raw/gated/sample mean lag %s/%s/%s f | "
                 "video RMS Euler %.5g, Early %.5g, Motion %.5g, total %.5g",
                 step["step"], step["motion_stage"], gain, "phase on" if step["phase_applied"] else "phase probe only",
                 phase["moving"], phase["cells"], phase.get("winner_mean_f"), phase.get("gated_mean_f"),
                 phase.get("sample_mean_f"), *[step["applied"].get(k + "_rms", 0.)
                                               for k in ("euler", "early", "motion", "total")])


def write_report(report):
    """Use a unique, atomic sidecar. A diagnostics failure must never discard a render."""
    try:
        import folder_paths
        folder = Path(folder_paths.get_output_directory()) / "WanH3_v15"
        folder.mkdir(parents=True, exist_ok=True)
        tag = report["label"] + "-early" + str(report["timing"]["early_gain"])
        path = folder / f"trace_{tag}_{uuid4().hex}.json"
        text = json.dumps(report, allow_nan=False, separators=(",", ":"))
        temp = path.with_suffix(".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
        logging.info("YAW v0.15 | trace saved for %s at %s", report["prompt_id"], path)
        return path
    except Exception:
        logging.exception("YAW v0.15 could not save diagnostics. Continuing render.")
        return None
