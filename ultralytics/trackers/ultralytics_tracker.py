# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Ultralytics Tracker, an online detector-native motion and appearance filter."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ultralytics.engine.results import OBB, Boxes
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import bbox_ioa
from ultralytics.utils.ops import linear_sum_assignment

from .basetrack import BaseTrack
from .utils.gmc import GMC
from .utils.matching import _get_lapjv

_VELOCITY_TIME = 2.0
_INNOVATION_TIME = 0.22
_MOTION = ("state", "velocity", "variance", "cross", "velocity_variance")
# Columns of a stored history endpoint: time, camera pose, P3 time, P3 availability, the four-wide _MOTION fields,
# the two motion residuals, then the P3 mean and variance. _remember writes them in this order.
_POSE, _P3_TIME, _P3_KNOWN, _MOTION_COLUMNS, _RESIDUAL, _P3 = slice(1, 10), 10, 11, slice(12, 32), slice(32, 34), 34


@lru_cache(maxsize=1)
def _lap_solver():
    """Recommend SciPy when Ultralytics Tracker first uses LAP."""
    LOGGER.warning("Ultralytics Tracker is using LAP. Install SciPy for faster track assignment.")
    return _get_lapjv()


def _lap_assignment(cost):
    """Solve Ultralytics Tracker's finite assignment costs using the tracker package's existing LAP solver."""
    assignment, _ = _lap_solver()(cost, extend_cost=True, return_cost=False)
    rows = np.flatnonzero(assignment >= 0)
    return rows, assignment[rows]


@lru_cache(maxsize=32)
def _transition(dt):
    """Integrate exponentially damped velocity and white acceleration over dt seconds."""
    tau = _VELOCITY_TIME
    decay = np.exp(-dt / tau)
    step = -tau * np.expm1(-dt / tau)
    integral = -0.5 * tau * np.expm1(-2 * dt / tau)
    return decay, step, integral, tau**2 * (dt - 2 * step + integral)


@lru_cache(maxsize=32)
def _innovation_transition(dt):
    """Integrate decaying acceleration noise against the damped velocity transition."""
    decay = _transition(dt)[0]
    rate = 2 / _INNOVATION_TIME
    damping = 1 / _VELOCITY_TIME
    zero = -np.expm1(-rate * dt) / rate
    first = -decay * np.expm1(-(rate - damping) * dt) / (rate - damping)
    second = -(decay**2) * np.expm1(-(rate - 2 * damping) * dt) / (rate - 2 * damping)
    return max(0.0, zero - 2 * first + second) / damping**2, max(0.0, first - second) / damping, second


def _corners(state):
    """Convert center and log extent into opposite corners."""
    half = 0.5 * np.exp(state[..., 2:].clip(0, 10))
    return np.concatenate((state[..., :2] - half, state[..., :2] + half), axis=-1)


def _warp_motion(state, velocity, variance, cross, velocity_variance, warp):
    """Transform motion and its covariance to the current camera coordinates."""
    linear = warp[:, :2]
    zoom = np.log(max(0.1, np.linalg.norm(linear[0])))
    state[..., :2] = state[..., :2] @ linear.T + warp[:, 2]
    state[..., 2:] += zoom
    velocity[..., :2] = velocity[..., :2] @ linear.T
    squared = (linear**2).T
    for covariance in (variance, cross, velocity_variance):
        covariance[..., :2] = covariance[..., :2] @ squared
    return linear, zoom


def _advance_motion(state, velocity, variance, cross, velocity_variance, residual_noise, dt):
    """Propagate the live and interpolated motion posteriors with the same transition."""
    decay, step, integral, integrated = _transition(dt)
    state += step * velocity
    velocity *= decay
    extent = np.exp(state[..., 2:].clip(0, 10))
    noise = np.concatenate((0.7 * extent, np.full_like(extent, 0.315)), axis=-1) ** 2
    excess = noise[..., :2] * residual_noise
    qxx, qxv, qvv = _innovation_transition(dt)
    variance += 2 * step * cross + step**2 * velocity_variance + noise * integrated
    cross = decay * (cross + step * velocity_variance) + 0.5 * noise * step**2
    velocity_variance = decay**2 * velocity_variance + noise * integral
    variance[..., :2] += qxx * excess
    cross[..., :2] += qxv * excess
    velocity_variance[..., :2] += qvv * excess
    return extent, cross, velocity_variance


class UltralyticsTracker:
    """Associate YOLO observations with a damped motion filter and growing within-identity P3 covariance.

    References:
        - [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) (Jocher et al., 2026)
    """

    recovery_floor = 0.065

    def __init__(self, args: SimpleNamespace):
        """Initialize tracker configuration and an empty stream."""
        self.args = args
        self.reset()

    def reset(self):
        """Clear sequence-local identities, scene statistics and camera coordinates."""
        self.data = {}
        self.camera = GMC()
        self.pose = np.eye(3)
        self.gaps = {}
        self.removed_stracks_frame = []
        self.next_id = 1
        self.background = self.between = None
        self.time = 0.0
        self.confidence_scale = 1.0

    def _keep(self, time):
        d = self.data
        return (time - d["last"] <= self.args.max_age) & ((d["hits"] >= 3) | (d["missed"] == 0))

    def _prepare_motion(self, warp, dt):
        """Predict on copies so an interrupted inference leaves the accepted state intact."""
        if not self.data:
            return None
        keep = self._keep(self.time + dt)
        fields = ("state", "anchor", "variance", "velocity_variance", "cross", "velocity")
        if keep.all():
            state = {k: self.data[k].copy() for k in fields}
        else:
            state = {k: self.data[k][keep] for k in fields}
        return state, self._predict(warp, dt, state)

    def _predict(self, warp, dt, motion=None):
        d = self.data if motion is None else motion
        state = (d["state"], d["velocity"], d["variance"], d["cross"], d["velocity_variance"])
        linear, zoom = _warp_motion(*state, warp)
        d["anchor"][:, :2] = d["anchor"][:, :2] @ linear.T + warp[:, 2]
        d["anchor"][:, 2:] += zoom
        memory, last = self.data["innovation_mean"], self.data["last"]
        if len(memory) != len(d["state"]):
            keep = self._keep(self.time + dt)
            memory, last = memory[keep], last[keep]
        start = self.time if motion is not None else self.time - dt
        age = np.maximum(0, start - last)
        residual_noise = 2 * np.minimum(4, memory**2) * np.exp(-2 * age[:, None] / _INNOVATION_TIME)
        extent, d["cross"], d["velocity_variance"] = _advance_motion(*state, residual_noise, dt)
        return extent

    @staticmethod
    def _visibility(boxes, size, label, conf, shape):
        """Estimate visible detection edges from image boundaries and overlapping foreground boxes."""
        low, high = boxes[:, :2], boxes[:, 2:]
        border = np.maximum(2.0, 0.025 * size)
        trust_low = (low / border).clip(0, 1)
        trust_high = ((np.asarray(shape[::-1]) - high) / border).clip(0, 1)
        foreground = (conf > 0.45).nonzero()[0]
        if len(boxes) > 1 and len(foreground):
            dx = np.maximum(
                0, np.minimum(high[:, None, 0], high[foreground, 0]) - np.maximum(low[:, None, 0], low[foreground, 0])
            )
            dy = np.maximum(
                0, np.minimum(high[:, None, 1], high[foreground, 1]) - np.maximum(low[:, None, 1], low[foreground, 1])
            )
            i, col = np.nonzero(
                (dx * dy >= 0.15 * size.prod(1)[:, None])
                & (high[None, foreground, 1] > high[:, None, 1] + 0.05 * size[:, None, 1])
                & (label[:, None] == label[foreground])
            )
            if len(i):
                j = foreground[col]
                cover = np.minimum(np.column_stack((dx[i, col], dy[i, col])) / size[i], 1)[:, ::-1]
                hidden_low = (low[j] <= low[i]) & (high[j] > low[i])
                hidden_high = (low[j] < high[i]) & (high[j] >= high[i])
                occluded_low, occluded_high = np.zeros_like(trust_low), np.zeros_like(trust_high)
                np.maximum.at(occluded_low, i, cover * hidden_low)
                np.maximum.at(occluded_high, i, cover * hidden_high)
                trust_low *= 1 - occluded_low
                trust_high *= 1 - occluded_high
        return trust_low, trust_high

    @staticmethod
    def _quadrant_visibility(low, high):
        """Map visible edges to the four P3 sample locations in top-left to bottom-right order."""
        return np.column_stack(
            (low[:, 0] * low[:, 1], high[:, 0] * low[:, 1], low[:, 0] * high[:, 1], high[:, 0] * high[:, 1])
        )

    def _association_geometry(self, boxes, state, size, conf, label, extent, visibility, pred, age, missed):
        """Return overlap, geometric scores and class-aware motion gates."""
        d = self.data
        iou = bbox_ioa(pred, boxes, iou=True)
        dx = state[:, 0] - d["state"][:, 0, None]
        dy = state[:, 1] - d["state"][:, 1, None]
        noise = (size * 0.13) ** 2
        var_x = d["variance"][:, 0, None] + noise[:, 0]
        var_y = d["variance"][:, 1, None] + noise[:, 1]
        distance = dx**2 / var_x + dy**2 / var_y
        # Reconstruct only detector edges that could be hidden from view.
        low, high = boxes[:, :2], boxes[:, 2:]
        same_label = label == d["label"][:, None]
        i, j = ((iou > 0.05) & same_label & ((visibility[0] < 0.95) | (visibility[1] < 0.95)).any(1)).nonzero()
        if len(i):
            correction_low = np.minimum(0, pred[i, :2] - low[j]) * (1 - visibility[0][j])
            correction_high = np.maximum(0, pred[i, 2:] - high[j]) * (1 - visibility[1][j])
            corrected_low = low[j] + 0.5 * correction_low
            corrected_high = high[j] + 0.5 * correction_high
            corrected_size = corrected_high - corrected_low
            inter = np.maximum(0, np.minimum(pred[i, 2:], corrected_high) - np.maximum(pred[i, :2], corrected_low))
            common_area = inter.prod(1)
            revised_iou = common_area / np.maximum(1.0, extent[i].prod(1) + corrected_size.prod(1) - common_area)
            residual = (corrected_low + corrected_high) * 0.5 - d["state"][i, :2]
            revised_distance = residual[:, 0] ** 2 / var_x[i, j] + residual[:, 1] ** 2 / var_y[i, j]
            # Keep the original geometry as a separate observation hypothesis.
            iou[i, j] = np.maximum(iou[i, j], revised_iou)
            distance[i, j] = np.minimum(distance[i, j], revised_distance)
        gate = ((distance < 25) | (iou > 0.1)) & same_label
        overlap = np.maximum(0, np.minimum(pred[:, None, 3], boxes[:, 3]) - np.maximum(pred[:, None, 1], boxes[:, 1]))
        score = iou * (0.5 + 0.5 * overlap / np.maximum(extent[:, None, 1] + size[:, 1] - overlap, 1))
        recent = (missed & (age < 0.55)).nonzero()[0]
        if len(recent):
            weight = 0.45 * (1 - np.exp(-age[recent, None] / 0.15))
            score[recent] = (1 - weight) * score[recent] + weight * bbox_ioa(
                _corners(d["anchor"][recent]), boxes, iou=True
            )
        # The Gaussian center forecast can link plausible motion even when consecutive boxes barely overlap.
        relative_area = np.sqrt(var_x * var_y) / np.maximum(1, extent.prod(1)[:, None])
        spatial = np.exp(-0.5 * np.minimum(25, distance)) / (1 + relative_area)
        lost = (missed & (age >= 0.55)).nonzero()[0]
        if len(lost):
            # A stopped object remains near the last observation while the coasting hypothesis follows velocity.
            typical = np.maximum(1, extent[lost])
            anchor = d["anchor"][lost, :2]
            displacement = state[None, :, :2] - anchor[:, None]
            progress = ((d["state"][lost, :2] - anchor) ** 2 / typical**2).sum(1)
            weight = 0.65 * (-np.expm1(-age[lost])) * (1 - 0.4 * np.tanh(progress))
            spread = (typical * 0.12) ** 2
            stopped_x = np.maximum(0.65 * var_x[lost], spread[:, 0, None])
            stopped_y = np.maximum(0.65 * var_y[lost], spread[:, 1, None])
            stopped_distance = displacement[..., 0] ** 2 / stopped_x + displacement[..., 1] ** 2 / stopped_y
            stopped_area = np.sqrt(stopped_x * stopped_y) / np.maximum(1, typical.prod(1)[:, None])
            stopped = np.exp(-0.5 * np.minimum(25, stopped_distance)) / (1 + stopped_area)
            spatial[lost] = (1 - weight[:, None]) * spatial[lost] + weight[:, None] * stopped
            gate[lost] |= (stopped_distance < 9) & same_label[lost]
        score = np.maximum(score, 0.62 * spatial)
        score *= np.exp(-0.2 * np.abs(conf[None] - d["confidence"][:, None]) / (1 + age[:, None]))
        return iou, score, gate

    def _associate(self, boxes, state, size, conf, label, features, full, extent, visibility, quadrants, shape, pred):
        d = self.data
        age = self.time - d["last"]
        missed = d["missed"] > 0
        iou, score, gate = self._association_geometry(
            boxes, state, size, conf, label, extent, visibility, pred, age, missed
        )
        discount = np.exp(-age * 0.15)
        penalty = 0.25 * np.maximum(0, 0.6 - conf)
        known = gate & d["has_feature"][:, None]
        if features is not None and self.background is not None:
            scale = np.maximum(0.3, 1 - iou)
            # The maximum possible appearance score cannot help pairs below the match threshold.
            plausible = (score + 0.28 * scale) * discount[:, None] - penalty > 0.249999
            i, j = (known & ((gate.sum(0) > 1) | missed[:, None]) & plausible).nonzero()
            if len(i):
                # Appearance statistics are elementwise, so evaluate them only for the candidate pairs.
                scale, candidate = scale[i, j], features[j]
                appearance_age = self.time - d["appearance_time"][i, None]
                variance = np.maximum(d["appearance_var"][i], 0.06 / features.shape[1]) * (1 + appearance_age)
                scene = np.maximum(self.between, 0.08 / features.shape[1])
                variance = np.maximum(variance, 0.08 * scene)
                other = np.log1p((candidate - self.background) ** 2 / (3 * scene))
                same = np.log1p((candidate - d["appearance"][i]) ** 2 / (3 * variance))
                channel_evidence = 0.5 * np.log(scene / variance) + 2 * (other - same)
                if quadrants is not None:
                    evidence_by_quadrant = channel_evidence.reshape(len(i), 4, features.shape[1] // 4).mean(2)
                    reliability = 1 - 0.9 * (1 - quadrants[j])
                    evidence = (evidence_by_quadrant * reliability).sum(1) / reliability.sum(1)
                else:
                    evidence = channel_evidence.mean(1)
                score[i, j] += 0.4 * ((0.5 + evidence).clip(0, 1) - 0.3) * scale
        if full is not None and "full" in d:
            # Per-point descriptors only rank known candidates against each other: zero-mean per detection.
            count = known.sum(0)
            cols = np.flatnonzero(count >= 2)
            if len(cols):
                mask = known[:, cols]
                cos = d["full"] @ full[cols].T
                score[:, cols] += (cos - (cos * mask).sum(0) / count[cols]) * mask
        self._finalize_scores(score, gate, age, missed, extent, discount, penalty, shape)
        match = np.full(len(boxes), -1, np.int32)
        mature = d["hits"] >= 3
        weak = conf < self.args.track_low_thresh
        strong = ~weak
        for group in (mature & ~missed, mature & missed, ~mature):
            tracks = group.nonzero()[0]
            dets = ((match < 0) & strong).nonzero()[0]
            if len(tracks) and len(dets):
                local = score[tracks[:, None], dets]
                if (local > 0.25).any():
                    a, b = linear_sum_assignment(-np.maximum(local - 0.25, 0), fallback=_lap_assignment)
                    use = local[a, b] > 0.25
                    match[dets[b[use]]] = tracks[a[use]]
        if weak.any():
            # Faint detections can update recently observed mature tracks after ordinary assignment.
            claimed = np.zeros(len(mature), bool)
            claimed[match[match >= 0]] = True
            recent = self.time - d["trusted"] <= 0.25
            tracks = (mature & ~claimed & recent & (d["peak"] >= 0.75)).nonzero()[0]
            if len(tracks):
                dets = weak.nonzero()[0]
                pairs = tracks[:, None], dets
                local = score[pairs]
                recovery = np.where((iou[pairs] >= 0.30) & (local > 0.25), local, 0)
                a, b = linear_sum_assignment(-recovery, fallback=_lap_assignment)
                use = recovery[a, b] > 0
                match[dets[b[use]]] = tracks[a[use]]
        observed = (match >= 0).nonzero()[0]
        if features is not None and len(observed):
            incumbent = match[observed]
            dormant = mature & missed & (age >= 0.15) & (age <= 1.3) & d["has_feature"]
            dormant[incumbent] = False
            challengers = dormant.nonzero()[0]
            if len(challengers):
                pairs = challengers[:, None], observed
                eligible = mature[incumbent] & ~missed[incumbent] & strong[observed] & d["has_feature"][incumbent]
                advantage = score[pairs] - score[incumbent, observed] - 0.02 - 0.02 * age[challengers, None]
                overlap = iou[pairs]
                viable = eligible & (overlap >= 0.30) & (overlap - iou[incumbent, observed] >= 0.04)
                row, col = (viable & (advantage > 0)).nonzero()
                if len(row):
                    # Let a recently lost track challenge an active match when both geometry and appearance agree.
                    descriptor = features[observed[col]]
                    profile = d["appearance"]
                    lost_profile, active_profile = profile[challengers[row]], profile[incumbent[col]]
                    lost_similarity = (lost_profile * descriptor).sum(1) / np.maximum(
                        1e-8, np.linalg.norm(lost_profile, axis=1)
                    )
                    active_similarity = (active_profile * descriptor).sum(1) / np.maximum(
                        1e-8, np.linalg.norm(active_profile, axis=1)
                    )
                    supported = (lost_similarity >= 0.60) & (lost_similarity - active_similarity >= 0.055)
                    if supported.any():
                        gain = np.zeros_like(advantage)
                        gain[row[supported], col[supported]] = advantage[row[supported], col[supported]]
                        left, right = linear_sum_assignment(-gain, fallback=_lap_assignment)
                        better = gain[left, right] > 0
                        match[observed[right[better]]] = challengers[left[better]]
        self._defer_ambiguous(match, observed, mature, age, extent, state, iou, score)
        return match

    def _finalize_scores(self, score, gate, age, missed, extent, discount, penalty, shape):
        """Discount age and penalize matches to tracks that were moving out of view."""
        d = self.data
        exits = (missed & (age > 0.12)).nonzero()[0]
        if len(exits):
            image = np.array(shape[::-1], dtype=score.dtype)
            anchor = _corners(d["anchor"][exits])
            direction = d["state"][exits, :2] - d["anchor"][exits, :2]
            margin = np.concatenate((anchor[:, :2], image - anchor[:, 2:]), 1)
            scale = np.maximum(1, extent[exits])
            scale = np.concatenate((scale, scale), 1)
            outward = (np.concatenate((-direction, direction), 1) / (0.50 * scale)).clip(0, 1)
            near_edge = (1 - margin / (0.30 * scale)).clip(0, 1)
            strength = (outward * near_edge).max(1)[:, None]
            score[exits] -= 0.1 * strength * (-np.expm1(-(age[exits, None] - 0.12) / 0.25))
        score *= discount[:, None]
        score -= penalty
        score[~gate] = -1

    def _defer_ambiguous(self, match, observed, mature, age, extent, state, iou, score):
        """Defer an observation while two recent identities plausibly explain it."""
        d = self.data
        if len(observed):
            assigned = match[observed]
            eligible = mature & (age <= 0.12)
            eligible[assigned] = False
            rivals = eligible.nonzero()[0]
            if len(rivals):
                pairs = rivals[:, None], observed
                alternatives = np.where(iou[pairs] > 0.3, score[pairs], -1)
                best = alternatives.argmax(0)
                competing = alternatives[best, np.arange(len(observed))]
                other = rivals[best]
                scale = np.maximum(1, extent[assigned])
                residual = (state[observed, :2] - d["state"][assigned, :2]) / scale
                separation = (d["state"][other, :2] - d["state"][assigned, :2]) / scale
                progress = (separation * residual).sum(1) / np.maximum(1e-6, (separation**2).sum(1))
                rival_residual = (state[observed, :2] - d["state"][other, :2]) / scale
                distance_gap = np.abs((residual**2).sum(1) - (rival_residual**2).sum(1))
                ambiguous = (competing > 0.25) & (score[assigned, observed] - competing < 0.10)
                ambiguous &= mature[assigned] & (d["missed"][assigned] == 0) & (iou[assigned, observed] > 0.3)
                ambiguous &= (distance_gap < 0.25) & (progress > 0.12)
                # Defer both the update and any new track while two recent identities explain one observation.
                match[observed[ambiguous]] = -2

    def _observation_error(self, k, obs, boxes, visibility, predicted):
        """Correct edges that truncate a predicted box and return the resulting innovation."""
        d = self.data
        # Treat a detector edge hidden by the image boundary or another object as a censored measurement.
        # Only correct innovations consistent with the hidden edge truncating the measured box.
        low, high = boxes[obs, :2], boxes[obs, 2:]
        trust_low, trust_high = visibility[0][obs], visibility[1][obs]
        correction_low = np.minimum(0, predicted[:, :2] - low) * (1 - trust_low)
        correction_high = np.maximum(0, predicted[:, 2:] - high) * (1 - trust_high)
        low += 0.8 * correction_low
        high += 0.8 * correction_high
        revised = np.concatenate(((low + high) / 2, np.log(np.maximum(high - low, 1))), 1)
        delta = revised - d["state"][k]
        return delta, low, high, trust_low, trust_high, correction_low, correction_high

    def _update_matches(
        self, obs, k, reliable, boxes, state, size, conf, features, full, visibility, quadrants, evidence, dt, pred
    ):
        """Apply the accepted observations to their motion and appearance posteriors."""
        d = self.data
        observed_size = size[obs]
        noise = 1.6 * np.concatenate((observed_size * 0.06, np.full_like(observed_size, 0.10)), 1) ** 2
        noise[~reliable] *= 4

        delta, low, high, trust_low, trust_high, correction_low, correction_high = self._observation_error(
            k, obs, boxes, visibility, pred[k]
        )
        prior_var, prior_cross = d["variance"][k], d["cross"][k]
        total = prior_var + noise
        # Large center and size errors in a weak observation are evidence of detector noise.
        position_error = delta[:, :2] / np.sqrt(total[:, :2])
        center_error = (position_error**2).sum(1)
        size_error = (delta[:, 2:] ** 2 / total[:, 2:]).sum(1)
        memory, missed = d["innovation_mean"][k], d["missed"][k]
        agreement = np.maximum(0, (memory * position_error).sum(1))
        weak = (1 - conf[obs]) * np.minimum(1, size_error / 3) / (1 + agreement)
        total += noise * np.minimum(4, 0.8 * np.maximum(0, center_error - 2) * weak)[:, None]
        gain = prior_var / total
        vel_gain = prior_cross / total
        position, motion = gain * delta, vel_gain * delta
        clipped = ((correction_low != 0) | (correction_high != 0)).any(1)
        if clipped.any():
            # Project independent edge noise into each center and log-size measurement pair.
            span = np.maximum(high[clipped] - low[clipped], 1)
            edge_low, edge_high = (1.2 * correction_low[clipped]) ** 2, (1.2 * correction_high[clipped]) ** 2
            edge_var = edge_low + edge_high
            center_var = total[clipped, :2] + 0.25 * edge_var
            size_var = total[clipped, 2:] + edge_var / span**2
            center_size_cov = 0.5 * (edge_high - edge_low) / span
            determinant = center_var * size_var - center_size_cov**2
            dx, ds = delta[clipped, :2], delta[clipped, 2:]
            residual = np.column_stack(
                (
                    (size_var * dx - center_size_cov * ds) / determinant,
                    (center_var * ds - center_size_cov * dx) / determinant,
                )
            ).astype(low.dtype)
            diagonal = np.column_stack((size_var, center_var))
            determinant = np.concatenate((determinant, determinant), 1)
            delta[clipped] = residual * total[clipped]
            position[clipped] = prior_var[clipped] * residual
            motion[clipped] = prior_cross[clipped] * residual
            gain[clipped] = prior_var[clipped] * diagonal / determinant
            vel_gain[clipped] = prior_cross[clipped] * diagonal / determinant
        d["velocity"][k] += motion
        d["state"][k] += position
        norm = (delta[:, :2] / np.sqrt(total[:, :2])).clip(-3, 3)
        reliability = trust_low * trust_high
        alpha_motion = (-np.expm1(-dt / _INNOVATION_TIME)) * reliable * (missed == 1)
        d["innovation_mean"][k] = memory + alpha_motion[:, None] * (norm * reliability - memory)
        d["velocity_variance"][k] -= vel_gain * prior_cross
        d["cross"][k] = prior_cross * (1 - gain)
        d["variance"][k] = prior_var * (1 - gain)
        if features is not None:
            alpha = np.maximum(0.12, 1 / (1 + d["hits"][k]))[:, None]
            if quadrants is not None:
                reliability = 1 - 0.75 * (1 - quadrants[obs])
                alpha = alpha * np.repeat(reliability, features.shape[1] // 4, axis=1)
            # Downweight appearance updates from low-confidence or poorly localized observations.
            innovation = (delta[:, :2] ** 2 / total[:, :2]).sum(1)
            alpha *= (0.25 + conf[obs] - 0.12 * innovation).clip(0.10, 1)[:, None]
            alpha[~reliable] = 0
            first = reliable & ~d["has_feature"][k]
            d["appearance"][k[first]] = features[obs[first]]
            observed = k[reliable]
            d["has_feature"][observed] = True
            d["appearance_time"][observed] = self.time
            appearance = d["appearance"][k]
            diff = features[obs] - appearance
            d["appearance"][k] = appearance + alpha * diff
            d["appearance_var"][k] = (1 - alpha) * (d["appearance_var"][k] + alpha * diff**2)
            if full is not None:
                d["full"][k[first]] = full[obs[first]]
                d["full"][k] += alpha.mean(1, keepdims=True) * (full[obs] - d["full"][k])
                d["full"][k] /= np.maximum(np.linalg.norm(d["full"][k], axis=1, keepdims=True), 1e-8)
        gap = self.time - d["last"][k]
        d["confidence_integral"][k] = np.exp(-gap / 0.5) * d["confidence_integral"][k] + evidence[obs] * reliable
        confidence, pending = d["confidence"][k], d["pending"][k]
        d["confidence"][k] = confidence + -np.expm1(-dt / 0.25) * (conf[obs] - confidence) * reliable
        d["peak"][k] = np.maximum(d["peak"][k], conf[obs])
        d["pending"][k] = np.where((missed > 1) & ((gap >= 1.0) | (pending > 0)), 2, np.maximum(0, pending - reliable))
        d["anchor"][k] = state[obs]
        d["hits"][k] += reliable
        d["missed"][k] = 0
        d["last"][k] = self.time
        d["trusted"][k[reliable]] = self.time

    def update(
        self,
        results: Boxes | OBB,
        img: np.ndarray | None = None,
        feats=None,
        dt: float = 1 / 30,
        camera_warp=None,
        motion_prior=None,
        classes=None,
    ) -> np.ndarray:
        """Advance the posterior and return confirmed observations in Ultralytics tracker format.

        Args:
            results (Boxes | OBB): Detector boxes for this frame.
            img (np.ndarray | None): The current BGR image for camera compensation.
            feats (torch.Tensor | np.ndarray | None): Native appearance features in detection order.
            dt (float): Elapsed time in seconds.
            camera_warp (np.ndarray | None): Camera transform already estimated for this image.
            motion_prior (tuple | None): Prepared motion state and predicted extents for this image.
            classes (list[int] | None): Classes to track. Every class still counts as crowd evidence.
        """
        self.time += dt
        self.removed_stracks_frame = []
        rotated = hasattr(results, "xywhr")
        source = results.xywhr if rotated else results.xyxy
        boxes, conf, label = results.xyxy, results.conf, results.cls
        if not isinstance(boxes, np.ndarray):
            boxes, conf, label, source = (v.detach().cpu().numpy() for v in (boxes, conf, label, source))
        floor = min(self.args.track_low_thresh, self.recovery_floor)
        idx = ((conf >= floor) & (boxes[:, 2:] > boxes[:, :2]).all(1)).nonzero()[0]
        boxes, conf, label = (
            boxes[idx].astype(np.float32, copy=False),
            conf[idx].astype(np.float32, copy=False),
            label[idx].astype(int),
        )
        # Increase the weight of the lower score quantile as evidence from weak detections accumulates.
        seed = max(self.args.track_low_thresh, self.args.new_track_thresh)
        weak_mass = np.maximum(0, 1 - conf / max(seed, 1e-8)).sum(dtype=np.float64)
        if classes is not None:  # every class stays crowd evidence; only the requested classes are tracked
            keep = np.isin(label, classes)
            idx, boxes, conf, label = idx[keep], boxes[keep], conf[keep], label[keep]
        odds = (weak_mass / 42) ** 8
        adaptation = odds / (1 + odds)
        scale = 1.0
        if len(conf):
            low, high = int(0.65 * len(conf)), int(0.85 * len(conf))
            ordered = np.partition(conf, (low, high))
            reference = ordered[high] + adaptation * (ordered[low] - ordered[high])
            reliability = -np.expm1(-((len(conf) / 28.0) ** 4))
            scale += reliability * (np.clip(0.57 / max(reference, 0.1), 1.0, 2.8) - 1.0)
        self.confidence_scale += -np.expm1(-dt / 0.40) * (scale - self.confidence_scale)
        scale = self.confidence_scale if self.confidence_scale >= 1.015 else 1.0
        calibrated_conf = np.minimum(1, scale * conf) if scale > 1.0 else conf
        trusted = conf >= self.args.track_low_thresh
        size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
        state = np.concatenate((boxes[:, :2] + size * 0.5, np.log(size)), 1)
        features = full = None
        if self.args.with_reid and feats is not None and len(idx):
            f = feats.detach().float().cpu().numpy() if hasattr(feats, "detach") else np.asarray(feats, np.float32)
            full = f[idx]
            full = full / np.maximum(np.sqrt((full * full).sum(1, keepdims=True)), 1e-8)
            # Scene-relative evidence uses 64 pooled channels; the per-point channels rank known candidates.
            features = full.reshape(len(full), 64, -1).mean(2) if full.shape[1] % 64 == 0 else full
            features = features / np.maximum(np.sqrt((features * features).sum(1, keepdims=True)), 1e-8)
        d = self.data
        if d:
            keep = self._keep(self.time)
            if not keep.all():
                for identity in d["id"][~keep]:
                    self.gaps.pop(identity, None)
                    retired = BaseTrack()
                    retired.track_id = int(identity)
                    retired.mark_removed()
                    self.removed_stracks_frame.append(retired)
                d.update({k: v[keep] for k, v in d.items()})
        count = len(d["id"]) if d else 0
        if features is not None and count and "appearance" not in d:
            d["appearance"] = np.zeros((count, features.shape[1]), np.float32)
            d["appearance_var"] = np.full_like(d["appearance"], 0.3 / features.shape[1])
        if full is not None and count and "full" not in d:
            d["full"] = np.zeros((count, full.shape[1]), np.float32)
        warp = camera_warp
        if warp is None:
            warp = self.camera._apply_retained_sparseoptflow(img) if img is not None else np.eye(2, 3, dtype=np.float32)
        self.pose[:2] = warp @ self.pose
        match = np.full(len(idx), -1, np.int32)
        quadrants = None
        if count:
            if motion_prior is None:
                extent = self._predict(warp, dt)
            else:
                state_prior, extent = motion_prior
                d.update(state_prior)
            if len(idx):
                pred = _corners(d["state"])
                visibility = self._visibility(boxes, size, label, conf, results.orig_shape)
                if features is not None and features.shape[1] % 4 == 0 and not rotated:
                    quadrants = self._quadrant_visibility(*visibility)
                match = self._associate(
                    boxes,
                    state,
                    size,
                    conf,
                    label,
                    features,
                    full,
                    extent,
                    visibility,
                    quadrants,
                    results.orig_shape,
                    pred,
                )
            d["missed"] += 1
        if features is not None and trusted.any():
            background_features = features if trusted.all() else features[trusted]
            mean = background_features.mean(0)
            if self.background is None:
                self.background = mean.copy()
                self.between = np.full_like(mean, 0.5 / len(mean))
            else:
                gain = -np.expm1(-dt)
                delta = mean - self.background
                spread = ((background_features - mean) ** 2).mean(0)
                self.between = (1 - gain) * self.between + gain * (spread + (1 - gain) * delta**2)
                self.background += gain * delta
        # Integrate confidence in seconds so a burst of adjacent frames carries comparable weight at different rates.
        # A steady score contributes up to half its margin above the pivot. Keep new tracks able to reach 0.065.
        pivot = min(0.4, self.args.new_track_thresh - 0.15)
        evidence = -0.5 * np.expm1(-dt / 0.5) * (calibrated_conf - pivot).clip(-0.5, 0.5)
        obs = (match >= 0).nonzero()[0]
        if len(obs):
            k = match[obs]
            reliable = trusted[obs]
            self._update_matches(
                obs, k, reliable, boxes, state, size, conf, features, full, visibility, quadrants, evidence, dt, pred
            )
        birth = ((match == -1) & trusted & (calibrated_conf >= self.args.new_track_thresh)).nonzero()[0]
        if len(birth):
            overlap = bbox_ioa(boxes[birth], boxes, iou=True)
            rivals = ((match >= 0) | (conf[None] > conf[birth, None])) & (label[birth, None] == label)
            birth = birth[~((overlap > 0.5) & rivals).any(1)]
        if len(birth):
            n, initial = len(birth), state[birth]
            new = {
                "id": np.arange(self.next_id, self.next_id + n),
                "state": initial.copy(),
                "velocity": np.zeros_like(initial),
                "innovation_mean": np.zeros((n, 2)),
                "variance": np.column_stack((size[birth] * 0.15, np.full_like(size[birth], 0.2))) ** 2,
                "velocity_variance": np.column_stack((size[birth], np.full_like(size[birth], 0.5))) ** 2,
                "cross": np.zeros_like(initial),
                "anchor": initial.copy(),
                "hits": np.ones(n, int),
                "missed": np.zeros(n, int),
                "pending": np.zeros(n, int),
                "last": np.full(n, self.time),
                "trusted": np.full(n, self.time),
                "label": label[birth],
                "has_feature": np.full(n, features is not None),
                "appearance_time": np.full(n, self.time),
                "peak": conf[birth].copy(),
                "confidence": conf[birth].copy(),
                "confidence_integral": evidence[birth],
            }
            if features is not None:
                new["appearance"] = features[birth].copy()
                new["appearance_var"] = np.full_like(new["appearance"], 0.3 / features.shape[1])
                new["full"] = full[birth].copy()
            elif "appearance" in d:
                new["appearance"] = np.zeros((n, d["appearance"].shape[1]), np.float32)
                new["appearance_var"] = np.full_like(new["appearance"], 0.3 / d["appearance"].shape[1])
                if "full" in d:
                    new["full"] = np.zeros((n, d["full"].shape[1]), np.float32)
            d.update({k: np.concatenate((d[k], v)) if count else v for k, v in new.items()})
            self.next_id += n
            match[birth] = np.arange(count, count + n)
        seen = (match >= 0).nonzero()[0]
        if len(seen):
            self._remember(match[seen], dt)
        k = match[seen]
        if len(k):
            confidence, hits, integral = d["confidence"][k], d["hits"][k], d["confidence_integral"][k]
            ready = (hits >= 3) | ((hits >= 2) & (confidence > 0.55))
            credible = ((d["peak"][k] >= 0.75) & (confidence + conf[seen] > 1.15)) | (
                (confidence >= pivot) & (integral >= 0.065)
            )
            if scale > 1.0:
                # Require repeated evidence before publishing an identity from lower-confidence detections.
                sustained = (hits >= 6) & (integral >= 0.040)
                credible |= sustained & (scale * confidence >= 0.45) & (calibrated_conf[seen] >= 0.35)
            # Use the configured score as a prior and increase each track's influence as it accumulates hits.
            weights = -np.expm1(-(hits - 1) / 4.0)
            support = 1 + weights.sum()
            center = (seed + weights @ confidence) / support
            variance = (seed**2 + weights @ confidence**2) / support - center**2
            learned = max(self.args.track_low_thresh, 0.60 * (center - 0.5 * np.sqrt(max(0, variance))))
            floor = 1 - (1 - learned) * adaptation * (1 - 1 / support)
            maturity = 1 - 2 / (1.0 + hits) ** 2
            credible |= maturity * confidence >= floor
            # Persistent tracks can confirm with weaker detections as the scene gets denser.
            crowd_support = -np.expm1(-((weak_mass / 34) ** 4))
            credible |= weights * crowd_support * confidence >= 0.17
            seen = seen[ready & credible & (d["pending"][k] == 0) & trusted[seen] & (conf[seen] >= 0.12)]
            k = match[seen]
        if not len(seen):
            return np.empty((0, source.shape[1] + 4), np.float32)
        weight = (1 - conf[seen, None]).clip(0.15, 0.85)
        output = source[idx[seen]] if rotated else (1 - weight) * boxes[seen] + weight * _corners(d["state"][k])
        return np.column_stack((output, d["id"][k], conf[seen], label[seen], idx[seen])).astype(np.float32)

    def _remember(self, indices, dt):
        """Keep two observed endpoints in each identity's row and the most recent gap per surviving identity."""
        d = self.data
        columns = [  # endpoint columns from _P3_TIME onward
            d["appearance_time"][:, None],
            d["has_feature"][:, None],
            *(d[k] for k in _MOTION),
            d["innovation_mean"],
        ]
        if "appearance" in d:
            columns += [d["appearance"], d["appearance_var"]]
        right = np.concatenate(columns, 1)[indices]
        # Identities born this frame, and P3 columns first seen after births, start without stored endpoints.
        width = _P3_TIME + right.shape[1]
        history = d.get("history", np.empty((0, 2, width)))
        if history.shape[2] < width:
            history = np.concatenate((history, np.full((len(history), 2, width - history.shape[2]), np.nan)), 2)
        if len(history) < len(d["id"]):
            history = np.concatenate((history, np.full((len(d["id"]) - len(history), 2, width), np.nan)))
        d["history"] = history
        endpoints = history[indices]
        endpoints[:, 0] = endpoints[:, 1]
        endpoints[:, 1, 0] = self.time
        endpoints[:, 1, _POSE] = self.pose.ravel()
        endpoints[:, 1, _P3_TIME:] = right
        history[indices] = endpoints
        for i in (self.time - endpoints[:, 0, 0] > 1.5 * dt).nonzero()[0]:
            self.gaps[d["id"][indices[i]]] = endpoints[i].copy()

    def _snapshot(self, endpoint):
        """Unpack a stored endpoint as time, pose, motion, residual noise, P3 mean, P3 variance and P3 time."""
        if np.isnan(endpoint[0]):
            return None
        feat = spread = None
        if endpoint[_P3_KNOWN]:
            feat, spread = endpoint[_P3:].reshape(2, -1).astype(self.data["appearance"].dtype)
        return (
            float(endpoint[0]),
            endpoint[_POSE].reshape(3, 3),
            endpoint[_MOTION_COLUMNS].reshape(len(_MOTION), 4),
            2 * np.minimum(4, endpoint[_RESIDUAL] ** 2),
            feat,
            spread,
            endpoint[_P3_TIME],
        )

    @staticmethod
    def _trajectory(snapshot, time, pose):
        """Propagate the four position/velocity pairs into the requested camera coordinates."""
        last, origin, state, extra = snapshot[:4]
        x, v, p, c, u = state.astype(np.float64)  # copy: the motion updates below work in place
        if pose is not origin:
            warp = np.linalg.solve(origin.T, pose.T).T[:2]
            _warp_motion(x, v, p, c, u, warp)
        _, c, u = _advance_motion(x, v, p, c, u, extra, time - last)
        cov = np.empty((4, 2, 2))
        cov[:, 0, 0] = p
        cov[:, 0, 1] = cov[:, 1, 0] = c
        cov[:, 1, 1] = u
        return np.stack((x, v), 1), cov

    def estimate(self, track_id: int, time: float) -> tuple:
        """Return xywh, marginal box variance, P3 mean and P3 variance at a sequence time in seconds.

        Current and future estimates start from the live motion posterior in the current camera frame.
        A closed gap uses the camera frame of the observation that ended it. Interpolation conditions a
        damped motion trajectory on both filtered endpoints. Process noise includes recent motion residuals and
        approximates scale changes during a gap.
        Appearance uncertainty grows from the last trusted P3 observation, including through motion-only updates.
        """
        ids = self.data.get("id", ())
        row = np.searchsorted(ids, track_id)
        if row == len(ids) or ids[row] != track_id:
            raise KeyError(track_id)
        left, right = map(self._snapshot, self.data["history"][row])
        if time >= right[0]:
            snapshot = right
            if time >= self.time:
                state = np.stack([self.data[k][row] for k in _MOTION])
                age = self.time - self.data["last"][row]
                extra = 2 * np.minimum(4, self.data["innovation_mean"][row] ** 2) * np.exp(-2 * age / _INNOVATION_TIME)
                snapshot = (self.time, self.pose, state, extra)
            mean, cov = self._trajectory(snapshot, time, self.pose)
            feat, spread, appearance_time = right[4:]
            if spread is not None:
                spread = spread * (1 + time - appearance_time)
        else:
            if left is None or time < left[0]:
                if track_id not in self.gaps:
                    raise ValueError("Time is outside the retained track intervals.")
                left, right = map(self._snapshot, self.gaps[track_id])
            if not left[0] <= time <= right[0]:
                raise ValueError("Time is outside the retained track intervals.")
            mean, cov = self._trajectory(left, time, right[1])
            expected, prior = self._trajectory(left, right[0], right[1])
            end, observed = self._trajectory(right, right[0], right[1])
            decay, step, _, _ = _transition(right[0] - time)
            transition = np.array([[1.0, step], [0.0, decay]])
            cross = cov @ transition.T
            gain = np.linalg.solve(prior, cross.transpose(0, 2, 1)).transpose(0, 2, 1)
            mean += (gain @ (end - expected)[..., None])[..., 0]
            cov += gain @ (observed - prior) @ gain.transpose(0, 2, 1)
            feat, left_app, appearance_time = left[4:]
            end_feat, end_app, end_appearance_time = right[4:]
            elapsed = time - appearance_time
            spread = None if left_app is None else left_app * (1 + elapsed)
            if feat is not None and end_appearance_time > appearance_time:
                duration = end_appearance_time - appearance_time
                prior_app = left_app * (1 + duration)
                weight = (1 + elapsed) / (1 + duration)
                feat = feat + weight * (end_feat - feat)
                spread = np.maximum(0, spread + weight**2 * (end_app - prior_app))
        box = mean[:, 0].copy()
        box[2:] = np.exp(np.clip(box[2:], 0, 10))
        variance = np.maximum(0, cov[:, 0, 0])
        variance[2:] *= box[2:] ** 2
        return box, variance, None if feat is None else feat.copy(), spread
