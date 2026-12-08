# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Ultralytics Tracker 1, an online detector-native motion and appearance filter."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np

from ultralytics.engine.results import OBB, Boxes
from ultralytics.utils.metrics import bbox_ioa
from ultralytics.utils.ops import linear_sum_assignment


class _Camera:
    """Track a small set of background corners in a reduced image and estimate camera similarity motion."""

    def __init__(self):
        self.previous = self.points = None
        self.frames = 0

    def apply(self, image):
        scale = min(1.0, 224 / image.shape[1])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        gray = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)
        warp = np.eye(2, 3, dtype=np.float32)
        if (
            self.previous is not None
            and gray.shape == self.previous.shape
            and self.points is not None
            and len(self.points) >= 6
        ):
            points, status, error = cv2.calcOpticalFlowPyrLK(
                self.previous, gray, self.points, None, winSize=(11, 11), maxLevel=2, criteria=(3, 12, 0.04)
            )
            valid = status.ravel().astype(bool) & (error.ravel() < 28)
            old, points = self.points[valid], points[valid]
            if len(old) >= 6:
                transform, inliers = cv2.estimateAffinePartial2D(
                    old, points, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=100
                )
                if transform is not None and inliers.sum() >= max(5, 0.45 * len(old)):
                    warp[:] = transform
                    points = points[inliers.ravel().astype(bool)]
            self.points = points
        if self.points is None or len(self.points) < 24 or self.frames % 5 == 0:
            self.points = cv2.goodFeaturesToTrack(gray, 64, 0.015, 5)
        self.previous = gray
        self.frames += 1
        warp[:, 2] /= scale
        return warp


_VELOCITY_TIME = 2.0
_INNOVATION_TIME = 0.22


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
    half = 0.5 * np.exp(np.clip(state[..., 2:], 0, 10))
    return np.concatenate((state[..., :2] - half, state[..., :2] + half), axis=-1)


class UltralyticsTracker1:
    """Associate YOLO observations with a damped motion filter and growing within-identity P3 covariance."""

    recovery_floor = 0.065

    def __init__(self, args: SimpleNamespace):
        """Initialize tracker configuration and an empty stream."""
        self.args = SimpleNamespace(
            with_reid=getattr(args, "with_reid", True),
            track_low_thresh=getattr(args, "track_low_thresh", 0.1),
            new_track_thresh=getattr(args, "new_track_thresh", 0.55),
            max_age=getattr(args, "max_age", 10.0),
        )
        self.reset()

    def reset(self):
        """Clear sequence-local identities, scene statistics and camera coordinates."""
        self.data = {}
        self.camera = _Camera()
        self.pose = np.eye(3)
        self.tracks = {}
        self.gaps = {}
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
        linear = warp[:, :2]
        zoom = np.log(max(0.1, np.linalg.norm(linear[0])))
        for field in ("state", "anchor"):
            d[field][:, :2] = d[field][:, :2] @ linear.T + warp[:, 2]
            d[field][:, 2:] += zoom
        for field in ("variance", "velocity_variance", "cross"):
            d[field][:, :2] = d[field][:, :2] @ (linear**2).T
        d["velocity"][:, :2] = d["velocity"][:, :2] @ linear.T
        decay, step, integral, integrated = _transition(dt)
        d["state"] += step * d["velocity"]
        d["velocity"] *= decay
        extent = np.exp(np.clip(d["state"][:, 2:], 0, 10))
        noise = np.column_stack((0.7 * extent, np.full_like(extent, 0.315))) ** 2
        memory, last = self.data["innovation_mean"], self.data["last"]
        if len(memory) != len(noise):
            keep = self._keep(self.time + dt)
            memory, last = memory[keep], last[keep]
        start = self.time if motion is not None else self.time - dt
        age = np.maximum(0, start - last)
        excess = noise[:, :2] * (2 * np.minimum(4, memory**2) * np.exp(-2 * age[:, None] / _INNOVATION_TIME))
        qxx, qxv, qvv = _innovation_transition(dt)
        cross, variance = d["cross"], d["velocity_variance"]
        d["variance"] += 2 * step * cross + step**2 * variance + noise * integrated
        d["cross"] = decay * (cross + step * variance) + 0.5 * noise * step**2
        d["velocity_variance"] = decay**2 * variance + noise * integral
        d["variance"][:, :2] += qxx * excess
        d["cross"][:, :2] += qxv * excess
        d["velocity_variance"][:, :2] += qvv * excess
        return extent

    @staticmethod
    def _visibility(boxes, size, label, conf, shape):
        """Estimate visible detection edges from image boundaries and overlapping foreground boxes."""
        low, high = boxes[:, :2], boxes[:, 2:]
        border = np.maximum(2.0, 0.025 * size)
        trust_low = np.clip(low / border, 0, 1)
        trust_high = np.clip((np.asarray(shape[::-1]) - high) / border, 0, 1)
        if len(boxes) > 1:
            # Use detection bottoms as a weak foreground cue for overlapping same-class objects.
            dx = np.maximum(0, np.minimum(high[:, None, 0], high[:, 0]) - np.maximum(low[:, None, 0], low[:, 0]))
            dy = np.maximum(0, np.minimum(high[:, None, 1], high[:, 1]) - np.maximum(low[:, None, 1], low[:, 1]))
            i, j = np.nonzero(
                (dx * dy >= 0.15 * size.prod(1)[:, None])
                & (high[None, :, 1] > high[:, None, 1] + 0.05 * size[:, None, 1])
                & (conf[None] > 0.45)
                & (label[:, None] == label)
            )
            if len(i):
                cover = np.minimum(np.column_stack((dx[i, j], dy[i, j])) / size[i], 1)[:, ::-1]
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
        use = (iou > 0.05) & (label == d["label"][:, None])
        i, j = np.where(use & ((visibility[0] < 0.95) | (visibility[1] < 0.95)).any(1))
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
        gate = ((distance < 25) | (iou > 0.1)) & (label == d["label"][:, None])
        overlap = np.maximum(0, np.minimum(pred[:, None, 3], boxes[:, 3]) - np.maximum(pred[:, None, 1], boxes[:, 1]))
        score = iou * (0.5 + 0.5 * overlap / np.maximum(extent[:, None, 1] + size[:, 1] - overlap, 1))
        recent = np.flatnonzero(missed & (age < 0.55))
        if len(recent):
            weight = 0.45 * (1 - np.exp(-age[recent, None] / 0.15))
            score[recent] = (1 - weight) * score[recent] + weight * bbox_ioa(
                _corners(d["anchor"][recent]), boxes, iou=True
            )
        # The Gaussian center forecast can link plausible motion even when consecutive boxes barely overlap.
        relative_area = np.sqrt(var_x * var_y) / np.maximum(1, extent.prod(1)[:, None])
        spatial = np.exp(-0.5 * np.minimum(25, distance)) / (1 + relative_area)
        lost = np.flatnonzero(missed & (age >= 0.55))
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
            gate[lost] |= (stopped_distance < 9) & (label == d["label"][lost, None])
        score = np.maximum(score, 0.62 * spatial)
        score *= np.exp(-0.2 * np.abs(conf[None] - d["confidence"][:, None]) / (1 + age[:, None]))
        return iou, score, gate

    def _associate(self, boxes, state, size, conf, label, features, extent, visibility, quadrants, shape):
        d = self.data
        pred = _corners(d["state"])
        age = self.time - d["last"]
        missed = d["missed"] > 0
        iou, score, gate = self._association_geometry(
            boxes, state, size, conf, label, extent, visibility, pred, age, missed
        )
        discount = np.exp(-age * 0.15)
        penalty = 0.25 * np.maximum(0, 0.6 - conf)
        if features is not None and self.background is not None:
            i, j = np.where(gate & d["has_feature"][:, None] & ((gate.sum(0) > 1) | (d["missed"][:, None] > 0)))
            scale = np.maximum(0.3, 1 - iou[i, j])
            # The maximum possible appearance score cannot help pairs below the match threshold.
            plausible = (score[i, j] + 0.28 * scale) * discount[i] - penalty[j] > 0.249999
            i, j, scale = i[plausible], j[plausible], scale[plausible]
            if len(i):
                appearance_age = self.time - d["appearance_time"][:, None]
                variance = np.maximum(d["appearance_var"], 0.06 / features.shape[1]) * (1 + appearance_age)
                scene = np.maximum(self.between, 0.08 / features.shape[1])
                variance = np.maximum(variance, 0.08 * scene)
                normalization = 0.5 * np.log(scene / variance)
                other = np.log1p((features - self.background) ** 2 / (3 * scene))
                same = np.log1p((features[j] - d["appearance"][i]) ** 2 / (3 * variance[i]))
                channel_evidence = normalization[i] + 2 * (other[j] - same)
                if quadrants is not None:
                    evidence_by_quadrant = channel_evidence.reshape(len(i), 4, features.shape[1] // 4).mean(2)
                    reliability = 1 - 0.9 * (1 - quadrants[j])
                    evidence = (evidence_by_quadrant * reliability).sum(1) / reliability.sum(1)
                else:
                    evidence = channel_evidence.mean(1)
                score[i, j] += 0.4 * (np.clip(0.5 + evidence, 0, 1) - 0.3) * scale
        self._finalize_scores(score, gate, age, missed, extent, discount, penalty, shape)
        match = np.full(len(boxes), -1, np.int32)
        mature = d["hits"] >= 3
        weak = conf < self.args.track_low_thresh
        for group in (mature & (d["missed"] == 0), mature & (d["missed"] > 0), ~mature):
            tracks = np.flatnonzero(group)
            dets = np.flatnonzero((match < 0) & ~weak)
            if len(tracks) and len(dets):
                local = score[np.ix_(tracks, dets)]
                a, b = linear_sum_assignment(-np.maximum(local - 0.25, 0))
                use = local[a, b] > 0.25
                match[dets[b[use]]] = tracks[a[use]]
        if weak.any():
            # Faint detections can update recently observed mature tracks after ordinary assignment.
            claimed = np.zeros(len(mature), bool)
            claimed[match[match >= 0]] = True
            recent = self.time - d["trusted"] <= 0.25
            tracks = np.flatnonzero(mature & ~claimed & recent & (d["peak"] >= 0.75))
            if len(tracks):
                dets = np.flatnonzero(weak)
                pairs = np.ix_(tracks, dets)
                recovery = np.where((iou[pairs] >= 0.30) & (score[pairs] > 0.25), score[pairs], 0)
                a, b = linear_sum_assignment(-recovery)
                use = recovery[a, b] > 0
                match[dets[b[use]]] = tracks[a[use]]
        observed = np.flatnonzero(match >= 0)
        if features is not None and len(observed):
            incumbent = match[observed]
            dormant = mature & missed & (age >= 0.15) & (age <= 1.3) & d["has_feature"]
            dormant[incumbent] = False
            challengers = np.flatnonzero(dormant)
            if len(challengers):
                pairs = np.ix_(challengers, observed)
                eligible = mature[incumbent] & ~missed[incumbent] & ~weak[observed] & d["has_feature"][incumbent]
                advantage = score[pairs] - score[incumbent, observed] - 0.02 - 0.02 * age[challengers, None]
                overlap = iou[pairs]
                viable = eligible & (overlap >= 0.30) & (overlap - iou[incumbent, observed] >= 0.04)
                row, col = np.where(viable & (advantage > 0))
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
                        left, right = linear_sum_assignment(-gain)
                        better = gain[left, right] > 0
                        match[observed[right[better]]] = challengers[left[better]]
        self._defer_ambiguous(match, observed, mature, age, extent, state, iou, score)
        return match

    def _finalize_scores(self, score, gate, age, missed, extent, discount, penalty, shape):
        """Discount age and penalize matches to tracks that were moving out of view."""
        d = self.data
        exits = np.flatnonzero(missed & (age > 0.12))
        if len(exits):
            image = np.array(shape[::-1], dtype=score.dtype)
            anchor = _corners(d["anchor"][exits])
            direction = d["state"][exits, :2] - d["anchor"][exits, :2]
            margin = np.column_stack((anchor[:, :2], image - anchor[:, 2:]))
            scale = np.tile(np.maximum(1, extent[exits]), (1, 2))
            outward = np.clip(np.column_stack((-direction, direction)) / (0.50 * scale), 0, 1)
            near_edge = np.clip(1 - margin / (0.30 * scale), 0, 1)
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
            rivals = np.flatnonzero(eligible)
            if len(rivals):
                pairs = np.ix_(rivals, observed)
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

    def _observation_error(self, k, obs, boxes, visibility):
        """Correct edges that truncate a predicted box and return the resulting innovation."""
        d = self.data
        # Treat a detector edge hidden by the image boundary or another object as a censored measurement.
        # Only correct innovations consistent with the hidden edge truncating the measured box.
        predicted = _corners(d["state"][k])
        low, high = boxes[obs, :2], boxes[obs, 2:]
        trust_low, trust_high = visibility[0][obs], visibility[1][obs]
        correction_low = np.minimum(0, predicted[:, :2] - low) * (1 - trust_low)
        correction_high = np.maximum(0, predicted[:, 2:] - high) * (1 - trust_high)
        low += 0.8 * correction_low
        high += 0.8 * correction_high
        revised = np.column_stack(((low + high) / 2, np.log(np.maximum(high - low, 1))))
        delta = revised - d["state"][k]
        return delta, low, high, trust_low, trust_high, correction_low, correction_high

    def _update_matches(
        self, obs, k, reliable, boxes, state, size, conf, features, visibility, quadrants, evidence, dt
    ):
        """Apply the accepted observations to their motion and appearance posteriors."""
        d = self.data
        noise = 1.6 * np.column_stack((size[obs] * 0.06, np.full_like(size[obs], 0.10))) ** 2
        noise[~reliable] *= 4

        delta, low, high, trust_low, trust_high, correction_low, correction_high = self._observation_error(
            k, obs, boxes, visibility
        )
        prior_var, prior_cross = d["variance"][k], d["cross"][k]
        total = prior_var + noise
        # Large center and size errors in a weak observation are evidence of detector noise.
        position_error = delta[:, :2] / np.sqrt(total[:, :2])
        center_error = (position_error**2).sum(1)
        size_error = (delta[:, 2:] ** 2 / total[:, 2:]).sum(1)
        agreement = np.maximum(0, (d["innovation_mean"][k] * position_error).sum(1))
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
            determinant = np.tile(determinant, (1, 2))
            delta[clipped] = residual * total[clipped]
            position[clipped] = prior_var[clipped] * residual
            motion[clipped] = prior_cross[clipped] * residual
            gain[clipped] = prior_var[clipped] * diagonal / determinant
            vel_gain[clipped] = prior_cross[clipped] * diagonal / determinant
        d["velocity"][k] += motion
        d["state"][k] += position
        norm = np.clip(delta[:, :2] / np.sqrt(total[:, :2]), -3, 3)
        reliability = trust_low * trust_high
        alpha_motion = (-np.expm1(-dt / _INNOVATION_TIME)) * reliable * (d["missed"][k] == 1)
        d["innovation_mean"][k] += alpha_motion[:, None] * (norm * reliability - d["innovation_mean"][k])
        d["velocity_variance"][k] -= vel_gain * prior_cross
        d["cross"][k] *= 1 - gain
        d["variance"][k] *= 1 - gain
        if features is not None:
            alpha = np.maximum(0.12, 1 / (1 + d["hits"][k]))[:, None]
            if quadrants is not None:
                reliability = 1 - 0.75 * (1 - quadrants[obs])
                alpha = alpha * np.repeat(reliability, features.shape[1] // 4, axis=1)
            # Downweight appearance updates from low-confidence or poorly localized observations.
            innovation = (delta[:, :2] ** 2 / total[:, :2]).sum(1)
            alpha *= np.clip(0.25 + conf[obs] - 0.12 * innovation, 0.10, 1)[:, None]
            alpha[~reliable] = 0
            first = reliable & ~d["has_feature"][k]
            d["appearance"][k[first]] = features[obs[first]]
            observed = k[reliable]
            d["has_feature"][observed] = True
            d["appearance_time"][observed] = self.time
            diff = features[obs] - d["appearance"][k]
            d["appearance"][k] += alpha * diff
            d["appearance_var"][k] = (1 - alpha) * (d["appearance_var"][k] + alpha * diff**2)
        gap = self.time - d["last"][k]
        d["confidence_integral"][k] = np.exp(-gap / 0.5) * d["confidence_integral"][k] + evidence[obs] * reliable
        d["confidence"][k] += -np.expm1(-dt / 0.25) * (conf[obs] - d["confidence"][k]) * reliable
        d["peak"][k] = np.maximum(d["peak"][k], conf[obs])
        interrupted = (d["pending"][k] > 0) & (d["missed"][k] > 1)
        d["pending"][k] = np.where((gap >= 1.0) | interrupted, 2, np.maximum(0, d["pending"][k] - reliable))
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
    ) -> np.ndarray:
        """Advance the posterior and return confirmed observations in Ultralytics tracker format.

        Args:
            results (Boxes | OBB): Detector boxes for this frame.
            img (np.ndarray | None): The current BGR image for camera compensation.
            feats (torch.Tensor | np.ndarray | None): Native appearance features in detection order.
            dt (float): Elapsed time in seconds.
            camera_warp (np.ndarray | None): Camera transform already estimated for this image.
            motion_prior (tuple | None): Prepared motion state and predicted extents for this image.
        """
        self.time += dt
        rotated = hasattr(results, "xywhr")
        source = results.xywhr if rotated else results.xyxy
        boxes, conf, label = results.xyxy, results.conf, results.cls
        if not isinstance(boxes, np.ndarray):
            boxes, conf, label, source = (v.detach().cpu().numpy() for v in (boxes, conf, label, source))
        floor = min(self.args.track_low_thresh, self.recovery_floor)
        idx = np.flatnonzero((conf >= floor) & (boxes[:, 2:] > boxes[:, :2]).all(1))
        boxes, conf, label = (
            boxes[idx].astype(np.float32, copy=False),
            conf[idx].astype(np.float32, copy=False),
            label[idx].astype(int),
        )
        # Increase the weight of the lower score quantile as evidence from weak detections accumulates.
        seed = max(self.args.track_low_thresh, self.args.new_track_thresh)
        weak_mass = np.maximum(0, 1 - conf / max(seed, 1e-8)).sum(dtype=np.float64)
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
        state = np.column_stack((boxes[:, :2] + size * 0.5, np.log(size)))
        features = None
        if self.args.with_reid and feats is not None and len(idx):
            f = feats.detach().float().cpu().numpy() if hasattr(feats, "detach") else np.asarray(feats, np.float32)
            features = f[idx]
            features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
        d = self.data
        if d:
            keep = self._keep(self.time)
            if not keep.all():
                for identity in d["id"][~keep]:
                    self.tracks.pop(identity, None)
                    self.gaps.pop(identity, None)
                d.update({k: v[keep] for k, v in d.items()})
        count = len(d["id"]) if d else 0
        if features is not None and count and "appearance" not in d:
            d["appearance"] = np.zeros((count, features.shape[1]), np.float32)
            d["appearance_var"] = np.full_like(d["appearance"], 0.3 / features.shape[1])
        warp = camera_warp
        if warp is None:
            warp = self.camera.apply(img) if img is not None else np.eye(2, 3, dtype=np.float32)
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
                visibility = self._visibility(boxes, size, label, conf, results.orig_shape)
                if features is not None and features.shape[1] % 4 == 0:
                    quadrants = self._quadrant_visibility(*visibility)
                match = self._associate(
                    boxes, state, size, conf, label, features, extent, visibility, quadrants, results.orig_shape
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
                self.between = (1 - gain) * self.between + gain * (background_features.var(0) + (1 - gain) * delta**2)
                self.background += gain * delta
        # Integrate confidence in seconds so a burst of adjacent frames carries comparable weight at different rates.
        evidence = -0.5 * np.expm1(-dt / 0.5) * np.clip(calibrated_conf - 0.4, -0.5, 0.5)
        obs = np.flatnonzero(match >= 0)
        if len(obs):
            k = match[obs]
            reliable = trusted[obs]
            self._update_matches(
                obs, k, reliable, boxes, state, size, conf, features, visibility, quadrants, evidence, dt
            )
        birth = np.flatnonzero((match == -1) & trusted & (calibrated_conf >= self.args.new_track_thresh))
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
            elif "appearance" in d:
                new["appearance"] = np.zeros((n, d["appearance"].shape[1]), np.float32)
                new["appearance_var"] = np.full_like(new["appearance"], 0.3 / d["appearance"].shape[1])
            d.update({k: np.concatenate((d[k], v)) if count else v for k, v in new.items()})
            self.next_id += n
            match[birth] = np.arange(count, count + n)
        seen = np.flatnonzero(match >= 0)
        if len(seen):
            self._remember(match[seen], dt)
        k = match[seen]
        if len(k):
            ready = (d["hits"][k] >= 3) | ((d["hits"][k] >= 2) & (d["confidence"][k] > 0.55))
            credible = ((d["peak"][k] >= 0.75) & (d["confidence"][k] + conf[seen] > 1.15)) | (
                (d["confidence"][k] >= 0.4) & (d["confidence_integral"][k] >= 0.065)
            )
            if scale > 1.0:
                # Require repeated evidence before publishing an identity from lower-confidence detections.
                sustained = (d["hits"][k] >= 6) & (d["confidence_integral"][k] >= 0.040)
                credible |= sustained & (scale * d["confidence"][k] >= 0.45) & (calibrated_conf[seen] >= 0.35)
            # Use the configured score as a prior and increase each track's influence as it accumulates hits.
            confidence, hits = d["confidence"][k], d["hits"][k]
            weights = -np.expm1(-(hits - 1) / 4.0)
            support = 1 + weights.sum()
            center = (seed + weights @ confidence) / support
            variance = (seed**2 + weights @ confidence**2) / support - center**2
            learned = max(self.args.track_low_thresh, 0.60 * (center - 0.5 * np.sqrt(max(0, variance))))
            floor = 1 - (1 - learned) * adaptation * (1 - 1 / support)
            maturity = 1 - 2 / (1.0 + hits) ** 2
            credible |= maturity * confidence >= floor
            seen = seen[ready & credible & (d["pending"][k] == 0) & trusted[seen] & (conf[seen] >= 0.12)]
            k = match[seen]
        if not len(seen):
            return np.empty((0, source.shape[1] + 4), np.float32)
        weight = np.clip(1 - conf[seen, None], 0.15, 0.85)
        output = source[idx[seen]] if rotated else (1 - weight) * boxes[seen] + weight * _corners(d["state"][k])
        return np.column_stack((output, d["id"][k], conf[seen], label[seen], idx[seen])).astype(np.float32)

    def _remember(self, indices, dt):
        """Keep two observed endpoints and the most recent gap per surviving identity."""
        d = self.data
        states = np.stack([d[k][indices] for k in ("state", "velocity", "variance", "cross", "velocity_variance")], 1)
        pose = self.pose.copy()
        appearance = d["appearance"][indices] if "appearance" in d else [None] * len(indices)
        spread = d["appearance_var"][indices] if "appearance_var" in d else [None] * len(indices)
        motion_noise = 2 * np.minimum(4, d["innovation_mean"][indices] ** 2)
        for key, state, extra, feat, variance, known, appearance_time in zip(
            d["id"][indices],
            states,
            motion_noise,
            appearance,
            spread,
            d["has_feature"][indices],
            d["appearance_time"][indices],
        ):
            if not known:
                feat = variance = None
            left = self.tracks[key][1] if key in self.tracks else None
            right = (
                self.time,
                pose,
                state.copy(),
                extra.copy(),
                None if feat is None else feat.copy(),
                None if variance is None else variance.copy(),
                appearance_time,
            )
            self.tracks[key] = (left, right)
            if left is not None and self.time - left[0] > 1.5 * dt:
                self.gaps[key] = (left, right)

    @staticmethod
    def _trajectory(snapshot, time, pose):
        """Propagate the four position/velocity pairs into the requested camera coordinates."""
        last, origin, state, extra = snapshot[:4]
        x, v, p, c, u = state.astype(np.float64)
        if pose is not origin:
            warp = np.linalg.solve(origin.T, pose.T).T[:2]
            A = warp[:, :2]
            x[:2] = A @ x[:2] + warp[:, 2]
            x[2:] += np.log(max(0.1, np.linalg.norm(A[0])))
            v[:2] = A @ v[:2]
            for row in (p, c, u):
                row[:2] = A**2 @ row[:2]
        elapsed = time - last
        decay, step, integral, integrated = _transition(elapsed)
        x += step * v
        v *= decay
        q = np.r_[0.7 * np.exp(np.clip(x[2:], 0, 10)), 0.315, 0.315] ** 2
        cov = np.empty((4, 2, 2))
        cov[:, 0, 0] = p + 2 * step * c + step**2 * u + integrated * q
        cov[:, 0, 1] = cov[:, 1, 0] = decay * (c + step * u) + 0.5 * step**2 * q
        cov[:, 1, 1] = decay**2 * u + integral * q
        qxx, qxv, qvv = _innovation_transition(elapsed)
        cov[:2] += (q[:2] * extra)[:, None, None] * np.array([[qxx, qxv], [qxv, qvv]])
        return np.stack((x, v), 1), cov

    def estimate(self, track_id: int, time: float) -> tuple:
        """Return xywh, marginal box variance, P3 mean and P3 variance at a sequence time in seconds.

        Current and future estimates start from the live motion posterior in the current camera frame.
        A closed gap uses the camera frame of the observation that ended it. Interpolation conditions a
        damped motion trajectory on both filtered endpoints. Process noise includes recent motion residuals and
        approximates scale changes during a gap.
        Appearance uncertainty grows from the last trusted P3 observation, including through motion-only updates.
        """
        left, right = self.tracks[track_id]
        if time >= right[0]:
            snapshot = right
            if time >= self.time:
                row = np.searchsorted(self.data["id"], track_id)
                state = np.stack(
                    [self.data[k][row] for k in ("state", "velocity", "variance", "cross", "velocity_variance")]
                )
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
                left, right = self.gaps[track_id]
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
