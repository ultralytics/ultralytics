# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Ultralytics Tracker 1. One predictive association model for detector-native observations."""

from __future__ import annotations

import math
from collections import deque
from itertools import count
from types import SimpleNamespace

import numpy as np
import torch

from ultralytics.engine.results import OBB, Boxes
from ultralytics.utils.ops import linear_sum_assignment

from .utils.gmc import GMC


def _motion(state: np.ndarray, covariance: np.ndarray, dt: float, size: np.ndarray):
    """Propagate independent position/velocity pairs with continuous white acceleration in seconds."""
    p, c, v = covariance
    acceleration = size**2
    return state + np.stack((dt * state[1], np.zeros(4))), np.stack(
        (
            p + 2 * dt * c + dt**2 * v + acceleration * dt**3 / 3,
            c + dt * v + acceleration * dt**2 / 2,
            v + acceleration * dt,
        )
    )


class _Appearance:
    """A regularized covariance in native P3 coordinates, stored in the observation space of at most 30 vectors."""

    def __init__(self):
        self.history = deque(maxlen=30)
        self.gram = np.empty((0, 0), dtype=np.float32)
        self.fit = None

    def append(self, time: float, feature: np.ndarray):
        # Reuse every dot product of retained observations when the 30-frame window advances.
        old = self.gram[1:, 1:] if len(self.history) == self.history.maxlen else self.gram
        self.history.append((time, feature))
        products = np.einsum("nd,d->n", np.stack([row for _, row in self.history]), feature)
        n = len(products)
        self.gram = np.empty((n, n), dtype=np.float32)
        self.gram[:-1, :-1] = old
        self.gram[:, -1] = self.gram[-1] = products
        self.fit = None

    def posterior(self):
        if self.fit is None:
            times, rows = zip(*self.history)
            x = np.stack(rows)
            n, d = x.shape
            centered = x - x.mean(0)
            average = self.gram.mean(0)
            gram = self.gram - average - average[:, None] + average.mean()
            # Four pseudo-observations stabilize new identities before their own variance is identifiable.
            trace = (max(0, gram.trace()) + 4 * 0.1) / (n + 3)
            ridge = max(0.8 * trace / d, 1e-8)
            values, axes = np.linalg.eigh(gram)
            values = np.maximum(values, 0)
            strength = 0.2 / (n + 3)
            correction = axes * np.sqrt(strength / (ridge + strength * values))
            logdet = d * math.log(ridge) + np.log1p(strength * values / ridge).sum()
            drift = 1.0
            if n >= 5:
                lag = n // 2
                norms = self.gram.diagonal()
                distances = [(norms[k:] + norms[:-k] - 2 * self.gram.diagonal(k)).mean() for k in (1, lag)]
                elapsed = [np.mean(np.subtract(times[k:], times[:-k])) for k in (1, lag)]
                empirical = np.clip((distances[1] - distances[0]) / (trace * (elapsed[1] - elapsed[0])), 0, 10)
                drift = (4 + n * empirical) / (4 + n)
            mean, scale = x[0].copy(), 1.0
            for i in range(1, n):
                prior = scale + drift * (times[i] - times[i - 1])
                scale = prior / (1 + prior)
                mean += scale * (x[i] - mean)
            diagonal = ridge + strength * np.square(centered).sum(0)
            self.fit = mean, scale, drift, ridge, (centered, correction), logdet, diagonal
        return self.fit

    def loss(self, features: np.ndarray, time: float):
        """Return predictive Student-t negative twice-log-density per channel, up to a shared constant."""
        mean, scale, drift, ridge, (centered, correction), logdet, _ = self.posterior()
        dt = time - self.history[-1][0]
        v = 1 + scale + drift * dt
        delta = features - mean
        projected = np.einsum("nd,kd->nk", delta, centered)
        whitened = np.einsum("nk,kl->nl", projected, correction)
        distance = np.maximum(0, np.square(delta).sum(1) - np.square(whitened).sum(1)) / (v * ridge)
        d = len(mean)
        return logdet / d + math.log(v) + (1 + 4 / d) * np.log1p(distance / 4)


class _Identity:
    """Posterior at the last accepted observation and evidence for any provisional return."""

    def __init__(self, tid: int, cls: int, box: np.ndarray, feature: np.ndarray | None, time: float, frame: int):
        self.tid, self.cls = tid, cls
        self.time, self.frame = time, frame
        self.state = np.stack((box, np.zeros(4)))
        scale = np.tile(box[2:], 2)
        self.covariance = np.stack(((0.05 * scale) ** 2, np.zeros(4), scale**2))
        self.appearance = _Appearance()
        if feature is not None:
            self.appearance.append(time, feature)
        self.hits = 1
        self.pending = []
        self.bridge = self.gap_bridge = None

    def transport(self, affine: np.ndarray):
        """Map the last accepted posterior and provisional observations into the current camera frame."""
        linear, offset = affine[:, :2], affine[:, 2]
        zoom = np.sqrt(abs(np.linalg.det(linear)))
        self.state[:, :2] = self.state[:, :2] @ linear.T
        self.state[0, :2] += offset
        self.state[:, 2:] *= zoom
        self.covariance[:, :2] = self.covariance[:, :2] @ np.square(linear).T
        self.covariance[:, 2:] *= zoom**2
        for (box, _, _, _), _ in self.pending:
            box[:2] = linear @ box[:2] + offset
            box[2:] *= zoom

    def motion(self, time: float):
        return _motion(self.state, self.covariance, time - self.time, np.tile(self.state[0, 2:], 2))

    @staticmethod
    def condition(pred: np.ndarray, cov: np.ndarray, box: np.ndarray):
        """Condition a box prediction on one detector observation."""
        total = cov[0] + (0.05 * np.tile(box[2:], 2)) ** 2
        delta = box - pred[0]
        gain = cov[:2] / total
        state = pred + gain * delta
        state[0, 2:] = np.maximum(state[0, 2:], 1)
        covariance = cov - np.stack((gain[0] * cov[0], gain[0] * cov[1], gain[1] * cov[1]))
        return state, covariance, delta, total

    def forecast(self, time: float, frame: int):
        """Condition subsequent return predictions on the provisional sightings without altering the identity."""
        state, cov, last = self.state, self.covariance, self.time
        if self.pending and self.pending[-1][0][3] == frame - 1:
            for (box, _, when, _), _ in self.pending:
                pred, prior = _motion(state, cov, when - last, np.tile(state[0, 2:], 2))
                state, cov, _, _ = self.condition(pred, prior, box)
                last = when
        return (*_motion(state, cov, time - last, np.tile(state[0, 2:], 2)), time - last)

    def observe(self, box: np.ndarray, feature: np.ndarray | None, time: float, frame: int):
        state, covariance, delta, total = self.condition(*self.motion(time), box)
        app = None
        if self.appearance.history:
            mean, scale, drift, _, _, _, diagonal = self.appearance.posterior()
            app = mean, scale + drift * (self.time - self.appearance.history[-1][0]), drift, diagonal
        self.bridge = (self.time, time, self.state.copy(), self.covariance.copy(), delta, total, app, feature)
        if frame > self.frame + 1:
            self.gap_bridge = self.bridge
        self.state, self.covariance = state, covariance
        if feature is not None:
            self.appearance.append(time, feature)
        self.hits += 1
        self.frame, self.time = frame, time

    def estimate(self, time: float):
        """Forecast in the current camera frame or smooth in the frame that ended the retained interval."""
        if time >= self.time:
            state, covariance = self.motion(time)
            mean = variance = None
            if self.appearance.history:
                mean, scale, drift, _, _, _, diagonal = self.appearance.posterior()
                variance = (scale + drift * (time - self.appearance.history[-1][0])) * diagonal
                mean = mean.copy()
            return state[0], covariance[0], mean, variance
        bridge = next((b for b in (self.bridge, self.gap_bridge) if b is not None and b[0] <= time <= b[1]), None)
        if bridge is None:
            raise ValueError("Estimate time is outside the retained observation intervals.")
        left, right, state, cov, delta, total, app, feature = bridge
        pred, prior = _motion(state, cov, time - left, np.tile(state[0, 2:], 2))
        cross = prior[0] + (right - time) * prior[1]
        position = pred[0] + cross / total * delta
        variance = np.maximum(0, prior[0] - cross**2 / total)
        if app is None:
            return position, variance, None, None
        mean, scale, drift, diagonal = app
        partial = scale + drift * (time - left)
        gain = partial / (1 + scale + drift * (right - left)) if feature is not None else 0
        return (
            position,
            variance,
            mean + gain * (feature - mean) if feature is not None else mean.copy(),
            (1 - gain) * partial * diagonal,
        )


class UltralyticsTracker1:
    """Track detections by their joint predictive motion and appearance evidence relative to a new arrival."""

    def __init__(self, args: SimpleNamespace):
        """Initialize the camera estimator and empty per-sequence posterior states."""
        self.args = args
        self.gmc = GMC(method=args.gmc_method)
        self.reset()

    def reset(self):
        """Clear all identities, scene statistics and camera coordinates for a new sequence."""
        self.ids = count(1)
        self.tracks = {}
        self.scene = {}
        self.frame = 0
        self.time = 0.0
        self.gmc.reset_params()

    def estimate(self, track_id: int, time: float):
        """Estimate xywh and appearance at a sequence time in seconds.

        Forecasts use the current camera coordinates. Interpolations use the camera coordinates of the
        observation that closed the interval. The latest interval and the last confirmed gap are retained.

        Returns:
            (tuple): Box mean, marginal box variances, appearance mean and marginal appearance variances. Appearance
                entries are None during motion-only tracking.
        """
        return self.tracks[track_id].estimate(time)

    def _scores(self, live, boxes, conf, cls, features, valid, area):
        """Score every track and observation against a new arrival of the same class."""
        scores = np.full((len(live), len(boxes)), -1e6)
        for label in np.unique(cls):
            ix = np.flatnonzero(cls == label)
            bg = None
            if features is not None and label in self.scene:
                center, variance, _ = self.scene[label]
                d = features.shape[1]
                err = np.square(features[ix] - center).sum(1)
                bg = math.log(variance / d) + (1 + 4 / d) * np.log1p(err * d / (4 * variance))
            for i, t in enumerate(live):
                if t.cls != label:
                    continue
                mean, cov, age = t.forecast(self.time, self.frame)
                size = np.maximum(mean[0, 2:], 1)
                # A detector localizes a visible footprint. Marginalize position noise over its extent.
                observed = boxes[ix]
                extent = np.minimum(size, observed[:, 2:])
                measurement = np.column_stack((extent, size + observed[:, 2:])) ** 2 / 48
                var = cov[0] + measurement
                dist = np.square(observed - mean[0]) / var
                pos = np.log(area / (len(ix) * 2 * np.pi * np.sqrt(var[:, 0] * var[:, 1]))) - 3 * np.log1p(
                    dist[:, :2].sum(1) / 4
                )
                shape = -3 * np.log1p(dist[:, 2:].sum(1) / 4)
                # Compare one shared footprint with two independent arrivals. A missed track gradually loses this cue.
                overlap_wh = np.maximum(
                    0,
                    np.minimum(mean[0, :2] + size / 2, observed[:, :2] + observed[:, 2:] / 2)
                    - np.maximum(mean[0, :2] - size / 2, observed[:, :2] - observed[:, 2:] / 2),
                )
                intersection = overlap_wh.prod(1)
                iou = intersection / np.maximum(1, size.prod() + observed[:, 2:].prod(1) - intersection)
                shared = np.log((iou + 0.01) / (1.01 - iou)) + math.log(9)
                spread = 2 * np.pi * np.sqrt(var[:, 0] * var[:, 1]) / area
                # A broad forecast carries little location evidence once conditioned on being inside the image.
                pos = np.logaddexp(pos, np.log(spread)) - np.log1p(spread)
                odds = np.logaddexp(-age + shared, np.log(-np.expm1(-age)) + pos + shape) - np.log1p(age**2)
                odds += np.log(np.maximum(conf[ix], 1e-6))
                if bg is not None and t.appearance.history:
                    odds += np.where(valid[ix], 2 * (bg - t.appearance.loss(features[ix], self.time)), 0)
                scores[i, ix] = odds
        return scores

    def update(
        self,
        results: Boxes | OBB,
        img: np.ndarray | None = None,
        feats: torch.Tensor | np.ndarray | None = None,
        dt: float = 1 / 30,
    ) -> np.ndarray:
        """Associate one frame and return tracked boxes with public ID, score, class and original detection index.

        Args:
            results (Boxes | OBB): Detections in original image coordinates.
            img (np.ndarray, optional): Image for camera motion estimation.
            feats (torch.Tensor | np.ndarray, optional): One native appearance descriptor per input detection.
            dt (float): Elapsed time in seconds since the previous frame.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive elapsed time in seconds")
        self.frame += 1
        self.time += dt
        self.tracks = {
            k: t
            for k, t in self.tracks.items()
            if self.time - t.time <= self.args.max_age + 1e-8 and (t.hits >= 3 or t.frame == self.frame - 1)
        }
        if isinstance(results.data, torch.Tensor):
            results = results.cpu().numpy()
        if img is not None and self.gmc.method is not None:
            affine = self.gmc.apply(img, results.xyxy)
            if np.linalg.det(affine[:, :2]) > 1e-8:
                for t in self.tracks.values():
                    t.transport(affine)
        xyxy = results.xyxy
        slots = np.flatnonzero((results.conf >= self.args.track_low_thresh) & (xyxy[:, 2:] > xyxy[:, :2]).all(1))
        rotated = hasattr(results, "xywhr")
        source = results.xywhr if rotated else results.xyxy
        rows = []
        if not len(slots):
            return np.empty((0, source.shape[1] + 4), dtype=np.float32)
        conf, cls = results.conf[slots], results.cls[slots].astype(int)
        xyxy = results.xyxy[slots]
        wh = np.maximum(xyxy[:, 2:] - xyxy[:, :2], 1)
        boxes = np.column_stack((xyxy[:, :2] + wh / 2, wh)).astype(np.float64)
        if not self.args.with_reid:
            feats = None
        if isinstance(feats, torch.Tensor):
            feats = feats.float().cpu().numpy()
        features = None if feats is None else np.asarray(feats, dtype=np.float32)[slots]
        valid = None
        if features is not None:
            norms = np.linalg.norm(features, axis=1)
            valid = np.isfinite(norms) & (norms > 0)
            features = np.divide(features, norms[:, None], out=np.zeros_like(features), where=valid[:, None])
        live = list(self.tracks.values())
        scores = self._scores(live, boxes, conf, cls, features, valid, np.prod(results.orig_shape))
        # A zero log-likelihood ratio makes starting a new identity an explicit assignment option for every observation.
        best = np.full(len(slots), -1, dtype=int)
        if live:
            j, i = linear_sum_assignment(-np.column_stack((scores.T, np.zeros((len(slots), len(slots))))))
            use = i < len(live)
            best[j[use]] = np.where(scores[i[use], j[use]] > 0, i[use], -1)
        for j, i in enumerate(best):
            feature = features[j] if valid is not None and valid[j] else None
            if i < 0:
                if conf[j] < self.args.new_track_thresh:
                    continue
                t = _Identity(next(self.ids), cls[j], boxes[j], feature, self.time, self.frame)
                self.tracks[t.tid] = t
            else:
                t = live[i]
                obs = boxes[j], feature, self.time, self.frame
                if self.time - t.time >= 1 and t.hits >= 3:
                    if t.pending:
                        previous, _ = t.pending[-1]
                        # Adjacent sightings must be consistent with one moving footprint before evidence can accumulate.
                        scale = (previous[0][2:] + boxes[j, 2:]) * (0.25 + self.time - previous[2])
                        if (
                            previous[3] != self.frame - 1
                            or np.square((boxes[j, :2] - previous[0][:2]) / scale).sum() > 4
                        ):
                            t.pending.clear()
                    rival = max(0, scores[:i, j].max(initial=0), scores[i + 1 :, j].max(initial=0))
                    t.pending.append((obs, scores[i, j] - rival))
                    if len(t.pending) < 3:
                        continue
                    pending, t.pending = t.pending, []
                    if sum(margin for _, margin in pending) <= 0:
                        if conf[j] < self.args.new_track_thresh:
                            continue
                        t = _Identity(next(self.ids), cls[j], *pending[0][0])
                        self.tracks[t.tid] = t
                        pending = pending[1:]
                    for sample, _ in pending:
                        t.observe(*sample)
                else:
                    t.observe(*obs)
            if t.hits >= 3:
                output = source[slots[j]]
                if not rotated:
                    center, size = t.state[0, :2], t.state[0, 2:]
                    output = np.r_[center - size / 2, center + size / 2]
                rows.append([*output, t.tid, conf[j], cls[j], slots[j]])
        if features is not None:
            for label in np.unique(cls[valid]):
                batch = features[(cls == label) & valid]
                old, var, n = self.scene.get(label, (batch[0], 0.1, 1))
                weight = len(batch) / (min(n, 256) + len(batch))
                mean = batch.mean(0)
                spread = np.square(batch - mean).sum(1).mean()
                var = (1 - weight) * var + weight * spread + weight * (1 - weight) * np.square(mean - old).sum()
                self.scene[label] = old + weight * (mean - old), max(var, 0.02), n + len(batch)
        return np.asarray(rows, dtype=np.float32).reshape(-1, source.shape[1] + 4)
