# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Ultralytics Tracker, an online detector-native motion and appearance filter."""

from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np

from ultralytics.engine.results import OBB, Boxes
from ultralytics.utils.metrics import batch_probiou, bbox_ioa
from ultralytics.utils.ops import letterbox_span, linear_sum_assignment, scale_boxes

from .basetrack import BaseTrack
from .utils.gmc import GMC

_VELOCITY_TIME = 2.0
_INNOVATION_TIME = 0.22
_GRID_Y = np.linspace(0.08, 0.92, 12, dtype=np.float32)[None, :]
_GRID_X = np.linspace(0.18, 0.82, 6, dtype=np.float32)[None, :]
_H_LUT = ((np.arange(256, dtype=np.uint16) * 8) // 180).astype(np.intp)
_MOTION = ("state", "velocity", "variance", "cross", "velocity_variance")
# Columns of a stored history endpoint: time, camera pose, P3 time, P3 availability, the four-wide _MOTION fields,
# the two motion residuals, then the P3 mean and variance. _remember writes them in this order.
_POSE, _P3_TIME, _P3_KNOWN, _MOTION_COLUMNS, _RESIDUAL, _P3 = slice(1, 10), 10, 11, slice(12, 32), slice(32, 34), 34


@lru_cache(maxsize=32)
def _transition(dt):
    """Integrate exponentially damped velocity and white acceleration over dt seconds."""
    tau = _VELOCITY_TIME
    decay = math.exp(-dt / tau)
    step = -tau * math.expm1(-dt / tau)
    integral = -0.5 * tau * math.expm1(-2 * dt / tau)
    return decay, step, integral, tau**2 * (dt - 2 * step + integral)


@lru_cache(maxsize=32)
def _innovation_transition(dt):
    """Integrate decaying acceleration noise against the damped velocity transition."""
    decay = _transition(dt)[0]
    rate = 2 / _INNOVATION_TIME
    damping = 1 / _VELOCITY_TIME
    zero = -math.expm1(-rate * dt) / rate
    first = -decay * math.expm1(-(rate - damping) * dt) / (rate - damping)
    second = -(decay**2) * math.expm1(-(rate - 2 * damping) * dt) / (rate - 2 * damping)
    return max(0.0, zero - 2 * first + second) / damping**2, max(0.0, first - second) / damping, second


def _l2_normalize(x):
    """Normalize rows to unit L2 length in place while preserving dtype."""
    x /= np.maximum(np.sqrt(np.einsum("ij,ij->i", x, x)[:, None]), np.float32(1e-8))
    return x


def _color_features(img, boxes, weights=None):
    """Extract L2-normalized 3-strip saturation-weighted Hellinger HSV histograms (72-D) for axis-aligned boxes."""
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim not in {2, 3} or not img.size:
        return None
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] < 3:
        return None
    n, (h, w) = len(boxes), img.shape[:2]
    if max(h, w) >= 32767:  # cv2.remap int16 coordinate limit
        return None
    x0, y0 = boxes[:, 0:1], boxes[:, 1:2]
    fx = np.minimum(np.maximum(x0 + (boxes[:, 2:3] - x0) * _GRID_X, 0), w - 1)
    fy = np.minimum(np.maximum(y0 + (boxes[:, 3:4] - y0) * _GRID_Y, 0), h - 1)
    mxy = np.empty((n, 12, 6, 2), dtype=np.int16)
    mxy[..., 0], mxy[..., 1] = fx[:, None, :], fy[:, :, None]
    # Wide row layout ensures OpenCV BGR2HSV executes full SIMD loops instead of 6-pixel scalar tails.
    patches = cv2.remap(img, mxy.reshape((1, n * 72, 2) if n <= 455 else (n, 72, 2)), None, cv2.INTER_NEAREST)
    patches = cv2.cvtColor(patches, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else patches[..., :3]
    n3 = n * 3
    hc, sc, vc = (c.reshape(n3, 24) for c in cv2.split(cv2.cvtColor(patches, cv2.COLOR_BGR2HSV)))
    b8 = (np.arange(n3, dtype=np.intp) * 8)[:, None]
    sv = np.concatenate((2 * b8 + (sc >> 5), 2 * b8 + 8 + (vc >> 5)), axis=1)
    hist = np.empty((n3, 24), dtype=np.float32)
    if weights is not None:
        mw = np.fmin(np.fmax(weights.reshape(n3, 24), np.float32(0.05)), np.float32(1.0))
        hw, svw = (mw * sc).ravel(), np.concatenate((mw, mw), axis=1).ravel()
    else:
        hw, svw = sc.ravel(), None
    hist[:, :8] = np.bincount((b8 + _H_LUT[hc]).ravel(), weights=hw, minlength=n3 * 8).reshape(n3, 8) / 255.0
    hist[:, 8:] = np.bincount(sv.ravel(), weights=svw, minlength=n3 * 16).reshape(n3, 16)
    hist = hist.reshape(n, 72)
    return _l2_normalize(np.sqrt(hist, out=hist))


def _corners(state):
    """Convert center and log extent into opposite corners."""
    half = 0.5 * np.exp(np.minimum(np.maximum(state[..., 2:], 0.0), 10.0))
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
    extent = np.exp(np.minimum(np.maximum(state[..., 2:], 0.0), 10.0))
    # Widen the center forecast as speed or time between observations increases.
    span2 = extent * extent
    scale = min(1.0, dt / 0.1)
    energy = velocity[..., :2] * velocity[..., :2] + (0.5 * scale) ** 2 * span2
    process = 0.63**2 * scale * span2 + 0.5**2 * energy
    noise = np.concatenate((process, np.full_like(extent, 0.315**2)), axis=-1)
    excess = span2 * residual_noise
    qxx, qxv, qvv = _innovation_transition(dt)
    variance += 2 * step * cross + step**2 * velocity_variance + noise * integrated
    cross = decay * (cross + step * velocity_variance) + 0.5 * noise * step**2
    velocity_variance = decay**2 * velocity_variance + noise * integral
    variance[..., :2] += qxx * excess
    cross[..., :2] += qxv * excess
    velocity_variance[..., :2] += qvv * excess
    return extent, cross, velocity_variance


class UltralyticsTracker:
    """Associate YOLO observations with a damped motion filter, native P3 features, and HSV color appearance.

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
        self.background = self.between = self.color_bg = self.color_var = None
        self.time = 0.0

    def _keep(self, time):
        d = self.data
        age = time - d["last"]
        established = np.isfinite(d["reported"])
        pending = (d["hits"] >= 3) & (d["missed"] <= 1)
        return (age <= self.args.max_age) & ((d["missed"] == 0) | established | pending)

    def _prepare_motion(self, warp, dt):
        """Predict on copies so an interrupted inference leaves the accepted state intact."""
        if not self.data:
            return None
        keep = self._keep(self.time + dt)
        fields = ("state", "anchor", "variance", "velocity_variance", "cross", "velocity")
        if "obb" in self.data:
            fields += ("obb",)
        state = {k: self.data[k][keep] for k in fields}
        return state, self._predict(warp, dt, state)

    def _predict(self, warp, dt, motion=None):
        d = self.data if motion is None else motion
        state = (d["state"], d["velocity"], d["variance"], d["cross"], d["velocity_variance"])
        linear, zoom = _warp_motion(*state, warp)
        if "obb" in d:
            d["obb"][:, :2] *= np.exp(zoom)
            d["obb"][:, 2] += np.arctan2(linear[1, 0], linear[0, 0])
        d["anchor"][:, :2] = d["anchor"][:, :2] @ linear.T + warp[:, 2]
        d["anchor"][:, 2:] += zoom
        memory, last = self.data["innovation_mean"], self.data["last"]
        if len(memory) != len(d["state"]):
            keep = self._keep(self.time + dt)
            memory, last = memory[keep], last[keep]
        start = self.time if motion is not None else self.time - dt
        age = np.maximum(0.0, start - last).astype(np.float32)
        residual_noise = 2 * np.minimum(4, memory * memory) * np.exp(-2 * age[:, None] / _INNOVATION_TIME)
        extent, d["cross"], d["velocity_variance"] = _advance_motion(*state, residual_noise, dt)
        return extent

    @staticmethod
    def _visibility(boxes, size, label, conf, shape, rotated=False):
        """Estimate visible detection edges from image boundaries and overlapping foreground boxes."""
        low, high = boxes[:, :2], boxes[:, 2:]
        border = np.maximum(2.0, 0.025 * size)
        trust_low = np.minimum(np.maximum(low / border, 0.0), 1.0)
        trust_high = np.minimum(np.maximum((np.asarray(shape[::-1], np.float32) - high) / border, 0.0), 1.0)
        foreground = (conf > 0.45).nonzero()[0]
        if not rotated and len(boxes) > 1 and len(foreground):
            dx = np.maximum(
                0, np.minimum(high[:, None, 0], high[foreground, 0]) - np.maximum(low[:, None, 0], low[foreground, 0])
            )
            dy = np.maximum(
                0, np.minimum(high[:, None, 1], high[foreground, 1]) - np.maximum(low[:, None, 1], low[foreground, 1])
            )
            i, col = np.nonzero(
                (dx * dy >= 0.15 * (size[:, 0] * size[:, 1])[:, None])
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

    @staticmethod
    def _scene_stats(mean, var, features, dt):
        """Update exponentially weighted scene feature mean and per-channel variance."""
        inv_n = 1.0 / len(features)
        current = np.add.reduce(features, 0) * inv_n
        if mean is None:
            return current, np.full_like(current, 0.5 / len(current))
        gain = -math.expm1(-dt)
        delta, diff = current - mean, features - current
        spread = np.einsum("ij,ij->j", diff, diff) * inv_n
        return mean + gain * delta, (1 - gain) * var + gain * (spread + (1 - gain) * delta * delta)

    def _associate(
        self, geometry, conf, label, features, extent, visibility, quadrants, pred, dt, obb=None, color=None, kpts=None
    ):
        """Score gated track-detection pairs on sparse 1D arrays and solve two-stage assignment."""
        d = self.data
        boxes, state, size = geometry
        n, m = len(pred), len(boxes)
        match = np.full(m, -1, np.int32)
        st_t, vel_t, var_t = d["state"], d["velocity"], d["variance"]
        age = (self.time - d["last"]).astype(np.float32)
        missed = d["missed"] > 0
        area_t = extent[:, 0] * extent[:, 1]
        # Undo _predict velocity damping so lost moving tracks are not mistaken for resting targets.
        speed = np.sqrt((vel_t[:, 0] ** 2 + vel_t[:, 1] ** 2) / area_t) * np.exp(np.minimum(60.0, age) / _VELOCITY_TIME)
        rest = np.where(d["hits"] >= 3, 1.0 - np.minimum(1.0, speed / 0.3), 0.0)
        iou = (
            batch_probiou(np.column_stack((st_t[:, :2], d["obb"])), obb).numpy()
            if obb is not None
            else bbox_ioa(pred, boxes, iou=True)
        )
        dx, dy = state[:, 0] - st_t[:, 0:1], state[:, 1] - st_t[:, 1:2]
        vx, vy = var_t[:, 0:1] + (0.13 * size[:, 0]) ** 2 + 1.0, var_t[:, 1:2] + (0.13 * size[:, 1]) ** 2 + 1.0
        dist = dx * dx / vx + dy * dy / vy
        same_label = label == d["label"][:, None]
        # Reconstruct only detector edges that could be hidden from view.
        if obb is None and (occl := ((visibility[0] < 0.95) | (visibility[1] < 0.95)).any(1)).any():
            ri, rj = ((iou > 0.05) & same_label & occl).nonzero()
            if len(ri):
                c_lo = boxes[rj, :2] + 0.5 * np.minimum(0.0, pred[ri, :2] - boxes[rj, :2]) * (1 - visibility[0][rj])
                c_hi = boxes[rj, 2:] + 0.5 * np.maximum(0.0, pred[ri, 2:] - boxes[rj, 2:]) * (1 - visibility[1][rj])
                c_sz = c_hi - c_lo
                r_int = np.maximum(0.0, np.minimum(pred[ri, 2:], c_hi) - np.maximum(pred[ri, :2], c_lo))
                ca = r_int[:, 0] * r_int[:, 1]
                res = (c_lo + c_hi) * 0.5 - st_t[ri, :2]
                # Keep the original geometry as a separate observation hypothesis.
                iou[ri, rj] = np.maximum(iou[ri, rj], ca / np.maximum(1.0, area_t[ri] + c_sz[:, 0] * c_sz[:, 1] - ca))
                dist[ri, rj] = np.minimum(dist[ri, rj], res[:, 0] ** 2 / vx[ri, rj] + res[:, 1] ** 2 / vy[ri, rj])
        # Another class must strongly overlap: a flickering label stays on the same box without merging distinct objects.
        # Widen motion gate in sparse or low-fps scenes for abrupt maneuvers and occlusions; keep high-fps crowds tight.
        thresh = 56 - 31 * self.density
        gate = (((dist < thresh) | (iou > 0.1)) & same_label) | (iou > 0.5)
        gi, gj = gate.nonzero()
        if not len(gi):
            return match
        iou_g = iou[gi, gj]
        aligned = iou_g
        if obb is None:
            overlap = np.maximum(0.0, np.minimum(pred[gi, 3], boxes[gj, 3]) - np.maximum(pred[gi, 1], boxes[gj, 1]))
            aligned = aligned * (0.5 + 0.5 * overlap / np.maximum(extent[gi, 1] + size[gj, 1] - overlap, 1.0))
        mi_g, age_g, rest_g, dt_c = missed[gi], age[gi], rest[gi], min(1.0, dt)
        exp_arg = (
            -np.abs(state[gj, 2] - st_t[gi, 2])
            - np.abs(state[gj, 3] - st_t[gi, 3])
            - dist[gi, gj] / (20.0 - 6.0 * self.density)
        )
        if has_mi := bool(mi_g.any()):
            exp_arg -= mi_g * age_g
        if rest_g.any():
            step_sq = (dx[gi, gj] / extent[gi, 0]) ** 2 + (dy[gi, gj] / extent[gi, 1]) ** 2
            exp_arg -= np.where(mi_g, 5.0 * step_sq, 2.2 * np.log1p(step_sq)) * rest_g * (dt_c * dt_c)
        conf_j = conf[gj]
        s = (aligned + (1 - aligned) * ((0.82 - 0.17 * self.density) * np.exp(exp_arg))) * np.exp(
            -0.4 * np.abs(conf_j - d["confidence"][gi]) / (1 + age_g)
            - age_g * (0.15 + 0.2 * self.density - 0.12 * dt_c * rest_g)
        )
        # Prefer the track's own class.
        s *= np.where(same_label[gi, gj], 1.0, 0.5)
        amb_g = (np.bincount(gj, minlength=m)[gj] > 1) | mi_g
        has_p3 = features is not None and self.background is not None
        if has_p3 and len(p3 := (amb_g & d["has_feature"][gi]).nonzero()[0]):
            # Score channel likelihoods when tracks compete or a target returns after a gap.
            pi, pj, fd = gi[p3], gj[p3], features.shape[1]
            cand, scene = features[pj], np.maximum(self.between, np.float32(0.08 / fd))
            var = np.maximum(
                np.maximum(d["appearance_var"][pi], np.float32(0.06 / fd))
                * (1 + (self.time - d["appearance_time"][pi, None]).astype(np.float32)),
                0.08 * scene,
            )
            ce = 2 * np.log((3 * scene + (cand - self.background) ** 2) / (3 * var + (cand - d["appearance"][pi]) ** 2))
            ce += 1.5 * np.log(var / scene)
            if quadrants is not None:
                rel = 0.1 + 0.9 * quadrants[pj]
                evidence = np.einsum("ij,ij->i", ce.reshape(len(pi), 4, fd // 4).mean(2), rel) / rel.sum(1)
            else:
                evidence = ce.mean(1)
            s_p = s[p3]
            dp3 = np.where(
                s_p >= 0.2,
                np.minimum(np.maximum(0.5 + evidence, 0.0), 1.0) - 0.3,
                np.minimum(np.maximum(evidence, 0.0), 0.7) * np.exp(-age[pi] / 2.5),
            )
            s[p3] = s_p + 0.4 * dp3 * np.maximum(0.3, 1 - iou_g[p3])
        if color is not None and self.color_bg is not None:
            cue = (d["color"], color, self.color_bg, self.color_var, d["has_color"], 0.35)
        elif has_p3:
            cue = (d["appearance"], features, self.background, self.between, d["has_feature"], 0.25)
        else:
            cue = None
        has_kpts = kpts is not None and "kpts" in d
        compete = amb_g | (np.bincount(gi, minlength=n)[gi] > 1) if (cue is not None or has_kpts) else None
        if cue is not None:
            # Isolated 1-to-1 non-missed pairs contribute exact 0 and are skipped.
            t_app, d_app, bg, var, has_app, w_cos = cue
            if len(ci_idx := (compete & has_app[gi]).nonzero()[0]):
                ci, cj = gi[ci_idx], gj[ci_idx]
                inv_std = 1.0 / np.sqrt(np.maximum(var, np.float32(0.08 / d_app.shape[1])))
                ti_u, dj_u = np.bincount(ci, minlength=n).nonzero()[0], np.bincount(cj, minlength=m).nonzero()[0]
                tf = _l2_normalize((t_app[ti_u] - bg) * inv_std)
                df = _l2_normalize((d_app[dj_u] - bg) * inv_std)
                rmap, cmap = np.empty(n, np.intp), np.empty(m, np.intp)
                rmap[ti_u], cmap[dj_u] = np.arange(len(ti_u)), np.arange(len(dj_u))
                cos = (tf @ df.T)[rmap[ci], cmap[cj]]
                high, peak = np.full(m, -1.0, np.float32), np.full(n, -1.0, np.float32)
                np.maximum.at(high, cj, cos)
                np.maximum.at(peak, ci, cos)
                s[ci_idx] += w_cos * (cos - np.maximum(high[cj], peak[ci]))
                if has_mi and len(mc := missed[ci].nonzero()[0]):
                    s[ci_idx[mc]] += 0.50 * np.exp(-age[ci[mc]]) * np.maximum(0.0, cos[mc] - 0.30)
        if has_kpts and len(ok := (compete & (age[gi] <= 0.25) & same_label[gi, gj]).nonzero()[0]):
            oi, oj = gi[ok], gj[ok]
            tk, dk = d["kpts"][oi], kpts[oj]
            vw = (tk[..., 2] > 0.5) & (dk[..., 2] > 0.5)
            w = tk[..., 2] * dk[..., 2] * vw
            wsum = w.sum(1)
            if (vp := (vw.sum(1) >= 3) & (wsum > 0.25)).any():
                vi, vj, vk = oi[vp], oj[vp], ok[vp]
                d2 = (tk[vp, :, 0] - dk[vp, :, 0]) ** 2 + (tk[vp, :, 1] - dk[vp, :, 1]) ** 2
                # Uniform OKS sigma=0.07 in COCO/kpt_iou convention: 2 * (2 * 0.07)^2 = 0.0392.
                scale = np.float32(0.0392) * np.maximum(extent[vi, 0] * extent[vi, 1], 16.0)[:, None]
                oks = (w[vp] * np.exp(-d2 / scale)).sum(1) / wsum[vp]
                oh, op = np.zeros(m, np.float32), np.zeros(n, np.float32)
                np.maximum.at(oh, vj, oks)
                np.maximum.at(op, vi, oks)
                s[vk] += 0.35 * np.exp(-age[vi] / 0.35) * (oks - np.maximum(oh[vj], op[vi]))
        s -= (0.25 + 0.1 * self.density) * np.maximum(0.0, 0.6 - conf_j)
        # Prefer motion along the last observed heading, with less weight after a gap or at low speed.
        if len(hd := (amb_g & (s > 0.14)).nonzero()[0]):
            hi, hj = gi[hd], gj[hd]
            ex, ey = extent[hi, 0], extent[hi, 1]
            vx_h, vy_h = vel_t[hi, 0] / ex, vel_t[hi, 1] / ey
            wx, wy = (state[hj, 0] - d["anchor"][hi, 0]) / ex, (state[hj, 1] - d["anchor"][hi, 1]) / ey
            s[hd] += (
                0.22
                * np.exp(-age[hi] / 0.6)
                * (1 - iou_g[hd])
                * (vx_h * wx + vy_h * wy)
                / np.sqrt((vx_h * vx_h + vy_h * vy_h + 0.16) * (wx * wx + wy * wy + 0.0625))
            )
        # Prefer recent, confident matches. Unconfirmed tracks can still compete for unclaimed observations.
        mature = np.isfinite(d["reported"])
        recent = np.exp(d["reported"] - self.time).astype(np.float32)
        priority = np.where(mature, (0.5 + 0.5 * recent) * (1 + d["confidence"]), 0.12)
        rew = (
            np.maximum(0.0, s - (0.20 - 0.07 * recent + 0.04 * self.density * missed)[gi]) * priority[gi] * (1 + conf_j)
        )
        weak = conf < self.args.track_low_thresh
        has_weak = bool(weak.any())
        if has_weak:
            # A faint observation can update motion for an established identity, but cannot start or report a track.
            wg = weak[gj].nonzero()[0]
            rew[wg] *= (mature & (self.time - d["trusted"] <= 0.25) & (d["peak"] >= 0.75))[gi[wg]] & (iou_g[wg] >= 0.30)
        # Match trusted detections first. Only the remaining tracks can use weaker observations for motion.
        used = np.zeros(n, bool) if has_weak else None
        for strong in (True, False) if has_weak else (True,):
            ok = (rew > 0) & ((~weak[gj] if strong else weak[gj] & ~used[gi]) if has_weak else True)
            if not len(p := ok.nonzero()[0]):
                continue
            pi, pj, pr = gi[p], gj[p], rew[p]
            solo = (np.bincount(pi, minlength=n)[pi] == 1) & (np.bincount(pj, minlength=m)[pj] == 1)
            match[pj[solo]] = pi[solo]
            if len(r := (~solo).nonzero()[0]):
                ri, rj = pi[r], pj[r]
                ru, cu = np.bincount(ri, minlength=n).nonzero()[0], np.bincount(rj, minlength=m).nonzero()[0]
                rmap, cmap = np.empty(n, np.intp), np.empty(m, np.intp)
                rmap[ru], cmap[cu] = np.arange(len(ru)), np.arange(len(cu))
                cost = np.zeros((len(ru), len(cu)), np.float32)
                cost[rmap[ri], cmap[rj]] = -pr[r]
                a, b = linear_sum_assignment(cost)
                use = cost[a, b] < 0
                match[cu[b[use]]] = ru[a[use]]
            if has_weak and strong:
                used[match[match >= 0]] = True
        return match

    def _update_matches(
        self, obs, k, reliable, geometry, conf, visibility, dt, pred, features=None, quadrants=None, color=None
    ):
        """Apply the accepted observations to their motion and appearance posteriors."""
        d = self.data
        boxes, state, size = geometry
        obs_conf, obs_state = conf[obs], state[obs]
        dc = 1.0 - obs_conf
        scale_n = (1.6 * (1.0 + 6.0 * dc * dc))[:, None]
        noise = np.empty((len(k), 4), np.float32)
        s06 = size[obs] * 0.06
        noise[:, :2], noise[:, 2:] = s06 * s06 * scale_n, 0.01 * scale_n
        st_k, prior_var, prior_cross = d["state"][k], d["variance"][k], d["cross"][k]
        tl, th = visibility[0][obs], visibility[1][obs]
        # Treat a detector edge hidden by the image boundary or another object as a censored measurement.
        delta, cidx = np.concatenate(((boxes[obs, :2] + boxes[obs, 2:]) * 0.5, obs_state[:, 2:]), 1) - st_k, None
        hidden = ((tl < 1.0) | (th < 1.0)).any(1)
        if len(vm := hidden.nonzero()[0]):
            kv, ov = k[vm], obs[vm]
            lo_v, hi_v = boxes[ov, :2], boxes[ov, 2:]
            sp_v = hi_v - lo_v
            cl_v = np.maximum(np.minimum(0.0, pred[kv, :2] - lo_v) * (1 - tl[vm]), -sp_v)
            ch_v = np.minimum(np.maximum(0.0, pred[kv, 2:] - hi_v) * (1 - th[vm]), sp_v)
            if len(cm := ((cl_v != 0) | (ch_v != 0)).any(1).nonzero()[0]):
                cidx, cl_c, ch_c = vm[cm], cl_v[cm], ch_v[cm]
                lo_c, hi_c = lo_v[cm] + 0.8 * cl_c, hi_v[cm] + 0.8 * ch_c
                delta[cidx, :2] = (lo_c + hi_c) * 0.5 - st_k[cidx, :2]
                delta[cidx, 2:] = np.log(np.maximum(hi_c - lo_c, 1.0)) - st_k[cidx, 2:]
        total = prior_var + noise
        if (first := (d["hits"][k] == 1) & reliable & ~hidden).any():
            # Second-hit MLE velocity update: inflate covariance only when displacement exceeds prior uncertainty.
            gap_ml = (self.time - d["last"][k]).astype(np.float32)
            s_ml = np.maximum(0.0, delta[:, :2] ** 2 - 2.0 * total[:, :2]) * (first & (gap_ml > 0))[:, None]
            r_ml = 1.0 / (_VELOCITY_TIME * np.expm1(np.maximum(1e-4, gap_ml)[:, None] / _VELOCITY_TIME))
            prior_var[:, :2] += s_ml
            total[:, :2] += s_ml
            prior_cross[:, :2] += r_ml * s_ml
            d["velocity_variance"][k, :2] += r_ml * r_ml * s_ml
        # Large center and size errors in a weak observation are evidence of detector noise.
        pe = delta[:, :2] / np.sqrt(total[:, :2])
        center_error = pe[:, 0] ** 2 + pe[:, 1] ** 2
        size_error = delta[:, 2] ** 2 / total[:, 2] + delta[:, 3] ** 2 / total[:, 3]
        memory, missed = d["innovation_mean"][k], d["missed"][k]
        agreement = np.maximum(0.0, memory[:, 0] * pe[:, 0] + memory[:, 1] * pe[:, 1])
        weak = dc * np.minimum(1.0, size_error / 3.0) / (1 + agreement)
        if extra := bool((center_error > 2.0).any()):
            total += noise * np.minimum(4.0, 0.8 * np.maximum(0.0, center_error - 2.0) * weak)[:, None]
        inv_tot = 1.0 / total
        gain, vel_gain = prior_var * inv_tot, prior_cross * inv_tot
        position, motion = gain * delta, vel_gain * delta
        if cidx is not None:
            # Project independent edge noise into each center and log-size measurement pair.
            span_c = np.maximum(hi_c - lo_c, 1.0)
            el, eh = (0.8 * cl_c) ** 2, (0.8 * ch_c) ** 2
            ev, tot_c = el + eh, total[cidx]
            cv, sv, csc = tot_c[:, :2] + 0.25 * ev, tot_c[:, 2:] + ev / span_c**2, 0.5 * (eh - el) / span_c
            inv_det = 1.0 / (cv * sv - csc * csc)
            dx_c, ds_c = delta[cidx, :2], delta[cidx, 2:]
            res = np.column_stack(((sv * dx_c - csc * ds_c) * inv_det, (cv * ds_c - csc * dx_c) * inv_det))
            pv_c, pc_c, diag = prior_var[cidx], prior_cross[cidx], np.column_stack((sv * inv_det, cv * inv_det))
            delta[cidx], position[cidx], motion[cidx] = res * tot_c, pv_c * res, pc_c * res
            gain[cidx], vel_gain[cidx] = pv_c * diag, pc_c * diag
        d["velocity"][k] += motion
        d["state"][k] = st_k + position
        norm = delta[:, :2] / np.sqrt(total[:, :2]) if (extra or cidx is not None) else pe
        alpha_m = ((-math.expm1(-dt / _INNOVATION_TIME)) * (reliable & (missed == 1))).astype(np.float32)[:, None]
        d["innovation_mean"][k] = memory + alpha_m * (np.minimum(np.maximum(norm, -3.0), 3.0) * (tl * th) - memory)
        d["velocity_variance"][k] -= vel_gain * prior_cross
        g1 = 1 - gain
        d["cross"][k], d["variance"][k] = prior_cross * g1, prior_var * g1
        hits_k = d["hits"][k]
        if features is not None or color is not None:
            # Downweight appearance updates from low-confidence or poorly localized observations.
            rm = slice(None) if reliable.all() else reliable.nonzero()[0]
            kr, obsr, nr = k[rm], obs[rm], norm[rm]
            if len(kr):
                quality = np.minimum(
                    np.maximum(0.25 + obs_conf[rm] - 0.12 * (nr[:, 0] ** 2 + nr[:, 1] ** 2), 0.10), 1.0
                )
                quality = quality.astype(np.float32)[:, None]
                hits_rate = (1.0 / (1.0 + hits_k[rm].astype(np.float32)))[:, None]
                if features is not None:
                    fd = features.shape[1]
                    alpha, f_obs = np.maximum(np.float32(0.12), hits_rate) * quality, features[obsr]
                    app, avar = d["appearance"][kr], d["appearance_var"][kr]
                    if len(first := (~d["has_feature"][kr]).nonzero()[0]):
                        app[first] = f_obs[first]
                    d["has_feature"][kr], d["appearance_time"][kr] = True, self.time
                    diff = f_obs - app
                    if quadrants is not None:
                        alpha = np.repeat(alpha * (0.25 + 0.75 * quadrants[obsr]), fd // 4, axis=1)
                    app += alpha * diff
                    d["appearance"][kr] = app
                    d["appearance_var"][kr] = (1 - alpha) * (avar + alpha * diff * diff)
                if color is not None:
                    ca = np.maximum(np.float32(min(0.50, -math.expm1(-dt / 1.50))), hits_rate) * quality
                    cur, c_obs = d["color"][kr], color[obsr]
                    if len(cfirst := (~d["has_color"][kr]).nonzero()[0]):
                        cur[cfirst] = c_obs[cfirst]
                    d["has_color"][kr] = True
                    cur += ca * (c_obs - cur)
                    d["color"][kr] = _l2_normalize(cur)
        confidence = d["confidence"][k]
        d["confidence"][k] = confidence + -math.expm1(-dt / 0.25) * (obs_conf - confidence) * reliable
        d["peak"][k] = np.maximum(d["peak"][k], obs_conf)
        d["anchor"][k], d["hits"][k], d["missed"][k], d["last"][k] = obs_state, hits_k + reliable, 0, self.time

    def _birth_prior(self, scene, selection, shape, seed, dt, elapsed, slow, obs, k):
        """Estimate how much evidence a detection needs from its class, scale and motion relative to the scene."""
        d = self.data
        conf, label, size, weight, votes, mass = scene
        weak_mass = np.maximum(0, 1 - conf / max(seed, 1e-8)).sum(dtype=np.float64)
        area = (size[:, 0] * size[:, 1]) / (shape[0] * shape[1])
        span = np.sqrt(area)
        total = np.maximum(0.001, votes)
        typical = np.bincount(label, weights=weight * span) / total
        ratio = span / np.maximum(0.001, typical[label])
        dispersion = np.bincount(label, weights=weight * (ratio - 1.0) ** 2) / total
        clutter = (weak_mass + 0.3) / (len(conf) + 1.0)
        cluttered = min(1.0, weak_mass / min(50.0, 20.0 + 10.0 * (conf @ weight))) ** 4
        # Compare each detection to its own class, including when classes were filtered for tracking.
        conf, label, size = conf[selection], label[selection], size[selection]
        area, ratio = area[selection], ratio[selection]
        strength = votes[label]
        relative = strength / mass
        population = min(1.0, mass / 5.0) ** 2
        dense = population * math.exp(-((clutter / 0.27) ** 4))
        aspect = np.minimum(1.0, 0.6 * size[:, 1] / size[:, 0])
        support = np.minimum(1.0, (mass - strength) / 3.0)
        risk = (1.0 - slow) * elapsed * aspect**2 * support * min(
            1.0, weak_mass / 4.0
        ) + 0.35 * slow * relative * aspect * (1.0 - cluttered)
        peers = np.minimum(1.0, strength / 3.0)
        view = np.maximum(0.66 * elapsed, peers * support) * np.minimum(1.0, area / 0.0018) ** 2
        scale = np.exp(-((dispersion[label] / 0.16) ** 2))
        shared = peers * relative * np.minimum(1.0, mass - strength)
        # Many weak boxes or similarly sized peers can signal an occluded crowd.
        crowded = cluttered * np.maximum(scale**2, np.minimum(1.0, strength / 35.0))
        pressure = np.maximum(shared * scale * (1.0 - slow), crowded) * aspect**2
        pressure = np.maximum(pressure, elapsed * min(1.0, weak_mass / 35.0) * aspect**2)
        pressure = np.maximum(pressure, 0.3 * peers * relative * (1.0 - scale) * (1.0 - self.density))
        # Reliable motion makes a small object less likely to be part of the background.
        follow = np.zeros_like(conf)
        if len(obs):
            velocity = d["velocity"][k, :2]
            power = velocity[:, 0] ** 2 + velocity[:, 1] ** 2
            noise = d["velocity_variance"][k, 0] + d["velocity_variance"][k, 1] + 0.4 * size[obs, 0] * size[obs, 1]
            follow[obs] = np.minimum(1.0, 2.5 * np.sqrt(power / (power + noise)))
        lag = min(1.0, max(0.0, dt / _INNOVATION_TIME - 1.0) * 2.0)
        view = np.maximum(view * (1.0 - 0.5 * slow), slow * (1.0 - 0.7 * relative * aspect))
        relief = np.maximum(np.maximum(pressure, view), 0.5 * dense)
        small = np.maximum(0.0, 1.0 - ratio**2)
        focus = 0.22 * (1.0 + small - follow) * population * min(1.0, clutter / 0.41) ** 4
        gain = cluttered * max(0.0, 3.5 * clutter - 1.0)
        calibrated_conf = conf * (1.0 + gain)
        # At low frame rates, a large, wide box needs more support when its class is rare in the scene.
        cost = (
            1.8 * slow**2 * (1.0 - peers) * (1.0 - relative) * (1.0 - aspect**4) * np.minimum(1.0, area / 0.012)
            + 0.6 * risk
            + 0.18 * lag * support * aspect**2
            + relative**2 * (1.0 - slow) * (1.0 - pressure) * (focus + cluttered * small)
        )
        pivot = min(0.4, seed - 0.15) + cost - 0.26 * relief + 0.14 * (1.0 - follow) * relative**2 * (1.0 - relief)
        # Limit the evidence a stationary background detection can gain from a crowd.
        margin = np.minimum(
            calibrated_conf - pivot, conf - 0.3 * (1.0 - small) + follow**2 + 0.3 * self.density**4 + 0.3 * elapsed**2
        )
        evidence = -0.5 * math.expm1(-min(0.16, dt) / 0.5) * np.minimum(np.maximum(margin, -0.5), 0.5)
        discount = 0.3 * relief * (1.0 - 0.6 * cluttered)
        threshold = seed - np.minimum(discount, max(0.0, min(seed - 0.2, 0.85 * (1.0 - seed))))
        return calibrated_conf >= threshold.astype(conf.dtype), evidence, dense, cost, pressure, relief

    def _recover(self, pred, boxes, label, candidates, reported, shape, conf_thresh):
        """Recover mutual matches between recently missed tracks and proposals suppressed by a neighbor."""
        d = self.data
        raw, input_shape, iou, limit = candidates
        matched = d["missed"] == 0
        recent = (self.time - d["reported"] < 1.0) & (d["confidence"] >= 0.25)
        waiting = np.flatnonzero(~matched & recent)
        if not len(waiting) or len(boxes) >= limit:
            return
        raw = raw.detach().cpu().numpy()
        if not len(raw := raw[raw[:, 4] > max(0.25, self.args.track_low_thresh, conf_thresh)]):
            return
        pw, w_lbl = pred[waiting], d["label"][waiting]
        py, px, nh, nw = letterbox_span(input_shape, shape)
        gx, gy = nw / shape[1], nh / shape[0]
        hit = (raw[:, 2] > pw[:, 0:1] * gx + px - 1) & (raw[:, 0] < pw[:, 2:3] * gx + px + 1)
        hit &= (raw[:, 3] > pw[:, 1:2] * gy + py - 1) & (raw[:, 1] < pw[:, 3:4] * gy + py + 1)
        if not len(raw := raw[(hit & (w_lbl[:, None] == raw[:, 5])).any(0)]):
            return
        scale_boxes(input_shape, raw[:, :4], shape)
        score = bbox_ioa(pw, raw[:, :4], iou=True) * (w_lbl[:, None] == raw[:, 5])
        best = score.argmax(1)
        quality = score[np.arange(len(waiting)), best]
        if not (possible := quality > iou).any():
            return
        waiting, quality, choice = waiting[possible], quality[possible], raw[best[possible]]
        # Let matched tracks compete too, so another track cannot take their duplicate.
        active = np.flatnonzero((matched | recent)[: len(pred)])
        overlap = bbox_ioa(pred[active], choice[:, :4], iou=True) * (d["label"][active, None] == choice[:, 5])
        other = (bbox_ioa(boxes, choice[:, :4], iou=True) * (label[:, None] == choice[:, 5])).max(0)
        use = (active[overlap.argmax(0)] == waiting) & (quality > other) & (other > iou) & (other < 0.97)
        keep = np.flatnonzero(use)[: limit - reported]
        if len(keep):
            return waiting[keep], choice[keep]

    def update(
        self,
        results: Boxes | OBB,
        img: np.ndarray | None = None,
        feats=None,
        dt: float = 1 / 30,
        camera_warp=None,
        motion_prior=None,
        classes=None,
        candidates=None,
        conf_thresh: float = 0.0,
        mask_weights=None,
        keypoints=None,
    ) -> np.ndarray:
        """Advance the posterior and return confirmed observations in Ultralytics tracker format.

        Args:
            results (Boxes | OBB): Detector boxes for this frame.
            img (np.ndarray | None): The current BGR image for camera compensation and color appearance.
            feats (torch.Tensor | np.ndarray | None): Native appearance features in detection order.
            dt (float): Elapsed time in seconds.
            camera_warp (np.ndarray | None): Camera transform already estimated for this image.
            motion_prior (tuple | None): Prepared motion state and predicted extents for this image.
            classes (list[int] | None): Classes to track. Every class still counts as crowd evidence.
            candidates (tuple | None): Boxes before NMS, input shape, IoU threshold and detection limit.
            conf_thresh (float): Detector confidence cutoff for starting or reporting a track.
            mask_weights (torch.Tensor | np.ndarray | None): Optional per-box (N, 72) foreground weights on the
                color sampling grid for segmentation or pose models.
            keypoints (torch.Tensor | np.ndarray | None): Optional per-box (N, K, 3) keypoint coordinates and
                confidences in image pixels for pose models.
        """
        self.time += dt
        self.removed_stracks_frame = []
        shape = results.orig_shape
        rotated = hasattr(results, "xywhr")
        source = results.xywhr if rotated else results.xyxy
        boxes, conf, label = results.xyxy, results.conf, results.cls
        if not isinstance(boxes, np.ndarray):
            boxes, conf, label, source = (v.detach().cpu().numpy() for v in (boxes, conf, label, source))
        floor = min(self.args.track_low_thresh, self.recovery_floor)
        idx = ((conf >= floor) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).nonzero()[0]
        boxes, conf, label = (
            boxes[idx].astype(np.float32, copy=False),
            conf[idx].astype(np.float32, copy=False),
            label[idx].astype(int),
        )
        seed = max(self.args.track_low_thresh, self.args.new_track_thresh)
        # With looser NMS, a weak duplicate can take the track ID from a fast-moving target.
        if candidates is not None and candidates[2] > 0.5 and len(conf) > 1:
            weak = np.flatnonzero(conf < 0.43)
            if len(weak):
                rivals = (conf > conf[weak, None] + 0.08) & (label == label[weak, None])
                keep = np.ones(len(conf), bool)
                keep[weak] = ~((bbox_ioa(boxes[weak], boxes, iou=True) > 0.5) & rivals).any(1)
                idx, boxes, conf, label = idx[keep], boxes[keep], conf[keep], label[keep]
        # Estimate crowding and appearance from all detections before selecting which classes to track.
        size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
        weight = conf * conf
        votes = np.bincount(label, weights=weight)
        # As frames get farther apart, rely less on dense spatial neighborhoods and more on elapsed time.
        elapsed, slow = min(1.0, 10 * dt) ** 3, min(1.0, 5 * dt) ** 3
        mass = max(0.001, float(votes.sum()))
        self.density = min(1.0, (mass / 24.0) ** 2) * (1.0 - elapsed)
        scene = conf, label, size, weight, votes, mass
        selection = slice(None)
        trusted = conf >= self.args.track_low_thresh
        to_np = lambda x: x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, np.float32)
        features = background_features = color = bg_color = kpts = None
        if self.args.with_reid and len(idx):
            if feats is not None:
                f = to_np(feats)[idx]
                if f.shape[1] > 64 and f.shape[1] % 64 == 0:
                    f = np.einsum("ijk->ij", f.reshape(len(f), 64, -1))
                features = _l2_normalize(f)
                background_features = features if trusted.all() else features[trusted]
            if img is not None and not rotated:
                color = _color_features(img, boxes, weights=None if mask_weights is None else to_np(mask_weights)[idx])
                if color is not None:
                    bg_color = color if trusted.all() else color[trusted]
            if keypoints is not None:
                kp = to_np(keypoints)
                if kp.ndim == 3 and min(kp.shape[1:3]) >= 3 and len(kp) == len(results.xyxy):
                    kpts = kp[idx, :, :3].copy()
                    kpts[~np.isfinite(kpts).all(-1)] = 0.0
        if classes is not None:
            selection = (label[:, None] == np.asarray(classes)).any(1)
            if not selection.all():
                idx, boxes, conf, label = idx[selection], boxes[selection], conf[selection], label[selection]
                size, trusted = size[selection], trusted[selection]
                if features is not None:
                    features = features[selection]
                if color is not None:
                    color = color[selection]
                if kpts is not None:
                    kpts = kpts[selection]
        obb = source[idx].astype(np.float32, copy=False) if rotated else None
        state = np.concatenate((boxes[:, :2] + size * 0.5, np.log(size)), 1)
        geometry = boxes, state, size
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
        if color is not None and count and "color" not in d:
            d["color"] = np.zeros((count, color.shape[1]), np.float32)
            d["has_color"] = np.zeros(count, bool)
        if kpts is not None and count and ("kpts" not in d or d["kpts"].shape[1] != kpts.shape[1]):
            d["kpts"] = np.zeros((count, kpts.shape[1], 3), np.float32)
        warp = camera_warp
        if warp is None:
            warp = self.camera._apply_retained_sparseoptflow(img) if img is not None else np.eye(2, 3, dtype=np.float32)
        self.pose[:2] = warp @ self.pose
        quadrants = None
        prev_center = d["state"][:, :2].copy() if (count and "kpts" in d) else None
        if count:
            if motion_prior is None:
                extent = self._predict(warp, dt)
            else:
                state_prior, extent = motion_prior
                d.update(state_prior)
            if prev_center is not None:
                d["kpts"][..., :2] = (d["kpts"][..., :2] - prev_center[:, None]) @ warp[:, :2].T + d["state"][
                    :, None, :2
                ]
                d["kpts"][..., 2] *= np.float32(math.exp(-dt / 0.35))
            if len(idx):
                center = d["state"][:, :2]
                half = extent * 0.5
                pred = np.concatenate((center - half, center + half), 1)
                visibility = self._visibility(boxes, size, label, conf, shape, rotated=rotated)
                if features is not None and features.shape[1] % 4 == 0 and not rotated:
                    quadrants = self._quadrant_visibility(*visibility)
                match = self._associate(
                    geometry, conf, label, features, extent, visibility, quadrants, pred, dt, obb, color, kpts
                )
            d["missed"] += 1
        if background_features is not None and len(background_features):
            self.background, self.between = self._scene_stats(self.background, self.between, background_features, dt)
        if bg_color is not None and len(bg_color) >= 2:
            self.color_bg, self.color_var = self._scene_stats(self.color_bg, self.color_var, bg_color, dt)
        if not len(idx):
            return np.empty((0, source.shape[1] + 4), np.float32)
        if not count:
            match = np.full(len(idx), -1, np.int32)
        obs = (match >= 0).nonzero()[0]
        k = match[obs]
        start, evidence, dense, cost, pressure, relief = self._birth_prior(
            scene, selection, shape, seed, dt, elapsed, slow, obs, k
        )
        if len(obs):
            reliable = trusted[obs]
            gap = self.time - d["last"][k]
            d["evidence"][k] = np.exp((max(0.0, dt - 0.16) - gap) / 0.5) * d["evidence"][k] + evidence[obs] * reliable
            # Take the class of the most confident detection, or the current one after 2 s detected as another class.
            # Time without any detection does not count toward the 2 s.
            d["trusted"][k] += (gap - dt) * (label[obs] != d["label"][k])
            stale = self.time - d["trusted"][k] > 2
            d["label"][k] = np.where(stale | (conf[obs] > d["peak"][k]), label[obs], d["label"][k])
            d["trusted"][k[reliable & (label[obs] == d["label"][k])]] = self.time
            self._update_matches(obs, k, reliable, geometry, conf, visibility, dt, pred, features, quadrants, color)
            if rotated:
                d["obb"][k] = obb[obs, 2:5]
            if kpts is not None and reliable.any():
                kr, ob = k[reliable], obs[reliable]
                d["kpts"][kr] = np.where((kpts[ob, :, 2] > 0.5)[..., None], kpts[ob], d["kpts"][kr])
        reportable = trusted & (conf > conf_thresh)
        birth = np.flatnonzero((match == -1) & reportable & start)
        if len(birth):
            overlap = batch_probiou(obb[birth], obb).numpy() if rotated else bbox_ioa(boxes[birth], boxes, iou=True)
            rivals = ((match >= 0) | (conf[None] > conf[birth, None])) & (label[birth, None] == label)
            birth = birth[~((overlap > 0.5) & rivals).any(1)]
        if len(birth):
            n, initial = len(birth), state[birth]
            new = {
                "id": np.arange(self.next_id, self.next_id + n),
                "state": initial,
                "velocity": np.zeros_like(initial),
                "innovation_mean": np.zeros((n, 2), np.float32),
                "variance": np.column_stack((size[birth] * 0.15, np.full_like(size[birth], 0.2))) ** 2,
                "velocity_variance": np.column_stack((size[birth], np.full_like(size[birth], 0.5))) ** 2,
                "cross": np.zeros_like(initial),
                "anchor": initial.copy(),
                "hits": np.ones(n, int),
                "missed": np.zeros(n, int),
                "reported": np.full(n, -np.inf),
                "evidence": evidence[birth],
                "last": np.full(n, self.time),
                "trusted": np.full(n, self.time),
                "label": label[birth],
                "has_feature": np.full(n, features is not None),
                "appearance_time": np.full(n, self.time),
                "peak": conf[birth],
                "confidence": conf[birth],
            }
            if rotated:
                new["obb"] = obb[birth, 2:5].copy()
            if features is not None:
                new["appearance"] = features[birth]
                new["appearance_var"] = np.full_like(new["appearance"], 0.3 / features.shape[1])
            elif "appearance" in d:
                new["appearance"] = np.zeros((n, d["appearance"].shape[1]), np.float32)
                new["appearance_var"] = np.full_like(new["appearance"], 0.3 / d["appearance"].shape[1])
            if color is not None:
                new["color"] = color[birth]
                new["has_color"] = np.ones(n, bool)
            elif "color" in d:
                new["color"] = np.zeros((n, d["color"].shape[1]), np.float32)
                new["has_color"] = np.zeros(n, bool)
            if kpts is not None:
                new["kpts"] = kpts[birth]
            elif "kpts" in d:
                new["kpts"] = np.zeros((n, d["kpts"].shape[1], 3), np.float32)
            d.update({k: np.concatenate((d[k], v)) if count else v for k, v in new.items()})
            self.next_id += n
            match[birth] = np.arange(count, count + n)
        seen = (match >= 0).nonzero()[0]
        k = match[seen]
        if len(k):
            self._remember(k, dt)
            # Strong observations can start immediately. Otherwise require repeated, consistent evidence.
            score = conf[seen]
            confidence, hits, integral = d["confidence"][k], d["hits"][k], d["evidence"][k]
            recent = self.time - d["reported"][k] < 0.5
            cost, pressure, relief = cost[seen], pressure[seen], relief[seen]
            fast = confidence >= max(seed, 0.9 - 0.12 * dense - 0.15 * slow)
            steady = hits * min(0.1, dt) >= 0.95
            peak = d["peak"][k]
            drop = (0.5 * (1.0 - elapsed) + (slow * cost) ** 2) * (peak - confidence)
            sustained = steady & (confidence >= seed + drop) & (score >= seed)
            strong = (peak >= 0.75) & (confidence + score > 1.15 + 0.45 * cost)
            discrepancy = (state[seen, :2] - d["state"][k, :2]) / size[seen]
            noise = np.sqrt(discrepancy[:, 0] ** 2 + discrepancy[:, 1] ** 2) * (1.0 - 0.65 * elapsed)
            ready = (
                fast | np.isfinite(d["reported"][k]) | (hits >= 3) | ((hits >= 2) & ((dt <= 0.3) | (confidence > 0.6)))
            )
            minimum = np.minimum(seed, 0.4 + 0.5 * cost - 0.32 * pressure).astype(conf.dtype)
            eligible = (confidence >= minimum - 0.14 * recent + 0.32 * noise) | (steady & (noise < 0.25))
            supported = integral >= 0.055 * (1.0 - 0.8 * relief)
            retained = recent & (score >= 0.21 - 0.1 * pressure) & (confidence >= 0.46 - 0.38 * relief) & (relief > 0.4)
            credible = fast | sustained | (retained & (noise < 0.20)) | (eligible & (strong | supported))
            valid = reportable[seen] & (score >= np.float32(min(0.12, seed)))
            seen = seen[valid & ready & credible]
            k = match[seen]
            d["reported"][k] = self.time
        scores, indices = conf[seen], idx[seen]
        if rotated:
            output = source[indices]
        else:
            measured = boxes[seen]
            # Only search suppressed proposals in busy frames with an established history.
            if count and len(idx) >= 5 and candidates is not None:
                recovered = self._recover(pred, boxes, label, candidates, len(k), shape, conf_thresh)
                if recovered is not None:
                    # An overlapping proposal updates motion only. Its appearance can belong to the occluder.
                    ids, extra = recovered
                    coords, prob, cls = extra[:, :4], extra[:, 4], extra[:, 5]
                    size = np.maximum(1.0, coords[:, 2:] - coords[:, :2])
                    state = np.column_stack(((coords[:, :2] + coords[:, 2:]) * 0.5, np.log(size)))
                    vis = self._visibility(coords, size, cls, prob, shape)
                    obs = np.arange(len(ids))
                    self._update_matches(obs, ids, np.ones(len(ids), bool), (coords, state, size), prob, vis, dt, pred)
                    self._remember(ids, dt)
                    d["reported"][ids] = d["trusted"][ids] = self.time
                    k = np.concatenate((k, ids))
                    measured = np.concatenate((measured, coords))
                    scores = np.concatenate((scores, prob))
                    indices = np.concatenate((indices, np.full(len(ids), -1)))
            if len(k):
                # Blend weaker boxes toward the posterior, limiting each edge correction to one observed span.
                span = measured[:, 2:] - measured[:, :2]
                bound = np.concatenate((span, span), 1)
                error = np.minimum(np.maximum(_corners(d["state"][k]) - measured, -bound), bound)
                slender = np.minimum(1.0, span[:, 1:2] / np.maximum(span[:, 0:1] * 2, 1.0))
                fragile = slender * elapsed * (1.0 - slow)
                weight = (1.0 - scores[:, None]) ** 0.8
                weight = np.minimum(0.9, weight + 0.45 * fragile**2)
                im = d["innovation_mean"][k]
                innovation = (im[:, 0] ** 2 + im[:, 1] ** 2)[:, None]
                output = measured + (weight / (1.0 + 0.5 * innovation)) * error
        if not len(k):
            return np.empty((0, source.shape[1] + 4), np.float32)
        out = np.empty((len(k), output.shape[1] + 4), np.float32)
        out[:, :-4], out[:, -4], out[:, -3], out[:, -2], out[:, -1] = output, d["id"][k], scores, d["label"][k], indices
        return out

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
        history = d["history"] if "history" in d else np.empty((0, 2, width))
        if history.shape[2] < width:
            history = np.concatenate((history, np.full((len(history), 2, width - history.shape[2]), np.nan)), 2)
        if len(history) < len(d["id"]):
            history = np.concatenate((history, np.full((len(d["id"]) - len(history), 2, width), np.nan)))
        d["history"] = history
        history[indices, 0] = history[indices, 1]
        history[indices, 1, 0] = self.time
        history[indices, 1, _POSE] = self.pose.ravel()
        history[indices, 1, _P3_TIME:] = right
        for i in indices[self.time - history[indices, 0, 0] > 1.5 * dt]:
            self.gaps[d["id"][i]] = history[i].copy()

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
