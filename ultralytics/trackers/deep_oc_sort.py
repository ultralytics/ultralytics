# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import numpy as np

from .byte_tracker import STrack
from .oc_sort import OCSORT, OCSortTrack
from .utils import matching
from .utils.gmc import GMC
from .utils.reid import build_encoder, smooth_feature
from .utils.stracks import parse_bboxes


class DeepOCSortTrack(OCSortTrack):
    """Track object for Deep OC-SORT with appearance features and observation-centric state management.

    Extends OCSortTrack with ReID embedding storage and exponential moving average smoothing, plus confidence-adaptive
    embedding update rates.

    Attributes:
        smooth_feat (np.ndarray | None): Smoothed feature vector via EMA.
        curr_feat (np.ndarray | None): Current frame's feature vector.
        alpha_fixed_emb (float): Base EMA factor for embedding updates.
        det_thresh (float): Confidence threshold at or below which a new embedding does not update an existing smoothed
            feature.
    """

    def __init__(
        self,
        xywh: np.ndarray,
        score: float,
        cls: Any,
        delta_t: int = 3,
        feat: np.ndarray | None = None,
        alpha_fixed_emb: float = 0.95,
        det_thresh: float = 0.25,
    ):
        """Initialize a `DeepOCSortTrack` with optional appearance features.

        Args:
            xywh (np.ndarray): Bounding box in `(x, y, w, h, idx)` or `(x, y, w, h, angle, idx)` format.
            score (float): Detection confidence in `[0, 1]`.
            cls (Any): Class label for the detection.
            delta_t (int): Temporal window for OCM velocity direction computation.
            feat (np.ndarray | None): Optional appearance feature vector for this detection.
            alpha_fixed_emb (float): Base EMA factor for embedding updates; higher = slower updates.
            det_thresh (float): Detection-confidence threshold at or below which a new embedding leaves an existing
                smoothed feature unchanged rather than being blended in.
        """
        super().__init__(xywh, score, cls, delta_t)
        self.smooth_feat = None
        self.curr_feat = None
        self.alpha_fixed_emb = alpha_fixed_emb
        self.det_thresh = det_thresh
        if feat is not None:
            self.update_features(feat, score)

    def update_features(self, feat: np.ndarray, score: float | None = None) -> None:
        """Blend a new appearance feature into `smooth_feat` with confidence-adaptive EMA.

        When `score` exceeds `det_thresh`, the EMA factor `alpha = alpha_fixed_emb + (1 - alpha_fixed_emb) * (1 - trust)`
        with `trust = (score - det_thresh) / (1 - det_thresh)`, so a high-confidence detection blends in more strongly.
        At or below `det_thresh`, `alpha = 1.0` so the existing `smooth_feat` is kept and the new (low-trust) feature is
        ignored — same behavior used by the reference Deep OC-SORT implementation.

        Args:
            feat (np.ndarray): New (un-normalized) appearance feature vector.
            score (float | None): Detection confidence used to modulate the EMA factor.
        """
        if score is not None and score > self.det_thresh:
            trust = (score - self.det_thresh) / max(1 - self.det_thresh, 1e-9)
            alpha = self.alpha_fixed_emb + (1 - self.alpha_fixed_emb) * (1 - trust)
        else:
            alpha = 1.0  # keep the existing smooth_feat for low-trust detections
        curr, smooth = smooth_feature(feat, self.smooth_feat, alpha)
        if curr is not None:
            self.curr_feat, self.smooth_feat = curr, smooth

    def update(self, new_track: STrack, frame_id: int) -> None:
        """Update track state with a matched detection and refresh appearance features.

        Args:
            new_track (STrack): Matched detection for this frame, with optional `curr_feat`.
            frame_id (int): Current frame id.
        """
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat, new_track.score)
        super().update(new_track, frame_id)

    def re_activate(self, new_track: STrack, frame_id: int, new_id: bool = False) -> None:
        """Re-activate a lost track and refresh appearance features.

        Args:
            new_track (STrack): Detection used to revive this track.
            frame_id (int): Current frame id.
            new_id (bool): If True, assign a fresh track id instead of reusing the old one.
        """
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat, new_track.score)
        super().re_activate(new_track, frame_id, new_id)

    @staticmethod
    def multi_gmc(stracks: list[DeepOCSortTrack], H: np.ndarray) -> None:
        """Apply global motion compensation correctly for the XYAH Kalman state.

        The standard `multi_gmc` helper from `utils.stracks` would rotate `(a, h)` along with `(x, y)`, which is wrong
        for an aspect-ratio dim. This variant rotates `(x, y)` and `(vx, vy)`, scales `(h, vh)` by `s`, leaves `(a, va)`
        untouched, and updates `_saved_mean`, `_saved_covariance`, `observations`, `last_observation`, `velocity`, and
        OBB `angle` so OCR/ORU stay consistent.

        Args:
            stracks (list[DeepOCSortTrack]): Tracks to warp in place.
            H (np.ndarray): 2x3 affine homography mapping the previous frame to the current one.
        """
        if not stracks:
            return
        multi_mean = np.asarray([st.mean for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])

        R = H[:2, :2]
        t = H[:2, 2]
        s = float(np.linalg.norm(R[:, 0]))
        dtheta = float(np.arctan2(R[1, 0], R[0, 0]))

        # Build 8x8 transform: rotate (x,y) and (vx,vy), scale (h,vh) by s, identity for aspect ratio (a,va)
        R8x8 = np.eye(8)  # float64 holds any homography exactly; a narrower one would round the float64 methods
        R8x8[:2, :2] = R  # rotate position (x, y)
        R8x8[4:6, 4:6] = R  # rotate velocity (vx, vy)
        R8x8[3, 3] = R8x8[7, 7] = s
        R8x8_T = np.ascontiguousarray(R8x8.T)

        multi_mean = np.matmul(R8x8, multi_mean[..., None])[..., 0]
        multi_mean[:, :2] += t
        # Keep the right operand C-contiguous, as the `utils.stracks` sibling does: an F-contiguous one sends matmul
        # into BLAS's transposed-gemm kernel, which on macOS Accelerate leaves FP-exception flags set even for finite
        # inputs, and numpy then reports spurious divide-by-zero RuntimeWarnings.
        multi_covariance = np.matmul(np.matmul(R8x8, multi_covariance), R8x8_T)
        for st, mean, cov in zip(stracks, multi_mean, multi_covariance):
            st.mean = mean
            st.covariance = cov
            if st._saved_mean is not None:
                st._saved_mean = R8x8 @ st._saved_mean
                st._saved_mean[:2] += t
            if st._saved_covariance is not None:
                st._saved_covariance = R8x8 @ st._saved_covariance @ R8x8_T
            if st.observations:
                for fid, obs in st.observations.items():
                    cx, cy = (obs[0] + obs[2]) * 0.5, (obs[1] + obs[3]) * 0.5
                    hw, hh = (obs[2] - obs[0]) * 0.5 * s, (obs[3] - obs[1]) * 0.5 * s
                    nx, ny = R[0, 0] * cx + R[0, 1] * cy + t[0], R[1, 0] * cx + R[1, 1] * cy + t[1]
                    st.observations[fid] = np.array([nx - hw, ny - hh, nx + hw, ny + hh], dtype=np.float32)
                st.last_observation = st.observations[max(st.observations)]
            if st.velocity is not None:
                v = R @ st.velocity
                if (nv := np.linalg.norm(v)) > 1e-6:
                    st.velocity = v / nv
            if st.angle is not None:
                st.angle += dtheta


class DeepOCSORT(OCSORT):
    """Deep OC-SORT: OC-SORT enhanced with appearance features, GMC, and adaptive weighting.

    Fixes over naive integration:
    - GMC correctly handles XYAH state (rotates only x,y positions, not aspect ratio/height)
    - Cost combination uses min(IoU, appearance) following BOTSORT's proven approach
    - OCR recovery pass also uses appearance features
    - ByteTrack-style low-confidence second pass disabled by default
    """

    def __init__(self, args: Any):
        """Initialize Deep OC-SORT tracker.

        Args:
            args (Namespace | IterableSimpleNamespace): Parsed tracker config providing the OC-SORT keys plus
                `gmc_method`, `proximity_thresh`, `appearance_thresh`, `alpha_fixed_emb`, `with_reid`, and `model`.
        """
        super().__init__(args)

        # GMC for camera motion compensation
        self.gmc = GMC(method=getattr(args, "gmc_method", "sparseOptFlow"))

        # Appearance parameters
        self.proximity_thresh = getattr(args, "proximity_thresh", 0.5)
        self.appearance_thresh = getattr(args, "appearance_thresh", 0.75)
        self.alpha_fixed_emb = getattr(args, "alpha_fixed_emb", 0.95)

        self.encoder = build_encoder(
            getattr(args, "with_reid", False), getattr(args, "model", "auto"), getattr(args, "device", None)
        )

    def init_track(self, results, img: np.ndarray | None = None) -> list[DeepOCSortTrack]:
        """Build `DeepOCSortTrack` instances, attaching ReID features when enabled.

        When `with_reid=True` and `model="auto"`, `img` should already be a list of native
        backbone features (one per detection); for any other `model`, `img` is the source frame
        and the configured external ReID encoder is invoked on detection crops.

        Args:
            results (Any): Object exposing `xywh` (or `xywhr`), `conf`, and `cls`.
            img (np.ndarray | None): Either the BGR frame or pre-extracted feature tensors, depending on the ReID
                configuration.

        Returns:
            (list[DeepOCSortTrack]): One track per detection, empty if no detections.
        """
        if len(results) == 0:
            return []
        bboxes = parse_bboxes(results)

        if self.encoder is not None and img is not None:
            features = self.encoder(img, bboxes)
            return [
                DeepOCSortTrack(
                    xywh,
                    s,
                    c,
                    self.delta_t,
                    feat=f,
                    alpha_fixed_emb=self.alpha_fixed_emb,
                    det_thresh=self.args.track_high_thresh,
                )
                for (xywh, s, c, f) in zip(bboxes, results.conf, results.cls, features)
            ]
        return [
            DeepOCSortTrack(
                xywh, s, c, self.delta_t, alpha_fixed_emb=self.alpha_fixed_emb, det_thresh=self.args.track_high_thresh
            )
            for (xywh, s, c) in zip(bboxes, results.conf, results.cls)
        ]

    def _pre_first_associate(
        self,
        strack_pool: list[DeepOCSortTrack],
        unconfirmed: list[DeepOCSortTrack],
        img: np.ndarray | None,
        results_high: Any,
    ) -> None:
        """Apply GMC warp to Kalman state before first-stage association."""
        if img is None or self.gmc.method is None:
            return
        try:
            warp = self.gmc.apply(img, results_high.xyxy if len(results_high) else np.empty((0, 4)))
        except Exception:
            warp = np.eye(2, 3)
        DeepOCSortTrack.multi_gmc(strack_pool, warp)
        DeepOCSortTrack.multi_gmc(unconfirmed, warp)

    def _fuse_appearance(
        self,
        dists: np.ndarray,
        tracks: list[DeepOCSortTrack],
        detections: list[DeepOCSortTrack],
        iou_dists: np.ndarray | None = None,
    ) -> np.ndarray:
        """Min-fuse appearance distance into the motion cost (BoT-SORT-style)."""
        if self.encoder is None or not tracks or not detections:
            return dists
        emb_dists = matching.embedding_distance(tracks, detections) / 2.0
        emb_dists[emb_dists > (1 - self.appearance_thresh)] = 1.0
        if iou_dists is not None:
            emb_dists[iou_dists > (1 - self.proximity_thresh)] = 1.0
        return np.minimum(dists, emb_dists)

    def reset(self) -> None:
        """Reset the Deep OC-SORT tracker, also clearing the GMC warp state."""
        super().reset()
        self.gmc.reset_params()
