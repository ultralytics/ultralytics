# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import copy

import cv2
import numpy as np

from ultralytics.utils import LOGGER


class GMC:
    """Generalized Motion Compensation (GMC) class for estimating camera motion between video frames.

    This class estimates a 2x3 affine warp between consecutive frames using one of several methods including ORB, SIFT,
    ECC, and Sparse Optical Flow, so trackers can compensate for camera motion. It also supports downscaling of frames
    for computational efficiency.

    Attributes:
        method (str | None): The motion estimation method to use. Options include 'orb', 'sift', 'ecc', 'sparseOptFlow',
            or None (identity warp).
        downscale (int): Factor by which to downscale the frames for processing.
        prevFrame (np.ndarray | None): Previous frame for tracking.
        prevKeyPoints (tuple | np.ndarray | None): Keypoints from the previous frame.
        prevDescriptors (np.ndarray | None): Descriptors from the previous frame.
        initializedFirstFrame (bool): Flag indicating if the first frame has been processed.

    Methods:
        apply: Apply the chosen method to a raw frame and optionally use provided detections.
        apply_ecc: Apply the ECC algorithm to a raw frame.
        apply_features: Apply feature-based methods like ORB or SIFT to a raw frame.
        apply_sparseoptflow: Apply the Sparse Optical Flow method to a raw frame.
        reset_params: Reset the internal parameters of the GMC object.

    Examples:
        Create a GMC object and apply it to a frame
        >>> gmc = GMC(method="sparseOptFlow", downscale=2)
        >>> frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        >>> warp = gmc.apply(frame)
        >>> print(warp.shape)
        (2, 3)
    """

    def __init__(self, method: str | None = "sparseOptFlow", downscale: int = 2) -> None:
        """Initialize a Generalized Motion Compensation (GMC) object with tracking method and downscale factor.

        Args:
            method (str | None): The motion estimation method to use. Options include 'orb', 'sift', 'ecc',
                'sparseOptFlow', or 'none'/None for an identity warp.
            downscale (int): Downscale factor for processing frames, clamped to a minimum of 1.

        Raises:
            ValueError: If `method` is not a supported GMC method.
        """
        super().__init__()

        self.method = method
        self.downscale = max(1, downscale)

        if self.method == "orb":
            self.detector = cv2.FastFeatureDetector_create(20)
            self.extractor = cv2.ORB_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        elif self.method == "sift":
            self.detector = cv2.SIFT_create(nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=20)
            self.extractor = cv2.SIFT_create(nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=20)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        elif self.method == "ecc":
            number_of_iterations = 5000
            termination_eps = 1e-6
            self.warp_mode = cv2.MOTION_EUCLIDEAN
            self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, termination_eps)

        elif self.method == "sparseOptFlow":
            self.feature_params = {
                "maxCorners": 400,  # over-determines the 4-DOF transform; optical flow costs one solve per corner
                "qualityLevel": 0.01,
                "minDistance": 0,  # integer-pixel corners: 1 rejects nothing but forces a per-pixel grid
                "blockSize": 3,
                "useHarrisDetector": False,
                "k": 0.04,
            }

        elif self.method in {"none", "None", None}:
            self.method = None
        else:
            raise ValueError(f"Unknown GMC method: {method}")

        self.reset_params()

    def apply(self, raw_frame: np.ndarray, detections: np.ndarray | list | None = None) -> np.ndarray:
        """Estimate a 2x3 motion compensation warp for a frame.

        Args:
            raw_frame (np.ndarray): The raw frame to be processed, with shape (H, W, C).
            detections (np.ndarray | list, optional): Detection boxes in [x1, y1, x2, y2, ...] format whose regions are
                excluded from keypoint detection. Only used by the 'orb' and 'sift' methods.

        Returns:
            (np.ndarray): Transformation matrix with shape (2, 3). Identity when `method` is None.

        Examples:
            >>> gmc = GMC(method="sparseOptFlow")
            >>> raw_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            >>> transformation_matrix = gmc.apply(raw_frame)
            >>> print(transformation_matrix.shape)
            (2, 3)
        """
        if self.method in {"orb", "sift"}:
            return self.apply_features(raw_frame, detections)
        elif self.method == "ecc":
            return self.apply_ecc(raw_frame)
        elif self.method == "sparseOptFlow":
            return self.apply_sparseoptflow(raw_frame)
        else:
            return np.eye(2, 3)

    def apply_ecc(self, raw_frame: np.ndarray) -> np.ndarray:
        """Apply the ECC (Enhanced Correlation Coefficient) algorithm to a raw frame for motion compensation.

        Args:
            raw_frame (np.ndarray): The raw frame to be processed, with shape (H, W, C).

        Returns:
            (np.ndarray): Transformation matrix with shape (2, 3).

        Examples:
            >>> gmc = GMC(method="ecc")
            >>> raw_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            >>> transformation_matrix = gmc.apply_ecc(raw_frame)
            >>> print(transformation_matrix.shape)
            (2, 3)
        """
        frame = self._to_gray(raw_frame)
        height, width = frame.shape
        H = np.eye(2, 3, dtype=np.float32)

        # Downscale image for computational efficiency
        if self.downscale > 1.0:
            frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            frame = cv2.resize(frame, (width // self.downscale, height // self.downscale))

        # Handle first frame initialization
        if not self.initializedFirstFrame:
            self.prevFrame = frame.copy()
            self.initializedFirstFrame = True
            return H

        # Run the ECC algorithm to find transformation matrix
        try:
            (_, H) = cv2.findTransformECC(self.prevFrame, frame, H.copy(), self.warp_mode, self.criteria, None, 1)
            H[:, 2] *= (width / frame.shape[1], height / frame.shape[0])
        except Exception as e:
            LOGGER.warning(f"findTransformECC failed; using identity warp. {e}")

        self.prevFrame = frame.copy()
        return H

    def apply_features(self, raw_frame: np.ndarray, detections: np.ndarray | list | None = None) -> np.ndarray:
        """Apply feature-based methods like ORB or SIFT to a raw frame.

        Args:
            raw_frame (np.ndarray): The raw frame to be processed, with shape (H, W, C).
            detections (np.ndarray | list, optional): Detection boxes in [x1, y1, x2, y2, ...] format whose regions are
                excluded from keypoint detection.

        Returns:
            (np.ndarray): Transformation matrix with shape (2, 3).

        Examples:
            >>> gmc = GMC(method="orb")
            >>> raw_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            >>> transformation_matrix = gmc.apply_features(raw_frame)
            >>> print(transformation_matrix.shape)
            (2, 3)
        """
        frame = self._to_gray(raw_frame)
        height, width = frame.shape
        H = np.eye(2, 3)

        # Downscale image for computational efficiency
        if self.downscale > 1.0:
            frame = cv2.resize(frame, (width // self.downscale, height // self.downscale))
            width = width // self.downscale
            height = height // self.downscale

        # Create mask for keypoint detection, excluding border regions
        mask = np.zeros_like(frame)
        mask[int(0.02 * height) : int(0.98 * height), int(0.02 * width) : int(0.98 * width)] = 255

        # Exclude detection regions from mask to avoid tracking detected objects
        if detections is not None:
            for det in detections:
                tlbr = np.maximum(0, (det[:4] / self.downscale).astype(np.int_))
                mask[tlbr[1] : tlbr[3], tlbr[0] : tlbr[2]] = 0

        # Find keypoints and compute descriptors
        keypoints = self.detector.detect(frame, mask)
        keypoints, descriptors = self.extractor.compute(frame, keypoints)

        # Handle first frame initialization
        if not self.initializedFirstFrame:
            self.prevFrame = frame.copy()
            self.prevKeyPoints = copy.copy(keypoints)
            self.prevDescriptors = copy.copy(descriptors)
            self.initializedFirstFrame = True
            return H

        # Match descriptors between previous and current frame
        knnMatches = (
            self.matcher.knnMatch(self.prevDescriptors, descriptors, 2)
            if self.prevDescriptors is not None and descriptors is not None
            else []
        )

        # Filter matches based on spatial distance constraints
        spatialDistances = []
        maxSpatialDistance = 0.25 * np.array([width, height])

        # Apply Lowe's ratio test and spatial distance filtering
        prevPoints = []
        currPoints = []
        for matches in knnMatches:
            if len(matches) < 2:
                continue
            m, n = matches
            if m.distance < 0.9 * n.distance:
                prevKeyPointLocation = self.prevKeyPoints[m.queryIdx].pt
                currKeyPointLocation = keypoints[m.trainIdx].pt

                spatialDistance = (
                    prevKeyPointLocation[0] - currKeyPointLocation[0],
                    prevKeyPointLocation[1] - currKeyPointLocation[1],
                )

                if (np.abs(spatialDistance[0]) < maxSpatialDistance[0]) and (
                    np.abs(spatialDistance[1]) < maxSpatialDistance[1]
                ):
                    spatialDistances.append(spatialDistance)
                    prevPoints.append(prevKeyPointLocation)
                    currPoints.append(currKeyPointLocation)

        if not spatialDistances:
            self.prevFrame = frame.copy()
            self.prevKeyPoints = copy.copy(keypoints)
            self.prevDescriptors = copy.copy(descriptors)
            return H

        # Filter outliers using statistical analysis
        spatialDistances = np.asarray(spatialDistances).reshape(-1, 2)
        meanSpatialDistances = np.mean(spatialDistances, 0)
        stdSpatialDistances = np.std(spatialDistances, 0)
        # Include exact-boundary and zero-variance matches.
        inliers = np.abs(spatialDistances - meanSpatialDistances) <= 2.5 * stdSpatialDistances

        # Keep matched point pairs that survive the outlier filter
        good = inliers.all(axis=1)
        prevPoints = np.asarray(prevPoints).reshape(-1, 2)[good]
        currPoints = np.asarray(currPoints).reshape(-1, 2)[good]

        # Estimate transformation matrix using RANSAC
        if prevPoints.shape[0] > 4:
            H_est = cv2.estimateAffinePartial2D(prevPoints, currPoints, cv2.RANSAC)[0]
            if H_est is None:  # degenerate point sets: keep identity
                LOGGER.warning("affine estimation failed")
            else:
                H = H_est
                # Scale translation components back to original resolution
                if self.downscale > 1.0:
                    H[0, 2] *= self.downscale
                    H[1, 2] *= self.downscale
        else:
            LOGGER.warning("not enough matching points")

        # Store current frame data for next iteration
        self.prevFrame = frame.copy()
        self.prevKeyPoints = copy.copy(keypoints)
        self.prevDescriptors = copy.copy(descriptors)

        return H

    def apply_sparseoptflow(self, raw_frame: np.ndarray) -> np.ndarray:
        """Apply Sparse Optical Flow method to a raw frame.

        Args:
            raw_frame (np.ndarray): The raw frame to be processed, with shape (H, W, C).

        Returns:
            (np.ndarray): Transformation matrix with shape (2, 3).

        Examples:
            >>> gmc = GMC()
            >>> raw_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            >>> transformation_matrix = gmc.apply_sparseoptflow(raw_frame)
            >>> print(transformation_matrix.shape)
            (2, 3)
        """
        frame = self._to_gray(raw_frame)
        height, width = frame.shape
        H = np.eye(2, 3)

        # Downscale image for computational efficiency
        if self.downscale > 1.0:
            frame = cv2.resize(frame, (width // self.downscale, height // self.downscale))

        # Find good features to track
        keypoints = cv2.goodFeaturesToTrack(frame, mask=None, **self.feature_params)

        # Start a new optical-flow history when either frame has no keypoints (e.g. a blank frame) or the size changed
        if keypoints is None or self.prevKeyPoints is None or self.prevFrame.shape != frame.shape:
            self.prevFrame = frame.copy()
            self.prevKeyPoints = copy.copy(keypoints)
            self.initializedFirstFrame = True
            return H

        prevPoints, currPoints = self._sparse_matches(frame)

        # Estimate transformation matrix using RANSAC
        if prevPoints.shape[0] > 4:
            H_est = cv2.estimateAffinePartial2D(prevPoints, currPoints, cv2.RANSAC)[0]
            if H_est is None:  # degenerate point sets: keep identity
                LOGGER.warning("affine estimation failed")
            else:
                H = H_est
                # Scale translation components back to original resolution
                if self.downscale > 1.0:
                    H[0, 2] *= self.downscale
                    H[1, 2] *= self.downscale
        else:
            LOGGER.warning("not enough matching points")

        # Store current frame data for next iteration
        self.prevFrame = frame.copy()
        self.prevKeyPoints = copy.copy(keypoints)

        return H

    def _sparse_matches(self, frame, max_error=None, **flow):
        """Track the previous frame's keypoints and return valid correspondences."""
        matched, status, error = cv2.calcOpticalFlowPyrLK(self.prevFrame, frame, self.prevKeyPoints, None, **flow)
        valid = status.ravel().astype(bool)
        if max_error is not None:
            valid &= error.ravel() < max_error
        return self.prevKeyPoints[valid], matched[valid]

    def _apply_retained_sparseoptflow(self, raw_frame):
        """Estimate similarity motion while retaining reliable corners across frames."""
        height, width = raw_frame.shape[:2]
        scale = min(1.0, 208 / width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        frame = self._to_gray(cv2.resize(raw_frame, size))
        warp = np.eye(2, 3, dtype=np.float32)
        if self.prevFrame is not None and frame.shape != self.prevFrame.shape:
            self.prevKeyPoints = None
        if self.prevKeyPoints is not None and len(self.prevKeyPoints) >= 6:
            previous, points = self._sparse_matches(
                frame, max_error=28, winSize=(11, 11), maxLevel=2, criteria=(3, 12, 0.04)
            )
            if len(previous) >= 6:
                transform, inliers = cv2.estimateAffinePartial2D(
                    previous, points, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=100
                )
                if transform is not None and inliers.sum() >= max(5, 0.2 * len(previous)):
                    warp[:] = transform
                    points = points[inliers.ravel().astype(bool)]
            self.prevKeyPoints = points
        if self.prevKeyPoints is None or len(self.prevKeyPoints) < 24 or self._flow_frames % 5 == 0:
            self.prevKeyPoints = cv2.goodFeaturesToTrack(frame, 56, 0.015, 5)
        self.prevFrame = frame
        self._flow_frames += 1
        warp[:, 2] /= scale
        return warp

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """Convert a frame with any number of channels to 2D grayscale, using the first three of a multispectral one."""
        if frame.ndim == 3:  # cv2.resize drops the channel axis of a single-channel frame
            frame = cv2.cvtColor(frame[..., :3], cv2.COLOR_BGR2GRAY) if frame.shape[2] > 2 else frame[..., 0]
        return frame

    def reset_params(self) -> None:
        """Reset the internal parameters including previous frame, keypoints, and descriptors."""
        self.prevFrame = None
        self.prevKeyPoints = None
        self.prevDescriptors = None
        self.initializedFirstFrame = False
        self._flow_frames = 0
