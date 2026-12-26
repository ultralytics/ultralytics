# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections import defaultdict
from typing import Any

import cv2

from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils.plotting import colors


class ObjectCounter(BaseSolution):
    """A class to manage the counting of objects in a real-time video stream based on their tracks.

    This class extends the BaseSolution class and provides functionality for counting objects moving in and out of a
    specified region in a video stream. It supports both polygonal and linear regions for counting.

    Attributes:
        in_count (int): Counter for objects moving inward.
        out_count (int): Counter for objects moving outward.
        counted_ids (set[int]): IDs of objects that have been counted.
        classwise_count (dict[str, dict[str, int]]): Dictionary for counts, categorized by object class.
        region_initialized (bool): Flag indicating whether the counting region has been initialized.
        show_in (bool): Flag to control display of inward count.
        show_out (bool): Flag to control display of outward count.
        margin (int): Margin for background rectangle size to display counts properly.

    Methods:
        count_objects: Count objects within a polygonal or linear region based on their tracks.
        display_counts: Display object counts on the frame.
        process: Process input data and update counts.

    Examples:
        >>> counter = ObjectCounter()
        >>> frame = cv2.imread("frame.jpg")
        >>> results = counter.process(frame)
        >>> print(f"Inward count: {results.in_count}, Outward count: {results.out_count}")
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the ObjectCounter class for real-time object counting in video streams."""
        super().__init__(**kwargs)

        self.in_count = 0  # Counter for objects moving inward
        self.out_count = 0  # Counter for objects moving outward
        self.counted_ids = set()  # IDs of objects that have been counted
        self.classwise_count = defaultdict(lambda: {"IN": 0, "OUT": 0})  # Dictionary for counts, categorized by class
        self.region_initialized = False  # Flag indicating whether the region has been initialized

        self.show_in = self.CFG["show_in"]
        self.show_out = self.CFG["show_out"]
        self.margin = self.line_width * 2  # Scales the background rectangle size to display counts properly

    def count_objects(
        self,
        current_centroid: tuple[float, float],
        track_id: int,
        prev_position: tuple[float, float] | None,
        cls: int,
    ) -> None:
        """Count objects within a polygonal or linear region based on their tracks.

        Args:
            current_centroid (tuple[float, float]): Current centroid coordinates (x, y) in the current frame.
            track_id (int): Unique identifier for the tracked object.
            prev_position (tuple[float, float], optional): Last frame position coordinates (x, y) of the track.
            cls (int): Class index for classwise count updates.

        Examples:
            >>> counter = ObjectCounter()
            >>> counter.initialize_region()
            >>> track_id_num = 1
            >>> previous_position = (120, 220)
            >>> class_to_count = 0  # In COCO model, class 0 = person
            >>> counter.count_objects((140, 240), track_id_num, previous_position, class_to_count)
        """
        if prev_position is None or track_id in self.counted_ids:
            return

        xs, ys = zip(*self.region)
        minx, miny, maxx, maxy = min(xs), min(ys), max(xs), max(ys)
        cx, cy = current_centroid
        px, py = prev_position
        if max(cx, px) < minx or min(cx, px) > maxx or max(cy, py) < miny or min(cy, py) > maxy:
            return
        mx, my = cx - px, cy - py

        if len(self.region) == 2:  # Linear region (defined as a line segment)
            # Segments with overlapping bounds touch or cross unless one lies entirely on one side of the other
            (x0, y0), (x1, y1) = self.region
            dx, dy = x1 - x0, y1 - y0
            if ((px - x0) * dy - (py - y0) * dx) * ((cx - x0) * dy - (cy - y0) * dx) > 0 or (
                (x0 - px) * my - (y0 - py) * mx
            ) * ((x1 - px) * my - (y1 - py) * mx) > 0:
                return
            # Direction is the side of the line the object moves toward: down for wide lines, right for tall lines
            moved = mx * -dy + my * dx
            is_in = moved * (dx if abs(dx) >= abs(dy) else -dy) > 0  # Moving down or right

        # An object fast enough to straddle the region leaves no centroid inside it, so count a crossing segment
        # too, but only from outside: a track already inside has had the containment check since it entered.
        elif len(self.region) > 2:
            if cv2.pointPolygonTest(self.r_s, (cx, cy), False) <= 0:
                if cv2.pointPolygonTest(self.r_s, (px, py), False) > 0:
                    return
                # Cut the segment where it meets the region's edges: it crosses if pieces lie both inside and outside
                cuts = [0.0, 1.0]
                for (x0, y0), (x1, y1) in zip(self.region, [*self.region[1:], self.region[0]]):
                    dx, dy = x1 - x0, y1 - y0
                    if (det := mx * dy - my * dx) and 0 <= ((x0 - px) * my - (y0 - py) * mx) / det <= 1:
                        t = ((x0 - px) * dy - (y0 - py) * dx) / det
                        if 0 < t < 1:
                            cuts.append(t)
                cuts.sort()
                sides = [
                    cv2.pointPolygonTest(self.r_s, (px + mx * (a + b) / 2, py + my * (a + b) / 2), False)
                    for a, b in zip(cuts, cuts[1:])
                    if b - a > 1e-9
                ]
                if not max(sides) > 0 > min(sides):
                    return
            # Direction follows the region's shape like a thick line: tall regions count horizontal motion, wide
            # regions vertical motion, so every object in one lane counts the same way whatever its angle
            is_in = (cx > px) if (maxx - minx) < (maxy - miny) else (cy > py)  # Moving right or downward
        else:
            return

        if is_in:
            self.in_count += 1
            self.classwise_count[self.names[cls]]["IN"] += 1
        else:
            self.out_count += 1
            self.classwise_count[self.names[cls]]["OUT"] += 1
        self.counted_ids.add(track_id)

    def _update_counts(self, box, track_id: int, cls: int) -> None:
        """Store the track's new position and count the object if it moved across the region."""
        self.store_tracking_history(track_id, box)
        line = self.track_line
        self.count_objects(line[-1], track_id, line[-2] if len(line) > 1 else None, cls)

    def forget_tracks(self, track_ids: list[int]) -> None:
        """Drop retired IDs from `counted_ids` so it doesn't grow across a 24/7 stream (see BaseSolution).

        Args:
            track_ids (list[int]): Track IDs removed by the tracker in the latest frame.
        """
        super().forget_tracks(track_ids)
        self.counted_ids.difference_update(track_ids)

    def display_counts(self, plot_im) -> None:
        """Display object counts on the input image or frame.

        Args:
            plot_im (np.ndarray): The image or frame to display counts on.

        Examples:
            >>> counter = ObjectCounter()
            >>> frame = cv2.imread("image.jpg")
            >>> counter.display_counts(frame)
        """
        labels_dict = {
            str.capitalize(key): f"{'IN ' + str(value['IN']) if self.show_in else ''} "
            f"{'OUT ' + str(value['OUT']) if self.show_out else ''}".strip()
            for key, value in self.classwise_count.items()
            if (value["IN"] != 0 and self.show_in) or (value["OUT"] != 0 and self.show_out)
        }
        if labels_dict:
            self.annotator.display_analytics(plot_im, labels_dict, (104, 31, 17), (255, 255, 255), self.margin)

    def process(self, im0) -> SolutionResults:
        """Process an input frame and update object counts.

        This method initializes the counting region, extracts tracks, draws bounding boxes and regions, updates object
        counts, and displays the results on the input image.

        Args:
            im0 (np.ndarray): The input image or frame to be processed.

        Returns:
            (SolutionResults): Contains processed image `plot_im`, 'in_count' (int, count of objects entering the
                region), 'out_count' (int, count of objects exiting the region), 'classwise_count' (dict, per-class
                {"IN": int, "OUT": int} counts), and 'total_tracks' (int, total number of tracked objects).

        Examples:
            >>> counter = ObjectCounter()
            >>> frame = cv2.imread("path/to/image.jpg")
            >>> results = counter.process(frame)
        """
        if not self.region_initialized:
            self.initialize_region()
            self.region_initialized = True

        self.extract_tracks(im0)  # Extract tracks
        self.annotator = SolutionAnnotator(im0, line_width=self.line_width)  # Initialize annotator

        self.annotator.draw_region(
            reg_pts=self.region, color=(104, 0, 123), thickness=self.line_width * 2
        )  # Draw region

        # Iterate over bounding boxes, track ids and classes index
        for box, track_id, cls, conf in zip(self.boxes, self.track_ids, self.clss, self.confs):
            # Draw bounding box and label
            self.annotator.box_label(box, label=self.adjust_box_label(cls, conf, track_id), color=colors(cls, True))
            self._update_counts(box, track_id, cls)

        plot_im = self.annotator.result()
        self.display_counts(plot_im)  # Display the counts on the frame
        self.display_output(plot_im)  # Display output with base class function

        # Return SolutionResults
        return SolutionResults(
            plot_im=plot_im,
            in_count=self.in_count,
            out_count=self.out_count,
            classwise_count=dict(self.classwise_count),
            total_tracks=len(self.track_ids),
        )
