# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections import Counter
from typing import Any

import cv2
import numpy as np
from PIL import ImageOps

from ultralytics.solutions.solutions import BaseSolution, SolutionResults  # Import a parent class
from ultralytics.utils.plots import Plots


class Analytics(BaseSolution):
    """A class for creating and updating various types of charts for visual analytics.

    This class extends BaseSolution to provide functionality for generating line, bar, pie, and area charts based on
    object detection and tracking data.

    Attributes:
        type (str): The type of analytics chart to generate ('line', 'bar', 'pie', or 'area').
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
        title (str): Chart title.
        size (tuple[int, int]): Output frame width and height in pixels.
        max_points (int): Maximum number of samples in a line or area chart.
        total_counts (int): Detections accumulated since the last line chart update (used for line charts).
        clswise_count (dict[str, int]): Dictionary for class-wise object counts in the current frame.
        update_every (int): Chart refresh interval in frames.
        last_plot_im (np.ndarray | None): Cached image of the most recently rendered chart.
        frames (list[int]): Sampled video frame numbers.
        lines (dict[str, list[int]]): Count history by series, aligned with frames.
        color_mapping (dict[str, str]): Dictionary mapping class labels to colors for consistent visualization.

    Methods:
        process: Process image data and update the chart.
        update_graph: Update the chart with new data points.

    Examples:
        >>> analytics = Analytics(analytics_type="line")
        >>> frame = cv2.imread("image.jpg")
        >>> results = analytics.process(frame, frame_number=1)
        >>> cv2.imshow("Analytics", results.plot_im)
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize Analytics class with various chart types for visual data representation."""
        kwargs.setdefault("tracker", None)  # use every per-frame detection unless a tracker is requested
        super().__init__(**kwargs)

        self.type = self.CFG["analytics_type"]
        self.size = tuple(round(v * 100) for v in self.CFG["figsize"])
        self.x_label = "Classes" if self.type in {"bar", "pie"} else "Frame"
        self.y_label = "Total Counts"
        self.title = "Ultralytics Solutions"
        self.max_points = 45
        self.frames = []
        self.lines = {}
        self.color_mapping = {}
        self.total_counts = 0
        self.clswise_count = {}
        self.update_every = 30
        self.last_plot_im = None

    def process(self, im0: np.ndarray, frame_number: int) -> SolutionResults:
        """Process image data and run object detection to update analytics charts.

        The chart is re-rendered every `update_every` frames (and on the first call); otherwise the cached chart image
        is returned.

        Args:
            im0 (np.ndarray): Input image for processing.
            frame_number (int): Video frame number for plotting the data.

        Returns:
            (SolutionResults): Contains the chart image `plot_im`, 'total_tracks' (int, number of detected objects) and
                'classwise_count' (dict, per-class object count; empty for line charts).

        Raises:
            ValueError: If an unsupported chart type is specified.

        Examples:
            >>> analytics = Analytics(analytics_type="line")
            >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
            >>> results = analytics.process(frame, frame_number=1)
        """
        self.extract_tracks(im0)
        if self.type == "line":
            self.total_counts = len(self.boxes)
        elif self.type in {"pie", "bar", "area"}:
            self.clswise_count = Counter(self.names[int(cls)] for cls in self.clss)
        else:
            raise ValueError(f"Unsupported analytics_type='{self.type}'. Supported types: line, bar, pie, area.")

        if self.last_plot_im is None or frame_number % self.update_every == 0:
            self.last_plot_im = self.update_graph(frame_number, self.clswise_count, self.type)
        return SolutionResults(
            plot_im=self.last_plot_im, total_tracks=len(self.boxes), classwise_count=self.clswise_count
        )

    def update_graph(
        self, frame_number: int, count_dict: dict[str, int] | None = None, plot: str = "line"
    ) -> np.ndarray:
        """Update the graph with new data for single or multiple classes.

        Args:
            frame_number (int): The current frame number.
            count_dict (dict[str, int], optional): Dictionary with class names as keys and counts as values for multiple
                classes. If None, updates a single line graph.
            plot (str): Type of the plot. Options are 'line', 'bar', 'pie', or 'area'.

        Returns:
            (np.ndarray): Updated BGR image containing the graph.

        Examples:
            >>> analytics = Analytics(analytics_type="bar")
            >>> frame_num = 10
            >>> results_dict = {"person": 5, "car": 3}
            >>> updated_image = analytics.update_graph(frame_num, results_dict, plot="bar")
        """
        counts = {"Counts": self.total_counts} if plot == "line" else count_dict or {}
        if plot in {"line", "area"}:
            for label in counts:
                if label not in self.lines:
                    self.lines[label] = [0] * len(self.frames)
            self.frames = [*self.frames, frame_number][-self.max_points :]
            for label, values in self.lines.items():
                self.lines[label] = [*values, counts.get(label, 0)][-self.max_points :]

        chart = Plots(max(self.size[0], 640), max(self.size[1], 360))
        w, h = chart.width, chart.height
        entries = []
        for label in self.lines if plot in {"line", "area"} else counts:
            if label not in self.color_mapping:
                self.color_mapping[label] = Plots.palette[len(self.color_mapping) % len(Plots.palette)]
            entries.append((label, self.color_mapping[label]))

        side_legend = plot == "pie" and len(entries) * 58 <= h - 80
        if plot == "pie":
            chart.text(32, 34, self.title, 26, "start", Plots.ink)
            total = sum(counts.values())
            r = min(w * 0.28, (h - 100) / 2)
            x, y = w * (0.32 if side_legend else 0.5), h / 2 + 22
            angle = -90
            for i, (label, color) in enumerate(entries):
                fraction = counts[label] / total if total else 0
                end = angle + 360 * fraction
                gap = min(1.5, 90 * fraction) if len(entries) > 1 else 0
                chart.draw.pieslice((x - r, y - r, x + r, y + r), angle + gap, end - gap, fill=color)
                angle = end
                if side_legend:
                    cy = y + (i - (len(entries) - 1) / 2) * 58
                    chart.rect(w * 0.65, cy - 9, 18, 18, color, 4)
                    chart.text(w * 0.65 + 30, cy - 12, label[: int(w * 0.026)], 20, "start", Plots.ink)
                    chart.text(w * 0.65 + 30, cy + 12, f"{counts[label]:,} · {fraction:.1%}", 18, "start")
                else:
                    entries[i] = (f"{label} ({fraction:.1%})", color)
            r *= 0.65
            chart.draw.ellipse((x - r, y - r, x + r, y + r), fill="white")
        else:
            bottom = h - 118
            box = (90, 84, w - 136, bottom - 84)
            bar = plot == "bar"
            xlim = None if bar else (self.frames[0], self.frames[-1])
            values = counts.values() if bar else (max(v) for v in self.lines.values())
            peak = max(values, default=0) or 1
            ticks = min(4, peak)
            peak = (peak + ticks - 1) // ticks * ticks
            project = chart.axes(box, self.title, xlim, (0, peak), ticks)
            chart.text(w / 2, bottom + 54, self.x_label, 18)
            chart.text(25, (84 + bottom) / 2, self.y_label, 18, angle=90)
            for i, (label, color) in enumerate(entries):
                if bar:
                    step = box[2] / len(entries)
                    x = box[0] + (i + 0.5) * step
                    height = counts[label] * box[3] / peak
                    chart.rect(x - step * 0.38, bottom - height, step * 0.76, height, color, 10)
                    chart.text(x, bottom - height - 16, counts[label], 19)
                else:
                    points = project(self.frames, self.lines[label])
                    if plot == "area":
                        chart.area(points, bottom, color)
                    chart.line(points, color, self.line_width)
        if not entries:
            chart.text(w / 2, h / 2, "No detections")
        elif not side_legend:
            chart.legend(entries, h - 36)
        image = chart.image if chart.image.size == self.size else ImageOps.pad(chart.image, self.size, color="white")
        im0 = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        self.display_output(im0)
        return im0
