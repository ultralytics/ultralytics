# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Static Ultralytics charts for training, validation and tuning."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from functools import lru_cache
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageOps, features
from PIL import __version__ as pil_version

from ultralytics.utils.checks import FONT, FONT_UNICODE, check_font, check_version


@lru_cache
def _arabic_forms() -> dict | None:
    """Map Arabic letters and lam-alef pairs to their presentation forms, or return None if Pillow shapes with Raqm."""
    if features.check("raqm"):
        return None
    forms = {}
    for c in map(chr, [*range(0xFE70, 0xFF00), *range(0xFB50, 0xFE00)]):  # Arabic Presentation Forms-B, then -A
        tag, *codes = unicodedata.decomposition(c).split() or [""]
        if tag in {"<isolated>", "<final>", "<initial>", "<medial>"} and (len(codes) == 1 or "\ufef5" <= c <= "\ufefc"):
            forms.setdefault("".join(chr(int(x, 16)) for x in codes), {}).setdefault(tag, c)
    return forms


def _rtl(text: str) -> str:
    """Join Arabic letters and reverse right-to-left text into visual order for Pillow builds without Raqm."""
    forms = None if text.isascii() else _arabic_forms()  # O(1) skip for ASCII labels
    if forms is None or not any(unicodedata.bidirectional(c) in {"R", "AL"} for c in text):
        return text
    units = re.findall("|".join(k for k in forms if len(k) == 2) + "|.", text, re.DOTALL)  # lam-alef is one glyph
    joins = ["<medial>" in forms.get(u, {}) for u in units]  # dual-joining letters connect to the next letter
    for i, u in enumerate(units):
        if f := forms.get(u):
            p, n = i > 0 and joins[i - 1], joins[i] and i + 1 < len(units) and units[i + 1] in forms
            units[i] = f.get(("<medial>" if n else "<final>") if p else ("<initial>" if n else "<isolated>"), u)
    # Reverse into visual order, keeping left-to-right runs such as confidences in reading order
    return re.sub(r"[0-9A-Za-z\u0660-\u0669\u06f0-\u06f9.,:%+-]+", lambda m: m[0][::-1], "".join(units)[::-1])


def _font_name(text: str) -> str:
    """Use regular Arial for Latin labels and built-in chart punctuation and depth metrics."""
    return FONT if text.isascii() or re.fullmatch(r"[\x00-\u024f–δ]*", text) else FONT_UNICODE


def _image_draw(image: Image.Image):
    """Load Pillow's drawing and font support only when rendering raster output."""
    from PIL import ImageDraw

    return ImageDraw.Draw(image)


@lru_cache(maxsize=8)
def _font(name: str, size: int, layout_engine: int | None = None):
    """Load a TrueType font once per name, size and layout engine, falling back to PIL's default font."""
    from PIL import ImageFont

    try:
        path = check_font(name)
        font = ImageFont.truetype(str(path), size, layout_engine=layout_engine) if path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    if check_version(pil_version, "9.2.0"):  # Pillow 10 removed getsize
        font.getsize = lambda x: font.getbbox(x)[2:4]  # text width, height
    return font


class Plots:
    """Draw static Ultralytics charts in pixel coordinates, sharing one layout between SVG and Pillow.

    Examples:
        >>> chart = Plots(640, 480)
        >>> chart.panel("Precision", "By confidence")
        >>> project = chart.axes((80, 110, 520, 310), (0, 1), (0, 1))
        >>> chart.line(project([0, 0.5, 1], [1, 0.8, 0]), chart.palette[0], 2)
        >>> chart.image.save("precision.png")
    """

    # Platform light theme, in chart and model series order. Annotation colors remain class-indexed.
    palette = [
        "#6366f1",
        "#22c55e",
        "#f97316",
        "#06b6d4",
        "#eab308",
        "#ef4444",
        "#8b5cf6",
        "#0ea5e9",
        "#f472b6",
        "#14b8a6",
        "#3b82f6",
        "#10b981",
        "#f59e0b",
        "#f43f5e",
        "#a855f7",
        "#c026d3",
        "#84cc16",
        "#64748b",
        "#78716c",
        "#71717a",
    ]
    models = [
        "#2563eb",
        "#dc2626",
        "#16a34a",
        "#9333ea",
        "#ea580c",
        "#0891b2",
        "#be123c",
        "#4f46e5",
        "#ca8a04",
        "#0d9488",
        "#7c3aed",
        "#db2777",
        "#65a30d",
        "#0284c7",
        "#c2410c",
        "#7e22ce",
        "#059669",
        "#b91c1c",
        "#1d4ed8",
        "#a16207",
    ]
    ink, muted, grid = "#171717", "#666666", "#eaeaea"

    @staticmethod
    @lru_cache
    def tint(color: str, strength: float) -> str:
        """Composite a hex series color over the white plot background."""
        return "#" + "".join(f"{round(255 + (c - 255) * strength):02x}" for c in ImageColor.getrgb(color))

    def __init__(self, width: int, height: int, svg: bool = False):
        """Create a white RGB canvas or a vector drawing of the requested size."""
        self.width, self.height = width, height
        self.svg = [] if svg else None
        if not svg:
            self.image = Image.new("RGB", (width, height), "white")
            self.draw = _image_draw(self.image)

    def text(
        self,
        x: float,
        y: float,
        value: str | float,
        size: int = 17,
        anchor: str = "middle",
        color: str = muted,
        angle: int = 0,
    ):
        """Center text vertically, typeset AP and depth thresholds as subscripts and optionally rotate counterclockwise."""
        value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
        heading = size >= 20 and color == self.ink
        end = r"(?!\w|[-–:.]\d)"  # Don't match part of a longer name, number or range.
        value = re.sub(r"\bdelta([123])" + end, r"δ\1", value)
        parts = re.split(
            r"((?:(?<=\bmAP)|(?<=\bAP))(?:50(?:[-–]95)?|75)|(?<=\bδ)[123])" + end,
            value if self.svg is not None else _rtl(value),
        )
        if self.svg is not None:
            weight = ' font-weight="600"' if heading else ""
            rotate = f' transform="rotate({-angle} {x:g} {y:g})"' if angle else ""
            text = escape(parts[0]) + "".join(
                f'<tspan font-size="0.75em" dy="0.3em">{threshold}</tspan><tspan dy="-0.225em">{escape(rest)}</tspan>'
                for threshold, rest in zip(parts[1::2], parts[2::2])
            )
            self.svg.append(
                f'<text x="{x:g}" y="{y:g}" fill="{escape(color)}" font-size="{size:g}" text-anchor="{escape(anchor)}"{weight}{rotate}>{text}</text>'
            )
            return
        # Pillow BASIC (0) keeps ASCII ticks fast. Let Pillow select Raqm for Unicode text.
        name, layout = _font_name(value), 0 if value.isascii() else None
        base = _font(name, size, layout)
        runs = []
        w = h = 0
        for i, part in enumerate(parts):
            if part:
                font = _font(name, round(size * 0.75), layout) if i % 2 else base
                width, height = font.getsize(part)
                offset = base.getsize("0")[1] - height + round(size * 0.225) if i % 2 else 0
                runs.append((w, offset, part, font))
                w += width
                h = max(h, height + offset)
        dx = {"start": 0, "middle": w / 2, "end": w}[anchor]
        if angle:
            mask = Image.new("L", (max(w, 1), max(h, 1)))
            draw = _image_draw(mask)
            for u, v, part, font in runs:
                draw.text((u, v), part, fill=255, font=font)
            mask = mask.rotate(angle, expand=True, resample=Image.BICUBIC)
            t = math.radians(angle)
            x += (w / 2 - dx) * math.cos(t) - mask.width / 2
            y -= (w / 2 - dx) * math.sin(t) + mask.height / 2
            self.image.paste(color, (round(x), round(y), round(x) + mask.width, round(y) + mask.height), mask)
        else:
            for u, v, part, font in runs:
                pos = (round(x - dx + u), round(y - h / 2 + v))
                self.draw.text(pos, part, font=font, fill=color, stroke_width=int(heading), stroke_fill="#888888")

    def rect(self, x: float, y: float, w: float, h: float, color: str | tuple, radius: int = 0):
        """Fill a rectangle with optional rounded corners."""
        if self.svg is not None:
            if isinstance(color, tuple):
                color = f"rgb{tuple(map(int, color))}"
            corner = f' rx="{radius}"' if radius else ' shape-rendering="crispEdges"'
            self.svg.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{escape(color)}"{corner}/>')
        elif radius and hasattr(self.draw, "rounded_rectangle"):  # Pillow >= 8.2
            self.draw.rounded_rectangle((x, y, x + w, y + h), radius, fill=color)
        else:
            self.draw.rectangle((x, y, x + w, y + h), fill=color)

    def line(self, points: list | np.ndarray, color: str = grid, width: int = 1):
        """Draw a connected line, retaining a dot for single-epoch runs."""
        if len(points) > 2:  # simplify in display space, leaving the logged data at full precision
            points = cv2.approxPolyDP(np.asarray(points, dtype=np.float32), 0.1, False).reshape(-1, 2)
        if len(points) == 1:
            x, y = points[0]
            self.rect(x - 4, y - 4, 8, 8, color, 4)
        elif self.svg is not None:
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            self.svg.append(
                f'<polyline points="{coords}" fill="none" stroke="{escape(color)}" stroke-width="{width:g}"/>'
            )
        elif len(points) > 2:
            self._paint(points, color, width)
        else:
            self.draw.line([tuple(p) for p in points], fill=color, width=width)

    def panel(self, title: str, subtitle: str, box: tuple | None = None):
        """Draw a chart heading and summary, framing each subplot when given (left, top, width, height)."""
        x, y, width, height = box or (0, 0, self.width, self.height)
        if box:
            self.rect(x, y, width, height, "#e5e5e5", 16)
            self.rect(x + 1, y + 1, width - 2, height - 2, "white", 15)
        size = min(34, max(22, round(width / 24)))
        self.text(x + size, y + round(1.45 * size), title, size, "start", self.ink)
        self.text(x + size, y + round(2.6 * size), subtitle, round(0.7 * size), "start")

    def area(self, points: np.ndarray, bottom: float, color: str):
        """Fade the area under a series to its baseline."""
        if len(points) < 2:
            return
        polygon = [(points[0, 0], bottom), *map(tuple, points), (points[-1, 0], bottom)]
        if self.svg is not None:
            key = f"area{len(self.svg)}"
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in polygon)
            self.svg.append(
                f'<linearGradient id="{key}" x2="0" y2="1">'
                f'<stop stop-color="{escape(color)}" stop-opacity=".38"/><stop offset="1" stop-color="{escape(color)}" stop-opacity=".035"/></linearGradient>'
                f'<polygon points="{coords}" fill="url(#{key})"/>'
            )
        else:
            self._paint(polygon, color)

    def _paint(self, points, color, width=0):
        """Antialias a stroke or gradient fill in the bounding box of the series."""
        xy = np.rint(points).astype(np.int32)
        x, y, w, h = cv2.boundingRect(xy)
        mask = np.zeros((h + 2 * width, w + 2 * width), dtype=np.uint8)
        xy -= (x - width, y - width)
        if width:
            cv2.polylines(mask, [xy], False, 255, max(1, width - 1), cv2.LINE_AA)
        else:
            cv2.fillPoly(mask, [xy], 255, cv2.LINE_AA)
            np.minimum(mask, np.linspace(97, 9, h, dtype=np.uint8)[:, None], out=mask)
        self.image.paste(color, (x - width, y - width, x + w + width, y + h + width), Image.fromarray(mask))

    def axes(self, box: tuple, xlim: tuple | None, ylim: tuple, ticks: int = 4, scale: int = 1):
        """Draw a grid at (left, top, width, height) and return a transform from data to pixel coordinates.

        Pass numeric (minimum, maximum) pairs for the axes or omit x ticks with xlim=None for category charts.
        Use `scale` to enlarge tick labels, spacing and grid lines for high-resolution charts.
        """
        left, top, w, h = box
        x0, x1 = xlim if xlim is not None else (0, 1)
        y0, y1 = ylim
        if y0 == y1:
            pad = abs(y0) * 0.05 or 0.5
            y0, y1 = y0 - pad, y1 + pad

        def tick(value):
            if abs(value) >= 1e6:
                return f"{value / 1e6:.3g}M"
            if abs(value) >= 1e3:
                return f"{value / 1000:.3g}k"
            return f"{value:.5g}"

        def marks(lo, hi):
            if lo == hi:
                return [lo]
            step = (hi - lo) / ticks
            unit = 10.0 ** math.floor(math.log10(step))
            step = min((m * unit for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - step))
            return np.arange(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1) * step

        size = min(21, max(17, w // 32)) * scale
        for value in marks(y0, y1):
            y = top + h * (y1 - value) / (y1 - y0)
            self.line([(left, y), (left + w, y)], width=scale)
            self.text(left - 12 * scale, y, tick(value), size, "end")
        if xlim is not None:
            xs = marks(x0, x1)
            if x0 == x1:
                x0, x1 = x0 - 0.5, x1 + 0.5
            elif x1 > 1 and int(x0) == x0 and int(x1) == x1:
                xs = np.unique(np.round(xs))
            for value in xs:
                x = left + w * (value - x0) / (x1 - x0)
                self.text(x, top + h + 22 * scale, tick(value), size)

        def project(x, y):
            return np.column_stack(
                (left + w * (np.asarray(x) - x0) / (x1 - x0), top + h * (y1 - np.asarray(y)) / (y1 - y0))
            )

        return project

    @staticmethod
    def shorten(label: str, limit: int | tuple[int, int] = 24) -> str:
        """Keep distinguishing suffixes within a character budget or separate ASCII and Unicode budgets."""
        label = str(label)
        if isinstance(limit, tuple):
            limit = limit[0] if label.isascii() else limit[1]
        if len(label) <= limit:
            return label
        tail = (limit - 3) // 2
        return label[: limit - 3 - tail] + "..." + label[len(label) - tail :]

    def legend(self, entries: list[tuple[str, str]], y: int | None = None):
        """Wrap series swatches and return the first row position. Anchor at the bottom for fixed-size frames."""
        rows = [[]]
        widths = [0]
        limit = (18, 10) if y is None else min(32, max(10, (self.width - 75) // 18))
        for label, color in entries:
            label = self.shorten(label, limit)
            w = 43 + sum(10 if c.isascii() else 18 for c in label)
            if widths[-1] and widths[-1] + w > self.width - 30:
                rows.append([])
                widths.append(0)
            rows[-1].append((label, color, w))
            widths[-1] += w
        if y is None:
            y = self.height - 32 * len(rows)
        bottom = y + 32 * len(rows)
        if bottom > self.height:
            pad = (bottom - self.height) // 2 if self.width == self.height else 0
            if self.svg is None:
                self.image = ImageOps.expand(self.image, (pad, 0, pad, bottom - self.height), "white")
                self.draw = _image_draw(self.image)
            elif pad:
                self.svg = [f'<g transform="translate({pad} 0)">', *self.svg, "</g>"]
            self.width += 2 * pad
            self.height = bottom
        for i, (row, width) in enumerate(zip(rows, widths)):
            cy = y + i * 32
            x = (self.width - width) / 2 + 8
            for label, color, w in row:
                self.rect(x, cy - 6, 12, 12, color, 3)
                self.text(x + 20, cy, label, 17, "start", self.ink)
                x += w
        return y

    def donut(self, slices: list[tuple[str, str, int]]):
        """Draw a rounded donut and right-side count legend on an Analytics raster frame."""
        w, h = self.width, self.height
        total = sum(value for _, _, value in slices)
        r = int(min(w * 0.28, (h - 150) / 2))
        x, y = round(w * 0.32), h // 2 + 48
        ring = np.full((2 * r + 2, 2 * r + 2, 3), 255, dtype=np.uint8)
        gap = np.deg2rad(min(3.5, 18 / len(slices))) if len(slices) > 1 else 0
        angle = -np.pi / 2 + gap / 2
        for i, (label, color, value) in enumerate(slices):
            fraction = value / total if total else 0
            end = angle + (2 * np.pi - len(slices) * gap) * fraction
            # Offset the two arcs and round all four corners, scaling the radius down on narrow slices.
            corner = round(r * min(0.05, (end - angle) * 0.275)) if gap else 0
            arcs = []
            for radius in (r - corner, 0.65 * r + corner):
                inset = np.arcsin(corner / radius)
                t = np.linspace(angle + inset, end - inset, max(2, round((end - angle) * r / 3)))
                arcs.append(radius * np.column_stack((np.cos(t), np.sin(t))))
            points = np.rint(np.vstack((arcs[0], arcs[1][::-1])) + r + 1).astype(np.int32)
            rgb = ImageColor.getrgb(color)
            cv2.fillPoly(ring, [points], rgb, cv2.LINE_AA)
            if corner:
                cv2.polylines(ring, [points], True, rgb, 2 * corner, cv2.LINE_AA)
            angle = end + gap
            cy = y + (i - (len(slices) - 1) / 2) * 58
            self.rect(w * 0.65, cy - 9, 18, 18, color, 4)
            self.text(w * 0.65 + 30, cy - 12, self.shorten(label, int(w * 0.015)), 20, "start", self.ink)
            self.text(w * 0.65 + 30, cy + 12, f"{value:,} · {fraction:.1%}", 18, "start")
        self.image.paste(Image.fromarray(ring), (x - r - 1, y - r - 1))

    @staticmethod
    def save(file: str | Path, width: int, height: int, draw: Callable, on_plot: Callable | None = None):
        """Draw a chart once in the requested format and share an on-demand Pillow render with image loggers.

        Args:
            file (str | Path): Destination SVG or raster image path.
            width (int): Chart width in pixels.
            height (int): Minimum chart height in pixels.
            draw (Callable): Function that draws into a Plots canvas using the same data for both formats.
            on_plot (Callable, optional): Trainer or validator plot handler whose callbacks consume the chart.

        Examples:
            >>> Plots.save("example.svg", 400, 200, lambda chart: chart.text(200, 100, "Hello"))
        """

        @lru_cache(maxsize=1)
        def raster():
            chart = Plots(width, height)
            draw(chart)
            return chart.image

        if Path(file).suffix.lower() != ".svg":
            raster().save(file)
            return
        chart = Plots(width, height, svg=True)
        draw(chart)
        w, h = chart.width, chart.height
        Path(file).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            'font-family="Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif" dominant-baseline="central" stroke-linejoin="round" stroke-linecap="round">'
            '<rect width="100%" height="100%" fill="white"/>' + "".join(chart.svg) + "</svg>",
            encoding="utf-8",
        )
        owner = getattr(on_plot, "__self__", None)
        for consumer in getattr(owner, "callbacks", {}).get("on_plot_figure", ()):
            consumer(Path(file), chart, raster)

    @staticmethod
    def bars(
        values: list | np.ndarray,
        names: list | dict,
        title: str,
        path: str | Path,
        on_plot: Callable | None = None,
        mean: bool = False,
    ):
        """Plot category counts, per-class IoU or per-dataset metrics."""
        from ultralytics.utils.plotting import colors

        n = len(values)
        width = max(900, min(1400, n * 65 + 140))
        step = (width - 125) / max(n, 1)
        angle = 60 if n > 12 or any(len(str(names[i])) * 12 > step for i in range(n)) else 0
        low = min(0, min(values, default=0))
        peak = max(values, default=0)
        peak = 1 if low == 0 and peak <= 1 else max(peak, 0) * 1.08

        avg = np.mean(values) if mean else None
        radius = min(7, int(step / 4))
        stride = math.ceil(52 / step)

        def draw(chart):
            chart.panel(title, f"Mean {avg:.3f}" if mean else f"{n:,} class{'es' if n != 1 else ''}")
            chart.axes((90, 145, width - 125, 420), None, (low, peak))
            scale = 420 / (peak - low)
            zero = 145 + peak * scale
            for i, v in enumerate(values):
                x = 90 + (i + 0.5) * step
                if v:
                    color = Plots.palette[0] if mean else colors(i)
                    chart.rect(x - 0.38 * step, zero - max(v, 0) * scale, 0.76 * step, abs(v) * scale, color, radius)
                    if n <= 20:
                        label = f"{v:,.0f}" if isinstance(v, (int, np.integer)) else f"{v:.3f}"
                        chart.text(x, zero - v * scale - 14, label, min(19, int(1.6 * step / len(label))))
                if i % stride == 0:
                    label = Plots.shorten(names[i], (13, 9))
                    chart.text(x, 587, label, 18, "end" if angle else "middle", angle=angle)
            if mean:
                y = zero - avg * scale
                chart.line([(90, y), (width - 35, y)], Plots.ink, 2)

        Plots.save(path, width, 740 if angle else 630, draw, on_plot)
        if on_plot:
            on_plot(path)
