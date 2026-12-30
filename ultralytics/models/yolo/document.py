# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import html as html_lib
import math
import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.ocr import _half_sd
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import nms, ops
from ultralytics.utils.torch_utils import TORCH_1_10, TORCH_2_0, smart_inference_mode

LAYOUT_TYPES: dict[int, str] = {
    0: "caption",
    1: "footnote",
    2: "formula",
    3: "list_item",
    4: "page_footer",
    5: "page_header",
    6: "picture",
    7: "section_header",
    8: "table",
    9: "text",
    10: "title",
}
_PROSE_TYPES = frozenset({"caption", "footnote", "list_item", "section_header", "text", "title"})
_FLOAT_TYPES = frozenset({"picture", "table"})
_OMIT_MD_TYPES = frozenset({"page_header", "page_footer"})
_TABLE_BUCKETS = ((640, 640), (896, 448), (448, 896), (1280, 320), (320, 1280))
_FORMULA_BUCKETS = ((64, 256), (64, 512), (96, 512), (96, 768), (128, 512), (160, 640), (256, 640))
_SPACING_TOKS = frozenset({"\\!", "\\ ", "\\;", "\\,", "\\:", "\\quad", "\\qquad", "~", " ", "\\", "&"})
_HEADING_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,4})\b")
_LIST_PREFIX_RE = re.compile(r"^([-*•]|\d+[.)])\s")
_LATEX_TOK_RE = re.compile(
    r"\\(begin|end)\{([A-Za-z*]+)\}|\\left(?![A-Za-z])|\\right(?![A-Za-z])"
    r"|\\\\(?:\s*\[[^\]]*\])?|\\\{|\\\}|\\&|&|[{}]"
)
_LATEX_TEXT_CMDS = ("\\text", "\\textrm", "\\textbf", "\\textit", "\\texttt", "\\mbox", "\\hbox")
_LATEX_ALIASES = {"\\bm": "\\boldsymbol", "\\mathscr": "\\mathcal", "\\coloneqq": ":=", "\\eqqcolon": "=:"}
_LATEX_ALIAS_RE = re.compile(r"(?:\\bm|\\mathscr|\\coloneqq|\\eqqcolon)(?![A-Za-z])")
_MATH_IN_TEXT_RE = re.compile(
    r"\\(?:frac|tfrac|dfrac|sqrt|sum|prod|int|oint|times|cdot|pm|mp|div|le|leq|leqslant|ge|geq|geqslant|ne|neq|approx|"
    r"equiv|sim|simeq|cong|to|rightarrow|leftarrow|Rightarrow|Leftarrow|leftrightarrow|Leftrightarrow|mapsto|infty|"
    r"alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|"
    r"upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega|partial|nabla|in|"
    r"notin|ni|subset|subseteq|supset|supseteq|cup|cap|setminus|colon|textstyle|displaystyle|scriptstyle|ldots|cdots|"
    r"vdots|ddots|mathbf|mathrm|mathbb|mathcal|mathit|mathsf|mathtt|mathfrak|boldsymbol|hat|widehat|tilde|widetilde|"
    r"bar|vec|overline|underline|overbrace|underbrace|triangle|angle|perp|parallel|circ|bullet|star|ast|oplus|otimes|"
    r"lceil|rceil|lfloor|rfloor|langle|rangle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|left|right|lim|sin|cos|tan|log|ln|"
    r"exp|max|min|sup|inf|det|dim|ker|deg|gcd|Pr|forall|exists|neg|land|lor|top|bot|vdash|models|propto|mid|nmid|ell|"
    r"hbar|Re|Im|wp|aleph|emptyset|varnothing|dagger|ddagger|dots|quad|qquad|!|,|;|:)(?![A-Za-z])"
)


def _is_cjk(ch: str) -> bool:
    """Return True if a character is CJK ideograph, Kana, or CJK punctuation."""
    return (
        ("\u4e00" <= ch <= "\u9fff")
        or ("\u3040" <= ch <= "\u30ff")
        or ("\u3000" <= ch <= "\u303f")
        or ("\uff00" <= ch <= "\uffef")
    )


def _join_tokens(tokens: list[str]) -> str:
    """Join word tokens omitting spaces between adjacent CJK characters."""
    tokens = [t for t in tokens if t]
    if not tokens:
        return ""
    out = [tokens[0]]
    for t in tokens[1:]:
        out.append(t if _is_cjk(out[-1][-1]) and _is_cjk(t[0]) else f" {t}")
    return "".join(out)


def _is_vertical_cjk(words: list[dict[str, Any]]) -> bool:
    """Detect predominantly vertical CJK pages from character composition and word aspect ratios."""
    text = "".join(w.get("text", "") for w in words)
    if not text or sum(("\u4e00" <= ch <= "\u9fff") or ("\u3040" <= ch <= "\u30ff") for ch in text) / len(text) < 0.5:
        return False
    ratios = [
        bh / bw
        for w in words
        if len(w.get("text", "").strip()) >= 2
        and (p := np.asarray(w["polygon"], dtype=np.float32)) is not None
        and (bw := float(np.ptp(p[:, 0]))) > 1.0
        and (bh := float(np.ptp(p[:, 1]))) > 1.0
    ]
    return len(ratios) >= 5 and float(np.median(ratios)) >= 2.0


def _interval_overlap(ivs_a: list[tuple[float, float]], ivs_b: list[tuple[float, float]]) -> float:
    """Compute total 1D overlap length between two unions of intervals."""

    def _merge(ivs: list[tuple[float, float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for a, b in sorted((float(a), float(b)) for a, b in ivs if b > a):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    ma, mb, i, j, tot = _merge(ivs_a), _merge(ivs_b), 0, 0, 0.0
    while i < len(ma) and j < len(mb):
        lo, hi = max(ma[i][0], mb[j][0]), min(ma[i][1], mb[j][1])
        tot += max(0.0, hi - lo)
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _reading_order(boxes: list[list[float]], h: float, floats: frozenset[int], is_vert: bool = False) -> list[int]:
    """Order layout blocks into multi-column reading order (supports vertical CJK via coordinate transform)."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    if is_vert:
        return _reading_order([[-b[2], b[1], -b[0], b[3]] for b in boxes], h, floats, is_vert=False)

    h, e = max(float(h), 4.0), 0.5 * max(float(h), 4.0)

    def sides(ids: list[int], x: float) -> tuple[list[int], list[int]]:
        left = [i for i in ids if boxes[i][2] <= x + e]
        ls = set(left)
        return left, [i for i in ids if i not in ls and boxes[i][0] >= x - e]

    def row_sort(ids: list[int]) -> list[int]:
        rows: list[tuple[float, float, list[int]]] = []
        for i in sorted(ids, key=lambda idx: (boxes[idx][1], boxes[idx][0])):
            x1, y1, x2, y2 = boxes[i]
            wi = max(1.0, x2 - x1)
            if (
                rows
                and (min(y2, rows[-1][1]) - max(y1, rows[-1][0]))
                > 0.5 * min(max(1.0, y2 - y1), max(1.0, rows[-1][1] - rows[-1][0]))
                and not any(
                    (min(x2, boxes[j][2]) - max(x1, boxes[j][0])) > 0.3 * min(wi, max(1.0, boxes[j][2] - boxes[j][0]))
                    for j in rows[-1][2]
                )
            ):
                rows[-1][2].append(i)
                if i not in floats:
                    rows[-1] = (min(rows[-1][0], y1), max(rows[-1][1], y2), rows[-1][2])
            else:
                rows.append((y1, y2, [i]))
        return [idx for _, _, rids in rows for idx in sorted(rids, key=lambda k: boxes[k][0])]

    def rec(ids: list[int]) -> list[int]:
        if len(ids) <= 1:
            return list(ids)
        nf = [i for i in ids if i not in floats] or ids
        best_x = best_x_clean = None
        best_f = best_f_clean = 0.0
        for x in sorted({boxes[i][2] for i in ids}):
            l_nf, r_nf = sides(nf, x)
            if l_nf and r_nf and any((boxes[i][3] - boxes[i][1]) > 2.2 * h for i in l_nf + r_nf):
                f = _interval_overlap(
                    [(boxes[i][1], boxes[i][3]) for i in l_nf], [(boxes[i][1], boxes[i][3]) for i in r_nf]
                )
                if f > best_f:
                    best_f, best_x = f, x
            l_all, r_all = sides(ids, x)
            if (
                l_all
                and r_all
                and len(l_all) + len(r_all) == len(ids)
                and any((boxes[i][3] - boxes[i][1]) > 2.2 * h for i in l_all + r_all)
            ):
                f_all = _interval_overlap(
                    [(boxes[i][1], boxes[i][3]) for i in l_all], [(boxes[i][1], boxes[i][3]) for i in r_all]
                )
                if f_all > best_f_clean:
                    best_f_clean, best_x_clean = f_all, x

        if best_x_clean is not None and best_f_clean >= 3.0 * h:
            left, right = sides(ids, best_x_clean)
            return rec(left) + rec(right)

        ys = sorted((boxes[i][1], boxes[i][3], i) for i in ids)
        cur_max, best_cut = ys[0][1], None
        for k in range(1, len(ys)):
            gap = ys[k][0] - cur_max
            if gap > 0.0 and (best_cut is None or gap > best_cut[0]):
                best_cut = (gap, [ys[j][2] for j in range(k)], [ys[j][2] for j in range(k, len(ys))])
            cur_max = max(cur_max, ys[k][1])
        if best_cut is not None:
            return rec(best_cut[1]) + rec(best_cut[2])

        if best_x is not None and best_f >= 3.0 * h:
            left, right = sides(ids, best_x)
            rest = set(left) | set(right)
            crossers = sorted(set(ids) - rest, key=lambda i: 0.5 * (boxes[i][1] + boxes[i][3]))
            if rest and len(left) < len(ids) and len(right) < len(ids):
                out: list[int] = []
                for s in [*crossers, None]:
                    sy = None if s is None else 0.5 * (boxes[s][1] + boxes[s][3])
                    band = {i for i in rest if sy is None or 0.5 * (boxes[i][1] + boxes[i][3]) < sy}
                    if band:
                        out.extend(rec([i for i in left if i in band]) + rec([i for i in right if i in band]))
                        rest -= band
                    if s is not None:
                        out.append(s)
                return out
        return row_sort(ids)

    return rec(list(range(n)))


def blocks_to_markdown(blocks: list[dict[str, Any]]) -> str:
    """Render ordered document blocks as a Markdown string (omitting running page headers and footers).

    Args:
        blocks (list[dict[str, Any]]): Ordered document block dictionaries from `DocumentParser.parse`.

    Returns:
        (str): Formatted Markdown text joined by blank lines.
    """
    parts: list[str] = []
    for b in blocks:
        btype, txt = b["type"], (b.get("text") or "").strip()
        if btype in _OMIT_MD_TYPES:
            continue
        if btype == "table":
            if out := (txt or (b.get("html") or "").strip()):
                parts.append(out)
        elif not txt:
            continue
        elif btype == "formula":
            parts.append(txt if txt.startswith("$$") else f"$$\n{txt}\n$$")
        elif btype == "title":
            parts.extend(f"# {p}" for p in txt.split("\n\n") if p)
        elif btype == "section_header":
            pfx = "#" * max(2, min(6, b.get("level") or 2))
            parts.extend(f"{pfx} {p}" for p in txt.split("\n\n") if p)
        elif btype == "list_item":
            parts.append(txt if _LIST_PREFIX_RE.match(txt) else f"- {txt}")
        elif btype == "caption":
            parts.extend(f"*{p}*" for p in txt.split("\n\n") if p)
        elif btype == "footnote":
            parts.append(f"> {txt}")
        else:
            parts.append(txt)
    return "\n\n".join(parts)


class _BackboneTap(nn.Module):
    """P2/P3/P4 feature extractor cloning the stem and stages 1..6 of a YOLO26-OCR backbone."""

    def __init__(self, ocr_det: nn.Module):
        super().__init__()
        self.stem = deepcopy(ocr_det.stem).float()
        self.layers = nn.ModuleList([deepcopy(ocr_det.det.model[i]).float() for i in range(1, 7)])

    @staticmethod
    def tap(stem: nn.Module, layers: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run stem P1-only path (skipping unused P0 residual blocks) and stages 1..6 to tap `(P2, P3, P4)`."""
        x = F.silu(stem.orig(x)) + stem.to_p1(F.silu(stem.p0_conv(x)))
        feats: dict[int, torch.Tensor] = {}
        for idx, m in enumerate(layers, start=1):
            x = m(x)
            if idx in {2, 4, 6}:
                feats[idx] = x
        return feats[2], feats[4], feats[6]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.tap(self.stem, self.layers, x)


class _AxialBlock(nn.Module):
    """2D axial self-attention block over an (R, C, D) table cell grid."""

    def __init__(self, d: int = 192, nhead: int = 6):
        super().__init__()
        self.row_norm = nn.LayerNorm(d)
        self.row_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.col_norm = nn.LayerNorm(d)
        self.col_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = self.row_norm(x)
        x = x + self.row_attn(xr, xr, xr, need_weights=False)[0]
        xc = self.col_norm(x.transpose(0, 1))
        x = x + self.col_attn(xc, xc, xc, need_weights=False)[0].transpose(0, 1)
        return x + self.ff(x)


class _TableNet(nn.Module):
    """Parallel 1D-split and 2D-axial edge-merge table structure recognition network."""

    def __init__(self, cfg: dict[str, Any], ocr_det: nn.Module):
        super().__init__()
        d = self.d = int(cfg.get("d", 192))
        self.thresh = float(cfg.get("thresh", 0.50))
        self.min_dist = int(cfg.get("min_dist", 2))
        self.edge_thresh = float(cfg.get("edge_thresh", 0.50))

        self.backbone = _BackboneTap(ocr_det)
        sd = cfg["state_dict"]
        c2, c3, c4 = sd["lat2.weight"].shape[1], sd["lat3.weight"].shape[1], sd["lat4.weight"].shape[1]
        self.lat2, self.lat3, self.lat4 = nn.Conv2d(c2, d, 1), nn.Conv2d(c3, d, 1), nn.Conv2d(c4, d, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(d, d, 3, 1, 1, bias=False),
            nn.GroupNorm(16, d),
            nn.SiLU(inplace=True),
            nn.Conv2d(d, d, 3, 1, 1, bias=False),
            nn.GroupNorm(16, d),
            nn.SiLU(inplace=True),
        )
        enc_kw = {"enable_nested_tensor": False} if TORCH_2_0 else {}

        def _enc() -> nn.TransformerEncoder:
            return nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d, nhead=6, dim_feedforward=d * 2, activation="gelu", batch_first=True, norm_first=True
                ),
                num_layers=2,
                **enc_kw,
            )

        self.row_proj, self.row_tf, self.row_head, self.row_off = (
            nn.Linear(2 * d, d),
            _enc(),
            nn.Linear(d, 1),
            nn.Linear(d, 1),
        )
        self.col_proj, self.col_tf, self.col_head, self.col_off = (
            nn.Linear(2 * d, d),
            _enc(),
            nn.Linear(d, 1),
            nn.Linear(d, 1),
        )
        self.pos_y, self.pos_x = nn.Parameter(torch.zeros(1, d, 320)), nn.Parameter(torch.zeros(1, d, 320))
        self.cell_proj = nn.Sequential(nn.Linear(d * 8 + 4, d), nn.LayerNorm(d), nn.SiLU(inplace=True))
        self.axial = nn.ModuleList([_AxialBlock(d, nhead=6) for _ in range(3)])
        self.left_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.up_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.load_state_dict(sd, strict=True)

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize TableNet configuration and FP16 weights."""
        return {
            "d": self.d,
            "thresh": self.thresh,
            "min_dist": self.min_dist,
            "edge_thresh": self.edge_thresh,
            "state_dict": _half_sd(self.state_dict()),
        }

    @staticmethod
    def _decode_1d_splits(
        probs: np.ndarray,
        offsets: np.ndarray,
        thresh: float,
        min_dist: int,
        lo: float,
        hi: float,
        plateau: bool = False,
    ) -> list[float]:
        """Decode 1D split peaks (and optional wide whitespace corridors for columns) into [0, 1] boundaries."""
        n = len(probs)
        margin = max(0.008 * (hi - lo), 1.0 / max(n - 1, 1))
        i_lo, i_hi = max(1, math.ceil((lo + margin) * (n - 1))), min(n - 2, math.floor((hi - margin) * (n - 1)))
        peaks: list[int] = []
        for i in range(i_lo, i_hi + 1):
            if probs[i] >= thresh and probs[i] >= probs[i - 1] and probs[i] >= probs[i + 1]:
                if not peaks or (i - peaks[-1]) >= min_dist:
                    peaks.append(i)
                elif probs[i] > probs[peaks[-1]]:
                    peaks[-1] = i
        cands = [p + float(np.clip(offsets[p], -0.5, 0.5)) for p in peaks]
        if plateau:
            i = i_lo
            while i <= i_hi:
                if probs[i] >= 0.12:
                    j = i
                    while j <= i_hi and probs[j] >= 0.12:
                        j += 1
                    if not any(i - 2 <= p <= j + 1 for p in peaks) and (mass := float(probs[i:j].sum())) >= 2.0:
                        cands.append(float((np.arange(i, j, dtype=np.float64) * probs[i:j]).sum() / mass))
                    i = j
                else:
                    i += 1
        bounds = [float(lo)]
        for pos in sorted(cands):
            if (b := float(np.clip(pos / (n - 1), lo + margin * 0.5, hi - margin * 0.5))) > bounds[-1] + 1e-4:
                bounds.append(b)
        return [*bounds, float(hi)]

    @staticmethod
    def _parse_spans(grid: list[list[str]]) -> list[list[tuple[int, int, int, int]]]:
        """Repair OTSL token grid into valid non-overlapping rectangular (row, col, rowspan, colspan) cells."""
        R, C = len(grid), len(grid[0]) if grid else 0
        claimed = [[False] * C for _ in range(R)]
        rows_cells = []
        for r in range(R):
            row_c = []
            for c in range(C):
                if claimed[r][c]:
                    continue
                cs = 1
                while c + cs < C and not claimed[r][c + cs] and grid[r][c + cs] == "lcel":
                    cs += 1
                rs = 1
                while r + rs < R and all(
                    not claimed[r + rs][cc]
                    and (
                        grid[r + rs][cc] in ("ucel", "xcel")
                        if cc == c
                        else grid[r + rs][cc] in ("xcel", "ucel", "lcel")
                    )
                    for cc in range(c, c + cs)
                ):
                    rs += 1
                for rr in range(r, r + rs):
                    for cc in range(c, c + cs):
                        claimed[rr][cc] = True
                row_c.append((r, c, rs, cs))
            rows_cells.append(row_c)
        return rows_cells

    @smart_inference_mode()
    def predict(
        self, crop_bgr: np.ndarray, crop_xyxy: tuple[float, float, float, float], words: list[dict[str, Any]]
    ) -> tuple[str | None, str]:
        """Predict table grid structure and render `(html, markdown)` populated with OCR words."""
        H, W = crop_bgr.shape[:2]
        if H < 4 or W < 4:
            return None, ""
        log_ar = math.log(max(W, 1) / max(H, 1))
        wt, ht = min(_TABLE_BUCKETS, key=lambda wh: abs(math.log(wh[0] / wh[1]) - log_ar))
        sc = min(wt / max(W, 1), ht / max(H, 1))
        nw, nh = max(1, round(W * sc)), max(1, round(H * sc))
        rgb = np.ascontiguousarray(crop_bgr[..., ::-1])
        pad_l, pad_t = (wt - nw) // 2, (ht - nh) // 2
        canvas = np.empty((ht, wt, 3), dtype=np.uint8)
        canvas[:] = np.median(rgb[:4].reshape(-1, 3), axis=0).astype(np.uint8)
        canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = np.asarray(
            Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.uint8
        )

        dev, dt = self.lat2.weight.device, self.lat2.weight.dtype
        p2, p3, p4 = self.backbone(
            torch.from_numpy(canvas.transpose(2, 0, 1))[None].to(device=dev, dtype=dt) * (1.0 / 255.0)
        )
        fh, fw = p2.shape[-2:]
        fm = self.fuse(
            self.lat2(p2)
            + F.interpolate(self.lat3(p3), size=(fh, fw), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat4(p4), size=(fh, fw), mode="bilinear", align_corners=False)
        )
        r_seq = self.row_tf(
            self.row_proj(torch.cat([fm.mean(3), fm.amax(3)], 1).transpose(1, 2))
            + F.interpolate(self.pos_y, size=fh, mode="linear", align_corners=False).transpose(1, 2)
        )
        c_seq = self.col_tf(
            self.col_proj(torch.cat([fm.mean(2), fm.amax(2)], 1).transpose(1, 2))
            + F.interpolate(self.pos_x, size=fw, mode="linear", align_corners=False).transpose(1, 2)
        )
        splits = (
            torch.cat(
                [
                    torch.sigmoid(self.row_head(r_seq).squeeze(-1)[0].float()),
                    torch.tanh(self.row_off(r_seq).squeeze(-1)[0].float()) * 0.5,
                    torch.sigmoid(self.col_head(c_seq).squeeze(-1)[0].float()),
                    torch.tanh(self.col_off(c_seq).squeeze(-1)[0].float()) * 0.5,
                ]
            )
            .cpu()
            .numpy()
        )
        rb_lb = self._decode_1d_splits(
            splits[:fh], splits[fh : 2 * fh], self.thresh, self.min_dist, pad_t / ht, (pad_t + nh) / ht
        )
        cb_lb = self._decode_1d_splits(
            splits[2 * fh : 2 * fh + fw],
            splits[2 * fh + fw :],
            self.thresh,
            self.min_dist,
            pad_l / wt,
            (pad_l + nw) / wt,
            plateau=True,
        )

        R, C = len(rb_lb) - 1, len(cb_lb) - 1
        if C <= 1:
            return None, ""

        from torchvision.ops import roi_align

        dx, dy = max(1.0, 0.012 * fw), max(1.0, 0.012 * fh)
        boxes, l_boxes, t_boxes, coords = [], [], [], []
        for r in range(R):
            ry1, ry2 = rb_lb[r], rb_lb[r + 1]
            fy1, fy2 = ry1 * fh, max(ry2 * fh, ry1 * fh + 0.5)
            for c in range(C):
                cx1, cx2 = cb_lb[c], cb_lb[c + 1]
                fx1, fx2 = cx1 * fw, max(cx2 * fw, cx1 * fw + 0.5)
                boxes.append([0.0, fx1, fy1, fx2, fy2])
                l_boxes.append([0.0, max(0.0, fx1 - dx), fy1, min(float(fw), fx1 + dx), fy2])
                t_boxes.append([0.0, fx1, max(0.0, fy1 - dy), fx2, min(float(fh), fy1 + dy)])
                coords.append([cx1, ry1, cx2, ry2])

        f32 = fm.float()
        pooled = (
            roi_align(f32, torch.tensor(boxes, device=dev, dtype=torch.float32), (2, 2), aligned=True).to(dt).flatten(1)
        )
        l_strip = (
            roi_align(f32, torch.tensor(l_boxes, device=dev, dtype=torch.float32), (2, 1), aligned=True)
            .to(dt)
            .flatten(1)
        )
        t_strip = (
            roi_align(f32, torch.tensor(t_boxes, device=dev, dtype=torch.float32), (1, 2), aligned=True)
            .to(dt)
            .flatten(1)
        )
        grid_f = self.cell_proj(
            torch.cat([pooled, l_strip, t_strip, torch.tensor(coords, device=dev, dtype=dt)], -1)
        ).view(R, C, self.d)
        for blk in self.axial:
            grid_f = blk(grid_f)

        left_nb = torch.cat([torch.zeros_like(grid_f[:, :1, :]), grid_f[:, :-1, :]], dim=1)
        up_nb = torch.cat([torch.zeros_like(grid_f[:1, :, :]), grid_f[:-1, :, :]], dim=0)
        ml, mu = (
            (
                torch.sigmoid(
                    torch.stack(
                        [
                            self.left_edge_head(torch.cat([grid_f, left_nb, l_strip.view(R, C, -1)], -1)).squeeze(-1),
                            self.up_edge_head(torch.cat([grid_f, up_nb, t_strip.view(R, C, -1)], -1)).squeeze(-1),
                        ]
                    ).float()
                )
                >= self.edge_thresh
            )
            .cpu()
            .numpy()
        )
        grid = [
            [
                "xcel"
                if c > 0 and ml[r, c] and r > 0 and mu[r, c]
                else "lcel"
                if c > 0 and ml[r, c]
                else "ucel"
                if r > 0 and mu[r, c]
                else "fcel"
                for c in range(C)
            ]
            for r in range(R)
        ]
        rb = [0.0, *(float(np.clip((b * ht - pad_t) / max(nh, 1), 0.005, 0.995)) for b in rb_lb[1:-1]), 1.0]
        cb = [0.0, *(float(np.clip((b * wt - pad_l) / max(nw, 1), 0.005, 0.995)) for b in cb_lb[1:-1]), 1.0]
        return self._render_table(self._parse_spans(grid), rb, cb, crop_xyxy, words)

    @staticmethod
    def _render_table(
        rows_cells: list[list[tuple[int, int, int, int]]],
        rb: list[float],
        cb: list[float],
        crop_xyxy: tuple[float, float, float, float],
        words: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Assign OCR words to grid cells and render `(html, markdown)`."""
        if not rows_cells:
            return "<table></table>", ""
        x1, y1, x2, y2 = crop_xyxy
        W, H = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        col_xs = [x1 + b * W for b in cb[1:-1]]
        cells = [
            {
                "rs": rs,
                "cs": cs,
                "box": (
                    x1 + cb[c] * W,
                    y1 + rb[r] * H,
                    x1 + cb[min(c + cs, len(cb) - 1)] * W,
                    y1 + rb[min(r + rs, len(rb) - 1)] * H,
                ),
                "words": [],
            }
            for row_c in rows_cells
            for r, c, rs, cs in row_c
        ]
        has_span = any(c["rs"] > 1 or c["cs"] > 1 for c in cells)

        tab_words = []
        for wi, w in enumerate(words):
            poly = np.asarray(w["polygon"], dtype=np.float32)
            wx1, wy1, wx2, wy2 = (
                float(poly[:, 0].min()),
                float(poly[:, 1].min()),
                float(poly[:, 0].max()),
                float(poly[:, 1].max()),
            )
            wy_mid = 0.5 * (wy1 + wy2)
            if not ((x1 - 4) <= 0.5 * (wx1 + wx2) <= (x2 + 4) and (y1 - 4) <= wy_mid <= (y2 + 4)):
                continue
            txt, w_box, w_line = w.get("text", ""), wx2 - wx1, w.get("line")
            if len(txt) >= 2 and w_box > 4.0:
                row_xs = sorted(
                    {c["box"][2] for c in cells if c["box"][1] <= wy_mid <= c["box"][3] and c["box"][2] < x2 - 2.0}
                )
                margin = max(4.0, min(0.25 * w_box, 1.15 * w_box / len(txt)))
                cuts = [sx for sx in (row_xs or col_xs) if (sx - wx1) >= margin and (wx2 - sx) >= margin]
            else:
                cuts = []
            if cuts:
                pts, pos_c = [wx1, *sorted(cuts), wx2], 0
                for pi in range(len(pts) - 1):
                    if pos_c >= len(txt):
                        break
                    if pi == len(pts) - 2:
                        end_c = len(txt)
                    else:
                        end_c = max(
                            pos_c + 1,
                            min(len(txt) - 1, pos_c + round((pts[pi + 1] - pts[pi]) / w_box * len(txt))),
                        )
                        for off in (0, -1, 1, -2, 2):
                            if pos_c < end_c + off < len(txt) and txt[end_c + off].isspace():
                                end_c += off
                                break
                    if seg := txt[pos_c:end_c].strip():
                        tab_words.append((pts[pi], wy1, pts[pi + 1], wy2, seg, wi, w_line))
                    pos_c = end_c
            else:
                tab_words.append((wx1, wy1, wx2, wy2, txt, wi, w_line))

        for wx1, wy1, wx2, wy2, txt, wi, w_line in tab_words:
            wa = max(1.0, (wx2 - wx1) * (wy2 - wy1))
            best_ci, best_ov = -1, 0.0
            for ci, cell in enumerate(cells):
                bx1, by1, bx2, by2 = cell["box"]
                if (
                    ov := (max(0.0, min(wx2, bx2) - max(wx1, bx1)) * max(0.0, min(wy2, by2) - max(wy1, by1))) / wa
                ) > best_ov:
                    best_ov, best_ci = ov, ci
            if best_ci >= 0:
                cells[best_ci]["words"].append((wx1, wy1, wx2, wy2, txt, wi, w_line))

        html_out, md_rows, ci = ["<table>"], [], 0
        for row_c in rows_cells:
            html_out.append("<tr>")
            md_r: list[str] = []
            for _ in row_c:
                cell, ci = cells[ci], ci + 1
                ws = cell["words"]
                if not ws:
                    cell_txt = ""
                elif all(w[6] is not None for w in ws):
                    by_line: dict[int, list] = {}
                    for w in ws:
                        by_line.setdefault(int(w[6]), []).append(w)
                    cell_txt = _join_tokens([_join_tokens([w[4] for w in lw]) for _, lw in sorted(by_line.items())])
                else:
                    lh = float(np.median([max(2.0, w[3] - w[1]) for w in ws]))
                    lines: list[tuple[float, list]] = []
                    for w in sorted(ws, key=lambda w: (0.5 * (w[1] + w[3]), w[5])):
                        wy = 0.5 * (w[1] + w[3])
                        if lines and abs(wy - lines[-1][0]) <= 0.5 * lh:
                            ly, lw = lines[-1]
                            lw.append(w)
                            lines[-1] = ((ly * (len(lw) - 1) + wy) / len(lw), lw)
                        else:
                            lines.append((wy, [w]))
                    cell_txt = _join_tokens(
                        [_join_tokens([w[4] for w in sorted(lw, key=lambda w: w[5])]) for _, lw in lines]
                    )
                attrs = (f' colspan="{cell["cs"]}"' if cell["cs"] > 1 else "") + (
                    f' rowspan="{cell["rs"]}"' if cell["rs"] > 1 else ""
                )
                html_out.append(f"<td{attrs}>{html_lib.escape(cell_txt)}</td>")
                md_r.append(cell_txt.replace("|", "\\|").replace("\n", " "))
            html_out.append("</tr>")
            md_rows.append(md_r)
        html_str = "".join([*html_out, "</table>"])
        if not has_span and md_rows and md_rows[0]:
            ncols = max(len(r) for r in md_rows)
            norm = [r + [""] * (ncols - len(r)) for r in md_rows]
            md_str = "\n".join(
                [
                    "| " + " | ".join(norm[0]) + " |",
                    "| " + " | ".join(["---"] * ncols) + " |",
                    *("| " + " | ".join(r) + " |" for r in norm[1:]),
                ]
            )
        else:
            md_str = html_str
        return html_str, md_str


class _CachedDecoderLayer(nn.Module):
    """Pre-LN Transformer decoder layer with self-KV and pre-projected cross-KV caching."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int):
        super().__init__()
        self.nhead, self.head_dim = nhead, d_model // nhead
        self.norm1, self.self_qkv, self.self_out = (
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 3 * d_model),
            nn.Linear(d_model, d_model),
        )
        self.norm2, self.cross_q, self.cross_kv, self.cross_out = (
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.Linear(d_model, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(0.0), nn.Linear(dim_ff, d_model), nn.Dropout(0.0)
        )

    def project_memory(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.cross_kv(mem).view(mem.shape[0], mem.shape[1], 2, self.nhead, self.head_dim)
        return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

    def _sdpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if hasattr(F, "scaled_dot_product_attention"):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        scores = q @ k.transpose(-2, -1) * (self.head_dim**-0.5)
        return (scores.masked_fill(~mask, float("-inf")) if mask is not None else scores).softmax(-1) @ v

    def forward_step(
        self,
        x: torch.Tensor,
        mem_kv: tuple[torch.Tensor, torch.Tensor],
        cache: tuple[torch.Tensor, torch.Tensor] | None,
        mem_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, _, D = x.shape
        qkv = self.self_qkv(self.norm1(x)).view(B, 1, 3, self.nhead, self.head_dim)
        q, kn, vn = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        k, v = (torch.cat([cache[0], kn], 2), torch.cat([cache[1], vn], 2)) if cache is not None else (kn, vn)
        x = x + self.self_out(self._sdpa(q, k, v).transpose(1, 2).reshape(B, 1, D))
        cq = self.cross_q(self.norm2(x)).view(B, 1, self.nhead, self.head_dim).transpose(1, 2)
        x = x + self.cross_out(self._sdpa(cq, mem_kv[0], mem_kv[1], mem_mask).transpose(1, 2).reshape(B, 1, D))
        return x + self.ffn(self.norm3(x)), (k, v)


class _FormulaNet(nn.Module):
    """Display formula LaTeX recognizer sharing the frozen YOLO26-OCR backbone with zero duplicated weights."""

    PAD, BOS, EOS = 0, 1, 2

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.vocab: list[str] = list(cfg["vocab"])
        d = self.d_model = int(cfg["d_model"])
        self.nhead, self.enc_layers, self.dec_layers_n = (
            int(cfg["nhead"]),
            int(cfg["enc_layers"]),
            int(cfg["dec_layers"]),
        )
        self.dim_ff, self.max_seq_len = int(cfg["dim_ff"]), int(cfg.get("max_seq_len", 320))

        sd = dict(cfg["state_dict"])
        c2 = sd["p2_down.0.weight"].shape[1]
        c3 = sd["p3_proj.0.weight"].shape[1]
        c4 = sd["p4_proj.0.weight"].shape[1]
        self.p2_down = nn.Sequential(
            nn.Conv2d(c2, 128, 3, 2, 1, bias=False), nn.GroupNorm(16, 128), nn.SiLU(inplace=True)
        )
        self.p3_proj = nn.Sequential(nn.Conv2d(c3, 192, 1, bias=False), nn.GroupNorm(16, 192), nn.SiLU(inplace=True))
        self.p4_proj = nn.Sequential(nn.Conv2d(c4, 128, 1, bias=False), nn.GroupNorm(16, 128), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(448, d, 3, padding=1, bias=False),
            nn.GroupNorm(24 if d % 24 == 0 else 32, d),
            nn.SiLU(inplace=True),
        )
        enc_kw = {"enable_nested_tensor": False} if TORCH_2_0 else {}
        self.vis_enc = (
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=self.nhead,
                    dim_feedforward=self.dim_ff,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=self.enc_layers,
                **enc_kw,
            )
            if self.enc_layers > 0
            else nn.Identity()
        )
        self.vis_norm = nn.LayerNorm(d)
        self.tok_emb, self.pos_emb = (
            nn.Embedding(len(self.vocab), d, padding_idx=self.PAD),
            nn.Embedding(self.max_seq_len, d),
        )
        self.dec_layers = nn.ModuleList(
            [_CachedDecoderLayer(d, self.nhead, self.dim_ff) for _ in range(self.dec_layers_n)]
        )
        self.dec_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, len(self.vocab), bias=False)
        self.lm_head.weight = self.tok_emb.weight
        sd["lm_head.weight"] = sd["tok_emb.weight"]
        self.load_state_dict(sd, strict=True)
        self._spacing_ids = frozenset(i for i, t in enumerate(self.vocab) if t in _SPACING_TOKS)

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize FormulaNet configuration, vocabulary, and FP16 weights (excluding tied lm_head)."""
        return {
            "vocab": list(self.vocab),
            "d_model": self.d_model,
            "nhead": self.nhead,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers_n,
            "dim_ff": self.dim_ff,
            "max_seq_len": self.max_seq_len,
            "state_dict": _half_sd({k: v for k, v in self.state_dict().items() if k != "lm_head.weight"}),
        }

    def _decode_ids(self, ids: list[int]) -> str:
        """Decode structural LaTeX token IDs with lossless UTF-8 byte fallback."""
        parts, buf = [], bytearray()
        for tid in ids:
            if tid in {self.BOS, self.PAD}:
                continue
            if tid == self.EOS:
                break
            if 3 <= tid < 259:
                buf.append(tid - 3)
            else:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if 0 <= tid < len(self.vocab):
                    parts.append(self.vocab[tid])
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return self._balance_latex("".join(parts).strip())

    @staticmethod
    def _extract_braced(s: str, start: int) -> tuple[str, int] | None:
        """Return `(inner_text, end_index)` for a balanced `{...}` group starting at `start`."""
        if start >= len(s) or s[start] != "{":
            return None
        depth, i = 0, start
        while i < len(s):
            if s[i] == "\\" and i + 1 < len(s):
                i += 2
                continue
            depth += (s[i] == "{") - (s[i] == "}")
            if depth == 0:
                return s[start + 1 : i], i + 1
            i += 1
        return None

    @classmethod
    def _sanitize_text_blocks(cls, s: str, unwrap_all: bool = False) -> str:
        r"""Fix math commands, bare subscripts/superscripts, stray `$`, and nested `\text` inside `\text{...}`."""
        out, i, n = [], 0, len(s)
        while i < n:
            cmd = next(
                (c for c in _LATEX_TEXT_CMDS if s.startswith(c, i) and i + len(c) < n and s[i + len(c)] == "{"), None
            )
            if cmd and (res := cls._extract_braced(s, i + len(cmd))) is not None:
                inner, end_i = res
                if unwrap_all:
                    out.append(cls._sanitize_text_blocks(inner, unwrap_all=True))
                else:
                    segs = re.split(r"(?<!\\)\$", inner)
                    if (len(segs) - 1) % 2 == 1:
                        inner = "".join(segs)
                        segs = [inner]
                    needs_math = any(
                        si % 2 == 0
                        and (
                            _MATH_IN_TEXT_RE.search(seg)
                            or re.search(r"(?<!\\)[_^&]|(?<!\\)\\\{|\\\}|\\\\", seg)
                            or "\\text" in seg
                        )
                        for si, seg in enumerate(segs)
                    )
                    if needs_math:
                        clean = cls._sanitize_text_blocks("".join(segs), unwrap_all=True)
                        clean = re.sub(r"\\text(?:rm|bf|it|tt)?(?![A-Za-z{])", "", clean)
                        out.append(re.sub(r"([^\x00-\x7f]+)", r"\\text{\1}", clean))
                    else:
                        out.append(f"{cmd}{{{inner}}}")
                i = end_i
                continue
            if not unwrap_all and s[i] == "$" and (i == 0 or s[i - 1] != "\\"):
                i += 1
                continue
            out.append(s[i])
            i += 1
        return "".join(out)

    @classmethod
    def _balance_latex(cls, s: str) -> str:
        """Close truncated braces, delimiters, and environments and repair common LaTeX compile faults."""
        if not s:
            return s
        s = re.sub(r"\\(?:begin|end|hspace|vspace)\{[^}]*$", "", s)
        s = re.sub(
            r"(?:\\(?:left|right|end|begin|[bB]ig{1,2}[lrm]?|math[a-z]+|text[a-z]*|boldsymbol|sqrt|"
            r"overline|underline|widehat|widetilde|hat|tilde|bar|vec)|\^|_|\\)+\s*(?=$|\\right\.|\\end\{)",
            "",
            s,
        ).strip()
        if not s:
            return s
        s = _LATEX_ALIAS_RE.sub(lambda m: _LATEX_ALIASES[m.group(0)], s)

        stack: list[list[Any]] = [["", 0, False]]
        has_top_align = False

        def _fix_env(m: re.Match[str]) -> str:
            nonlocal has_top_align
            tok = m.group(0)
            if tok in {"\\{", "\\}", "\\&"}:
                return tok
            if tok == "{":
                stack.append(["{", 0, s[max(0, m.start() - 12) : m.start()].rstrip().endswith("\\substack")])
                return tok
            if tok == "}":
                if len(stack) > 1 and stack[-1][0] == "{":
                    _, lr, _ = stack.pop()
                    return (" \\right." * lr) + tok
                return ""
            if tok == "\\left":
                stack[-1][1] += 1
                return tok
            if tok == "\\right":
                if stack[-1][1] > 0:
                    stack[-1][1] -= 1
                    return tok
                return "\\left. \\right"
            if tok == "&" or tok.startswith("\\\\"):
                prefix = ""
                while len(stack) > 1 and stack[-1][0] == "{" and not stack[-1][2]:
                    _, lr, _ = stack.pop()
                    prefix += (" \\right." * lr) + "}"
                if len(stack) == 1:
                    has_top_align = True
                lr = stack[-1][1]
                return prefix + ((" \\right." * lr) + f" {tok} " + ("\\left. " * lr) if lr > 0 else tok)
            if m.group(1) == "begin":
                stack.append([m.group(2), 0, False])
                return tok
            end_env = m.group(2)
            if any(st[0] == end_env for st in stack[1:]):
                prefix = ""
                while len(stack) > 1 and stack[-1][0] != end_env:
                    env, lr, _ = stack.pop()
                    prefix += (" \\right." * lr) + ("}" if env == "{" else f" \\end{{{env}}}")
                _, lr, _ = stack.pop()
                return prefix + (" \\right." * lr) + tok
            return ""

        s = _LATEX_TOK_RE.sub(_fix_env, s)
        while len(stack) > 1:
            env, lr, _ = stack.pop()
            s += (" \\right." * lr) + ("}" if env == "{" else f" \\end{{{env}}}")
        if stack[0][1] > 0:
            s += " \\right." * stack[0][1]

        s = cls._sanitize_text_blocks(s)
        s = re.sub(r"\\math(?:bb|cal|bf|rm|it|sf)\{\\text\{([^{}]*)\}\}", r"\\text{\1}", s)
        s = re.sub(r"\\(?:hspace|vspace)\{[-+0-9.]*\}", "", s)

        def _missing_arg(p: int) -> bool:
            return (
                p >= len(s)
                or s[p] in ("}", "&")
                or s.startswith(("\\end{", "\\\\"), p)
                or (s.startswith("\\right", p) and not s[p + 6 : p + 7].isalpha())
            )

        for cmd in (
            "\\frac",
            "\\tfrac",
            "\\dfrac",
            "\\binom",
            "\\tbinom",
            "\\dbinom",
            "\\overset",
            "\\underset",
            "\\stackrel",
        ):
            idx = 0
            while (pos := s.find(cmd, idx)) != -1:
                after = pos + len(cmd)
                if after < len(s) and s[after].isalpha():
                    idx = after
                    continue
                j = after + len(s[after:]) - len(s[after:].lstrip())
                if j < len(s) and s[j] == "{" and (r1 := cls._extract_braced(s, j)) is not None:
                    k = r1[1] + len(s[r1[1] :]) - len(s[r1[1] :].lstrip())
                    if _missing_arg(k):
                        s = s[: r1[1]] + "{}" + s[r1[1] :]
                        idx = r1[1] + 2
                        continue
                elif _missing_arg(j):
                    s = s[:after] + "{}{}" + s[after:]
                    idx = after + 4
                    continue
                idx = after

        def _widen_array(m: re.Match[str]) -> str:
            spec, body = m.group(1), m.group(2)
            if "\\begin{" in body:
                return m.group(0)
            ncols = sum(c in "lcrp" for c in spec)
            max_cols = max((r.count("&") - r.count("\\&") + 1 for r in re.split(r"\\\\", body)), default=1)
            return f"\\begin{{array}}{{{spec + 'c' * max(0, max_cols - ncols)}}}{body}\\end{{array}}"

        s = re.sub(r"\\begin\{array\}\{([^{}]+)\}(.*?)\\end\{array\}", _widen_array, s, flags=re.DOTALL)

        def _fix_cases(m: re.Match[str]) -> str:
            if "\\begin{" in m.group(1):
                return m.group(0)
            rows = []
            for row in re.split(r"\\\\", m.group(1)):
                row_s = re.sub(r"^\s*&\s*", "", row)
                parts = re.split(r"(?<!\\)&", row_s)
                rows.append(f"{parts[0]} & {' '.join(parts[1:])}" if len(parts) > 2 else row_s)
            return "\\begin{cases}" + "\\\\".join(rows) + "\\end{cases}"

        s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", _fix_cases, s, flags=re.DOTALL)
        arg = r"(?:\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|[A-Za-z0-9*'])"
        for _ in range(2):
            s = re.sub(rf"(\^{arg}(?:\s*_{arg})?)\s*\^", r"\1{}^", s)
            s = re.sub(rf"(_{arg}(?:\s*\^{arg})?)\s*_", r"\1{}_", s)
        return (f"\\begin{{aligned}} {s} \\end{{aligned}}" if has_top_align else s).strip()

    @staticmethod
    def _preprocess_crop(crop_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Resize formula crop into its aspect-matched bucket with white padding."""
        h, w = crop_rgb.shape[:2]
        bh, bw = min(
            _FORMULA_BUCKETS,
            key=lambda b: (
                max(0.0, 1.0 - (s := min(b[0] / max(h, 1), b[1] / max(w, 1), 1.35))) * 4.0
                + max(0.0, 22.0 - h * s) * 0.15
                + (1.0 - (h * s * w * s) / (b[0] * b[1])) * 0.35
                + (b[0] * b[1]) / 1e6
            ),
        )
        sc = min(bh / max(h, 1), bw / max(w, 1), 1.5)
        nw, nh = max(1, min(bw, round(w * sc))), max(1, min(bh, round(h * sc)))
        canvas = np.full((bh, bw, 3), 255, dtype=np.uint8)
        y0 = (bh - nh) // 2
        canvas[y0 : y0 + nh, 0:nw] = np.asarray(
            Image.fromarray(crop_rgb).resize((nw, nh), Image.BOX if sc < 1.0 else Image.BICUBIC), dtype=np.uint8
        )
        return canvas.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0), (bh, bw)

    @smart_inference_mode()
    def predict(self, crops_bgr: list[np.ndarray], ocr_det: nn.Module, max_len: int = 320) -> list[str]:
        """Batch-recognize display formula crops in one unified cross-bucket pass using shared `ocr_det` features."""
        groups: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
        for idx, crop in enumerate(crops_bgr):
            if crop.size and crop.shape[0] >= 2 and crop.shape[1] >= 2:
                chw, bkt = self._preprocess_crop(np.ascontiguousarray(crop[..., ::-1]))
                groups.setdefault(bkt, []).append((idx, chw))
        out = [""] * len(crops_bgr)
        if not groups:
            return out

        dev, dt, det_dt = self.tok_emb.weight.device, self.tok_emb.weight.dtype, next(ocr_det.parameters()).dtype
        all_idxs: list[int] = []
        mem_parts: list[torch.Tensor] = []
        for items in groups.values():
            all_idxs.extend(i for i, _ in items)
            p2, p3, p4 = _BackboneTap.tap(
                ocr_det.stem,
                (ocr_det.det.model[i] for i in range(1, 7)),
                torch.stack([torch.from_numpy(c) for _, c in items]).to(device=dev, dtype=det_dt),
            )
            f2, f3 = self.p2_down(p2.to(dt)), self.p3_proj(p3.to(dt))
            f4 = F.interpolate(self.p4_proj(p4.to(dt)), size=f3.shape[-2:], mode="bilinear", align_corners=False)
            feat = self.fuse(torch.cat([f2, f3, f4], dim=1))
            _, D, h8, w8 = feat.shape
            half = D // 2
            omega = torch.exp(torch.arange(0, half, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / half))
            ys, xs = (
                torch.arange(h8, device=dev, dtype=torch.float32)[:, None] * omega,
                torch.arange(w8, device=dev, dtype=torch.float32)[:, None] * omega,
            )
            pe = (
                torch.cat(
                    [
                        torch.cat([ys.sin(), ys.cos()], -1)[:, None, :].expand(h8, w8, half),
                        torch.cat([xs.sin(), xs.cos()], -1)[None, :, :].expand(h8, w8, half),
                    ],
                    -1,
                )
                .reshape(1, h8 * w8, D)
                .to(dt)
            )
            mem_parts.append(self.vis_norm(self.vis_enc(feat.flatten(2).transpose(1, 2) + pe)))

        B, s_max = len(all_idxs), max(m.shape[1] for m in mem_parts)
        if len(mem_parts) == 1:
            mem, mem_mask = mem_parts[0], None
        else:
            mem, mem_mask, pos = (
                mem_parts[0].new_zeros((B, s_max, self.d_model)),
                torch.zeros((B, 1, 1, s_max), dtype=torch.bool, device=dev),
                0,
            )
            for m in mem_parts:
                mem[pos : pos + m.shape[0], : m.shape[1]] = m
                mem_mask[pos : pos + m.shape[0], :, :, : m.shape[1]] = True
                pos += m.shape[0]

        steps = min(max_len, self.max_seq_len)
        is_sp = torch.zeros(len(self.vocab), dtype=torch.bool, device=dev)
        if self._spacing_ids:
            is_sp[sorted(self._spacing_ids)] = True
        mem_kvs = [layer.project_memory(mem) for layer in self.dec_layers]
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.dec_layers)
        cur = torch.full((B, 1), self.BOS, dtype=torch.long, device=dev)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        seqs = torch.full((B, steps), self.PAD, dtype=torch.long, device=dev)
        sp_run, prev_tok, same_run = (
            torch.zeros(B, dtype=torch.long, device=dev),
            torch.zeros(B, dtype=torch.long, device=dev),
            torch.zeros(B, dtype=torch.long, device=dev),
        )
        pad_b, zeros_b, ones_b = (
            torch.full((B,), self.PAD, dtype=torch.long, device=dev),
            torch.zeros(B, dtype=torch.long, device=dev),
            torch.ones(B, dtype=torch.long, device=dev),
        )
        neg_inf, zero_l = (
            torch.full((B,), float("-inf"), dtype=torch.float32, device=dev),
            torch.zeros(1, dtype=torch.long, device=dev),
        )

        for t in range(steps):
            x_t = self.tok_emb(cur) + self.pos_emb(zero_l + t)[None, :]
            for li, layer in enumerate(self.dec_layers):
                x_t, self_kvs[li] = layer.forward_step(x_t, mem_kvs[li], self_kvs[li], mem_mask)
            logits = self.lm_head(self.dec_norm(x_t[:, 0])).float()
            logits.masked_fill_((sp_run >= 4)[:, None] & is_sp[None, :], float("-inf"))
            logits.scatter_(
                1,
                prev_tok[:, None],
                torch.where((same_run >= 6) & ~finished, neg_inf, logits.gather(1, prev_tok[:, None]).squeeze(1))[
                    :, None
                ],
            )
            nxt = torch.where(finished, pad_b, logits.argmax(-1))
            seqs[:, t], active = nxt, ~finished
            sp_run = torch.where(active & is_sp[nxt], sp_run + 1, torch.where(active, zeros_b, sp_run))
            same_run = torch.where(active & (nxt == prev_tok), same_run + 1, torch.where(active, ones_b, same_run))
            prev_tok = torch.where(active, nxt, prev_tok)
            finished |= nxt == self.EOS
            if (t & 7) == 7 and finished.all():
                break
            cur = nxt[:, None]

        for idx, row in zip(all_idxs, seqs.cpu().tolist()):
            out[idx] = self._decode_ids(row).strip()
        return out


class DocumentParser(nn.Module):
    """Unified layout, table, display-formula, and reading-order parser attached to `OCRModel`."""

    def __init__(self, cfg: dict[str, Any], ocr_det: nn.Module):
        """Initialize DocumentParser sub-modules from a `ckpt['document']` dictionary.

        Args:
            cfg (dict[str, Any]): Document parser checkpoint dictionary with `layout` and optional `table`/`formula`.
            ocr_det (nn.Module): Shared YOLO26-OCR detector backbone used to clone TableNet's backbone architecture.
        """
        super().__init__()
        lcfg = cfg["layout"]
        self.layout_yaml = lcfg["yaml"]
        self.layout_imgsz = int(lcfg.get("imgsz", 1280))
        self.layout_end2end = bool(lcfg.get("end2end", False))
        self.thresholds: dict[int, float] = {int(k): float(v) for k, v in lcfg["thresholds"].items()}
        self.pic_scan_ign = float(lcfg.get("pic_scan_ign", 0.55))

        lay = DetectionModel(self.layout_yaml, nc=len(LAYOUT_TYPES), verbose=False).float().eval()
        lay.end2end = self.layout_end2end
        lay.fuse(verbose=False)
        lay.model[-1].dynamic = True
        lay.load_state_dict(lcfg["state_dict"], strict=True)
        self.layout = lay
        if ("table" in cfg or "formula" in cfg) and not TORCH_1_10:
            raise ModuleNotFoundError("DocumentParser table and formula heads require torch>=1.10.")
        self.table = _TableNet(cfg["table"], ocr_det).eval() if "table" in cfg else None
        self.formula = _FormulaNet(cfg["formula"]).eval() if "formula" in cfg else None

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize DocumentParser components in FP16 CPU format for `Model.save()`."""
        out: dict[str, Any] = {
            "layout": {
                "yaml": self.layout_yaml,
                "imgsz": self.layout_imgsz,
                "end2end": self.layout_end2end,
                "thresholds": dict(self.thresholds),
                "pic_scan_ign": self.pic_scan_ign,
                "state_dict": _half_sd(self.layout.state_dict()),
            }
        }
        if self.table is not None:
            out["table"] = self.table.state_dict_ckpt()
        if self.formula is not None:
            out["formula"] = self.formula.state_dict_ckpt()
        return out

    @smart_inference_mode()
    def _run_layout(self, orig_img: np.ndarray) -> list[list[float]]:
        """Run fused YOLO layout detector on a BGR page image and return `[x1, y1, x2, y2, cls, conf]` boxes."""
        lb = LetterBox((self.layout_imgsz, self.layout_imgsz), auto=True, scaleup=True, stride=32)(image=orig_img)
        p = next(self.layout.parameters())
        x = torch.from_numpy(np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))[None]).to(
            device=p.device, dtype=p.dtype
        ) * (1.0 / 255.0)
        preds = self.layout(x)
        raw = preds[0] if isinstance(preds, (tuple, list)) else preds
        det = nms.non_max_suppression(
            raw.float(),
            conf_thres=min(self.thresholds.get(c, 0.25) for c in LAYOUT_TYPES),
            iou_thres=0.50,
            max_det=300,
            end2end=self.layout_end2end,
        )[0]
        if not len(det):
            return []
        det[:, :4] = ops.scale_boxes(x.shape[2:], det[:, :4], orig_img.shape)
        return [
            [float(b[0]), float(b[1]), float(b[2]), float(b[3]), int(b[5]), float(b[4])] for b in det.cpu().tolist()
        ]

    @smart_inference_mode()
    def parse(
        self,
        orig_img: np.ndarray,
        words: list[dict[str, Any]],
        ocr_det: nn.Module,
        lines_fn: Callable[[np.ndarray], list[list[int]]],
    ) -> list[dict[str, Any]]:
        """Parse a page image and OCR word list into reading-order document blocks.

        Args:
            orig_img (np.ndarray): Original page image in BGR uint8 `(H, W, 3)` format.
            words (list[dict[str, Any]]): OCR word records containing `text` and `polygon`.
            ocr_det (nn.Module): Shared YOLO26-OCR detector backbone tapped by FormulaNet.
            lines_fn (Callable): Line-grouping callable taking word polygons and returning line index lists.

        Returns:
            (list[dict[str, Any]]): Reading-order list of structured document block dictionaries.
        """
        H, W = orig_img.shape[:2]
        pa, is_vert = float(max(1, W * H)), _is_vertical_cjk(words)
        cands = [
            b
            for b in self._run_layout(orig_img)
            if b[5] >= self.thresholds.get(int(b[4]), 0.25)
            and not (b[4] == 6 and max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / pa >= self.pic_scan_ign)
        ]
        cands.sort(key=lambda b: -b[5])
        kept: list[list[float]] = []
        for b in cands:
            ba, b_is_prose = max(1.0, (b[2] - b[0]) * (b[3] - b[1])), b[4] not in {2, 6, 8}
            if not any(
                (inter := max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(0.0, min(b[3], k[3]) - max(b[1], k[1]))) > 0
                and (ka := max(1.0, (k[2] - k[0]) * (k[3] - k[1]))) > 0
                and (
                    (inter / ba > 0.70 and not (k[4] == 6 and (b[4] == 8 or (b[4] != 6 and ba < 0.75 * ka))))
                    or (b_is_prose and k[4] not in {2, 6, 8} and inter / ka > 0.70)
                )
                for k in kept
            ):
                if b[4] == 8:
                    kept = [
                        k
                        for k in kept
                        if not (
                            k[4] != 8
                            and (ka := max(1.0, (k[2] - k[0]) * (k[3] - k[1]))) > 0
                            and (k[4] == 6 or ka < 0.50 * ba)
                            and max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
                            * max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
                            / ka
                            > 0.70
                        )
                    ]
                kept.append(b)

        buckets: list[list[dict[str, Any]]] = [[] for _ in kept]
        orphans: list[dict[str, Any]] = []
        for w in words:
            poly = np.asarray(w["polygon"], dtype=np.float32)
            wx1, wy1, wx2, wy2 = (
                float(poly[:, 0].min()),
                float(poly[:, 1].min()),
                float(poly[:, 0].max()),
                float(poly[:, 1].max()),
            )
            wa = max((wx2 - wx1) * (wy2 - wy1), 1.0)
            best_i, best_key = -1, (0.0, 0, 0.0)
            for bi, b in enumerate(kept):
                if (
                    ov := (max(0.0, min(wx2, b[2]) - max(wx1, b[0])) * max(0.0, min(wy2, b[3]) - max(wy1, b[1]))) / wa
                ) > 0.25:
                    key = (
                        (1.0 if ov >= 0.50 and LAYOUT_TYPES[b[4]] in _PROSE_TYPES else 0.0) + round(ov * 20) / 20.0,
                        int(b[4] != 6),
                        b[5],
                    )
                    if key > best_key:
                        best_key, best_i = key, bi
            (buckets[best_i] if best_i >= 0 else orphans).append(w)

        def _group_lines(ws: list[dict[str, Any]]) -> list[list[int]]:
            if not ws:
                return []
            if not is_vert and all("line" in w for w in ws):
                by_line: dict[int, list[int]] = {}
                for idx, w in enumerate(ws):
                    by_line.setdefault(int(w["line"]), []).append(idx)
                return [idxs for _, idxs in sorted(by_line.items())]
            ps = np.asarray([w["polygon"] for w in ws], dtype=np.float32)
            return lines_fn(np.stack([ps[:, :, 1], -ps[:, :, 0]], axis=-1) if is_vert else ps)

        def _join_lines(ws: list[dict[str, Any]], btype: str) -> str:
            lns = _group_lines(ws)
            if not lns:
                return ""
            strs = [_join_tokens([ws[i]["text"] for i in ln]) for ln in lns]
            if btype == "picture":
                return "\n\n".join(s for s in strs if s)
            ax = 0 if is_vert else 1
            bnds = [
                (float(p[:, :, ax].min()), float(p[:, :, ax].max()))
                for ln in lns
                if (p := np.asarray([ws[i]["polygon"] for i in ln], dtype=np.float32)) is not None
            ]
            single_line = btype in {"caption", "section_header", "title"}
            parts = [strs[0]]
            for k in range(1, len(strs)):
                if strs[k]:
                    lh = max(4.0, bnds[k - 1][1] - bnds[k - 1][0], bnds[k][1] - bnds[k][0])
                    gap = (bnds[k - 1][0] - bnds[k][1]) if is_vert else (bnds[k][0] - bnds[k - 1][1])
                    if gap > lh:
                        parts.append("\n\n" + strs[k])
                    elif single_line:
                        parts[-1] = _join_tokens([parts[-1], strs[k]])
                    else:
                        parts.append("\n" + strs[k])
            return "".join(parts)

        raw_blocks: list[dict[str, Any]] = []
        formula_indices, formula_crops = [], []
        for b, ws in zip(kept, buckets):
            btype = LAYOUT_TYPES[int(b[4])]
            if btype == "page_header" and b[1] > 0.18 * H:
                btype = "text"
            elif btype == "page_footer" and b[3] < 0.82 * H:
                btype = "footnote"
            elif btype == "table" and is_vert:
                btype = "text"
            txt = _join_lines(ws, btype) if ws and not (btype == "table" and self.table is not None) else ""
            html_s = None
            if btype == "table" and self.table is not None:
                x1, y1, x2, y2 = (
                    max(0, int(b[0] - 6)),
                    max(0, int(b[1] - 6)),
                    min(W, int(b[2] + 6)),
                    min(H, int(b[3] + 6)),
                )
                html_s, txt = self.table.predict(
                    orig_img[y1:y2, x1:x2], (float(x1), float(y1), float(x2), float(y2)), words
                )
                if html_s is None or not re.sub(r"<[^>]+>|\s+", "", html_s):
                    btype, html_s = "text", None
                    txt = _join_lines(ws, btype) if ws else ""
            elif btype == "formula" and self.formula is not None:
                x1, y1, x2, y2 = (
                    max(0, int(b[0] - 4)),
                    max(0, int(b[1] - 4)),
                    min(W, int(b[2] + 4)),
                    min(H, int(b[3] + 4)),
                )
                if x2 > x1 + 2 and y2 > y1 + 2:
                    formula_indices.append(len(raw_blocks))
                    formula_crops.append(orig_img[y1:y2, x1:x2])
            lvl = (
                1
                if btype == "title"
                else (
                    min(6, 2 + m.group(1).count("."))
                    if btype == "section_header" and (m := _HEADING_NUM_RE.match(txt))
                    else (2 if btype == "section_header" else None)
                )
            )
            raw_blocks.append(
                {
                    "id": -1,
                    "type": btype,
                    "confidence": float(b[5]),
                    "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                    "text": txt,
                    "html": html_s,
                    "level": lvl,
                    "parent": None,
                }
            )

        if formula_crops and self.formula is not None:
            for bi, latex in zip(formula_indices, self.formula.predict(formula_crops, ocr_det)):
                if latex:
                    raw_blocks[bi]["text"] = latex

        if orphans:
            ps = np.asarray([w["polygon"] for w in orphans], dtype=np.float32)
            for ln in _group_lines(orphans):
                lp = ps[ln]
                raw_blocks.append(
                    {
                        "id": -1,
                        "type": "text",
                        "confidence": 0.0,
                        "bbox": [
                            float(lp[:, :, 0].min()),
                            float(lp[:, :, 1].min()),
                            float(lp[:, :, 0].max()),
                            float(lp[:, :, 1].max()),
                        ],
                        "text": _join_tokens([orphans[i]["text"] for i in ln]),
                        "html": None,
                        "level": None,
                        "parent": None,
                    }
                )

        axis = 0 if is_vert else 1
        hs = [hv for w in words if (hv := float(np.ptp(np.asarray(w["polygon"], dtype=np.float32)[:, axis]))) >= 4.0]
        h_med = (
            float(np.median(hs))
            if hs
            else (
                float(
                    np.median(
                        [
                            max(4.0, (b["bbox"][2] - b["bbox"][0]) if is_vert else (b["bbox"][3] - b["bbox"][1]))
                            for b in raw_blocks
                        ]
                    )
                )
                * 0.35
                if raw_blocks
                else 18.0
            )
        )
        hdr = sorted(
            [i for i, b in enumerate(raw_blocks) if b["type"] == "page_header"],
            key=lambda i: (raw_blocks[i]["bbox"][1], raw_blocks[i]["bbox"][0]),
        )
        ftr = sorted(
            [i for i, b in enumerate(raw_blocks) if b["type"] == "page_footer"],
            key=lambda i: (raw_blocks[i]["bbox"][1], raw_blocks[i]["bbox"][0]),
        )
        body = [i for i, b in enumerate(raw_blocks) if b["type"] not in _OMIT_MD_TYPES]
        body_ord = (
            [
                body[k]
                for k in _reading_order(
                    [raw_blocks[i]["bbox"] for i in body],
                    h_med,
                    frozenset(k for k, i in enumerate(body) if raw_blocks[i]["type"] in _FLOAT_TYPES),
                    is_vert=is_vert,
                )
            ]
            if body
            else []
        )

        ordered = [raw_blocks[i] for i in (*hdr, *body_ord, *ftr)]
        for idx, blk in enumerate(ordered):
            blk["id"] = idx
        if floats := [b for b in ordered if b["type"] in _FLOAT_TYPES]:
            max_d = max(120.0, 6.0 * h_med)
            for b in ordered:
                if b["type"] == "caption":
                    bx1, by1, bx2, by2 = b["bbox"]
                    best = min(
                        (
                            (
                                math.hypot(
                                    max(0.0, f["bbox"][0] - bx2, bx1 - f["bbox"][2]),
                                    max(0.0, f["bbox"][1] - by2, by1 - f["bbox"][3]),
                                ),
                                f["id"],
                            )
                            for f in floats
                        ),
                        default=(max_d, None),
                    )
                    if best[0] < max_d:
                        b["parent"] = best[1]
        return ordered
