# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import html as html_lib
import math
import re
from collections.abc import Callable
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
from ultralytics.utils.torch_utils import TORCH_2_0, smart_inference_mode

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
_HEADING_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,4})\b")
_LIST_PREFIX_RE = re.compile(r"^([-*•]|\d+[.)])\s")
_LATEX_DELIMS = (
    frozenset({"(", ")", "[", "]", "|", ".", "/", r"\{", r"\}", r"\langle", r"\rangle", r"\lfloor", r"\rfloor"})
    | frozenset({r"\lceil", r"\rceil", r"\lvert", r"\rvert", r"\|", r"\vert", r"\Vert", r"\backslash"})
    | frozenset({r"\uparrow", r"\downarrow", r"\Uparrow", r"\Downarrow", r"\updownarrow", r"\Updownarrow"})
)
_LATEX_FRAC = frozenset({r"\frac", r"\tfrac", r"\dfrac", r"\binom", r"\tbinom", r"\dbinom", r"\cfrac"})
_LATEX_TEXT = frozenset({r"\text", r"\mbox", r"\textrm", r"\textbf", r"\textit", r"\textsf", r"\texttt"})
_LATEX_ACCENT = frozenset({r"\vec", r"\hat", r"\bar", r"\tilde", r"\dot", r"\ddot", r"\overline"}) | frozenset(
    {r"\underline", r"\widehat", r"\widetilde", r"\acute", r"\grave", r"\breve", r"\check"}
)
_LATEX_TEXT_SAFE = frozenset({r"\%", r"\#", r"\&", r"\_", r"\$", r"\{", r"\}", r"\,", r"\;", r"\:", r"\!", "\\ "}) | {
    r"\quad",
    r"\qquad",
}


def _area(b: Any) -> float:
    """Return clamped positive area of a `[x1, y1, x2, y2]` box."""
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def _inter(a: Any, b: Any) -> float:
    """Return axis-aligned intersection area between two `[x1, y1, x2, y2]` boxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _poly_xyxy(poly: Any) -> tuple[float, float, float, float]:
    """Convert a polygon array to `(x1, y1, x2, y2)` floats."""
    p = np.asarray(poly, dtype=np.float32)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _conv_gn(ci: int, co: int, k: int = 3, s: int = 1, p: int = 1, g: int = 16) -> nn.Sequential:
    """Build a Conv2d + GroupNorm + SiLU block."""
    return nn.Sequential(nn.Conv2d(ci, co, k, s, p, bias=False), nn.GroupNorm(g, co), nn.SiLU(inplace=True))


def _tf_enc(d: int, nh: int, ff: int, nl: int, dropout: float = 0.1) -> nn.TransformerEncoder:
    """Build a pre-LN GELU TransformerEncoder compatible with PyTorch 1.10+ and 2.x."""
    kw = {"enable_nested_tensor": False} if TORCH_2_0 else {}
    layer = nn.TransformerEncoderLayer(d, nh, ff, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=nl, **kw)


def _tap_backbone(ocr_det: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tap `(P2, P3, P4)` directly from the shared frozen YOLO26-OCR backbone (zero duplicated weights)."""
    x = F.silu(ocr_det.stem.orig(x)) + ocr_det.stem.to_p1(F.silu(ocr_det.stem.p0_conv(x)))
    feats: dict[int, torch.Tensor] = {}
    for idx in range(1, 7):
        x = ocr_det.det.model[idx](x)
        if idx in {2, 4, 6}:
            feats[idx] = x
    return feats[2], feats[4], feats[6]


def _is_cjk(ch: str) -> bool:
    """Return True if a character is a CJK ideograph, Kana, or CJK punctuation."""
    return (
        "\u4e00" <= ch <= "\u9fff"
        or "\u3040" <= ch <= "\u30ff"
        or "\u3000" <= ch <= "\u303f"
        or "\uff00" <= ch <= "\uffef"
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
    if not text or sum("\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" for ch in text) / len(text) < 0.5:
        return False
    ratios = []
    for w in words:
        if len(w.get("text", "").strip()) >= 2:
            x1, y1, x2, y2 = _poly_xyxy(w["polygon"])
            if x2 - x1 > 1.0 and y2 - y1 > 1.0:
                ratios.append((y2 - y1) / (x2 - x1))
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
        tot += max(0.0, min(ma[i][1], mb[j][1]) - max(ma[i][0], mb[j][0]))
        i, j = (i + 1, j) if ma[i][1] < mb[j][1] else (i, j + 1)
    return tot


def _reading_order(boxes: list[list[float]], h: float, floats: frozenset[int], is_vert: bool = False) -> list[int]:
    """Order layout blocks into multi-column reading order (supports vertical CJK via coordinate transform)."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    if is_vert:
        return _reading_order([[-b[2], b[1], -b[0], b[3]] for b in boxes], h, floats, is_vert=False)

    h = max(float(h), 4.0)
    e = 0.5 * h

    def sides(ids: list[int], x: float) -> tuple[list[int], list[int]]:
        left = [i for i in ids if boxes[i][2] <= x + e]
        ls = set(left)
        return left, [i for i in ids if i not in ls and boxes[i][0] >= x - e]

    def row_sort(ids: list[int]) -> list[int]:
        rows: list[tuple[float, float, list[int]]] = []
        for i in sorted(ids, key=lambda idx: (boxes[idx][1], boxes[idx][0])):
            x1, y1, x2, y2 = boxes[i]
            wi = max(1.0, x2 - x1)
            if rows:
                ry1, ry2, rids = rows[-1]
                same_row = min(y2, ry2) - max(y1, ry1) > 0.5 * min(max(1.0, y2 - y1), max(1.0, ry2 - ry1))
                clash = any(
                    min(x2, boxes[j][2]) - max(x1, boxes[j][0]) > 0.3 * min(wi, max(1.0, boxes[j][2] - boxes[j][0]))
                    for j in rids
                )
                if same_row and not clash:
                    rids.append(i)
                    if i not in floats:
                        rows[-1] = (min(ry1, y1), max(ry2, y2), rids)
                    continue
            rows.append((y1, y2, [i]))
        return [idx for _, _, rids in rows for idx in sorted(rids, key=lambda k: boxes[k][0])]

    def y_ov(a: list[int], b: list[int]) -> float:
        return _interval_overlap([(boxes[i][1], boxes[i][3]) for i in a], [(boxes[i][1], boxes[i][3]) for i in b])

    def has_tall(ids: list[int]) -> bool:
        return any((boxes[i][3] - boxes[i][1]) > 2.2 * h for i in ids)

    def rec(ids: list[int]) -> list[int]:
        if len(ids) <= 1:
            return list(ids)
        nf = [i for i in ids if i not in floats] or ids
        best_x = best_xc = None
        best_f = best_fc = 0.0
        for x in sorted({boxes[i][2] for i in ids}):
            lnf, rnf = sides(nf, x)
            if lnf and rnf and has_tall(lnf + rnf) and (f := y_ov(lnf, rnf)) > best_f:
                best_f, best_x = f, x
            la, ra = sides(ids, x)
            if la and ra and len(la) + len(ra) == len(ids) and has_tall(la + ra) and (fa := y_ov(la, ra)) > best_fc:
                best_fc, best_xc = fa, x

        if best_xc is not None and best_fc >= 3.0 * h:
            left, right = sides(ids, best_xc)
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
    """Render ordered document blocks as a Markdown string (omitting running page headers and footers)."""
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


class _AxialBlock(nn.Module):
    """2D axial self-attention block over an `(R, C, D)` table cell grid."""

    def __init__(self, d: int = 192, nhead: int = 6):
        super().__init__()
        self.row_norm, self.row_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, nhead, batch_first=True)
        self.col_norm, self.col_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, nhead, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = self.row_norm(x)
        x = x + self.row_attn(xr, xr, xr, need_weights=False)[0]
        xc = self.col_norm(x.transpose(0, 1))
        x = x + self.col_attn(xc, xc, xc, need_weights=False)[0].transpose(0, 1)
        return x + self.ff(x)


class _TableNet(nn.Module):
    """Parallel 1D-split and 2D-axial edge-merge table structure head sharing the frozen OCR backbone."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = self.d = int(cfg.get("d", 192))
        nh = self.nhead = int(cfg.get("nhead", 4 if d == 128 else 6))
        self.thresh = float(cfg.get("thresh", 0.50))
        self.min_dist = int(cfg.get("min_dist", 2))
        self.edge_thresh = float(cfg.get("edge_thresh", 0.50))
        sd = cfg["state_dict"]
        c2, c3, c4 = sd["lat2.weight"].shape[1], sd["lat3.weight"].shape[1], sd["lat4.weight"].shape[1]
        self.lat2, self.lat3, self.lat4 = nn.Conv2d(c2, d, 1), nn.Conv2d(c3, d, 1), nn.Conv2d(c4, d, 1)
        self.fuse = nn.Sequential(*_conv_gn(d, d), *_conv_gn(d, d))
        self.row_proj, self.row_tf = nn.Linear(2 * d, d), _tf_enc(d, nh, d * 2, 2)
        self.row_head, self.row_off = nn.Linear(d, 1), nn.Linear(d, 1)
        self.col_proj, self.col_tf = nn.Linear(2 * d, d), _tf_enc(d, nh, d * 2, 2)
        self.col_head, self.col_off = nn.Linear(d, 1), nn.Linear(d, 1)
        self.pos_y, self.pos_x = nn.Parameter(torch.zeros(1, d, 320)), nn.Parameter(torch.zeros(1, d, 320))
        self.cell_proj = nn.Sequential(nn.Linear(d * 8 + 4, d), nn.LayerNorm(d), nn.SiLU(inplace=True))
        self.axial = nn.ModuleList([_AxialBlock(d, nhead=nh) for _ in range(3)])
        self.left_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.up_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.load_state_dict(sd, strict=True)

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize TableNet head configuration and FP16 weights (zero duplicated backbone weights)."""
        return {
            "d": self.d,
            "nhead": self.nhead,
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
        """Decode 1D split probabilities and sub-bin offsets into normalized `[0, 1]` grid boundaries."""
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
        """Convert an OTSL merge grid into non-overlapping `(row, col, rowspan, colspan)` cells."""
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
                    and grid[r + rs][cc] in (("ucel", "xcel") if cc == c else ("xcel", "ucel", "lcel"))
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
        self,
        crop_bgr: np.ndarray,
        crop_xyxy: tuple[float, float, float, float],
        words: list[dict[str, Any]],
        ocr_det: nn.Module,
    ) -> tuple[str | None, str]:
        """Predict table grid structure using shared `ocr_det` features and render `(html, markdown)`."""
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
        img_rs = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
        canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = np.asarray(img_rs, dtype=np.uint8)

        dev, dt, det_dt = self.lat2.weight.device, self.lat2.weight.dtype, next(ocr_det.parameters()).dtype
        inp = torch.from_numpy(canvas.transpose(2, 0, 1))[None].to(device=dev, dtype=det_dt) * (1.0 / 255.0)
        p2, p3, p4 = _tap_backbone(ocr_det, inp)
        fh, fw = p2.shape[-2:]
        f3 = F.interpolate(self.lat3(p3.to(dt)), size=(fh, fw), mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.lat4(p4.to(dt)), size=(fh, fw), mode="bilinear", align_corners=False)
        fm = self.fuse(self.lat2(p2.to(dt)) + f3 + f4)

        py = F.interpolate(self.pos_y, size=fh, mode="linear", align_corners=False).transpose(1, 2)
        px = F.interpolate(self.pos_x, size=fw, mode="linear", align_corners=False).transpose(1, 2)
        r_seq = self.row_tf(self.row_proj(torch.cat([fm.mean(3), fm.amax(3)], 1).transpose(1, 2)) + py)
        c_seq = self.col_tf(self.col_proj(torch.cat([fm.mean(2), fm.amax(2)], 1).transpose(1, 2)) + px)
        r_p, r_o = (
            torch.sigmoid(self.row_head(r_seq)[0, :, 0].float()),
            torch.tanh(self.row_off(r_seq)[0, :, 0].float()) * 0.5,
        )
        c_p, c_o = (
            torch.sigmoid(self.col_head(c_seq)[0, :, 0].float()),
            torch.tanh(self.col_off(c_seq)[0, :, 0].float()) * 0.5,
        )
        sp = torch.cat([r_p, r_o, c_p, c_o]).cpu().numpy()
        rb_lb = self._decode_1d_splits(
            sp[:fh], sp[fh : 2 * fh], self.thresh, self.min_dist, pad_t / ht, (pad_t + nh) / ht
        )
        cb_lb = self._decode_1d_splits(
            sp[2 * fh : 2 * fh + fw], sp[2 * fh + fw :], self.thresh, self.min_dist, pad_l / wt, (pad_l + nw) / wt, True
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
        pooled, l_strip, t_strip = (
            roi_align(f32, torch.tensor(bxs, device=dev, dtype=torch.float32), sz, aligned=True).to(dt).flatten(1)
            for bxs, sz in ((boxes, (2, 2)), (l_boxes, (2, 1)), (t_boxes, (1, 2)))
        )
        ct = torch.tensor(coords, device=dev, dtype=dt)
        grid_f = self.cell_proj(torch.cat([pooled, l_strip, t_strip, ct], -1)).view(R, C, self.d)
        for blk in self.axial:
            grid_f = blk(grid_f)

        left_nb = torch.cat([torch.zeros_like(grid_f[:, :1, :]), grid_f[:, :-1, :]], dim=1)
        up_nb = torch.cat([torch.zeros_like(grid_f[:1, :, :]), grid_f[:-1, :, :]], dim=0)
        l_log = self.left_edge_head(torch.cat([grid_f, left_nb, l_strip.view(R, C, -1)], -1)).squeeze(-1)
        u_log = self.up_edge_head(torch.cat([grid_f, up_nb, t_strip.view(R, C, -1)], -1)).squeeze(-1)
        ml, mu = (torch.sigmoid(torch.stack([l_log, u_log]).float()) >= self.edge_thresh).cpu().numpy()
        grid = []
        for r in range(R):
            row_t = []
            for c in range(C):
                dl, du = c > 0 and ml[r, c], r > 0 and mu[r, c]
                row_t.append("xcel" if dl and du else "lcel" if dl else "ucel" if du else "fcel")
            grid.append(row_t)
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
        cells = []
        for row_c in rows_cells:
            for r, c, rs, cs in row_c:
                bx = (
                    x1 + cb[c] * W,
                    y1 + rb[r] * H,
                    x1 + cb[min(c + cs, len(cb) - 1)] * W,
                    y1 + rb[min(r + rs, len(rb) - 1)] * H,
                )
                cells.append({"rs": rs, "cs": cs, "box": bx, "words": []})
        has_span = any(c["rs"] > 1 or c["cs"] > 1 for c in cells)

        tab_words = []
        for wi, w in enumerate(words):
            wx1, wy1, wx2, wy2 = _poly_xyxy(w["polygon"])
            wy_mid = 0.5 * (wy1 + wy2)
            if not ((x1 - 4) <= 0.5 * (wx1 + wx2) <= (x2 + 4) and (y1 - 4) <= wy_mid <= (y2 + 4)):
                continue
            txt, w_box, w_line = w.get("text", ""), wx2 - wx1, w.get("line")
            cuts = []
            if len(txt) >= 2 and w_box > 4.0:
                row_xs = sorted(
                    {c["box"][2] for c in cells if c["box"][1] <= wy_mid <= c["box"][3] and c["box"][2] < x2 - 2.0}
                )
                margin = max(4.0, min(0.25 * w_box, 1.15 * w_box / len(txt)))
                cuts = [sx for sx in (row_xs or col_xs) if (sx - wx1) >= margin and (wx2 - sx) >= margin]
            if cuts:
                pts, pos_c = [wx1, *sorted(cuts), wx2], 0
                for pi in range(len(pts) - 1):
                    if pos_c >= len(txt):
                        break
                    if pi == len(pts) - 2:
                        end_c = len(txt)
                    else:
                        end_c = max(
                            pos_c + 1, min(len(txt) - 1, pos_c + round((pts[pi + 1] - pts[pi]) / w_box * len(txt)))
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

        for tw in tab_words:
            wa = _area(tw)
            best_ci, best_ov = -1, 0.0
            for ci, cell in enumerate(cells):
                if (ov := _inter(tw, cell["box"]) / wa) > best_ov:
                    best_ov, best_ci = ov, ci
            if best_ci >= 0:
                cells[best_ci]["words"].append(tw)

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
            md_lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
            md_lines.extend("| " + " | ".join(r) + " |" for r in norm[1:])
            return html_str, "\n".join(md_lines)
        return html_str, html_str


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
        self.norm2, self.cross_q = nn.LayerNorm(d_model), nn.Linear(d_model, d_model)
        self.cross_kv, self.cross_out = nn.Linear(d_model, 2 * d_model), nn.Linear(d_model, d_model)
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
    """Display formula LaTeX recognizer sharing the frozen YOLO26-OCR backbone with constrained decoding."""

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
        c2, c3, c4 = sd["p2_down.0.weight"].shape[1], sd["p3_proj.0.weight"].shape[1], sd["p4_proj.0.weight"].shape[1]
        self.p2_down = _conv_gn(c2, 128, 3, 2, 1, 16)
        self.p3_proj = _conv_gn(c3, 192, 1, 1, 0, 16)
        self.p4_proj = _conv_gn(c4, 128, 1, 1, 0, 16)
        self.fuse = _conv_gn(448, d, 3, 1, 1, 24 if d % 24 == 0 else 32)
        self.vis_enc = (
            _tf_enc(d, self.nhead, self.dim_ff, self.enc_layers, dropout=0.0) if self.enc_layers > 0 else nn.Identity()
        )
        self.vis_norm = nn.LayerNorm(d)
        self.tok_emb = nn.Embedding(len(self.vocab), d, padding_idx=self.PAD)
        self.pos_emb = nn.Embedding(self.max_seq_len, d)
        self.dec_layers = nn.ModuleList(
            [_CachedDecoderLayer(d, self.nhead, self.dim_ff) for _ in range(self.dec_layers_n)]
        )
        self.dec_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, len(self.vocab), bias=False)
        self.lm_head.weight = self.tok_emb.weight
        sd["lm_head.weight"] = sd["tok_emb.weight"]
        self.load_state_dict(sd, strict=True)

        t2i = self._t2i = {t: i for i, t in enumerate(self.vocab)}
        g_keys = (
            "{",
            "}",
            r"\begin",
            r"\end",
            r"\left",
            r"\right",
            r"\middle",
            "&",
            r"\\",
            "^",
            "_",
            ".",
            " ",
            r"\substack",
        )
        self._gid = {k: t2i.get(k) for k in g_keys}
        V = len(self.vocab)
        atom_bad = (
            {"}", "&", r"\\", r"\end", r"\right", "^", "_", r"\begin", r"\left", r"\middle", r"\substack"}
            | _LATEX_FRAC
            | _LATEX_TEXT
            | _LATEX_ACCENT
        )
        text_bad = {"$", "^", "_", "&", r"\\"}
        self._delim_mask = np.fromiter((t in _LATEX_DELIMS or t == " " for t in self.vocab), bool, V)
        self._envc_mask = np.fromiter((len(t) == 1 and (t.isalpha() or t == "*") for t in self.vocab), bool, V)
        self._colspec_mask = np.fromiter((len(t) == 1 and t in "lcrpmb|@ " for t in self.vocab), bool, V)
        self._text_ban = np.fromiter(
            (t in text_bad or (t.startswith("\\") and t not in _LATEX_TEXT_SAFE) for t in self.vocab), bool, V
        )
        self._atom_ban = np.fromiter((i < 3 or t in atom_bad for i, t in enumerate(self.vocab)), bool, V)
        self._frac_ids = {t2i[k] for k in _LATEX_FRAC if k in t2i}
        self._text_ids = {t2i[k] for k in _LATEX_TEXT if k in t2i}
        self._accent_ids = {t2i[k] for k in _LATEX_ACCENT if k in t2i}
        self._pend_map = {
            t2i[k]: v
            for k, v in (
                (r"\begin", "begin"),
                (r"\left", "left_delim"),
                (r"\right", "right_delim"),
                (r"\substack", "substack"),
            )
            if k in t2i
        }

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize FormulaNet head configuration, vocabulary, and FP16 weights (zero duplicated backbone)."""
        sd = _half_sd({k: v for k, v in self.state_dict().items() if k != "lm_head.weight"})
        return {
            "vocab": list(self.vocab),
            "d_model": self.d_model,
            "nhead": self.nhead,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers_n,
            "dim_ff": self.dim_ff,
            "max_seq_len": self.max_seq_len,
            "state_dict": sd,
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
        return "".join(parts).strip()

    def _grammar_close(self, st: dict[str, Any], sq: list[int]) -> list[int]:
        """Build exact LIFO closing token IDs for any open LaTeX constructs."""
        g, seq = self._gid, []
        ob, cb, dot, begin_id, end_id, r_id = g["{"], g["}"], g["."], g[r"\begin"], g[r"\end"], g[r"\right"]
        pend = st["pending"]
        if pend == "begin" and sq and sq[-1] == begin_id:
            sq.pop()
            pend = st["pending"] = ""
        elif st["stack"] and st["stack"][-1] == ["brace", "begin_name"] and begin_id in sq:
            del sq[len(sq) - 1 - sq[::-1].index(begin_id) :]
            st["stack"].pop()
            st["buf"] = ""
        if pend in {"left_delim", "right_delim"} and dot is not None:
            seq.append(dot)
            if pend == "left_delim":
                st["stack"].append(["left"])
            elif st["stack"] and st["stack"][-1][0] == "left":
                st["stack"].pop()
        elif pend == "colspec" and ob is not None and cb is not None:
            c_id = self._t2i.get("c")
            seq.extend([ob, c_id, cb] if c_id is not None else [ob, cb])
        elif pend == "frac1" and ob is not None and cb is not None:
            seq.extend([ob, cb, ob, cb])
        elif pend in {"frac2", "text", "substack", "accent", "sup", "sub"} and ob is not None and cb is not None:
            seq.extend([ob, cb])
        for frame in reversed(st["stack"]):
            if frame[0] == "brace":
                if (
                    frame[1] == "colspec"
                    and not any(c in "lcrpmb" for c in st["buf"])
                    and (c_id := self._t2i.get("c")) is not None
                ):
                    seq.append(c_id)
                if cb is not None:
                    seq.append(cb)
                if frame[1] == "frac1" and ob is not None and cb is not None:
                    seq.extend([ob, cb])
            elif frame[0] == "left" and r_id is not None and dot is not None:
                seq.extend([r_id, dot])
            elif frame[0] == "env" and end_id is not None and ob is not None and cb is not None:
                seq.extend([end_id, ob, *(self._t2i[c] for c in frame[1] if c in self._t2i), cb])
        return [*seq, self.EOS]

    def _grammar_pick(self, st: dict[str, Any], row: np.ndarray) -> int:
        """Apply exact LaTeX grammar constraints to one CPU logit vector and return argmax token ID."""
        if st["forced"]:
            return st["forced"].pop(0)
        g, pend, stack = self._gid, st["pending"], st["stack"]
        ob, cb = g["{"], g["}"]
        top = stack[-1] if stack else None
        if pend in {"begin", "colspec", "text", "substack"}:
            return ob if ob is not None else int(row.argmax())
        if pend in {"left_delim", "right_delim"}:
            row[~self._delim_mask] = -1e9
            return int(row.argmax())
        if top is not None and top[0] == "brace" and top[1] in {"begin_name", "colspec"}:
            m = self._envc_mask if top[1] == "begin_name" else self._colspec_mask
            can_close = bool(st["buf"]) if top[1] == "begin_name" else any(c in "lcrpmb" for c in st["buf"])
            if cb is not None and can_close:
                m = m.copy()
                m[cb] = True
            row[~m] = -1e9
            return int(row.argmax())
        if pend in {"frac1", "frac2", "accent", "sup", "sub"}:
            row[self._atom_ban] = -1e9
            return int(row.argmax())

        in_text = any(f[0] == "brace" and f[1] == "text" for f in stack)
        if in_text:
            row[self._text_ban] = -1e9
        t0 = top[0] if top is not None else ""
        in_nl_ctx = t0 == "env" or (t0 == "brace" and top[1] == "substack")
        for tid, cond in (
            (cb, t0 != "brace"),
            (g[r"\right"], t0 != "left"),
            (g[r"\middle"], not any(f[0] == "left" for f in stack)),
            (g[r"\end"], t0 != "env"),
            (g["&"], t0 != "env" or top[3] >= top[2]),
            (g[r"\\"], not in_nl_ctx),
            (g["^"], st["sup_done"]),
            (g["_"], st["sub_done"]),
            (self.EOS, bool(stack or pend)),
            (g[r"\begin"], in_text or st["rem"] < 14),
            (g[r"\left"], in_text or st["rem"] < 6),
        ):
            if tid is not None and cond:
                row[tid] = -1e9
        if st["rem"] < 5:
            for tid in (
                *self._frac_ids,
                *self._text_ids,
                *self._accent_ids,
                g[r"\substack"],
                g["^"],
                g["_"],
                ob,
            ):
                if tid is not None:
                    row[tid] = -1e9
        return int(row.argmax())

    def _grammar_step(self, st: dict[str, Any], tid: int) -> None:
        """Advance LaTeX grammar state after emitting token `tid`."""
        if tid in {self.PAD, self.EOS}:
            return
        g = self._gid
        tok = self.vocab[tid] if 0 <= tid < len(self.vocab) else ""
        pend, stack = st["pending"], st["stack"]
        top = stack[-1] if stack else None

        if pend in {"left_delim", "right_delim"}:
            if tok != " ":
                if pend == "left_delim":
                    stack.append(["left"])
                elif top is not None and top[0] == "left":
                    stack.pop()
                st["pending"] = ""
            return
        if pend in {"begin", "colspec", "text", "substack"}:
            if tid == g["{"]:
                stack.append(["brace", "begin_name" if pend == "begin" else pend])
                if pend in {"begin", "colspec"}:
                    st["buf"] = ""
                st["pending"] = ""
            return
        if pend in {"frac1", "frac2", "accent", "sup", "sub"}:
            if tok == " ":
                return
            if tid == g["{"]:
                stack.append(["brace", pend])
                st["pending"] = ""
            else:
                st["pending"] = "frac2" if pend == "frac1" else ""
                if pend in {"sup", "sub"}:
                    st[f"{pend}_done"] = True
            return

        if top is not None and top[0] == "brace" and top[1] in {"begin_name", "colspec"}:
            if tid == g["}"]:
                kind = stack.pop()[1]
                buf, st["buf"] = st["buf"], ""
                if kind == "begin_name":
                    cap = 1 if buf in {"cases", "dcases", "rcases"} else 9 if "matrix" in buf else 10
                    stack.append(["env", buf, cap, 0])
                    if buf == "array":
                        st["pending"] = "colspec"
                elif stack and stack[-1][0] == "env":
                    stack[-1][2] = max(0, sum(c in "lcrpmb" for c in buf) - 1)
            else:
                st["buf"] += tok
            return

        reset = True
        if tid == g["{"]:
            stack.append(["brace", ""])
        elif tid == g["}"]:
            if top is not None and top[0] == "brace":
                tag = stack.pop()[1]
                if tag == "frac1":
                    st["pending"], reset = "frac2", False
                elif tag in {"sup", "sub"}:
                    st[f"{tag}_done"], reset = True, False
        elif tid == g[r"\end"]:
            if top is not None and top[0] == "env" and g["{"] is not None and g["}"] is not None:
                env = stack.pop()[1]
                st["forced"] = [g["{"], *(self._t2i[c] for c in env if c in self._t2i), g["}"]] + st["forced"]
        elif tid in {g["&"], g[r"\\"]}:
            if top is not None and top[0] == "env":
                top[3] = top[3] + 1 if tid == g["&"] else 0
        elif tid in {g["^"], g["_"]}:
            st["pending"], reset = ("sup" if tid == g["^"] else "sub"), False
        elif tid in self._pend_map:
            st["pending"] = self._pend_map[tid]
        elif tid in self._frac_ids:
            st["pending"] = "frac1"
        elif tid in self._text_ids:
            st["pending"] = "text"
        elif tid in self._accent_ids:
            st["pending"] = "accent"
        elif tok == " ":
            reset = False
        if reset:
            st["sup_done"] = st["sub_done"] = False

    @staticmethod
    def _preprocess_crop(crop_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Resize formula crop into its aspect-matched bucket with white padding."""
        h, w = crop_rgb.shape[:2]

        def _cost(b: tuple[int, int]) -> float:
            s = min(b[0] / max(h, 1), b[1] / max(w, 1), 1.35)
            return (
                max(0.0, 1.0 - s) * 4.0
                + max(0.0, 22.0 - h * s) * 0.15
                + (1.0 - h * s * w * s / (b[0] * b[1])) * 0.35
                + (b[0] * b[1]) / 1e6
            )

        bh, bw = min(_FORMULA_BUCKETS, key=_cost)
        sc = min(bh / max(h, 1), bw / max(w, 1), 1.5)
        nw, nh = max(1, min(bw, round(w * sc))), max(1, min(bh, round(h * sc)))
        canvas = np.full((bh, bw, 3), 255, dtype=np.uint8)
        y0 = (bh - nh) // 2
        filt = Image.BOX if sc < 1.0 else Image.BICUBIC
        canvas[y0 : y0 + nh, 0:nw] = np.asarray(Image.fromarray(crop_rgb).resize((nw, nh), filt), dtype=np.uint8)
        return canvas.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0), (bh, bw)

    @smart_inference_mode()
    def predict(self, crops_bgr: list[np.ndarray], ocr_det: nn.Module, max_len: int = 256) -> list[str]:
        """Batch-recognize display formula crops using shared `ocr_det` features and syntax-constrained decoding."""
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
            batch = torch.stack([torch.from_numpy(c) for _, c in items]).to(device=dev, dtype=det_dt)
            p2, p3, p4 = _tap_backbone(ocr_det, batch)
            f2, f3 = self.p2_down(p2.to(dt)), self.p3_proj(p3.to(dt))
            f4 = F.interpolate(self.p4_proj(p4.to(dt)), size=f3.shape[-2:], mode="bilinear", align_corners=False)
            feat = self.fuse(torch.cat([f2, f3, f4], dim=1))
            _, D, h8, w8 = feat.shape
            half = D // 2
            omega = torch.exp(torch.arange(0, half, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / half))
            ys = torch.arange(h8, device=dev, dtype=torch.float32)[:, None] * omega
            xs = torch.arange(w8, device=dev, dtype=torch.float32)[:, None] * omega
            pe_y = torch.cat([ys.sin(), ys.cos()], -1)[:, None, :].expand(h8, w8, half)
            pe_x = torch.cat([xs.sin(), xs.cos()], -1)[None, :, :].expand(h8, w8, half)
            pe = torch.cat([pe_y, pe_x], -1).reshape(1, h8 * w8, D).to(dt)
            mem_parts.append(self.vis_norm(self.vis_enc(feat.flatten(2).transpose(1, 2) + pe)))

        B, s_max = len(all_idxs), max(m.shape[1] for m in mem_parts)
        if len(mem_parts) == 1:
            mem, mem_mask = mem_parts[0], None
        else:
            mem = mem_parts[0].new_zeros((B, s_max, self.d_model))
            mem_mask = torch.zeros((B, 1, 1, s_max), dtype=torch.bool, device=dev)
            pos = 0
            for m in mem_parts:
                mem[pos : pos + m.shape[0], : m.shape[1]] = m
                mem_mask[pos : pos + m.shape[0], :, :, : m.shape[1]] = True
                pos += m.shape[0]

        steps = min(max_len, self.max_seq_len)
        mem_kvs = [layer.project_memory(mem) for layer in self.dec_layers]
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.dec_layers)
        cur = torch.full((B, 1), self.BOS, dtype=torch.long, device=dev)
        zero_l = torch.zeros(1, dtype=torch.long, device=dev)
        seqs: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        states = [
            {"stack": [], "pending": "", "buf": "", "forced": [], "sup_done": False, "sub_done": False, "rem": steps}
            for _ in range(B)
        ]

        for t in range(steps):
            x_t = self.tok_emb(cur) + self.pos_emb(zero_l + t)[None, :]
            for li, layer in enumerate(self.dec_layers):
                x_t, self_kvs[li] = layer.forward_step(x_t, mem_kvs[li], self_kvs[li], mem_mask)
            logits_np = self.lm_head(self.dec_norm(x_t[:, 0])).float().cpu().numpy()
            nxt_list, rem = [self.PAD] * B, steps - 1 - t
            for b in range(B):
                if done[b]:
                    continue
                st = states[b]
                if not st["forced"]:
                    sq = seqs[b]
                    is_rep = t >= 24 and any(
                        sq[t - k :] == sq[t - 2 * k : t - k] == sq[t - 3 * k : t - 2 * k] == sq[t - 4 * k : t - 3 * k]
                        for k in (1, 2, 3, 4, 6)
                    )
                    p = st["pending"]
                    p_need = (
                        4 if p == "frac1" else 3 if p in {"colspec", "left_delim"} else 2 if p and p != "begin" else 0
                    )
                    need = (
                        1
                        + p_need
                        + sum(
                            (
                                3
                                if f[1] == "frac1"
                                else len(st["buf"]) + 7
                                if f[1] == "begin_name"
                                else 2
                                if f[1] == "colspec"
                                else 1
                            )
                            if f[0] == "brace"
                            else 2
                            if f[0] == "left"
                            else len(f[1]) + 3
                            for f in st["stack"]
                        )
                    )
                    st["rem"] = rem - need
                    if is_rep or rem <= need:
                        st["forced"] = self._grammar_close(st, sq)
                was_forced = bool(st["forced"])
                tid = self._grammar_pick(st, logits_np[b])
                if not was_forced:
                    self._grammar_step(st, tid)
                seqs[b].append(tid)
                nxt_list[b] = tid
                done[b] = tid == self.EOS
            if all(done):
                break
            cur = torch.tensor(nxt_list, dtype=torch.long, device=dev)[:, None]

        for idx, row in zip(all_idxs, seqs):
            out[idx] = self._decode_ids(row)
        return out


class DocumentParser(nn.Module):
    """Unified shared-backbone layout, table, display-formula, and reading-order parser attached to `OCRModel`."""

    def __init__(self, cfg: dict[str, Any]):
        """Initialize head-only layout, table, and formula heads (zero duplicated backbone weights)."""
        super().__init__()
        lcfg = cfg["layout"]
        self.layout_yaml = lcfg["yaml"]
        self.n_frozen = int(lcfg.get("n_frozen", 7))
        self.layout_stride = list(lcfg.get("stride", [16.0, 32.0, 64.0]))
        self.layout_end2end = bool(lcfg.get("end2end", True))
        self.thresholds: dict[int, float] = {int(k): float(v) for k, v in lcfg["thresholds"].items()}
        self.pic_scan_ign = float(lcfg.get("pic_scan_ign", 0.55))

        lay = DetectionModel(self.layout_yaml, nc=len(LAYOUT_TYPES), verbose=False).float().eval()
        lay.end2end = self.layout_end2end
        lay.fuse(verbose=False)
        for i in range(self.n_frozen):
            lay.model[i] = nn.Identity()  # discard backbone layers — shared with OCRModel._DetNet!
        lay.model[-1].dynamic = True
        lay.load_state_dict(lcfg["state_dict"], strict=True)
        self.layout = lay
        self.table = _TableNet(cfg["table"]).eval() if "table" in cfg else None
        self.formula = _FormulaNet(cfg["formula"]).eval() if "formula" in cfg else None

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Serialize head-only DocumentParser components in FP16 CPU format (zero duplicated backbone)."""
        lay = {
            "yaml": self.layout_yaml,
            "n_frozen": self.n_frozen,
            "stride": self.layout_stride,
            "end2end": self.layout_end2end,
            "thresholds": dict(self.thresholds),
            "pic_scan_ign": self.pic_scan_ign,
            "state_dict": _half_sd(self.layout.state_dict()),
        }
        out: dict[str, Any] = {"layout": lay}
        if self.table is not None:
            out["table"] = self.table.state_dict_ckpt()
        if self.formula is not None:
            out["formula"] = self.formula.state_dict_ckpt()
        return out

    @smart_inference_mode()
    def run_layout_img(self, orig_img: np.ndarray, ocr_det: nn.Module, imgsz: int = 1920) -> list[list[float]]:
        """Lazily run shared frozen backbone + C3S layout head on a BGR page (zero plain-OCR overhead)."""
        imgsz = max(64, (imgsz + 63) // 64 * 64)
        lb = LetterBox((imgsz, imgsz), auto=True, scaleup=True, stride=64)(image=orig_img)
        p = next(ocr_det.parameters())
        x = torch.from_numpy(np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))[None]).to(p.device, p.dtype) * (
            1.0 / 255.0
        )
        _, p3, p4 = _tap_backbone(ocr_det, x)
        dt = next(self.layout.parameters()).dtype
        y: list[torch.Tensor | None] = [None] * self.n_frozen
        y[4], y[6] = p3.to(dt), p4.to(dt)
        h = y[6]
        for i in range(self.n_frozen, len(self.layout.model)):
            m = self.layout.model[i]
            h = m(h if m.f == -1 else y[m.f] if isinstance(m.f, int) else [h if j == -1 else y[j] for j in m.f])
            y.append(h)
        raw = h[0] if isinstance(h, (tuple, list)) else h
        min_c = min(self.thresholds.get(c, 0.25) for c in LAYOUT_TYPES)
        det = nms.non_max_suppression(
            raw.float(), conf_thres=min_c, iou_thres=0.50, max_det=300, end2end=self.layout_end2end
        )[0]
        if not len(det):
            return []
        det[:, :4] = ops.scale_boxes(x.shape[2:], det[:, :4], orig_img.shape[:2])
        return [
            [float(b[0]), float(b[1]), float(b[2]), float(b[3]), int(b[5]), float(b[4])] for b in det.cpu().tolist()
        ]

    @staticmethod
    def _mk_block(
        btype: str, conf: float, bbox: list[float], text: str = "", html: str | None = None, level: int | None = None
    ) -> dict[str, Any]:
        """Build a normalized block dictionary."""
        return {
            "id": -1,
            "type": btype,
            "confidence": conf,
            "bbox": bbox,
            "text": text,
            "html": html,
            "level": level,
            "parent": None,
        }

    @smart_inference_mode()
    def parse(
        self,
        orig_img: np.ndarray,
        words: list[dict[str, Any]],
        ocr_det: nn.Module,
        lines_fn: Callable[[np.ndarray], list[list[int]]],
        imgsz: int = 1920,
    ) -> list[dict[str, Any]]:
        """Parse a page image and OCR word list into reading-order document blocks."""
        H, W = orig_img.shape[:2]
        pa, is_vert = float(max(1, W * H)), _is_vertical_cjk(words)
        cands = [
            b
            for b in self.run_layout_img(orig_img, ocr_det, imgsz)
            if b[5] >= self.thresholds.get(int(b[4]), 0.25)
            and not (b[4] == 6 and max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / pa >= self.pic_scan_ign)
        ]
        cands.sort(key=lambda b: -b[5])
        kept: list[list[float]] = []
        for b in cands:
            ba, b_prose = _area(b), b[4] not in {2, 6, 8}
            sup = False
            for k in kept:
                inter, ka = _inter(b, k), _area(k)
                if inter <= 0:
                    continue
                if inter / ba > 0.70 and not (k[4] == 6 and (b[4] == 8 or (b[4] != 6 and ba < 0.75 * ka))):
                    sup = True
                    break
                if b_prose and k[4] not in {2, 6, 8} and inter / ka > 0.70:
                    sup = True
                    break
            if sup:
                continue
            if b[4] == 8:
                kept = [
                    k
                    for k in kept
                    if not (k[4] != 8 and (k[4] == 6 or _area(k) < 0.50 * ba) and _inter(b, k) / _area(k) > 0.70)
                ]
            kept.append(b)

        buckets: list[list[dict[str, Any]]] = [[] for _ in kept]
        orphans: list[dict[str, Any]] = []
        for w in words:
            wb = _poly_xyxy(w["polygon"])
            wa = _area(wb)
            best_i, best_key = -1, (0.0, 0, 0.0)
            for bi, b in enumerate(kept):
                if (ov := _inter(wb, b) / wa) > 0.25:
                    p_bonus = 1.0 if ov >= 0.50 and LAYOUT_TYPES[b[4]] in _PROSE_TYPES else 0.0
                    key = (p_bonus + round(ov * 20) / 20.0, int(b[4] != 6), b[5])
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
                (
                    float((p := np.asarray([ws[i]["polygon"] for i in ln], np.float32))[:, :, ax].min()),
                    float(p[:, :, ax].max()),
                )
                for ln in lns
            ]
            single_line, parts = btype in {"caption", "section_header", "title"}, [strs[0]]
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
            if btype == "formula" and txt:
                ns = [ch for ch in txt if not ch.isspace()]
                if (n_cjk := sum(_is_cjk(ch) for ch in ns)) >= 3 and n_cjk >= 0.4 * len(ns):
                    btype = "text"
            html_s = None
            if btype == "table" and self.table is not None:
                x1, y1, x2, y2 = (
                    max(0, int(b[0] - 6)),
                    max(0, int(b[1] - 6)),
                    min(W, int(b[2] + 6)),
                    min(H, int(b[3] + 6)),
                )
                html_s, txt = self.table.predict(
                    orig_img[y1:y2, x1:x2], (float(x1), float(y1), float(x2), float(y2)), words, ocr_det
                )
                if html_s is None or not re.sub(r"<[^>]+>|\s+", "", html_s):
                    btype, html_s, txt = "text", None, (_join_lines(ws, "text") if ws else "")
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
            m = _HEADING_NUM_RE.match(txt) if btype == "section_header" else None
            lvl = (
                1
                if btype == "title"
                else (min(6, 2 + m.group(1).count(".")) if m else (2 if btype == "section_header" else None))
            )
            raw_blocks.append(
                self._mk_block(
                    btype, float(b[5]), [float(b[0]), float(b[1]), float(b[2]), float(b[3])], txt, html_s, lvl
                )
            )

        if formula_crops and self.formula is not None:
            for bi, latex in zip(formula_indices, self.formula.predict(formula_crops, ocr_det)):
                if latex and re.sub(r"\\(?:begin|end)\{[^}]+\}|[&\s\\]", "", latex):
                    raw_blocks[bi]["text"] = latex
                elif raw_blocks[bi]["text"]:
                    raw_blocks[bi]["type"] = "text"

        if orphans:
            ps = np.asarray([w["polygon"] for w in orphans], dtype=np.float32)
            for ln in _group_lines(orphans):
                lp = ps[ln]
                if lt := _join_tokens([orphans[i]["text"] for i in ln]):
                    bx = [
                        float(lp[:, :, 0].min()),
                        float(lp[:, :, 1].min()),
                        float(lp[:, :, 0].max()),
                        float(lp[:, :, 1].max()),
                    ]
                    raw_blocks.append(self._mk_block("text", 0.0, bx, lt))

        axis = 0 if is_vert else 1
        hs = [hv for w in words if (hv := float(np.ptp(np.asarray(w["polygon"], dtype=np.float32)[:, axis]))) >= 4.0]
        if hs:
            h_med = float(np.median(hs))
        elif raw_blocks:
            bhs = [
                max(4.0, (b["bbox"][2] - b["bbox"][0]) if is_vert else (b["bbox"][3] - b["bbox"][1]))
                for b in raw_blocks
            ]
            h_med = float(np.median(bhs)) * 0.35
        else:
            h_med = 18.0
        hdr = sorted(
            [i for i, b in enumerate(raw_blocks) if b["type"] == "page_header"],
            key=lambda i: (raw_blocks[i]["bbox"][1], raw_blocks[i]["bbox"][0]),
        )
        ftr = sorted(
            [i for i, b in enumerate(raw_blocks) if b["type"] == "page_footer"],
            key=lambda i: (raw_blocks[i]["bbox"][1], raw_blocks[i]["bbox"][0]),
        )
        body = [i for i, b in enumerate(raw_blocks) if b["type"] not in _OMIT_MD_TYPES]
        body_fl = frozenset(k for k, i in enumerate(body) if raw_blocks[i]["type"] in _FLOAT_TYPES)
        body_ord = (
            [body[k] for k in _reading_order([raw_blocks[i]["bbox"] for i in body], h_med, body_fl, is_vert=is_vert)]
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
                    dists = (
                        (
                            math.hypot(
                                max(0.0, f["bbox"][0] - bx2, bx1 - f["bbox"][2]),
                                max(0.0, f["bbox"][1] - by2, by1 - f["bbox"][3]),
                            ),
                            f["id"],
                        )
                        for f in floats
                    )
                    best = min(dists, default=(max_d, None))
                    if best[0] < max_d:
                        b["parent"] = best[1]
        return ordered
