# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import html
import math
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.ocr import OCRPredictor
from ultralytics.nn.modules.transformer import AIFI
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import nms, ops
from ultralytics.utils.metrics import bbox_ioa
from ultralytics.utils.torch_utils import smart_inference_mode

LAYOUT_TYPES = (
    *("caption", "footnote", "formula", "list_item", "page_footer", "page_header"),
    *("picture", "section_header", "table", "text", "title"),
)
_FORMULA, _PICTURE, _TABLE = 2, 6, 8  # LAYOUT_TYPES indices with their own handling
_RUNNING = {"page_header", "page_footer"}  # repeated page furniture, optionally omitted from Markdown
_TABLE_SIZES = ((640, 640), (896, 448), (448, 896), (1280, 320), (320, 1280))  # training (w, h) buckets
_FORMULA_SIZES = ((64, 256), (64, 512), (96, 512), (96, 768), (128, 512), (160, 640), (256, 640))  # (h, w) buckets
_CJK = "\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef"

# LaTeX constructs opened by a token, as (kind, *tokens that close it), outermost first
_ARG = ("arg", "{", "}")
_LATEX_OPEN: dict[str, tuple[tuple[str, ...], ...]] = {
    **dict.fromkeys((r"\frac", r"\tfrac", r"\dfrac", r"\cfrac", r"\binom", r"\tbinom", r"\dbinom"), (_ARG, _ARG)),
    **dict.fromkeys((r"\vec", r"\hat", r"\bar", r"\tilde", r"\dot", r"\ddot", r"\acute", r"\grave"), (_ARG,)),
    **dict.fromkeys((r"\breve", r"\check", r"\overline", r"\underline", r"\widehat", r"\widetilde"), (_ARG,)),
    **dict.fromkeys(("^", "_"), (_ARG,)),
    **dict.fromkeys((r"\text", r"\mbox", r"\textrm", r"\textbf", r"\textit", r"\textsf", r"\texttt"), (("text", "}"),)),
    "{": (("group", "}"),),
    r"\substack": (("substack", "}"),),
    r"\left": (("left", r"\right", "."), ("delim", ".")),
    r"\begin": (("name",),),
}
_LATEX_COMMANDS = {  # commands with arguments that, unlike those above, can be an argument themselves
    **dict.fromkeys((r"\mathrm", r"\mathbf", r"\mathbb", r"\mathcal", r"\mathsf", r"\mathfrak", r"\mathit"), (_ARG,)),
    **dict.fromkeys((r"\mathtt", r"\boldsymbol", r"\pmb", r"\operatorname", r"\sqrt", r"\boxed", r"\pmod"), (_ARG,)),
    **dict.fromkeys((r"\underbrace", r"\overbrace", r"\overrightarrow", r"\overleftarrow", r"\mathop"), (_ARG,)),
    **dict.fromkeys((r"\overset", r"\underset", r"\stackrel"), (_ARG, _ARG)),
    **{rf"\{b}{s}": (("delim", "."),) for b in ("big", "Big", "bigg", "Bigg") for s in ("", "l", "r", "m")},
}
_LATEX_BANNED = {"$", "%", "#", r"\hspace", r"\vspace", r"\kern", r"\mkern"}  # comments, math shifts, and pure spacing
_LATEX_ENVS = ("aligned", "array", "bmatrix", "cases", "pmatrix", "matrix", "vmatrix", "Vmatrix", "Bmatrix", "gathered")
_LATEX_DELIMS = {
    *(*"()[]|./ ", r"\{", r"\}", r"\|", r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil"),
    *(r"\vert", r"\Vert", r"\backslash", r"\uparrow", r"\downarrow", r"\Downarrow"),
}
_LATEX_TEXT = {r"\%", r"\#", r"\&", r"\_", r"\$", r"\{", r"\}", r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad"}


def _join_words(words: list[str]) -> str:
    """Join words with spaces, except between two CJK characters."""
    return re.sub(f"(?<=[{_CJK}]) (?=[{_CJK}])", "", " ".join(w for w in words if w))


def lines_to_text(words: list[dict[str, Any]]) -> str:
    """Join OCR words into one text line per detected line."""
    lines: dict[int, list[str]] = {}
    for w in words:
        lines.setdefault(w.get("line", 0), []).append(w["text"])
    return "\n".join(_join_words(lines[k]) for k in sorted(lines))


def blocks_to_markdown(blocks: list[dict[str, Any]], headers_footers: bool = True) -> str:
    """Render ordered document blocks as Markdown, optionally omitting running page headers and footers.

    Args:
        blocks (list[dict[str, Any]]): Ordered document blocks from `DocumentParser.parse()`.
        headers_footers (bool): Include `page_header` and `page_footer` blocks in the rendered Markdown.

    Returns:
        (str): Rendered Markdown string.
    """
    parts = []
    for b in blocks:
        kind, text = b["type"], b["text"].strip()
        if not text or (not headers_footers and kind in _RUNNING):
            continue
        if kind == "formula":
            text = f"$$\n{text}\n$$"
        elif kind == "footnote":
            text = f"> {text}"
        elif kind == "list_item" and not re.match(r"([-*•]|\d+[.)])\s", text):
            text = f"- {text}"
        elif kind in {"title", "section_header", "caption"}:
            pre, post = ("*", "*") if kind == "caption" else ("#" * b["level"] + " ", "")
            text = "\n\n".join(f"{pre}{p}{post}" for p in text.split("\n\n"))
        parts.append(text)
    return "\n\n".join(parts)


def _conv_gn(ci: int, co: int, k: int = 3, s: int = 1, p: int = 1, g: int = 16) -> nn.Sequential:
    """Build a Conv2d, GroupNorm, and SiLU block."""
    return nn.Sequential(nn.Conv2d(ci, co, k, s, p, bias=False), nn.GroupNorm(g, co), nn.SiLU(inplace=True))


def _encoder(d: int, nh: int, ff: int, n: int) -> nn.TransformerEncoder:
    """Build a pre-norm GELU transformer encoder."""
    layer = nn.TransformerEncoderLayer(d, nh, ff, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class _AxialBlock(nn.Module):
    """Self-attention along the rows and then the columns of an `(R, C, D)` table cell grid."""

    def __init__(self, d: int, nh: int):
        super().__init__()
        self.row_norm, self.row_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, nh, batch_first=True)
        self.col_norm, self.col_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, nh, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.row_norm(x)
        x = x + self.row_attn(y, y, y, need_weights=False)[0]
        y = self.col_norm(x.transpose(0, 1))
        x = x + self.col_attn(y, y, y, need_weights=False)[0].transpose(0, 1)
        return x + self.ff(x)


class _TableNet(nn.Module):
    """Table structure head that splits a crop into rows and columns, then merges cells across missing edges."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg, sd = cfg, cfg["state_dict"]
        d, nh = cfg["d"], cfg["nhead"]
        self.lat2, self.lat3, self.lat4 = (nn.Conv2d(sd[f"lat{i}.weight"].shape[1], d, 1) for i in (2, 3, 4))
        self.fuse = nn.Sequential(*_conv_gn(d, d), *_conv_gn(d, d))
        self.row_proj, self.row_tf = nn.Linear(2 * d, d), _encoder(d, nh, d * 2, 2)
        self.row_head, self.row_off = nn.Linear(d, 1), nn.Linear(d, 1)
        self.col_proj, self.col_tf = nn.Linear(2 * d, d), _encoder(d, nh, d * 2, 2)
        self.col_head, self.col_off = nn.Linear(d, 1), nn.Linear(d, 1)
        self.pos_y, self.pos_x = nn.Parameter(torch.zeros(1, d, 320)), nn.Parameter(torch.zeros(1, d, 320))
        self.cell_proj = nn.Sequential(nn.Linear(d * 8 + 4, d), nn.LayerNorm(d), nn.SiLU(inplace=True))
        self.axial = nn.ModuleList(_AxialBlock(d, nh) for _ in range(3))
        self.left_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.up_edge_head = nn.Sequential(nn.Linear(d * 4, d), nn.SiLU(inplace=True), nn.Linear(d, 1))
        self.load_state_dict(sd)

    def _splits(self, probs: np.ndarray, offsets: np.ndarray, lo: float, hi: float, wide: bool = False) -> np.ndarray:
        """Decode split probabilities and sub-bin offsets into sorted grid boundaries from `lo` to `hi`."""
        n = len(probs) - 1
        margin = max(0.008 * (hi - lo), 1.0 / n)
        i_lo, i_hi = max(1, math.ceil((lo + margin) * n)), min(n - 1, math.floor((hi - margin) * n))
        peaks: list[int] = []
        for i in range(i_lo, i_hi + 1):
            if probs[i] >= max(self.cfg["thresh"], probs[i - 1], probs[i + 1]):
                if not peaks or i - peaks[-1] >= self.cfg["min_dist"]:
                    peaks.append(i)
                elif probs[i] > probs[peaks[-1]]:
                    peaks[-1] = i
        cuts = [p + float(offsets[p]) for p in peaks]
        if wide:  # a wide gutter spreads its probability over many bins without a clear peak
            idx = np.flatnonzero(probs[i_lo : i_hi + 1] >= 0.12) + i_lo
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(run) and probs[run].sum() >= 2.0 and not any(run[0] - 2 <= p <= run[-1] + 2 for p in peaks):
                    cuts.append(float((run * probs[run]).sum() / probs[run].sum()))
        cuts = [min(max(c / n, lo + margin * 0.5), hi - margin * 0.5) for c in sorted(cuts)]
        return np.array([lo, *(c for c, prev in zip(cuts, [lo, *cuts]) if c > prev + 1e-4), hi])

    def predict(
        self, img: np.ndarray, x1: int, y1: int, words: list[dict[str, Any]], boxes: np.ndarray, det: nn.Module
    ) -> tuple[str, str] | None:
        """Return the `(html, markdown)` of a BGR table crop with its corner at `(x1, y1)`, or None if not a table."""
        H, W = img.shape[:2]
        wt, ht = min(_TABLE_SIZES, key=lambda s: abs(math.log(s[0] / s[1]) - math.log(W / H)))
        sc = min(wt / W, ht / H)
        nw, nh = max(1, round(W * sc)), max(1, round(H * sc))
        px, py = (wt - nw) // 2, (ht - nh) // 2
        rgb = np.ascontiguousarray(img[..., ::-1])
        canvas = np.full((ht, wt, 3), np.median(rgb[:4].reshape(-1, 3), axis=0).astype(np.uint8))
        canvas[py : py + nh, px : px + nw] = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
        p2, p3, p4 = (f.to(self.pos_x.dtype) for f in det.tap(canvas[None]))
        fh, fw = p2.shape[-2:]
        fm = self.lat2(p2)
        for f in (self.lat3(p3), self.lat4(p4)):
            fm = fm + F.interpolate(f, size=(fh, fw), mode="bilinear", align_corners=False)
        fm = self.fuse(fm)

        out = []
        for dim, n, pos, proj, tf, head, off in (
            (3, fh, self.pos_y, self.row_proj, self.row_tf, self.row_head, self.row_off),
            (2, fw, self.pos_x, self.col_proj, self.col_tf, self.col_head, self.col_off),
        ):
            pe = F.interpolate(pos, size=n, mode="linear", align_corners=False).transpose(1, 2)
            seq = tf(proj(torch.cat([fm.mean(dim), fm.amax(dim)], 1).transpose(1, 2)) + pe)
            out += [head(seq)[0, :, 0].float().sigmoid(), off(seq)[0, :, 0].float().tanh() * 0.5]
        rp, ro, cp, co = np.split(torch.cat(out).cpu().numpy(), np.cumsum([fh, fh, fw]))
        ys = self._splits(rp, ro, py / ht, (py + nh) / ht)
        xs = self._splits(cp, co, px / wt, (px + nw) / wt, wide=True)
        R, C = len(ys) - 1, len(xs) - 1
        if C < 2:
            return None

        def grid(*edges: np.ndarray) -> torch.Tensor:
            """Stack per-column x and per-row y edges into flat `(R * C, 4)` boxes."""
            cells = np.stack(
                [np.broadcast_to(e if i % 2 == 0 else e[:, None], (R, C)) for i, e in enumerate(edges)], -1
            )
            return torch.from_numpy(cells.reshape(-1, 4).astype(np.float32)).to(fm.device)

        from torchvision.ops import roi_align

        fx, fy = xs[:-1] * fw, ys[:-1] * fh
        fx2, fy2 = np.maximum(xs[1:] * fw, fx + 0.5), np.maximum(ys[1:] * fh, fy + 0.5)
        dx, dy = max(1.0, 0.012 * fw), max(1.0, 0.012 * fh)
        cell, left, top = (
            roi_align(fm.float(), [b], size, aligned=True).to(fm.dtype).flatten(1)
            for b, size in (
                (grid(fx, fy, fx2, fy2), (2, 2)),
                (grid(np.maximum(0, fx - dx), fy, np.minimum(fw, fx + dx), fy2), (2, 1)),
                (grid(fx, np.maximum(0, fy - dy), fx2, np.minimum(fh, fy + dy)), (1, 2)),
            )
        )
        coords = grid(xs[:-1], ys[:-1], xs[1:], ys[1:]).to(fm.dtype)
        g = self.cell_proj(torch.cat([cell, left, top, coords], -1)).view(R, C, -1)
        for blk in self.axial:
            g = blk(g)
        ml = self.left_edge_head(torch.cat([g, F.pad(g, (0, 0, 1, 0))[:, :-1], left.view(R, C, -1)], -1))
        mu = self.up_edge_head(torch.cat([g, F.pad(g, (0, 0, 0, 0, 1, 0))[:-1], top.view(R, C, -1)], -1))
        ml, mu = (torch.cat([ml, mu], -1).float().sigmoid() >= self.cfg["edge_thresh"]).cpu().numpy().transpose(2, 0, 1)
        xs = x1 + W * np.array([0, *((xs[1:-1] * wt - px) / nw).clip(0.005, 0.995), 1])
        ys = y1 + H * np.array([0, *((ys[1:-1] * ht - py) / nh).clip(0.005, 0.995), 1])
        return self._render(ml, mu, xs, ys, words, boxes)

    @staticmethod
    def _render(
        ml: np.ndarray, mu: np.ndarray, xs: np.ndarray, ys: np.ndarray, words: list[dict[str, Any]], boxes: np.ndarray
    ) -> tuple[str, str]:
        """Merge grid cells by their left/up masks, fill them with OCR words, and render `(html, markdown)`."""
        (R, C), cells = ml.shape, []
        free = np.ones((R, C), bool)
        for r in range(R):
            for c in range(C):
                if free[r, c]:
                    rs = cs = 1
                    while c + cs < C and ml[r, c + cs] and free[r, c + cs] and not (r and mu[r, c + cs]):
                        cs += 1
                    span = slice(c + 1, c + cs)
                    while r + rs < R and (free & mu)[r + rs, c] and (free & (ml | mu))[r + rs, span].all():
                        rs += 1
                    free[r : r + rs, c : c + cs] = False
                    cells.append((r, c, rs, cs))
        cell_boxes = np.array([(xs[c], ys[r], xs[c + cs], ys[r + rs]) for r, c, rs, cs in cells])

        fill: list[dict[int, list[str]]] = [{} for _ in cells]  # cell -> text line -> words
        ioa = bbox_ioa(cell_boxes, boxes)
        for i in np.flatnonzero(ioa.sum(0) > 0.5):  # words mostly inside the table
            fill[ioa[:, i].argmax()].setdefault(words[i]["line"], []).append(words[i]["text"])
        texts = [_join_words([_join_words(line) for _, line in sorted(f.items())]) for f in fill]

        rows: list[list[str]] = [[] for _ in range(R)]
        for (r, _, rs, cs), t in zip(cells, texts):
            span = (f' colspan="{cs}"' if cs > 1 else "") + (f' rowspan="{rs}"' if rs > 1 else "")
            rows[r].append(f"<td{span}>{html.escape(t)}</td>")
        out = "<table>" + "".join(f"<tr>{''.join(r)}</tr>" for r in rows) + "</table>"
        if len(cells) < R * C or not any(texts):  # Markdown tables cannot hold merged cells
            return out, out if any(texts) else ""
        md = ["| " + " | ".join(t.replace("|", "\\|") for t in texts[r * C : r * C + C]) + " |" for r in range(R)]
        return out, "\n".join([md[0], "| " + " | ".join(["---"] * C) + " |", *md[1:]])


class _DecoderLayer(nn.Module):
    """Pre-norm transformer decoder layer with cached self-attention and cross-attention keys and values."""

    def __init__(self, d: int, nh: int, ff: int):
        super().__init__()
        self.nh = nh
        self.norm1, self.self_qkv, self.self_out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm2, self.cross_q = nn.LayerNorm(d), nn.Linear(d, d)
        self.cross_kv, self.cross_out = nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.norm3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Identity(), nn.Linear(ff, d))

    def heads(self, x: torch.Tensor, n: int) -> tuple[torch.Tensor, ...]:
        """Split `(B, T, n * D)` projections into `n` tensors shaped `(B, heads, T, head_dim)`."""
        return x.view(*x.shape[:2], n, self.nh, -1).permute(2, 0, 3, 1, 4).unbind()

    def forward(self, x: torch.Tensor, mem: tuple, cache: tuple | None, mask: torch.Tensor | None) -> tuple:
        q, k, v = self.heads(self.self_qkv(self.norm1(x)), 3)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        x = x + self.self_out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        q = self.heads(self.cross_q(self.norm2(x)), 1)[0]
        x = x + self.cross_out(F.scaled_dot_product_attention(q, *mem, attn_mask=mask).transpose(1, 2).flatten(2))
        return x + self.ffn(self.norm3(x)), (k, v)


class _FormulaNet(nn.Module):
    """Autoregressive LaTeX recognizer for display formulas with syntax-constrained greedy decoding."""

    BOS, EOS, MAX_LEN = 1, 2, 256

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        sd, d, nh, ff = cfg["state_dict"], cfg["d_model"], cfg["nhead"], cfg["dim_ff"]
        self.vocab: list[str] = cfg["vocab"]
        self.p2_down = _conv_gn(sd["p2_down.0.weight"].shape[1], 128, 3, 2, 1)
        self.p3_proj = _conv_gn(sd["p3_proj.0.weight"].shape[1], 192, 1, 1, 0)
        self.p4_proj = _conv_gn(sd["p4_proj.0.weight"].shape[1], 128, 1, 1, 0)
        self.fuse = _conv_gn(448, d, g=24 if d % 24 == 0 else 32)
        self.vis_enc, self.vis_norm = _encoder(d, nh, ff, cfg["enc_layers"]), nn.LayerNorm(d)
        self.tok_emb, self.pos_emb = nn.Embedding(len(self.vocab), d), nn.Embedding(cfg["max_seq_len"], d)
        self.dec_layers = nn.ModuleList(_DecoderLayer(d, nh, ff) for _ in range(cfg["dec_layers"]))
        self.dec_norm = nn.LayerNorm(d)
        self.load_state_dict(sd)

        self.ids = {t: i for i, t in enumerate(self.vocab)}

        def ids(cond: Any) -> np.ndarray:
            return np.array([i for i, t in enumerate(self.vocab) if cond(t)])

        self.openers = ids(lambda t: t in _LATEX_OPEN or t in _LATEX_COMMANDS)
        self.banned = ids(_LATEX_BANNED.__contains__)
        self.not_delim = ids(lambda t: t not in _LATEX_DELIMS)
        self.not_atom = ids(
            lambda t: (
                t in {"<PAD>", "<BOS>", "<EOS>", "}", "&", r"\\", r"\end", r"\right", r"\middle"}
                or (t in _LATEX_OPEN and t != "{")
            )
        )
        self.not_text = ids(lambda t: t in {*"^_&"} or (t[0] == "\\" and t not in _LATEX_TEXT))

    def _constrain(self, row: np.ndarray, state: SimpleNamespace, rem: int) -> int:
        """Return the best next token that keeps the LaTeX balanced and closable in `rem` more tokens.

        `state.frames` is a stack of open constructs. Each frame knows the tokens that would close it, so running out of
        budget or repeating tokens can always end in a valid formula by emitting them innermost first.
        """

        def push(kind: str, *close: str, cells: int = 0) -> None:
            state.frames.append(SimpleNamespace(kind=kind, close=close, used="", buf="", cells=cells, left=cells))
            if kind == "name":
                update_name()
            if kind in {"name", "cols", "text", "substack"}:
                state.forced.append("{")

        def update_name() -> None:
            env = next(e for e in _LATEX_ENVS if e.startswith(state.frames[-1].buf))
            cols = ("{", "c", "}") if env == "array" else ()
            state.frames[-1].close = (*env[len(state.frames[-1].buf) :], "}", *cols, r"\end", "{", *env, "}")

        frames, seq = state.frames, state.seq
        need = 1 + sum(len(f.close) for f in frames)
        looping = len(seq) >= 24 and any(seq[-k:] * 4 == seq[-4 * k :] for k in (1, 2, 3, 4, 6))
        if not state.forced and (rem <= need or looping):
            state.forced = [*(t for f in reversed(frames) for t in f.close), "<EOS>"]
        if state.forced:
            return self.ids[state.forced.pop(0)]

        top = frames[-1]
        kind, inner = top.kind, None
        row[self.banned] = -np.inf
        if kind == "name":
            inner = {e[len(top.buf)] for e in _LATEX_ENVS if e.startswith(top.buf) and e != top.buf}
            inner |= {"}"} if top.buf in _LATEX_ENVS else set()
        elif kind == "cols":
            inner = {*"lcr| "} | ({"}"} if set(top.buf) & set("lcr") else set())
        if inner is not None:
            tok = max(inner, key=lambda t: row[self.ids[t]])
        else:
            if kind in {"delim", "arg"}:
                row[self.not_delim if kind == "delim" else self.not_atom] = -np.inf
            else:
                kinds = {f.kind for f in frames}
                allowed = {
                    "<EOS>": len(frames) == 1,
                    "}": kind in {"group", "text", "substack"},
                    "&": kind == "env" and top.left > 0,
                    r"\\": kind in {"env", "substack"},
                    r"\end": kind == "env",
                    r"\right": kind == "left",
                    r"\middle": "left" in kinds,
                    "^": "^" not in top.used,
                    "_": "_" not in top.used,
                }
                row[[self.ids[t] for t, ok in allowed.items() if not ok]] = -np.inf
                if "text" in kinds:
                    row[self.not_text] = -np.inf
                if rem - need < 24:
                    row[self.openers] = -np.inf
            tok = self.vocab[int(row.argmax())]

        if kind in {"delim", "arg"}:
            if tok != " ":
                frames.pop()
            if kind == "arg":
                for frame in _LATEX_OPEN["{"] if tok == "{" else _LATEX_COMMANDS.get(tok, ()):
                    push(*frame)
        elif kind in {"name", "cols"} and tok != "}":
            top.buf += tok
            if kind == "name":
                update_name()
        elif tok == "}":
            frames.pop()
            if kind == "name":
                push("env", r"\end", "{", *top.buf, "}", cells=1 if top.buf == "cases" else 9)
                if top.buf == "array":
                    push("cols", "c", "}")
            elif kind == "cols":
                frames[-1].cells = frames[-1].left = len(re.findall("[lcr]", top.buf)) - 1
        elif tok == r"\end":
            state.forced = list(frames.pop().close[1:])
        elif tok == r"\right":
            frames.pop()
            push("delim", ".")
        else:
            if tok == "&":
                top.left -= 1
            elif tok == r"\\":
                top.left = top.cells
            top.used = top.used + tok if tok in {"^", "_"} else top.used if tok == " " else ""
            for frame in _LATEX_OPEN.get(tok) or _LATEX_COMMANDS.get(tok, ()):
                push(*frame)
        return self.ids[tok]

    @staticmethod
    def _preprocess(img: np.ndarray) -> np.ndarray:
        """Resize an RGB crop into its best matching size bucket with white padding."""
        h, w = img.shape[:2]

        def cost(size: tuple[int, int]) -> float:
            s, area = min(size[0] / h, size[1] / w, 1.35), size[0] * size[1]
            return (
                4.0 * max(0.0, 1.0 - s)
                + 0.15 * max(0.0, 22.0 - h * s)
                + 0.35 * (1.0 - h * w * s * s / area)
                + area / 1e6
            )

        bh, bw = min(_FORMULA_SIZES, key=cost)
        s = min(bh / h, bw / w, 1.5)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas, top = np.full((bh, bw, 3), 255, np.uint8), (bh - nh) // 2
        canvas[top : top + nh, :nw] = Image.fromarray(img).resize((nw, nh), Image.BOX if s < 1 else Image.BICUBIC)
        return canvas

    def predict(self, crops: list[np.ndarray], det: nn.Module) -> list[str]:
        """Recognize BGR display formula crops as LaTeX."""
        groups: dict[tuple, list[int]] = {}
        canvases = [self._preprocess(np.ascontiguousarray(c[..., ::-1])) for c in crops]
        for i, c in enumerate(canvases):
            groups.setdefault(c.shape, []).append(i)
        feats: list[torch.Tensor] = []
        for ids in groups.values():
            p2, p3, p4 = (f.to(self.tok_emb.weight.dtype) for f in det.tap(np.stack([canvases[i] for i in ids])))
            p3 = self.p3_proj(p3)
            p4 = F.interpolate(self.p4_proj(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
            x = self.fuse(torch.cat([self.p2_down(p2), p3, p4], 1))
            pe = AIFI.build_2d_sincos_position_embedding(x.shape[3], x.shape[2], x.shape[1], like=x).to(x.dtype)
            feats.extend(self.vis_norm(self.vis_enc(x.flatten(2).transpose(1, 2) + pe)))
        mem, mask = nn.utils.rnn.pad_sequence(feats, batch_first=True), None
        if len(groups) > 1:
            lens = torch.tensor([len(f) for f in feats], device=mem.device)
            mask = (torch.arange(mem.shape[1], device=mem.device) < lens[:, None])[:, None, None]

        mems = [layer.heads(layer.cross_kv(mem), 2) for layer in self.dec_layers]
        caches: list[tuple | None] = [None] * len(mems)
        states = [
            SimpleNamespace(frames=[SimpleNamespace(kind="root", close=(), used="", left=0)], forced=[], seq=[])
            for _ in crops
        ]
        cur = [self.BOS] * len(crops)
        for t in range(self.MAX_LEN):
            x = self.tok_emb(torch.tensor(cur, device=mem.device)[:, None]) + self.pos_emb.weight[t]
            for i, layer in enumerate(self.dec_layers):
                x, caches[i] = layer(x, mems[i], caches[i], mask)
            logits = F.linear(self.dec_norm(x[:, 0]), self.tok_emb.weight).float().cpu().numpy()
            for i, s in enumerate(states):
                if cur[i] != self.EOS:
                    cur[i] = self._constrain(logits[i], s, self.MAX_LEN - 1 - t)
                    s.seq.append(cur[i])
            if all(c == self.EOS for c in cur):
                break
        out = [""] * len(crops)
        for i, state in zip((i for ids in groups.values() for i in ids), states):  # <B_00> to <B_FF> are UTF-8 bytes
            raw = (bytes([t - 3]) if 3 <= t < 259 else self.vocab[t].encode() for t in state.seq if t > self.EOS)
            out[i] = b"".join(raw).decode(errors="replace").strip()
        return out


class DocumentParser(nn.Module):
    """Layout, table, formula, and reading-order parser that shares the backbone of its `OCRModel`."""

    def __init__(self, cfg: dict[str, Any]):
        """Build the document heads from the `document` entry of a YOLO26-OCR checkpoint."""
        super().__init__()
        self.cfg = cfg["layout"]
        self.layout = DetectionModel(self.cfg["yaml"], nc=len(LAYOUT_TYPES), verbose=False)
        self.layout.end2end = self.cfg["end2end"]
        self.layout.fuse(verbose=False)
        for i in range(7):
            self.layout.model[i] = nn.Identity()  # these layers run in the OCR model
        self.layout.model[-1].dynamic = True
        self.layout.load_state_dict(self.cfg["state_dict"])
        self.table, self.formula = _TableNet(cfg["table"]), _FormulaNet(cfg["formula"])
        self.eval()

    def _detect(self, img: np.ndarray, det: nn.Module, imgsz: int) -> list[tuple[int, np.ndarray, float]]:
        """Detect layout regions and resolve overlaps, returning `(class, xyxy, confidence)` by confidence."""
        imgsz = math.ceil(imgsz / 64) * 64
        x = LetterBox((imgsz, imgsz), auto=True, stride=64)(image=img)[..., ::-1]
        _, p3, p4 = det.tap(x[None])
        dt = next(self.layout.parameters()).dtype
        y: list[torch.Tensor | None] = [None] * 4 + [p3.to(dt), None, p4.to(dt)]
        for m in self.layout.model[7:-1]:
            y.append(m(y[m.f] if isinstance(m.f, int) else [y[j] for j in m.f]))
        m = self.layout.model[-1]
        with torch.autocast("cpu", enabled=False):
            raw = m([y[j].to(dt) for j in m.f])[0].float()
        thr = torch.tensor([self.cfg["thresholds"][c] for c in range(len(LAYOUT_TYPES))])
        pred = nms.non_max_suppression(raw, thr.min().item(), 0.5, end2end=self.layout.end2end)[0].cpu()
        pred[:, :4] = ops.scale_boxes(x.shape[:2], pred[:, :4], img.shape[:2])
        pred = pred[pred[:, 4] >= thr[pred[:, 5].long()]].numpy().astype(np.float64)
        boxes, conf, cls = pred[:, :4], pred[:, 4], pred[:, 5].astype(int)
        area = ops.xyxy2xywh(boxes)[:, 2:].prod(1)
        ioa = bbox_ioa(boxes, boxes)  # ioa[i, j] is the share of box j inside box i
        prose = ~np.isin(cls, (_FORMULA, _PICTURE, _TABLE))
        kept: list[int] = []
        for j in np.argsort(-conf, kind="stable"):
            if cls[j] == _PICTURE and area[j] >= self.cfg["pic_scan_ign"] * img.shape[0] * img.shape[1]:
                continue  # a full-page scan, not a picture on the page
            k = np.array(kept, int)
            inside = ioa[k, j] > 0.7  # pictures may contain tables and smaller regions
            inside &= (cls[k] != _PICTURE) | (cls[j] == _PICTURE) | ((cls[j] != _TABLE) & (area[j] >= 0.75 * area[k]))
            if (inside | (prose[k] & prose[j] & (ioa[j, k] > 0.7))).any():
                continue
            if cls[j] == _TABLE:  # a table replaces pictures and small regions inside it
                kept = [
                    i
                    for i in kept
                    if cls[i] == _TABLE or ioa[j, i] <= 0.7 or (cls[i] != _PICTURE and area[i] >= 0.5 * area[j])
                ]
            kept.append(j)
        return [(cls[i], boxes[i], conf[i]) for i in kept]

    @staticmethod
    def _reading_order(b: np.ndarray, h: float) -> list[int]:
        """Return the reading order of `(N, 4)` boxes by recursive XY cuts, for a page with text height `h`."""
        h, out, stack = max(h, 4.0), [], [np.arange(len(b))]
        tall, mid = b[:, 3] - b[:, 1] > 2.2 * h, (b[:, 1] + b[:, 3]) / 2

        def sides(ids: np.ndarray, x: float) -> tuple[np.ndarray, np.ndarray]:
            left = b[ids, 2] <= x + 0.5 * h
            return ids[left], ids[~left & (b[ids, 0] >= x - 0.5 * h)]

        def shared_height(left: np.ndarray, right: np.ndarray) -> float:
            """Return the page height covered by both sides."""
            y = np.unique(b[np.concatenate([left, right])][:, [1, 3]])
            cover = [((b[s, 1, None] <= y[:-1]) & (b[s, 3, None] >= y[1:])).any(0) for s in (left, right)]
            return float(np.diff(y)[cover[0] & cover[1]].sum())

        while stack:
            ids = stack.pop()
            if len(ids) < 2:
                out.extend(ids.tolist())
                continue
            # Find the best column cut that no box crosses, and the best one that some boxes, such as titles, may cross
            clean, crossed = (3 * h, None), (3 * h, None)
            for x in np.unique(b[ids, 2]) if tall[ids].any() else ():
                left, right = sides(ids, x)
                if len(left) and len(right) and tall[[*left, *right]].any():
                    cut = (shared_height(left, right), x)
                    if cut[0] > crossed[0] + 1e-6:
                        crossed = cut
                    if cut[0] > clean[0] + 1e-6 and len(left) + len(right) == len(ids):
                        clean = cut
            if clean[1] is not None:
                stack.extend(sides(ids, clean[1])[::-1])
                continue
            ids = ids[np.lexsort((b[ids, 0], b[ids, 1]))]
            gaps = b[ids, 1][1:] - np.maximum.accumulate(b[ids, 3])[:-1]
            if gaps.max() > 0:
                k = gaps.argmax() + 1
                stack.extend((ids[k:], ids[:k]))
                continue
            if crossed[1] is not None:  # read both columns down to each crossing box, then that box
                left, right = sides(ids, crossed[1])
                parts, lo = [], -np.inf
                for c in [*sorted(set(ids) - {*left, *right}, key=mid.__getitem__), None]:
                    hi = np.inf if c is None else mid[c]
                    parts += [s[(mid[s] >= lo) & (mid[s] < hi)] for s in (left, right)]
                    parts += [] if c is None else [np.array([c])]
                    lo = hi
                stack.extend(parts[::-1])
                continue
            rows: list[list[int]] = []  # overlapping rows are read left to right
            for i in ids:
                if rows:
                    r = rows[-1]
                    dy = min(b[i, 3], b[r, 3].max()) - b[i, 1]
                    dx = np.minimum(b[i, 2], b[r, 2]) - np.maximum(b[i, 0], b[r, 0])
                    if (dx <= 0.3 * np.minimum(b[i, 2] - b[i, 0], b[r, 2] - b[r, 0])).all() and (
                        dy > 0.5 * min(b[i, 3] - b[i, 1], b[r, 3].max() - b[r, 1].min())
                    ):
                        r.append(i)
                        continue
                rows.append([i])
            out.extend(int(i) for r in rows for i in sorted(r, key=lambda k: b[k, 0]))
        return out

    @smart_inference_mode()
    def parse(self, img: np.ndarray, words: list[dict[str, Any]], det: nn.Module, imgsz: int) -> list[dict[str, Any]]:
        """Parse a BGR page and its OCR words into document blocks in reading order.

        Args:
            img (np.ndarray): BGR page image.
            words (list[dict[str, Any]]): OCR word records of the page.
            det (nn.Module): OCR detection network whose backbone the document heads share.
            imgsz (int): Layout inference size.

        Returns:
            (list[dict[str, Any]]): Blocks with `type`, `confidence`, `bbox`, `text`, `html`, and heading `level`.
        """
        H, W = img.shape[:2]
        polys = np.array([w["polygon"] for w in words], np.float32).reshape(-1, 4, 2)
        wb = np.concatenate([polys.min(1), polys.max(1)], 1)
        size = wb[:, 2:] - wb[:, :2]
        chars = "".join(w["text"] for w in words)
        long = np.array([len(w["text"]) > 1 for w in words], bool)
        # Vertical CJK pages read top to bottom in columns from right to left
        vert = (
            long.sum() >= 5
            and len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", chars)) >= 0.5 * len(chars)
            and np.median(size[long, 1] / size[long, 0].clip(1)) >= 2
        )
        axis = 0 if vert else 1

        def lines(ids: np.ndarray) -> list[list[int]]:
            if vert:
                turned = np.stack([polys[ids][..., 1], -polys[ids][..., 0]], -1)
                return [[ids[i] for i in line] for line in OCRPredictor.lines(turned)]
            by_line: dict[int, list[int]] = {}
            for i in ids:
                by_line.setdefault(words[i]["line"], []).append(i)
            return [by_line[k] for k in sorted(by_line)]

        def read(ids: np.ndarray, kind: str) -> str:
            """Join words into text, unwrapping headings and captions, with a blank line at gaps over one line high."""
            text, last = "", (0.0, 0.0)
            for line in lines(ids):
                lo, hi = wb[line, axis].min(), wb[line, axis + 2].max()
                gap = last[0] - hi if vert else lo - last[1]
                wrap = " " if kind in {"caption", "section_header", "title"} else "\n"
                sep = "\n\n" if kind == "picture" or gap > max(hi - lo, last[1] - last[0]) else wrap
                text += (sep if text else "") + " ".join(words[i]["text"] for i in line)
                last = lo, hi
            return _join_words([text])

        blocks: list[dict[str, Any]] = []

        def add(kind: str, conf: float, box: np.ndarray, text: str, markup: str | None = None) -> None:
            num = re.match(r"\s*\d+((?:\.\d+){1,4})\b", text)
            level = {"title": 1, "section_header": min(6, 2 + num[1].count(".")) if num else 2}.get(kind)
            box = [float(v) for v in box]
            blocks.append(
                {"type": kind, "confidence": float(conf), "bbox": box, "text": text, "html": markup, "level": level}
            )

        regions = self._detect(img, det, imgsz)
        owner = np.full(len(words), -1)
        if regions and words:  # each word joins the region that covers it best, prose first and pictures last
            ioa = bbox_ioa(np.stack([box for _, box, _ in regions]), wb)
            kinds = np.array([LAYOUT_TYPES[c] for c, _, _ in regions])[:, None]
            prose = (ioa >= 0.5) & ~np.isin(kinds, ("formula", "picture", "table", *_RUNNING))
            score = np.round(ioa * 20) + 99 * prose - 99 * (kinds == "picture")
            owner = np.where(ioa > 0.25, score, -np.inf).argmax(0)
            owner[ioa.max(0) <= 0.25] = -1
        formulas: list[tuple[int, np.ndarray]] = []
        for r, (c, box, conf) in enumerate(regions):
            kind, ids, markup = LAYOUT_TYPES[c], np.flatnonzero(owner == r), None
            if kind == "page_header" and box[1] > 0.18 * H:  # text styled like a header or footer in mid-page
                kind = "text"
            elif kind == "page_footer" and box[3] < 0.82 * H:
                kind = "footnote"
            text = read(ids, kind)
            if kind in {"table", "formula"}:
                pad = 6 if kind == "table" else 4
                x1, y1, x2, y2 = np.clip([*(box[:2] - pad), *(box[2:] + pad)], 0, (W, H, W, H)).astype(int)
                valid = x2 > x1 + 2 and y2 > y1 + 2
                if kind == "table":
                    res = self.table.predict(img[y1:y2, x1:x2], x1, y1, words, wb, det) if valid and not vert else None
                    kind, (markup, text) = ("table", res) if res and res[1] else ("text", (None, text))
                elif not valid or len(re.findall(f"[{_CJK}]", text)) >= max(3, 0.4 * len("".join(text.split()))):
                    kind = "text"  # too small or a Chinese/Japanese sentence, not a formula
                else:
                    formulas.append((len(blocks), img[y1:y2, x1:x2]))
            add(kind, conf, box, text, markup)
        for (i, _), latex in zip(formulas, self.formula.predict([c for _, c in formulas], det) if formulas else ()):
            if re.sub(r"\\(begin|end)\{\w+\}|[&\s\\]", "", latex):
                blocks[i]["text"] = latex
            else:
                blocks[i]["type"] = "text"
        for line in lines(np.flatnonzero(owner < 0)):  # words outside every region
            box = np.concatenate([wb[line, :2].min(0), wb[line, 2:].max(0)])
            add("text", 0.0, box, _join_words([words[i]["text"] for i in line]))
        if not blocks:
            return []

        b, kinds = np.array([k["bbox"] for k in blocks]), np.array([k["type"] for k in blocks])
        if vert:
            b = np.stack([-b[:, 2], b[:, 1], -b[:, 0], b[:, 3]], 1)
        h = float(np.median(size[:, axis])) if words else 0.0
        header, footer = kinds == "page_header", kinds == "page_footer"
        groups = (np.flatnonzero(g) for g in (header, ~header & ~footer, footer))
        return [blocks[ids[i]] for ids in groups for i in self._reading_order(b[ids], h)]
