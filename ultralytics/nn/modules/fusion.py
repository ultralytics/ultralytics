# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""RGB-multispectral fusion layers for fire-ant nest detection.

The model reads one tensor that stacks the RGB bands at full resolution with the multispectral G, R, RE, NIR bands
upsampled 2x onto the same grid. The multispectral branch is LSIL -> CSSC -> HSVD backbone (SVStem, SV), the RGB branch
starts with WTE, and the branches meet at P3-P5 in CDCF, conditioned on the habitat embedding from HabitatHead.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .conv import Conv

__all__ = "CDCF", "CGAS", "CSSC", "LSIL", "SV", "WTE", "CSSCGate", "HabitatHead", "SVStem"


def _integral(x: torch.Tensor, p: int) -> torch.Tensor:
    """Return the float32 integral image of x zero-padded by p, for window sums reaching p pixels from the centre."""
    return F.pad(x.float(), (p + 1, p, p + 1, p)).cumsum(-1).cumsum(-2)


def _window(s: torch.Tensor, p: int, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
    """Sum over the window rows i+y0..i+y1, cols j+x0..j+x1 of every pixel (i, j), from integral image s of padding p."""
    h, w = s.shape[-2] - 2 * p - 1, s.shape[-1] - 2 * p - 1
    a, b, c, d = y1 + p + 1, y0 + p, x1 + p + 1, x0 + p
    return (
        s[..., a : a + h, c : c + w]
        - s[..., b : b + h, c : c + w]
        - s[..., a : a + h, d : d + w]
        + s[..., b : b + h, d : d + w]
    )


def _box_sum(x: torch.Tensor, r: int) -> torch.Tensor:
    """Sum every (2r+1)x(2r+1) window of x in float32 with zero padding, O(1) per pixel via integral images."""
    return _window(_integral(x, r), r, -r, r, -r, r)


def box_mean(x: torch.Tensor, r: int) -> torch.Tensor:
    """Mean of every (2r+1)x(2r+1) window of x in float32, counting only pixels inside the image."""
    return _box_sum(x, r) / _box_sum(x.new_ones(1, 1, *x.shape[-2:]), r)


class LSIL(nn.Module):
    """Learnable scale-invariant spectral index layer.

    Index k is I_k = tanh((ln(a_k·x + ε) - ln(b_k·x + ε)) / 2) with non-negative band weights a_k = softplus(α_k) and
    b_k = softplus(β_k). Every normalized-difference or ratio index is a monotonic function of such a log-ratio, since
    (u - v) / (u + v) = tanh((ln u - ln v) / 2), and a gain shared by all bands cancels. The first four indices start as
    NIR/R (NDVI), NIR/G (GNDVI, CIg), NIR/RE (NDRE, CIre) and R/G (NGRDI), the rest start random.

    Attributes:
        div (torch.Tensor | None): Diversity loss of the last training forward, mean(max(0, |ρ_ij| - 0.9)) over pairs.

    Args:
        bands (list[int]): Input channels holding the G, R, RE, NIR bands, in this order.
        k (int): Number of learned indices, 0 to pass the raw bands only.
        s (int): Average-pooling factor that maps the input grid back to the multispectral grid.
        init (bool): Start the first four indices from the analysis indices; False starts all of them random.
    """

    BANDS = "G", "R", "RE", "NIR"
    INIT = (3, 1), (3, 0), (3, 2), (1, 0)  # (numerator, denominator) bands of NIR/R, NIR/G, NIR/RE, R/G

    def __init__(self, bands: list[int], k: int = 8, s: int = 1, init: bool = True):
        """Initialize the index weights, the first ones from the indices the spectral analysis found effective."""
        super().__init__()
        self.bands, self.s, self.div = list(bands), s, None
        alpha, beta = torch.empty(2, k, len(self.bands)).uniform_(-3, 1)
        on, off = math.log(math.e - 1), math.log(math.expm1(0.01))  # softplus^-1 of 1 and 0.01
        for i, (a, b) in enumerate(self.INIT[:k] if init else ()):
            alpha[i], beta[i] = off, off
            alpha[i, a], beta[i, b] = on, on
        self.alpha, self.beta = nn.Parameter(alpha.clone()), nn.Parameter(beta.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the raw bands followed by the k index maps on the multispectral grid."""
        x = x[:, self.bands]
        if self.s > 1:
            x = F.avg_pool2d(x, self.s)
        if not len(self.alpha):  # k=0: raw bands only (LSIL ablation)
            return x
        a, b = (F.softplus(w).to(x.dtype)[..., None, None] for w in (self.alpha, self.beta))
        idx = torch.tanh((torch.log(F.conv2d(x, a).float() + 1e-4) - torch.log(F.conv2d(x, b).float() + 1e-4)) / 2)
        if self.training:
            z = idx[..., ::4, ::4].transpose(0, 1).flatten(1)  # (k, N) subsampled pixels
            z = z - z.mean(1, keepdim=True)
            z = z / (z.norm(dim=1, keepdim=True) + 1e-6)
            i, j = torch.triu_indices(len(z), len(z), 1)
            self.div = ((z @ z.T)[i, j].abs() - 0.9).clamp(min=0).mean()
        return torch.cat((x, idx.to(x.dtype)), 1)

    def formulas(self) -> list[str]:
        """Return each learned index as a readable band ratio, e.g. '0.92·NIR / (0.85·R + 0.12·G)'."""

        def term(w):
            return " + ".join(f"{v:.2f}·{n}" for v, n in sorted(zip(w.tolist(), self.BANDS), reverse=True) if v >= 0.05)

        return [f"({term(a)}) / ({term(b)})" for a, b in zip(F.softplus(self.alpha), F.softplus(self.beta))]


class CSSC(nn.Module):
    """Centre-surround spectral contrast.

    For every band and LSIL index it compares the centre mean μc of a box of radius r with the mean μs of the ring from
    r to 3r, the inner ring of the nest-versus-surround paired tests: D = μc - μs for indices and the normalized
    C = (μc - μs) / (μc + μs + ε) for bands. Signs are kept because NIR contrast flips between habitats. The output is
    the HSVD stable group [x[keep], contrasts of keep] followed by the variable group [x, compressed contrasts].

    With `trim`, μs is a trimmed mean that resists neighbouring nests or edges inside the ring: the ring is split into its
    8 sectors around the centre box (each an O(1) integral-image window) and the highest and lowest sector means are
    dropped, about 25% of the ring.

    Args:
        c1 (int): Input channels, the LSIL output of nb bands followed by indices.
        c2 (int): Channels the full contrast stack is compressed to.
        r (list[int]): Centre radii in pixels of the multispectral grid, empty to output [x[keep], x] only.
        keep (list[int]): Habitat-stable input channels that lead the output together with their raw contrasts.
        nb (int): Number of leading input channels that are bands.
        ring (list[int]): Inner and outer ring radius as multiples of r, (1, 3) or e.g. (2, 4).
        trim (bool): Use the sector-trimmed ring mean instead of the plain mean.
        signed (bool): Keep contrast signs; False takes absolute contrasts.
    """

    def __init__(
        self,
        c1: int,
        c2: int = 8,
        r: list[int] = (16, 20, 24),
        keep: list[int] = (),
        nb: int = 4,
        ring: list[int] = (1, 3),
        trim: bool = False,
        signed: bool = True,
    ):
        """Initialize the radii, the stable channels and the 1x1 compression of the contrast stack."""
        super().__init__()
        self.r, self.keep, self.nb, self.ring, self.trim, self.signed = (
            list(r),
            list(keep),
            nb,
            list(ring),
            trim,
            signed,
        )
        self.kc = [i * c1 + k for k in self.keep for i in range(len(self.r))]  # contrasts of keep, radius-major stack
        self.cv = Conv(c1 * len(self.r), c2, 1, act=False) if self.r else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [stable channels and their contrasts, input, compressed contrasts]."""
        if not self.r:  # no contrasts (CSSC ablation)
            return torch.cat((x[:, self.keep], x), 1)
        n = x.new_ones(1, 1, *x.shape[-2:])
        c = []
        for r in self.r:
            ri, ro = self.ring[0] * r, self.ring[1] * r
            s, sn = _integral(x, ro), _integral(n, ro)

            def sums(*win, s=s, sn=sn, ro=ro):
                return _window(s, ro, *win), _window(sn, ro, *win)

            (sc, nc), (si, ni), (so, no) = sums(-r, r, -r, r), sums(-ri, ri, -ri, ri), sums(-ro, ro, -ro, ro)
            mc, ms = sc / nc, (so - si) / (no - ni).clamp(min=1)
            if self.trim:
                bands = (-ro, -ri - 1), (-ri, ri), (ri + 1, ro)
                tot = hi = lo = None
                for y0, y1 in bands:
                    for x0, x1 in bands:
                        if y0 == x0 == -ri:
                            continue  # centre box, not ring
                        ss, ns = sums(y0, y1, x0, x1)
                        v = torch.where(ns > 0, ss / ns.clamp(min=1), ms)  # sectors outside the image: ring mean
                        tot, hi, lo = (
                            (v, v, v) if tot is None else (tot + v, torch.maximum(hi, v), torch.minimum(lo, v))
                        )
                ms = (tot - hi - lo) / 6
            d = mc - ms
            d = torch.cat((d[:, : self.nb] / (mc + ms + 1e-4)[:, : self.nb], d[:, self.nb :]), 1)
            c.append(d if self.signed else d.abs())
        c = torch.cat(c, 1).to(x.dtype)
        return torch.cat((x[:, self.keep], c[:, self.kc], x, self.cv(c)), 1)


class CSSCGate(nn.Module):
    """Residual contrast-saliency gate F + F·A, A = σ(1x1 conv of the compressed CSSC contrasts) pooled to F's grid.

    Args:
        c (int): Number of compressed contrast channels at the end of the CSSC output.
    """

    def __init__(self, c: int = 8):
        """Initialize the saliency projection."""
        super().__init__()
        self.c = c
        self.cv = nn.Conv2d(c, 1, 1)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Gate feature map x[0] with the saliency of the CSSC output x[1]."""
        f, c = x
        return f + f * F.adaptive_avg_pool2d(self.cv(c[:, -self.c :]).sigmoid(), f.shape[-2:])


class SVStem(nn.Module):
    """HSVD stem: stable path S convolves the first cs (habitat-stable) channels, variable path V the rest.

    The output is [S | V] with channels split 1:3, the layout every following SV layer expects.

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
        cs (int): Leading input channels of the stable group.
        k (int): Kernel size.
        s (int): Stride.
    """

    def __init__(self, c1: int, c2: int, cs: int, k: int = 3, s: int = 2):
        """Initialize the stable and variable convolutions."""
        super().__init__()
        self.cs = cs
        self.s = Conv(cs, c2 // 4, k, s)
        self.v = Conv(c1 - cs, c2 - c2 // 4, k, s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [S | V]."""
        return torch.cat((self.s(x[:, : self.cs]), self.v(x[:, self.cs :])), 1)


class SV(nn.Module):
    """Run a block as a stable path and a variable path on a [S | V] tensor split 1:3.

    S never reads V, so habitat-dependent features cannot leak into it; V reads S through a 1x1 link.

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
        block (type[nn.Module]): Block class built as block(c_in, c_out, *args) for each path.
        *args (Any): Block arguments after its input and output channels.
    """

    def __init__(self, c1: int, c2: int, block: type[nn.Module], *args):
        """Initialize both paths and the S -> V link."""
        super().__init__()
        self.cs, cs2 = c1 // 4, c2 // 4
        self.s = block(self.cs, cs2, *args)
        self.v = block(c1 - self.cs, c2 - cs2, *args)
        self.link = Conv(cs2, c2 - cs2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [S | V + link(S)]."""
        s = self.s(x[:, : self.cs])
        return torch.cat((s, self.v(x[:, self.cs :]) + self.link(s)), 1)


class _GradReverse(torch.autograd.Function):
    """Identity in the forward pass, negated gradient in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        """Return x unchanged."""
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        """Return the negated gradient."""
        return -g


class HabitatHead(nn.Module):
    """Habitat classifier on pooled RGB and multispectral P5 that returns the habitat embedding e = pᵀE.

    p is the predicted habitat distribution softmax(logits), so no habitat input is needed at inference. A model built
    with `use_gt` (a plot of known habitat) takes p as the one-hot true habitat set in `gt` before each forward, by
    RGBMSTrainer and RGBMSValidator or by hand for prediction; unknown (-1) entries keep the prediction. After a training
    forward the habitat logits and the pooled stable path S of the multispectral P5 are kept for the HSVD loss, whose
    discriminator `disc` makes S habitat-invariant (gradient reversal or entropy maximization).

    Attributes:
        gt (torch.Tensor | None): True habitat per image for the next forward, consumed by it.
        logits (torch.Tensor | None): Habitat logits of the last training forward.
        stable (torch.Tensor | None): Pooled stable path S of the last training forward.

    Args:
        c1 (int): RGB P5 channels.
        cm (int): Multispectral P5 channels, [S | V] split 1:3.
        nh (int): Number of habitats.
        d (int): Embedding dimension.
        use_gt (bool): Condition on the true habitat in `gt` instead of the prediction.
    """

    def __init__(self, c1: int, cm: int, nh: int = 5, d: int = 64, use_gt: bool = False):
        """Initialize the classifier, the discriminator and the habitat embedding matrix."""
        super().__init__()
        self.cs, self.use_gt = cm // 4, use_gt
        self.cls = nn.Sequential(nn.Linear(c1 + cm, 128), nn.SiLU(), nn.Linear(128, nh))
        self.disc = nn.Sequential(nn.Linear(self.cs, 128), nn.SiLU(), nn.Linear(128, nh))
        self.embed = nn.Parameter(torch.randn(nh, d))
        self.gt = self.logits = self.stable = None

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Return the (B, d) habitat embedding."""
        r, m = (t.mean((2, 3)) for t in x)
        logits = self.cls(torch.cat((r, m), 1))
        p = logits.softmax(1)
        if self.gt is not None:
            g = self.gt.to(p.device).long().view(-1)
            p = torch.where((g >= 0)[:, None], F.one_hot(g.clamp(min=0), p.shape[1]).to(p.dtype), p)
            self.gt = None
        if self.training:
            self.logits, self.stable = logits, m[:, : self.cs]
        return p @ self.embed.to(p.dtype)


class CDCF(nn.Module):
    """Common/differential-mode complementary fusion of RGB and multispectral features, conditioned on habitat.

    FiLM from the habitat embedding modulates the variable path V of the multispectral features, γ = 1 + Δγ may turn
    negative to flip a contrast direction; habitat-conditioned softmax weights mix both modalities into the common mode,
    and a gate on the differential mode R - M keeps what only one modality sees.

    Args:
        c1 (int): RGB channels.
        cm (int): Multispectral channels, [S | V] split 1:3.
        d (int): Habitat embedding dimension, 0 for fusion without habitat conditioning (two inputs, no FiLM).
        c2 (int): Output channels.
    """

    def __init__(self, c1: int, cm: int, d: int, c2: int):
        """Initialize FiLM (as identity), modality alignment, modality weights, differential gate and output conv."""
        super().__init__()
        self.cs = cm // 4
        self.film = nn.Linear(d, 2 * (cm - self.cs)) if d else None
        if d:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.align = Conv(cm, c1, 1) if cm != c1 else nn.Identity()
        self.w = nn.Linear(2 * c1 + d, 2)
        self.gate = nn.Conv2d(c1, c1, 1)
        self.cv = Conv(2 * c1, c2, 1)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Fuse RGB x[0] and multispectral x[1], under habitat embedding x[2] if given."""
        r, m, *e = x
        if e:
            g, b = self.film(e[0])[..., None, None].chunk(2, 1)
            m = torch.cat((m[:, : self.cs], (1 + g) * m[:, self.cs :] + b), 1)
        m = self.align(m)
        w = self.w(torch.cat((r.mean((2, 3)), m.mean((2, 3)), *e), 1)).softmax(1)[..., None, None]
        d = r - m
        return self.cv(torch.cat((w[:, :1] * r + w[:, 1:] * m, d * self.gate(d).sigmoid()), 1))


class WTE(nn.Module):
    """Haar wavelet downsampling (ARTB) with wavelet texture energy maps.

    The RGB bands are split losslessly into Haar LL, H, V, D subbands at stride 2. On the grayscale subbands, for each
    window: local energy of the three detail bands (like GLCM contrast), the coefficient of variation of LL (like GLCM
    homogeneity, and invariant to brightness scaling) and the orientation anisotropy |E_H - E_V| / (E_H + E_V) that
    separates fibrous dry grass from granular nest surfaces. Subbands and texture maps are fused by a 3x3 Conv.

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
        bands (list[int]): Input channels holding the RGB bands.
        w (list[int]): Texture window sizes on the downsampled grid; empty for plain Haar downsampling.
        aniso (bool): Include the orientation anisotropy maps.
        extra (list[int]): Further input channels, e.g. the SDR sun-direction relief band, average-pooled and fused too.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        bands: list[int] = (0, 1, 2),
        w: list[int] = (8, 16),
        aniso: bool = True,
        extra: list[int] = (),
    ):
        """Initialize the band selection, the texture windows and the fusion conv."""
        super().__init__()
        self.bands, self.r, self.aniso, self.extra = list(bands), [k // 2 for k in w], aniso, list(extra)
        self.cv = Conv(4 * len(self.bands) + (4 + aniso) * len(self.r) + len(self.extra), c2, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fused subbands and texture maps at half resolution."""
        e = [F.avg_pool2d(x[:, self.extra], 2)] if self.extra else []
        x = x[:, self.bands]
        a, b, c, d = x[..., ::2, ::2], x[..., ::2, 1::2], x[..., 1::2, ::2], x[..., 1::2, 1::2]
        sub = (a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2  # LL, H, V, D
        y = list(sub)
        ll, h, v, dd = (s.mean(1, keepdim=True) for s in sub)  # Haar is linear: subbands of the grayscale image
        for r in self.r:
            eh, ev, ed, m, m2 = box_mean(torch.cat((h * h, v * v, dd * dd, ll, ll * ll), 1), r).split(1, 1)
            cv = ((m2 - m * m).clamp(min=0) + 1e-8).sqrt() / (m + 1e-4)
            t = (eh, ev, ed, cv, (eh - ev).abs() / (eh + ev + 1e-6))
            y += [u.to(x.dtype) for u in t[: 4 + self.aniso]]
        return self.cv(torch.cat((*y, *e), 1))


class CGAS(nn.Module):
    """Training-only confuser segmentation head (CGAS, the opening-proposal baseline of CPCL).

    It passes its input through unchanged and, in training, keeps per-pixel logits over background plus every dataset
    class (nests and confuser ROIs) for the segmentation loss. With n = 0 it is an identity without parameters.

    Attributes:
        logits (torch.Tensor | None): Segmentation logits of the last training forward.

    Args:
        c1 (int): Input channels.
        n (int): Segmentation classes, 1 + number of dataset classes; 0 disables the head.
    """

    def __init__(self, c1: int, n: int = 0):
        """Initialize the segmentation head."""
        super().__init__()
        self.n, self.logits = n, None
        self.cv = nn.Sequential(Conv(c1, c1, 3), nn.Conv2d(c1, n, 1)) if n else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return x, keeping segmentation logits in training."""
        if self.n and self.training:
            self.logits = self.cv(x)
        return x
