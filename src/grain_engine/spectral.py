"""Spectral side of the film model: scene spectra, layer sensitivities, dyes.

Scene colour -> spectrum uses Jakob & Hanika (2019) smooth reflectance
spectra, fitted per sRGB grid point by tools/build_spectral_lut.py.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom as ndimage_zoom
from scipy.optimize import least_squares

from .data import gold200 as g2

DATA = Path(__file__).parent / "data" / "spectral.npz"
ILLUMINANTS = {
    "daylight": ("D55", "Daylight 5500 K"),
    "overcast": ("D65", "Overcast / shade 6500 K"),
    "shade": ("D75", "Open shade 7500 K"),
    "tungsten": ("B3200", "Tungsten 3200 K"),
    "household": ("A", "Household bulb 2850 K"),
    "fluorescent": ("F2", "Cool white fluorescent"),
}


@lru_cache(maxsize=1)
def tables() -> dict:
    with np.load(DATA) as z:
        return {k: z[k] for k in z.files}


def wl() -> np.ndarray:
    return tables()["wl"].astype(np.float64)


def _interp_log(points: list[tuple[float, float]]) -> np.ndarray:
    x, y = zip(*points)
    return np.interp(wl(), x, y)


@lru_cache(maxsize=1)
def layer_sensitivities() -> np.ndarray:
    """(3, 36) linear spectral sensitivity of the red-, green-, blue-sensitive layers."""
    logs = np.stack([
        _interp_log(g2.SENS_CYAN_LAYER),
        _interp_log(g2.SENS_MAGENTA_LAYER),
        _interp_log(g2.SENS_YELLOW_LAYER),
    ])
    return 10.0 ** logs


def _gauss(peak: float, sigma: float) -> np.ndarray:
    w = np.exp(-0.5 * ((wl() - peak) / sigma) ** 2)
    return w / w.sum()


def band_matrix(bands: dict) -> np.ndarray:
    """(3, 36) normalised weights for R, G, B measurement channels."""
    return np.stack([_gauss(*bands[c]) for c in "RGB"])


def _sigmoid(x):
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


@lru_cache(maxsize=1)
def grid_spectra() -> np.ndarray:
    """(N, N, N, 36) reflectance spectra on the linear-sRGB grid, scaled so
    each spectrum's colour equals the grid colour (exposure is linear)."""
    t = tables()
    lam = (wl() - wl()[0]) / (wl()[-1] - wl()[0])
    basis = np.stack([lam**2, lam, np.ones_like(lam)], 1)
    spec = _sigmoid(t["coeffs"].astype(np.float64) @ basis.T)
    g = t["grid"].astype(np.float64)
    r, gg, b = np.meshgrid(g, g, g, indexing="ij")
    m = np.maximum(np.maximum(r, gg), b)
    return spec * (m / float(t["fit_max"]))[..., None]


@lru_cache(maxsize=8)
def exposure_lut(illuminant: str) -> np.ndarray:
    """(N, N, N, 3) linear layer exposure (R, G, B layer) for each grid colour.

    Normalised so an 18% grey lit by daylight lands on Log H Ref in every
    layer (the film is daylight balanced). Other lights are metered: their
    green-layer grey exposure is matched, so only the colour cast changes.
    """
    t = tables()
    sens = layer_sensitivities()
    grey = np.full(len(wl()), 0.18)

    def response(illum_key):
        w = sens * t[f"illum_{illum_key}"][None, :]
        return w, grey @ w.T

    w_day, grey_day = response("D55")
    norm = 10.0 ** g2.LOG_H_REF / grey_day  # per layer: daylight-balanced film
    w, grey_here = response(ILLUMINANTS[illuminant][0])
    meter = (10.0 ** g2.LOG_H_REF) / (grey_here[1] * norm[1])  # camera meters on green-ish luminance
    return (grid_spectra() @ w.T) * norm * meter


FINE_N = 129  # fine lookup grid, interpolated once per light source


@lru_cache(maxsize=8)
def fine_exposure_lut(illuminant: str) -> np.ndarray:
    """exposure_lut resampled (trilinear) to a FINE_N^3 grid for direct lookup."""
    lut = exposure_lut(illuminant)
    zoom = FINE_N / lut.shape[0]  # with grid_mode=False, corners map to corners
    return np.stack([ndimage_zoom(lut[..., c], zoom, order=1) for c in range(3)], -1).astype(np.float32)


def scene_exposure(lin: np.ndarray, illuminant: str = "daylight", chunk: int = 1 << 21) -> np.ndarray:
    """Linear sRGB (H, W, 3) -> linear layer exposures (H, W, 3), lux-seconds.

    Looks up the colour's chromaticity on the max-channel = 1 face of a fine
    grid (nearest cell, < 0.4% chroma step) and scales by brightness, since
    exposure is linear in light.
    """
    lut = fine_exposure_lut(illuminant)
    n = FINE_N - 1
    flat = lin.reshape(-1, 3)
    out = np.empty(flat.shape, dtype=np.float32)
    for s in range(0, len(flat), chunk):
        x = np.maximum(flat[s:s + chunk], 0.0)
        m = x.max(1)
        idx = np.rint(x * (n / np.maximum(m, 1e-12))[:, None]).astype(np.int32)
        np.clip(idx, 0, n, out=idx)
        out[s:s + chunk] = lut[idx[:, 0], idx[:, 1], idx[:, 2]] * m[:, None]
    return out.reshape(lin.shape)


# --- dyes ------------------------------------------------------------------------

def _skewed(peak, s_left, s_right):
    x = wl() - peak
    return np.exp(-0.5 * (x / np.where(x < 0, s_left, s_right)) ** 2)


def _dye_shapes(p):
    yel = _skewed(p[0], p[1], p[2])
    mag = _skewed(p[3], p[4], p[5]) + p[6] * _skewed(435, 35, 35)
    cya = _skewed(p[7], p[8], p[9]) + p[10] * _skewed(500, 50, 50)
    return np.stack([cya, mag, yel])  # order matches R, G, B layers


@lru_cache(maxsize=1)
def dyes() -> np.ndarray:
    """(3, 36) effective spectral density of cyan, magenta and yellow dye per
    unit amount (unit = 1.0 Status M density in the dye's own channel).

    E-7022 only plots the sum (midscale neutral minus D-min), so the three
    shapes are fitted to that sum with typical C-41 dye forms as priors.
    'Effective' because the plot already includes the colour mask being used
    up as dye forms, which cancels most unwanted absorption.
    """
    target = np.array(g2.D_MIDSCALE_NEUTRAL) - np.array(g2.D_MIN)
    target = np.interp(wl(), g2.DYE_WL, target)

    def model(p):
        shapes = _dye_shapes(p[:11])
        return p[11:] @ shapes

    p0 = [450, 30, 25, 550, 30, 35, 0.15, 690, 55, 60, 0.05, 0.9, 0.9, 1.0]
    lo = [430, 15, 15, 530, 15, 15, 0.0, 650, 30, 30, 0.0, 0.1, 0.1, 0.1]
    hi = [465, 60, 60, 565, 60, 60, 0.4, 720, 90, 90, 0.25, 3.0, 3.0, 3.0]
    reg = lambda p: np.concatenate([model(p) - target, 0.002 * (np.array(p) - p0)])
    fit = least_squares(reg, p0, bounds=(lo, hi))
    shapes = _dye_shapes(fit.x[:11])
    own = np.einsum("ij,ij->i", band_matrix(g2.STATUS_M), shapes)
    return shapes / own[:, None]


def dye_fit_error() -> float:
    """Max abs error of the 3-dye fit against the datasheet neutral curve."""
    target = np.interp(wl(), g2.DYE_WL, np.array(g2.D_MIDSCALE_NEUTRAL) - np.array(g2.D_MIN))
    d = dyes()
    amounts = np.linalg.lstsq(d.T, target, rcond=None)[0]
    return float(np.abs(amounts @ d - target).max())


def _masked(m: np.ndarray) -> np.ndarray:
    """Apply colour masking: keep only MASK_RESIDUAL of the off-diagonal terms."""
    out = m * g2.MASK_RESIDUAL
    np.fill_diagonal(out, np.diag(m))
    return out


@lru_cache(maxsize=1)
def status_m_matrix() -> np.ndarray:
    """M[c, i]: Status M density in channel c from one unit of dye i (masked)."""
    return _masked(band_matrix(g2.STATUS_M) @ dyes().T)


@lru_cache(maxsize=1)
def scanner_matrix() -> tuple[np.ndarray, np.ndarray]:
    """Scanner density per unit dye (3x3) and the scanner density of D-min (3,)."""
    bands = band_matrix(g2.SCANNER)
    dmin = np.interp(wl(), g2.DYE_WL, g2.D_MIN)
    return _masked(bands @ dyes().T), bands @ dmin
