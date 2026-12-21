"""Full Kodak Gold 200 pipeline: camera lens -> film -> lab scan.

    sRGB photo
      -> linear scene light
      -> [lens]      Olympus XA2: distortion, lateral colour, softness, glare, vignetting
      -> spectrum    smooth reflectance spectrum per pixel (Jakob & Hanika 2019)
      -> exposure    x Gold 200 layer spectral sensitivities, under the chosen light
      -> halation    light bounced off the film base re-exposes the red layer
      -> film MTF    dye-cloud / emulsion blur
      -> curves      Gold 200 characteristic curves -> dye amount per layer,
                     with inter-layer (DIR) saturation effects
      -> grain       added as dye-density fluctuations (render.density_grain)
      -> dyes        Beer-Lambert: dye amounts -> scanner densities (crosstalk)
      -> scan        lab scanner inversion, auto exposure / colour, tone curve
      -> sRGB
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from . import spectral as sp
from .data import gold200 as g2
from .lens import LensParams, apply_lens, wide_blur
from .render import DENSITY_FLOOR, GrainParams, apply_grain, density_grain, linear_to_srgb, pixel_size_um, srgb_to_linear

LOG_E_FLOOR = -5.0
WHITE_P = float(np.log10(1.0 / 0.18))  # scene white relative to mid grey
SCAN_WHITE = 0.95                       # ASSUMPTION: lab scanners put white paper at ~95%

# Scan looks. contrast = slope of output log-brightness vs scene log-exposure at
# mid grey; d_range = density range of the output (sets the black level);
# warmth = (R, G, B) log offsets at warmth 1.0.
LOOKS = {
    # Typical minilab scan: punchy, warm, slightly lifted blacks.
    "lab": {"contrast": 1.30, "d_range": 2.4, "warmth": (0.025, 0.008, -0.035)},
    # Optical print on colour paper: more contrast, deeper blacks.
    "print": {"contrast": 1.60, "d_range": 2.6, "warmth": (0.015, 0.0, -0.02)},
    # Flat scan with the film's raw response, for editing later.
    "neutral": {"contrast": 0.80, "d_range": 2.4, "warmth": (0.0, 0.0, 0.0)},
}


@dataclass
class FilmParams:
    exposure_ev: float = 0.0        # over/under exposure vs the camera's meter
    illuminant: str = "daylight"
    halation: float = 1.0
    saturation: float = 1.0         # multiplies the inter-layer effect

    @classmethod
    def from_dict(cls, d: dict) -> "FilmParams":
        p = cls()
        for k in ("exposure_ev", "halation", "saturation"):
            if k in d:
                setattr(p, k, float(d[k]))
        if d.get("illuminant") in sp.ILLUMINANTS:
            p.illuminant = d["illuminant"]
        return p


@dataclass
class ScanParams:
    look: str = "lab"
    auto_exposure: bool = True
    auto_colour: float = 0.8        # 0 = keep the light's colour cast, 1 = fully neutral
    contrast: float = 1.0           # multiplies the look's contrast
    warmth: float = 1.0             # multiplies the look's warmth

    @classmethod
    def from_dict(cls, d: dict) -> "ScanParams":
        p = cls()
        if d.get("look") in LOOKS:
            p.look = d["look"]
        if "auto_exposure" in d:
            p.auto_exposure = bool(d["auto_exposure"])
        for k in ("auto_colour", "contrast", "warmth"):
            if k in d:
                setattr(p, k, float(d[k]))
        return p


@dataclass
class DevelopParams:
    lens_on: bool = True
    film_on: bool = True
    grain_on: bool = True
    lens: LensParams = field(default_factory=LensParams)
    film: FilmParams = field(default_factory=FilmParams)
    scan: ScanParams = field(default_factory=ScanParams)
    grain: GrainParams = field(default_factory=GrainParams)

    @classmethod
    def from_dict(cls, d: dict) -> "DevelopParams":
        return cls(
            lens_on=bool(d.get("lens_on", True)),
            film_on=bool(d.get("film_on", True)),
            grain_on=bool(d.get("grain_on", True)),
            lens=LensParams.from_dict(d.get("lens", {})),
            film=FilmParams.from_dict(d.get("film", {})),
            scan=ScanParams.from_dict(d.get("scan", {})),
            grain=GrainParams.from_dict(d.get("grain", {})),
        )


# --- film curves -------------------------------------------------------------------

def _layer_curve_tables() -> tuple[np.ndarray, np.ndarray]:
    """log H grid and per-layer dye amount (3, n), from the neutral Status M curves."""
    curves = np.array([g2.CURVE_R, g2.CURVE_G, g2.CURVE_B])
    amounts = np.linalg.solve(sp.status_m_matrix(), curves - curves[:, :1])
    amounts = np.maximum.accumulate(np.maximum(amounts, 0.0), axis=1)
    x = np.array(g2.LOG_H)
    # Flat below the plotted toe; above +1.0 continue at 30% of the last slope (shoulder).
    slope = (amounts[:, -1] - amounts[:, -2]) / (x[-1] - x[-2])
    x_ext = np.concatenate([[LOG_E_FLOOR], x, [3.0]])
    a_ext = np.concatenate([amounts[:, :1], amounts, amounts[:, -1:] + 0.3 * slope[:, None] * 2.0], axis=1)
    return x_ext, a_ext


_CURVES = None


def layer_dye_amount(log_h: np.ndarray, layer: int) -> np.ndarray:
    global _CURVES
    if _CURVES is None:
        _CURVES = _layer_curve_tables()
    x, a = _CURVES
    return np.interp(log_h, x, a[layer]).astype(np.float32)


def _interimage(log_h: np.ndarray, strength: float) -> np.ndarray:
    m = log_h.mean(-1, keepdims=True)
    return log_h + strength * (log_h - m)


def _negative(log_h: np.ndarray, film: FilmParams) -> np.ndarray:
    """(..., 3) log exposure -> (..., 3) dye amounts, no grain."""
    x = _interimage(log_h, g2.INTERIMAGE * film.saturation)
    return np.stack([layer_dye_amount(x[..., i], i) for i in range(3)], -1)


def _scan_density(dye: np.ndarray) -> np.ndarray:
    m, dmin = sp.scanner_matrix()
    return dye @ m.T.astype(np.float32) + dmin.astype(np.float32)


def _scan_reference(film: FilmParams) -> tuple[np.ndarray, np.ndarray]:
    """Scanner density of a correctly exposed daylight grey, and its slope vs log H."""
    def s_at(x):
        return _scan_density(_negative(np.full((1, 3), x, np.float32), film))[0]
    ref = s_at(g2.LOG_H_REF)
    slope = (s_at(g2.LOG_H_REF + 0.3) - s_at(g2.LOG_H_REF - 0.3)) / 0.6
    return ref, slope


def _tone(p: np.ndarray, contrast: float, d_range: float) -> np.ndarray:
    """Print-like S curve: log brightness rel. grey -> linear display value.

    Output density D = d_range * logistic(-g (p - p0)), refl = 10^-D, with g
    and p0 chosen so mid grey (p = 0) gives 18% and the slope there equals
    `contrast`.
    """
    d_mid = -np.log10(0.18)
    s = d_mid / d_range
    g = contrast / (d_range * s * (1 - s))  # slope of -D at p = 0 equals contrast
    p0 = np.log(s / (1 - s)) / g
    d = d_range / (1.0 + np.exp(g * (p - p0)))
    return np.power(10.0, -d).astype(np.float32)


# --- pipeline -------------------------------------------------------------------------

def _cached(cache: dict | None, key, fn):
    """Return cache[stage] if its key matches, else compute and store it."""
    if cache is None:
        return fn()
    stage = key[0]
    hit = cache.get(stage)
    if hit is not None and hit[0] == key:
        return hit[1]
    value = fn()
    cache[stage] = (key, value)
    return value


def develop(img: np.ndarray, params: DevelopParams, frame_long_edge_px: int | None = None,
            cache: dict | None = None) -> np.ndarray:
    """sRGB float (H, W, 3) in [0, 1] -> developed and scanned sRGB float.

    cache: optional dict reused between calls on the *same* image, so moving
    a scan or grain slider skips the lens and film stages.
    """
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    pixel_um = pixel_size_um(params.grain.film_format, frame_long_edge_px or max(h, w))

    src_key = (id(img), img.shape, pixel_um)
    lens_key = ("lens", src_key, params.lens_on, tuple(vars(params.lens).values()))
    lin = _cached(cache, lens_key, lambda: _lens_stage(img, params, pixel_um))

    if not params.film_on:
        out = linear_to_srgb(lin).astype(np.float32)
        return apply_grain(out, params.grain, frame_long_edge_px) if params.grain_on else out

    film, scan = params.film, params.scan
    film_key = ("film", lens_key, tuple(vars(film).values()))
    dye = _cached(cache, film_key, lambda: _film_stage(lin, film, pixel_um)).copy()

    if params.grain_on:
        g = params.grain
        grain_key = ("grain", film_key, g.strength, g.size, g.colour, g.seed, g.film_format)
        deltas = _cached(cache, grain_key, lambda: density_grain(
            [dye[..., i] + DENSITY_FLOOR for i in range(3)], g, pixel_um))
        for i in range(3):
            dye[..., i] += deltas[i]

    return _scan_stage(dye, film, scan)


def _lens_stage(img: np.ndarray, params: DevelopParams, pixel_um: float) -> np.ndarray:
    lin = srgb_to_linear(img)
    return apply_lens(lin, params.lens, pixel_um) if params.lens_on else lin


def _film_stage(lin: np.ndarray, film: FilmParams, pixel_um: float) -> np.ndarray:
    """Linear scene light -> per-layer dye amounts (no grain)."""
    # exposure of each layer
    H = sp.scene_exposure(lin, film.illuminant) * np.float32(2.0 ** film.exposure_ev)

    # halation: light reflected from the base, mostly reaching the red layer
    if film.halation > 0:
        s = g2.HALATION_SIGMA_UM / pixel_um
        for c, k in ((0, g2.HALATION_RED), (1, g2.HALATION_GREEN)):
            k *= film.halation
            H[..., c] = (H[..., c] + k * wide_blur(H[..., c], s)) / (1 + k)

    # film MTF
    s = g2.MTF_SIGMA_UM / pixel_um
    if s > 0.3:
        H = gaussian_filter(H, (s, s, 0), mode="nearest")

    log_h = np.log10(np.maximum(H, 10.0 ** LOG_E_FLOOR))
    return _negative(log_h, film)


def _scan_stage(dye: np.ndarray, film: FilmParams, scan: ScanParams) -> np.ndarray:
    """Dye amounts -> lab-scanned sRGB."""
    S = _scan_density(dye)
    s_ref, slope = _scan_reference(film)
    p = (S - s_ref) / slope  # log10 brightness relative to a correctly exposed grey

    # What a grey card in this light and exposure scans as, for auto correction.
    grey_lin = np.full((1, 1, 3), 0.18, np.float32)
    grey_h = sp.scene_exposure(grey_lin, film.illuminant)[0, 0] * np.float32(2.0 ** film.exposure_ev)
    grey_p = (_scan_density(_negative(np.log10(grey_h)[None, :], film))[0] - s_ref) / slope
    if scan.auto_exposure:
        p = p - grey_p.mean()
        grey_p = grey_p - grey_p.mean()
    p = p - scan.auto_colour * (grey_p - grey_p.mean())

    look = LOOKS[scan.look]
    p = p + scan.warmth * np.array(look["warmth"], np.float32)
    contrast = look["contrast"] * scan.contrast
    out = _tone(p, contrast, look["d_range"])
    # Scanner white point: a white surface (2.5 stops over grey) scans near white.
    out = out * np.float32(SCAN_WHITE / _tone(np.array([WHITE_P]), contrast, look["d_range"])[0])
    return linear_to_srgb(out).astype(np.float32)
