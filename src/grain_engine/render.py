"""Rough grain renderer (preview of plan step 4).

This is a physically *motivated* model. It is not calibrated yet; steps 5-9 of
PLAN.md replace the guessed numbers marked ASSUMPTION with measured ones.

Pipeline, per colour layer:
  1. Scan value (sRGB) -> linear exposure.
  2. Exposure -> negative density D via an H&D curve: straight line (gamma
     ~0.6) with a soft toe. In the toe the local contrast drops, so a given
     density fluctuation means a *bigger* exposure fluctuation once the scan
     is inverted. That is why shadows of negative scans look grainy.
  3. Grain = a correlated random field in *density* space. Two sub-layers
     (fast/coarse and slow/fine) are blended by density, because shadows are
     only recorded by the fast emulsion.
  4. Strength follows Selwyn's law: sigma_D^2 * area = G^2, so grain per pixel
     depends on how many microns of film each pixel covers. This keeps it
     resolution independent: a 2000 px preview and a 6000 px export of the same
     frame show the same grain once viewed at the same size.
  5. Density change -> exposure change (multiplicative) -> back to sRGB.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

# Long edge of the negative in mm, per format.
FORMATS_MM = {
    "35mm": 36.0,
    "645": 56.0,  # 6x4.5, long edge ~56 mm
    "6x6": 56.0,
    "6x7": 70.0,
}

MID_GREY = 0.18
NEG_GAMMA = 0.6          # ASSUMPTION: typical colour-negative contrast
DENSITY_FLOOR = 0.15     # base + fog still has grain
TOE_LOG_E = -0.9         # ASSUMPTION: toe centre, ~3 stops under mid grey
TOE_SOFTNESS = 0.30      # ASSUMPTION: toe width in log10 exposure
MIN_LOCAL_GAMMA = 0.15   # keeps deep shadows from blowing up
# ASSUMPTION: scanners light the film specularly, so measured granularity is
# higher than Kodak's diffuse figure (Callier effect, typically 1.3-1.6x).
SPECULAR_FACTOR = 1.5
MID_GREY_D = NEG_GAMMA * -TOE_LOG_E + DENSITY_FLOOR


@dataclass
class Layer:
    name: str
    radius_um: float  # correlation radius of the coarse (fast) dye clouds
    gain: float       # relative granularity of this layer


@dataclass
class GrainParams:
    strength: float = 1.0      # multiplies granularity
    size: float = 1.0          # multiplies grain radius
    colour: float = 0.5        # 0 = mono grain, 1 = fully independent layers
    film_format: str = "35mm"
    seed: int = 1
    # ASSUMPTION: Selwyn constant from an rms granularity of ~5
    # (sigma_D = 0.005 at D = 1.0, 48 um aperture): G = 0.005 * sqrt(pi * 24^2).
    selwyn_g_um: float = 0.005 * float(np.sqrt(np.pi * 24.0**2))
    # ASSUMPTION: blue-sensitive layer is the coarsest (fastest) in most stocks.
    layers: tuple[Layer, ...] = field(
        default_factory=lambda: (
            Layer("red", 7.0, 1.0),
            Layer("green", 6.0, 0.9),
            Layer("blue", 9.0, 1.25),
        )
    )

    @classmethod
    def from_dict(cls, d: dict) -> "GrainParams":
        p = cls()
        for key in ("strength", "size", "colour"):
            if key in d:
                setattr(p, key, float(d[key]))
        if "seed" in d:
            p.seed = int(d["seed"])
        if d.get("film_format") in FORMATS_MM:
            p.film_format = d["film_format"]
        return p


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def density_curve(lin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Negative density above base, and local gamma dD/dlogE, per pixel."""
    logE = np.log10(np.maximum(lin, 1e-6) / MID_GREY)
    x = (logE - TOE_LOG_E) / TOE_SOFTNESS
    # Softplus toe joining the straight line; its slope is a sigmoid.
    # Mid grey lands at 0.6 * 0.9 + 0.15 = 0.69 above base.
    d = NEG_GAMMA * TOE_SOFTNESS * np.logaddexp(0.0, x) + DENSITY_FLOOR
    local_gamma = np.maximum(NEG_GAMMA / (1.0 + np.exp(-x)), MIN_LOCAL_GAMMA)
    return d.astype(np.float32), local_gamma.astype(np.float32)


def _unit_field(rng: np.random.Generator, shape, sigma_px: float) -> np.ndarray:
    """White noise blurred to the grain's correlation length, unit variance."""
    n = rng.standard_normal(shape, dtype=np.float32)
    if sigma_px > 0.3:
        n = gaussian_filter(n, sigma_px, mode="wrap")
        n /= n.std() + 1e-12
    return n


def grain_sigma(selwyn_g_um: float, pixel_um: float, radius_um: float) -> float:
    """rms density over one pixel.

    A field with Gaussian correlation of radius r integrates to 4*pi*r^2, so
    sigma^2 = G^2 / (A_pixel + 4*pi*r^2). That is Selwyn's law for big pixels
    and caps at the microscopic grain contrast for tiny ones.
    """
    return selwyn_g_um / np.sqrt(pixel_um**2 + 4 * np.pi * radius_um**2)


def density_grain(densities, params: GrainParams, pixel_um: float):
    """Grain as density fluctuations, one array per layer (R, G, B order).

    densities: per-layer density above base (H, W) arrays, base fog included.
    Returns a list of delta-density arrays of the same shape.
    """
    h, w = densities[0].shape
    rng = np.random.default_rng(params.seed)

    # Shared component gives the cross-channel correlation a scanner sees
    # (dye unwanted absorptions + overlapping cloud structure).
    rho = 1.0 - float(np.clip(params.colour, 0.0, 1.0))
    mean_r = float(np.mean([l.radius_um for l in params.layers])) * params.size
    shared_fast = _unit_field(rng, (h, w), mean_r / pixel_um)
    shared_slow = _unit_field(rng, (h, w), 0.5 * mean_r / pixel_um)

    out = []
    for d, layer in zip(densities, params.layers):
        # Fast (coarse) layer dominates thin areas, slow (fine) dense areas.
        w_fast = np.clip(1.0 - 0.45 * d, 0.35, 1.0)
        w_slow = np.sqrt(1.0 - w_fast**2)
        # ASSUMPTION: rms granularity of colour negatives is fairly flat over the
        # normal density range, rising slowly with D (measured curve: step 5).
        density_scale = np.power(np.maximum(d, DENSITY_FLOOR) / MID_GREY_D, np.float32(0.15))

        r_fast = layer.radius_um * params.size
        r_slow = 0.5 * r_fast
        g = params.selwyn_g_um * SPECULAR_FACTOR * params.strength * layer.gain
        s_fast = grain_sigma(g, pixel_um, r_fast)
        s_slow = grain_sigma(g, pixel_um, r_slow)

        own_fast = _unit_field(rng, (h, w), r_fast / pixel_um)
        own_slow = _unit_field(rng, (h, w), r_slow / pixel_um)
        n_fast = np.sqrt(rho) * shared_fast + np.sqrt(1 - rho) * own_fast
        n_slow = np.sqrt(rho) * shared_slow + np.sqrt(1 - rho) * own_slow
        out.append((density_scale * (w_fast * s_fast * n_fast + w_slow * s_slow * n_slow)).astype(np.float32))
    return out


def apply_grain(img: np.ndarray, params: GrainParams, frame_long_edge_px: int | None = None) -> np.ndarray:
    """Grain only: add grain to an sRGB float image in [0, 1], shape (H, W, 3).

    Uses a generic negative curve to place the grain in density space, then
    maps it back, leaving colour and tone untouched. film.develop() is the
    full Gold 200 pipeline.

    frame_long_edge_px: long edge of the *whole frame* in pixels. Defaults to
    this image's long edge (i.e. the image is the full frame).
    """
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    pixel_um = pixel_size_um(params.film_format, frame_long_edge_px or max(h, w))
    lin = srgb_to_linear(img)
    curves = [density_curve(lin[..., c]) for c in range(3)]
    deltas = density_grain([d for d, _ in curves], params, pixel_um)
    out = np.empty_like(lin)
    for c, ((_, local_gamma), dd) in enumerate(zip(curves, deltas)):
        out[..., c] = lin[..., c] * np.power(np.float32(10.0), dd / local_gamma)
    return linear_to_srgb(out).astype(np.float32)


def pixel_size_um(film_format: str, long_edge_px: int) -> float:
    return FORMATS_MM[film_format] * 1000.0 / long_edge_px
