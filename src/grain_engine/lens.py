"""Olympus XA2 lens model: 35 mm f/3.5 Zuiko, programmed auto exposure.

Known facts: 35 mm focal length, f/3.5 maximum aperture, fully programmed
exposure from f/3.5 at 2 s to f/14 at 1/750 s (no manual aperture), zone focus.
There are no published lab measurements of this lens, so every strength below
is an ASSUMPTION chosen to match typical behaviour of small 4-element 35 mm
compact lenses: about 1-1.5 stops of corner falloff wide open, soft corners
wide open that sharpen when stopped down, mild barrel distortion, a little
lateral colour and some veiling glare.

Works on linear scene RGB, before the film.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

FOCAL_MM = 35.0
HALF_DIAGONAL_MM = float(np.hypot(18.0, 12.0))  # 35 mm frame
F_MIN, F_MAX = 3.5, 14.0

# XA2 program line, from f/3.5 @ 2 s (EV 2.6) to f/14 @ 1/750 s (EV 17.2), ISO 100 EV.
PROGRAM_EV = (2.6, 17.2)


def aperture_for_ev(ev100: float, iso: float = 200.0) -> float:
    """f-number the XA2 program picks for a scene of given EV (at ISO 100)."""
    ev = ev100 + np.log2(iso / 100.0)
    t = np.clip((ev - PROGRAM_EV[0]) / (PROGRAM_EV[1] - PROGRAM_EV[0]), 0.0, 1.0)
    # aperture and shutter share the program evenly in stops
    return float(F_MIN * (F_MAX / F_MIN) ** t)


@dataclass
class LensParams:
    aperture: float = 8.0        # f-number
    vignetting: float = 1.0      # strength multiplier
    softness: float = 1.0        # corner/centre blur multiplier
    flare: float = 1.0           # veiling glare + glow multiplier
    distortion: float = 1.0      # barrel distortion + lateral colour multiplier

    @classmethod
    def from_dict(cls, d: dict) -> "LensParams":
        p = cls()
        for k in ("aperture", "vignetting", "softness", "flare", "distortion"):
            if k in d:
                setattr(p, k, float(d[k]))
        p.aperture = float(np.clip(p.aperture, F_MIN, F_MAX))
        return p


# ASSUMPTIONS (see module docstring)
NATURAL_FALLOFF_POWER = 3.0      # cos^3 rather than cos^4: retrofocus-free but not ideal
OPTICAL_VIGNETTE_WIDE_OPEN = 0.40  # extra corner loss at f/3.5, gone by f/8
CENTRE_ABERRATION_UM = 5.0       # blur sigma at f/3.5, image centre
FIELD_ABERRATION_UM = 18.0       # extra blur sigma at f/3.5, extreme corner
BARREL_K1 = -0.010               # radial distortion at the corner (1% barrel)
LATERAL_CA = 0.0006              # red/blue magnification difference at the corner
VEIL = 0.010                     # fraction of mean light spread over the frame
GLOW = 0.020                     # fraction of light in a wide halo (lens glow)
GLOW_SIGMA_FRAC = 0.02           # glow radius as a fraction of the diagonal


def _radius(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    half_diag_px = float(np.hypot(h, w) / 2)
    dy, dx = (y - cy) / half_diag_px, (x - cx) / half_diag_px
    return dy, dx, np.sqrt(dx * dx + dy * dy)


def vignette(r: np.ndarray, p: LensParams) -> np.ndarray:
    tan_t = r * HALF_DIAGONAL_MM / FOCAL_MM
    natural = (1.0 / (1.0 + tan_t**2)) ** (NATURAL_FALLOFF_POWER / 2)
    open_frac = np.clip((8.0 - p.aperture) / (8.0 - F_MIN), 0.0, 1.0)
    edge = np.clip((r - 0.5) / 0.5, 0.0, 1.0) ** 2
    optical = 1.0 - OPTICAL_VIGNETTE_WIDE_OPEN * open_frac * edge
    v = natural * optical
    return np.power(v, p.vignetting).astype(np.float32)


def blur_sigma_um(r: np.ndarray, p: LensParams) -> np.ndarray:
    diffraction = 0.42 * 0.55 * p.aperture  # Airy core sigma, um
    k = F_MIN / p.aperture
    aberr = p.softness * (CENTRE_ABERRATION_UM * k**2 + FIELD_ABERRATION_UM * k * r**2)
    return np.sqrt(diffraction**2 + aberr**2)


def _variable_blur(img: np.ndarray, sigma_px: np.ndarray) -> np.ndarray:
    """Spatially varying Gaussian blur: blend a few fixed blur levels with
    triangular weights on the per-pixel sigma."""
    smax = float(sigma_px.max())
    if smax < 0.35:
        return img
    n_levels = 3  # sharp / half / full blur: a sharp core plus halo, like real aberrations
    levels = np.linspace(0.0, smax, n_levels)
    pos = sigma_px / smax * (n_levels - 1)
    out = np.zeros_like(img)
    for k, s in enumerate(levels):
        wk = np.maximum(0.0, 1.0 - np.abs(pos - k)).astype(np.float32)
        if not wk.any():
            continue
        level = img if s == 0 else gaussian_filter(img, (s, s, 0), mode="nearest")
        out += level * wk[..., None]
    return out


def _remap(img: np.ndarray, dy: np.ndarray, dx: np.ndarray, r: np.ndarray, p: LensParams) -> np.ndarray:
    h, w = img.shape[:2]
    if p.distortion <= 0:
        return img
    cy, cx = (h - 1) / 2, (w - 1) / 2
    half_diag_px = float(np.hypot(h, w) / 2)
    out = np.empty_like(img)
    # Barrel: an image point at radius r came from r / (1 + k r^2) in the
    # ideal image. Scaled by (1 + k) so the corners stay exactly filled.
    k = p.distortion * BARREL_K1
    base = (1.0 + k) / (1.0 + k * r**2)
    for c, ca in enumerate((LATERAL_CA, 0.0, -LATERAL_CA)):
        s = base * (1.0 - p.distortion * ca)  # per-channel magnification (lateral colour)
        yy = cy + dy * half_diag_px * s
        xx = cx + dx * half_diag_px * s
        out[..., c] = map_coordinates(img[..., c], [yy, xx], order=1, mode="nearest")
    return out


def wide_blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Wide Gaussian blur of an (H, W) or (H, W, C) image, computed on a
    downscaled copy (fast, and exact enough for smooth halos)."""
    if img.ndim == 2:
        return wide_blur(img[..., None], sigma_px)[..., 0]
    h, w = img.shape[:2]
    if sigma_px < 8:
        return gaussian_filter(img, (sigma_px, sigma_px, 0), mode="nearest")
    scale = max(1, int(sigma_px // 4))
    small_size = (max(1, w // scale), max(1, h // scale))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        small = np.asarray(Image.fromarray(img[..., c]).resize(small_size, Image.BILINEAR))
        small = gaussian_filter(small, sigma_px / scale, mode="nearest")
        out[..., c] = np.asarray(Image.fromarray(small).resize((w, h), Image.BILINEAR))
    return out


def apply_lens(lin: np.ndarray, p: LensParams, pixel_um: float) -> np.ndarray:
    """lin: linear scene RGB (H, W, 3). pixel_um: microns of film per pixel."""
    lin = np.asarray(lin, dtype=np.float32)
    h, w = lin.shape[:2]
    dy, dx, r = _radius(h, w)

    out = _remap(lin, dy, dx, r, p)
    if p.softness > 0:
        out = _variable_blur(out, blur_sigma_um(r, p) / pixel_um)
    if p.flare > 0:
        diag = float(np.hypot(h, w))
        g = GLOW * p.flare
        out = out * (1 - g) + g * wide_blur(out, GLOW_SIGMA_FRAC * diag)
        v = VEIL * p.flare
        out = out * (1 - v) + v * out.mean(axis=(0, 1), keepdims=True)
    if p.vignetting > 0:
        out = out * vignette(r, p)[..., None]
    return out.astype(np.float32)
