"""Build src/grain_engine/data/spectral.npz (run once; needs `pip install colour-science`).

Contents:
  wl                 wavelengths, 380-730 nm in 10 nm steps
  coeffs             (N, N, N, 3) Jakob & Hanika 2019 sigmoid-polynomial
                     coefficients for a linear-sRGB grid, normalised so the
                     brightest channel is 0.8 (see "brightness" below)
  grid               the N grid values in [0, 1] (linear sRGB)
  illum_<name>       relative spectral power of each light source
  cmf_xyz            CIE 1931 2 deg colour matching functions (for checks)

Brightness: in photos most brightness variation is lighting, not surface
colour, so a dark pixel gets the same spectrum *shape* as a bright pixel of
the same chromaticity, scaled down. Each grid colour is fitted at max channel
0.8 (comfortably inside the reflectance limit of 1.0) and exposure scales
linearly with brightness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import colour

N = 33
WL = np.arange(380, 731, 10, dtype=np.float64)
OUT = Path(__file__).resolve().parents[1] / "src" / "grain_engine" / "data" / "spectral.npz"
FIT_MAX = 0.8


def sd_values(sd) -> np.ndarray:
    return colour.SpectralDistribution(sd).copy().align(colour.SpectralShape(380, 730, 10)).values


def sigmoid(x):
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


def main() -> None:
    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape).values  # (36, 3)
    d65 = colour.SDS_ILLUMINANTS["D65"].copy().align(shape).values
    illums = {
        "D55": colour.sd_CIE_illuminant_D_series(colour.temperature.CCT_to_xy_CIE_D(5503)).copy().align(shape).values,
        "D65": d65,
        "D75": colour.SDS_ILLUMINANTS["D75"].copy().align(shape).values,
        "A": colour.SDS_ILLUMINANTS["A"].copy().align(shape).values,  # tungsten 2856 K
        "B3200": colour.sd_blackbody(3200, shape).values,
        "F2": colour.SDS_ILLUMINANTS["FL2"].copy().align(shape).values,  # cool white fluorescent
    }

    # reflectance -> XYZ under D65, white -> Y = 1
    w = cmfs * d65[:, None]
    w /= w[:, 1].sum()
    xyz_to_rgb = colour.models.RGB_COLOURSPACE_sRGB.matrix_XYZ_to_RGB
    refl_to_rgb = (w @ xyz_to_rgb.T)  # (36, 3): linear sRGB of a reflectance spectrum

    grid = np.linspace(0.0, 1.0, N)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    target = np.stack([r, g, b], -1).reshape(-1, 3)
    m = target.max(1, keepdims=True)
    target = np.where(m > 0, target / np.maximum(m, 1e-9) * FIT_MAX, FIT_MAX)  # black -> grey shape

    lam = (WL - WL[0]) / (WL[-1] - WL[0])  # 0..1 for conditioning
    basis = np.stack([lam**2, lam, np.ones_like(lam)], 1)  # (36, 3)

    def rgb_of(c):
        x = c @ basis.T  # (P, 36)
        return sigmoid(x) @ refl_to_rgb

    # Levenberg-Marquardt, vectorised over every grid colour.
    # Start from the flat spectrum that matches each colour's luminance.
    c = np.zeros_like(target)
    y = target @ np.array([0.2126, 0.7152, 0.0722])
    yc = np.clip(y, 1e-3, 0.999)
    c[:, 2] = (yc - 0.5) / np.sqrt(yc * (1 - yc))  # inverse sigmoid
    lmb = np.full(len(c), 1e-2)
    weight = 1.0 / (target.sum(1, keepdims=True) + 0.05)

    def cost(cc):
        res = (rgb_of(cc) - target) * weight
        return res, (res**2).sum(1)

    res, err = cost(c)
    eps = 1e-5
    for it in range(400):
        J = np.empty((len(c), 3, 3))
        for k in range(3):
            dc = np.zeros(3)
            dc[k] = eps
            J[:, :, k] = ((rgb_of(c + dc) - target) * weight - res) / eps
        JtJ = np.einsum("pik,pil->pkl", J, J)
        Jtr = np.einsum("pik,pi->pk", J, res)
        A = JtJ + lmb[:, None, None] * (np.eye(3) * (np.einsum("pkk->pk", JtJ)[:, :, None] + 1e-9))
        step = np.linalg.solve(A, -Jtr[:, :, None])[:, :, 0]
        c_new = c + step
        res_new, err_new = cost(c_new)
        better = err_new < err
        c[better], res[better], err[better] = c_new[better], res_new[better], err_new[better]
        lmb = np.where(better, lmb * 0.3, lmb * 10.0).clip(1e-9, 1e9)
        if it % 50 == 0 or it == 399:
            print(f"iter {it:3d}  max err {np.sqrt(err.max()):.2e}  median {np.sqrt(np.median(err)):.2e}", file=sys.stderr)
        if np.sqrt(err.max()) < 1e-4:
            break

    rgb_fit = rgb_of(c)
    worst = np.abs(rgb_fit - target).max()
    print(f"worst absolute rgb error {worst:.2e}", file=sys.stderr)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        wl=WL.astype(np.float32),
        grid=grid.astype(np.float32),
        coeffs=c.reshape(N, N, N, 3).astype(np.float32),
        fit_max=np.float32(FIT_MAX),
        cmf_xyz=cmfs.astype(np.float32),
        refl_to_rgb=refl_to_rgb.astype(np.float32),
        **{f"illum_{k}": (v / v[np.searchsorted(WL, 560)]).astype(np.float32) for k, v in illums.items()},
    )
    print("wrote", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
