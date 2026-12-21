import numpy as np

from grain_engine import spectral as sp
from grain_engine.film import DevelopParams, develop
from grain_engine.lens import LensParams, apply_lens, aperture_for_ev


def clean(**kw):
    p = DevelopParams(lens_on=False, grain_on=False)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def ramp(n=16):
    v = np.linspace(0.02, 1.0, n, dtype=np.float32)
    return np.repeat(v[None, :, None], 3, 2)


def test_grey_card_lands_on_log_h_ref():
    e = sp.scene_exposure(np.full((1, 1, 3), 0.18, np.float32))
    assert np.allclose(np.log10(e), -1.14, atol=0.01)


def test_tungsten_is_warmer_than_daylight():
    day = sp.scene_exposure(np.full((1, 1, 3), 0.18, np.float32), "daylight")[0, 0]
    tung = sp.scene_exposure(np.full((1, 1, 3), 0.18, np.float32), "tungsten")[0, 0]
    assert tung[0] / tung[2] > 2 * day[0] / day[2]


def test_dye_fit_matches_datasheet_neutral():
    assert sp.dye_fit_error() < 0.08


def test_tone_is_monotonic_and_near_neutral():
    out = develop(ramp(), clean())[0]
    assert np.all(np.diff(out, axis=0) > 0)
    # lab look is warm on purpose, but greys stay close to neutral
    assert np.abs(out[:, 0] - out[:, 2]).max() < 0.06


def test_mid_grey_survives_exposure_latitude():
    grey = np.full((4, 4, 3), 0.46, np.float32)  # ~18% grey in sRGB
    base = develop(grey, clean())[0, 0].mean()
    for ev in (-2, 3):
        p = clean()
        p.film.exposure_ev = ev
        assert abs(develop(grey, p)[0, 0].mean() - base) < 0.08


def test_cache_gives_identical_result():
    img = np.random.default_rng(1).random((64, 96, 3), dtype=np.float32)
    p = DevelopParams()
    cache = {}
    a = develop(img, p, cache=cache)
    p.scan.warmth = 2.0
    develop(img, p, cache=cache)
    p.scan.warmth = 1.0
    b = develop(img, p, cache=cache)
    assert np.array_equal(a, b)
    assert np.array_equal(a, develop(img, p))


def test_vignetting_darkens_corners_more_wide_open():
    flat = np.full((200, 300, 3), 0.5, np.float32)
    wide = apply_lens(flat, LensParams(aperture=3.5, flare=0, softness=0, distortion=0), 120.0)
    stopped = apply_lens(flat, LensParams(aperture=14, flare=0, softness=0, distortion=0), 120.0)
    assert wide[0, 0, 1] < stopped[0, 0, 1] < flat[0, 0, 1]
    assert np.isclose(wide[100, 150, 1], 0.5, atol=0.01)


def test_xa2_program_line():
    assert np.isclose(aperture_for_ev(1), 3.5)
    assert np.isclose(aperture_for_ev(17), 14.0)
