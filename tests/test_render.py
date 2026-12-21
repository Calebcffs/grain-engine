import numpy as np

from grain_engine.render import GrainParams, apply_grain, grain_sigma


def flat(value, size=256):
    return np.full((size, size, 3), value, dtype=np.float32)


def test_shape_and_range():
    out = apply_grain(flat(0.5), GrainParams())
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_zero_strength_is_identity():
    img = np.random.default_rng(0).random((64, 96, 3), dtype=np.float32)
    out = apply_grain(img, GrainParams(strength=0.0))
    assert np.allclose(out, img, atol=1e-5)


def test_same_seed_same_grain():
    a = apply_grain(flat(0.4), GrainParams(seed=7))
    b = apply_grain(flat(0.4), GrainParams(seed=7))
    c = apply_grain(flat(0.4), GrainParams(seed=8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_strength_increases_grain():
    weak = apply_grain(flat(0.5), GrainParams(strength=0.5)).std()
    strong = apply_grain(flat(0.5), GrainParams(strength=2.0)).std()
    assert strong > 2 * weak


def test_brightness_preserved():
    out = apply_grain(flat(0.5, 512), GrainParams())
    assert abs(out.mean() - 0.5) < 0.01


def test_mono_grain_when_colour_zero():
    out = apply_grain(flat(0.5), GrainParams(colour=0.0))
    # channels share one field, so they move together
    r, g = out[..., 0].ravel(), out[..., 1].ravel()
    assert np.corrcoef(r, g)[0, 1] > 0.9


def test_selwyn_law_for_large_pixels():
    # sigma * pixel side is constant once pixels are much bigger than the grain
    g = 0.2
    assert np.isclose(grain_sigma(g, 200.0, 1.0) * 200.0, grain_sigma(g, 400.0, 1.0) * 400.0, rtol=0.01)


def test_bigger_negative_means_less_grain_per_pixel():
    img = flat(0.5)
    small = apply_grain(img, GrainParams(film_format="35mm"), frame_long_edge_px=6000).std()
    big = apply_grain(img, GrainParams(film_format="6x7"), frame_long_edge_px=6000).std()
    assert big < small
