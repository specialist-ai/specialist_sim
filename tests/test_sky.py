"""A sky repeats its texture around the world without a seam."""

import numpy as np

from specialist_sim.camera import sky


def test_a_tiled_sky_repeats_its_texture_seamlessly_around_the_world() -> None:
  texture = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
  for seed in range(20):
    out = sky.tiled(texture, np.random.default_rng(seed), rows=64)
    assert out.dtype == np.uint8 and out.shape == (64, 128, 3)
    periods = [128 // across for across in sky.ACROSS]
    assert any(np.array_equal(np.roll(out, period, axis=1), out) for period in periods)
