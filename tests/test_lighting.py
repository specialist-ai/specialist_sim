"""Random lights keep the room lit from above, at a known brightness and color."""

import numpy as np
import pytest

from specialist_sim.camera import lighting

_LUMA = np.array([0.2126, 0.7152, 0.0722])


def test_white_is_6500_kelvin_and_a_temperature_changes_hue_not_brightness() -> None:
  np.testing.assert_allclose(lighting.kelvin(6500.0), [1.0, 1.0, 1.0], atol=1e-12)
  warm, cool = lighting.kelvin(4000.0), lighting.kelvin(9000.0)
  assert warm[0] > warm[1] > warm[2], "a warm light is red over blue"
  assert cool[2] > cool[1] > cool[0], "a cool light is blue over red"
  for temperature in (4000.0, 5000.0, 9000.0):
    assert _LUMA @ lighting.kelvin(temperature) == pytest.approx(1.0)


def test_varied_lights_turn_together_and_still_shine_from_above() -> None:
  base = lighting.Lights(
    key_dir=np.array([0.371, 0.0, -0.928]),
    key_diffuse=np.full(3, 0.7),
    fill_dir=np.array([0.609, 0.508, -0.609]),
    fill_diffuse=np.full(3, 0.25),
    ambient=np.full(3, 0.35),
  )
  low, high = lighting.BRIGHTNESS
  tint = lighting.TINT
  for seed in range(200):
    lights = lighting.varied(base, np.random.default_rng(seed))
    for way, was in ((lights.key_dir, base.key_dir), (lights.fill_dir, base.fill_dir)):
      assert np.linalg.norm(way) == pytest.approx(np.linalg.norm(was), abs=1e-12)
      assert way[2] < 0.0, "light travels down"
    assert lights.key_dir @ lights.fill_dir == pytest.approx(
      base.key_dir @ base.fill_dir
    )
    tilt = np.arccos(-lights.key_dir[2] / np.linalg.norm(lights.key_dir))
    assert (
      tilt <= np.arccos(-base.key_dir[2] / np.linalg.norm(base.key_dir)) + lighting.TILT
    )
    gain = lights.ambient / base.ambient
    np.testing.assert_allclose(lights.key_diffuse / base.key_diffuse, gain)
    assert low * (1 - tint) <= _LUMA @ gain <= high * (1 + tint)
