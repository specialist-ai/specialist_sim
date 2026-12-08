"""The lights the tracer shades with, and random variations of them for datasets:
their direction, brightness, color temperature and tint."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from specialist_sim.arrays import Float64Array

BRIGHTNESS = (0.6, 1.4)
"""The range of the gain on every light."""
KELVIN = (4000.0, 9000.0)
"""The range of color temperatures, warm white lamp to overcast sky; 6500 K is
white. Warmer than 4000 K the blue gain falls under a half and the blue bricks
turn near black."""
TINT = 0.1
"""The most each channel's gain strays from the color temperature's."""
TILT = np.radians(20.0)
"""The most the lights tilt off their turn about z. The model's fill travels 52
degrees off straight down, so every light still shines from above."""
_SRGB = np.array(
  [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]
)
"""CIE XYZ to linear sRGB."""
_LUMA = np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class Lights:
  """A key light that casts shadows, a shadowless fill and an ambient term. A
  direction is the unit vector the light travels along in the world frame; a
  color is the gain on a surface's albedo per channel."""

  key_dir: Float64Array
  key_diffuse: Float64Array
  fill_dir: Float64Array
  fill_diffuse: Float64Array
  ambient: Float64Array


def of(model: mujoco.MjModel) -> Lights:
  """The model's lights: its first shadow-casting light is the key, its first
  other light the fill, whose ambient is the room's."""
  key = int(np.flatnonzero(model.light_castshadow)[0])
  fill = int(np.flatnonzero(model.light_castshadow == 0)[0])
  return Lights(
    key_dir=np.array(model.light_dir[key], np.float64),
    key_diffuse=np.array(model.light_diffuse[key], np.float64),
    fill_dir=np.array(model.light_dir[fill], np.float64),
    fill_diffuse=np.array(model.light_diffuse[fill], np.float64),
    ambient=np.array(model.light_ambient[fill], np.float64),
  )


def _chromaticity(kelvin: float) -> tuple[float, float]:
  """The CIE 1931 xy of a blackbody, 1667 to 25000 K: Kim et al.'s (2002) cubic
  fit of the Planckian locus."""
  t = kelvin
  if t <= 4000.0:
    x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
  else:
    x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
  if t <= 2222.0:
    y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
  elif t <= 4000.0:
    y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
  else:
    y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
  return x, y


def _rgb(kelvin: float) -> Float64Array:
  x, y = _chromaticity(kelvin)
  rgb: Float64Array = _SRGB @ np.array([x / y, 1.0, (1.0 - x - y) / y])
  return rgb


def kelvin(temperature: float) -> Float64Array:
  """The per-channel gain of light at ``temperature`` K: a blackbody's color
  relative to 6500 K, scaled to unit luminance so it changes hue, not brightness."""
  gain = _rgb(temperature) / _rgb(6500.0)
  out: Float64Array = gain / (_LUMA @ gain)
  return out


def _turn(axis: Float64Array, angle: float) -> Float64Array:
  """The rotation by ``angle`` about the unit ``axis`` (Rodrigues)."""
  cross = np.array(
    [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
  )
  out: Float64Array = (
    np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
  )
  return out


def varied(base: Lights, rng: np.random.Generator) -> Lights:
  """``base`` with both lights turned about z by any angle and tilted by up to
  ``TILT`` about a random level axis, every light scaled by a gain in
  ``BRIGHTNESS``, and colored by a temperature in ``KELVIN`` with each channel
  strayed by up to ``TINT``."""
  level = rng.uniform(0.0, 2.0 * np.pi)
  turn = _turn(np.array([np.cos(level), np.sin(level), 0.0]), rng.uniform(0.0, TILT))
  turn = turn @ _turn(np.array([0.0, 0.0, 1.0]), rng.uniform(-np.pi, np.pi))
  color = rng.uniform(*BRIGHTNESS) * kelvin(rng.uniform(*KELVIN))
  color = color * rng.uniform(1.0 - TINT, 1.0 + TINT, 3)
  return replace(
    base,
    key_dir=turn @ base.key_dir,
    key_diffuse=base.key_diffuse * color,
    fill_dir=turn @ base.fill_dir,
    fill_diffuse=base.fill_diffuse * color,
    ambient=base.ambient * color,
  )


def described(lights: Lights) -> dict[str, list[float]]:
  """``lights`` as JSON."""
  return {name: np.round(value, 6).tolist() for name, value in vars(lights).items()}
