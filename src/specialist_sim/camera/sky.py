"""Random skies for ``Renderer.set_sky``: a texture repeated around the world, so
that a policy cannot lean on what lies beyond the room."""

import numpy as np

from specialist_sim.arrays import UInt8Array

ROWS = 512
"""A sky's rows, straight up to straight down; it is twice as wide, so a texel
spans about 0.35 degrees."""
ACROSS = (4, 8, 16)
"""How many tiles a sky may repeat once around: 90, 45 or 22.5 degrees each."""


def tiled(
  texture: UInt8Array, rng: np.random.Generator, rows: int = ROWS
) -> UInt8Array:
  """An equirectangular sky ``(rows, 2 * rows, 3)`` that repeats ``texture``
  ``(h, w, 3)`` in square tiles, a whole number of them around the world so the
  seam at -x does not show. The tile size, mirroring, offset and brightness are
  drawn from ``rng``."""
  side = 2 * rows // int(rng.choice(ACROSS))
  height, width = texture.shape[:2]
  tile = texture[
    (np.arange(side) * height // side)[:, None],
    (np.arange(side) * width // side)[None, :],
  ]
  if rng.random() < 0.5:
    tile = tile[:, ::-1]
  sky = np.tile(tile, (-(-rows // side), 2 * rows // side, 1))
  sky = np.roll(sky, (int(rng.integers(side)), int(rng.integers(side))), axis=(0, 1))
  gain = rng.uniform(0.6, 1.2)
  return np.clip(sky[:rows] * gain, 0, 255).astype(np.uint8)
