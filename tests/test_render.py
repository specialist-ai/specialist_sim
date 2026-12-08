"""The tracer draws the scene the way the lens model projects it."""

from dataclasses import replace
from typing import Any

import mujoco
import numpy as np
import pytest
import warp as wp

from fixtures.scene import BLIND, Bare, look, overhead
from specialist_sim.camera import lighting
from specialist_sim.camera.lens import Lens, Mei, project
from specialist_sim.camera.render import Renderer, parts
from specialist_sim.env import Env, Start
from specialist_sim.gripper import HANDS, HOUSING

Stood = tuple[Env[Bare], mujoco.MjData]


@pytest.fixture(scope="module")
def stood() -> Stood:
  """Both hands standing over the slab, and the room as it stands."""
  env = Env(Bare(), BLIND)
  standing = np.array(
    [
      [0.47, 0.16, -0.08, 1.0, 0.0, 0.0, 0.0, 0.3],
      [0.47, -0.16, -0.08, 0.0, 0.0, 0.0, 1.0, 0.3],
    ]
  )
  env.reset([0], start=Start(standing))
  return env, env.sim.get_data(0)


def _renderer(env: Env[Bare], size: int, supersample: int = 1) -> Any:
  return Renderer(
    env.model,
    [(hand.lens_site, Lens(), hand.housing) for hand in env.hands],
    size,
    supersample,
  )


def _lenses(stood: Stood, size: int) -> Any:
  """Both lenses' views of the room as it stands."""
  env, data = stood
  return _renderer(env, size).render(
    data.geom_xpos[None],
    data.geom_xmat[None],
    data.site_xpos[None],
    data.site_xmat[None],
    range(len(HANDS)),
  )


def test_a_lens_reports_which_body_each_pixel_struck(stood: Stood) -> None:
  model = stood[0].model
  images, bodies = _lenses(stood, 96)
  assert images.dtype == np.uint8 and images.shape == (1, 2, 96, 96, 3)
  for lens in range(len(HANDS)):
    assert (images[0, lens].sum(axis=2) > 0).mean() > 0.2
  assert not np.array_equal(images[0, 0], images[0, 1])
  drawn = np.zeros(96 * 96, bool)
  drawn[Lens().rays(96).pixel] = True
  outside = ~drawn.reshape(96, 96)
  assert images[0, 0][outside].sum() == 0 and (bodies[0, 0][outside] == -1).all()
  seen = [
    {model.body(int(body)).name for body in np.unique(bodies[0, lens]) if body >= 0}
    for lens in range(len(HANDS))
  ]
  own, other = HANDS
  assert f"{own}_gripper_base" in seen[0], "a lens sees the body it is mounted on"
  assert f"{other}_gripper_base" in seen[0], "a lens sees the other hand"
  assert "world" in seen[0], "a lens sees the slab"


def test_a_lens_cannot_see_the_part_it_looks_out_of(stood: Stood) -> None:
  model = stood[0].model
  renderer = _renderer(stood[0], 32)
  names = [model.geom(part.geom).name for part in renderer.parts]
  for hand, view in zip(HANDS, renderer.views, strict=True):
    seen = view.seen.numpy()
    hidden = {name for name, drawn in zip(names, seen, strict=True) if not drawn}
    housing = tuple(f"{hand}_gripper_{part}" for part in HOUSING)
    assert hidden and hidden == {name for name in names if name.startswith(housing)}


def test_skipping_the_parts_a_ray_cannot_strike_changes_no_pixel(stood: Stood) -> None:
  """The bounding balls only save work: a ball wide enough to hold the whole room
  queries every part for every ray, and draws the same views."""
  env, data = stood
  culled, every = _renderer(env, 96, 2), _renderer(env, 96, 2)
  every._radius = wp.full(len(every.parts), np.inf, dtype=float)
  poses = (
    data.geom_xpos[None],
    data.geom_xmat[None],
    data.site_xpos[None],
    data.site_xmat[None],
  )
  for got, want in zip(
    culled.render(*poses, range(len(HANDS))),
    every.render(*poses, range(len(HANDS))),
    strict=True,
  ):
    np.testing.assert_array_equal(got, want)


def test_a_body_lands_on_the_pixel_the_lens_projects_it_to(stood: Stood) -> None:
  """The render and the projection agree about where the room is."""
  env, data = stood
  model = env.model
  above = overhead((0.47, 0.0, 0.4), 300.0, 240)
  _, body = look(model, data, above, 240)
  for hand in env.hands:
    local = np.diag([1.0, -1.0, -1.0]) @ (data.xpos[hand.base] - np.asarray(above.pos))
    column, row = np.rint(project(local[None], above.params.scaled(240))[0]).astype(int)
    struck = model.body(int(body[row, column])).name
    assert struck.startswith(f"{hand.name}_gripper_"), struck
  assert model.body(int(body[5, 5])).name == "world", "the slab fills the corners"


def test_a_geom_is_shaded_by_its_material_unless_it_has_a_color_of_its_own() -> None:
  model = mujoco.MjModel.from_xml_string("""
<mujoco>
  <asset>
    <material name="ink" rgba="0.078 0.078 0.078 1"/>
    <material name="chalk" rgba="0.867 0.867 0.867 1"/>
  </asset>
  <worldbody>
    <light dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
    <light castshadow="false" dir="0 0 -1" ambient="0.5 0.5 0.5" diffuse="0.2 0.2 0.2"/>
    <geom name="inked" type="box" size="0.1 0.1 0.1" group="1" material="ink"/>
    <geom name="chalked" type="box" size="0.1 0.1 0.1" group="1" material="chalk"/>
    <geom name="painted" type="box" size="0.1 0.1 0.1" group="1" material="ink"
          rgba="0.9 0.4 0.1 1"/>
    <geom name="hidden" type="box" size="0.1 0.1 0.1" group="0" material="ink"/>
  </worldbody>
</mujoco>
""")
  shaded = {model.geom(part.geom).name: part.albedo for part in parts(model)}
  assert set(shaded) == {"inked", "chalked", "painted"}
  assert shaded["inked"] == pytest.approx([0.078] * 3, abs=1e-6)
  assert shaded["chalked"] == pytest.approx([0.867] * 3, abs=1e-6)
  assert shaded["painted"] == pytest.approx([0.9, 0.4, 0.1], abs=1e-6)


def test_a_ray_that_strikes_nothing_takes_the_sky_and_no_other_pixel_changes(
  stood: Stood,
) -> None:
  env, data = stood
  poses = (
    data.geom_xpos[None],
    data.geom_xmat[None],
    data.site_xpos[None],
    data.site_xmat[None],
  )
  renderer = _renderer(env, 96)
  black, bodies = renderer.render(*poses, range(len(HANDS)))
  renderer.set_sky(np.full((4, 8, 3), [40, 200, 90], np.uint8))
  painted, _ = renderer.render(*poses, range(len(HANDS)))
  drawn = np.zeros(96 * 96, bool)
  drawn[Lens().rays(96).pixel] = True
  sky = drawn.reshape(96, 96) & (bodies[0] == -1)
  assert sky.any(), "a lens sees past the room"
  assert (painted[0][sky] == [40, 200, 90]).all()
  assert (black[0][sky] == 0).all()
  np.testing.assert_array_equal(painted[0][~sky], black[0][~sky])
  renderer.set_sky(None)
  np.testing.assert_array_equal(renderer.render(*poses, range(len(HANDS)))[0], black)


def test_the_sky_runs_from_straight_up_to_straight_down_and_around_z_from_minus_x() -> (
  None
):
  """Narrow pinholes at the origin, the only part high overhead, see the texel
  their axis points at; each texel holds its own row and column."""
  model = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <light dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
    <light castshadow="false" dir="0 0 -1" ambient="0.5 0.5 0.5" diffuse="0.2 0.2 0.2"/>
    <geom type="box" size="0.01 0.01 0.01" pos="0 0 50" group="1"/>
  </worldbody>
</mujoco>
""")
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  pinhole = Lens(params=Mei(fx=20.0, fy=20.0, cx=0.5, cy=0.5), mask_radius=None)
  renderer = Renderer(model, [(0, pinhole, ())], 5)
  rows, columns = 8, 9
  texels = np.zeros((rows, columns, 3), np.uint8)
  texels[..., 0] = 30 * np.arange(rows)[:, None]
  texels[..., 1] = 25 * np.arange(columns)[None, :]
  renderer.set_sky(texels)
  low = np.sin(np.radians(30.0))
  ahead = np.cos(np.radians(30.0))
  # Straight down; then 30 degrees below the horizon toward +x, +y and -y.
  axes = {(7, None): (0, 0, -1), (5, 4): (ahead, 0, -low), (5, 6): (0, ahead, -low)}
  axes[(5, 2)] = (0, -ahead, -low)
  for (row, column), axis in axes.items():
    z = np.asarray(axis, np.float64)
    x = np.cross([0.0, 1.0, 0.0], z) if column is None else np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    turned = np.column_stack([x, np.cross(z, x), z])
    image, body = renderer.render(
      data.geom_xpos[None],
      data.geom_xmat[None],
      np.zeros((1, 1, 3)),
      turned.reshape(1, 1, 9),
      [0],
    )
    assert (body == -1).all()
    assert (image[0, 0, ..., 0] == 30 * row).all(), axis
    if column is not None:
      assert (image[0, 0, ..., 1] == 25 * column).all(), axis


def test_the_lights_shade_what_a_ray_strikes_and_leave_the_sky(stood: Stood) -> None:
  env, data = stood
  poses = (
    data.geom_xpos[None],
    data.geom_xmat[None],
    data.site_xpos[None],
    data.site_xmat[None],
  )
  renderer = _renderer(env, 96)
  renderer.set_sky(np.full((4, 8, 3), [40, 200, 90], np.uint8))
  plain, bodies = renderer.render(*poses, range(len(HANDS)))
  renderer.set_lights(lighting.of(env.model))
  np.testing.assert_array_equal(renderer.render(*poses, range(len(HANDS)))[0], plain)
  dim = lighting.of(env.model)
  dim = replace(
    dim,
    key_diffuse=0.5 * dim.key_diffuse,
    fill_diffuse=0.5 * dim.fill_diffuse,
    ambient=0.5 * dim.ambient,
  )
  renderer.set_lights(dim)
  dimmed, _ = renderer.render(*poses, range(len(HANDS)))
  struck = bodies[0] >= 0
  sky = ~struck & (plain[0].sum(axis=-1) > 0)
  np.testing.assert_array_equal(dimmed[0][sky], plain[0][sky])
  assert dimmed[0][struck].astype(int).sum() < 0.6 * plain[0][struck].astype(int).sum()
  renderer.set_lights(None)
  np.testing.assert_array_equal(renderer.render(*poses, range(len(HANDS)))[0], plain)
