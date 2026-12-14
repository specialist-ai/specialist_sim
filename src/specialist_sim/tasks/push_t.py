"""The Push-T task, after Diffusion Policy's (Chi et al., 2023): the hands, held
shut, push a T-shaped block across the desk onto a T-shaped goal."""

from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from specialist_sim import rotation
from specialist_sim.arrays import BoolArray, Float64Array
from specialist_sim.env import Objects, Task, Verdict
from specialist_sim.gripper import ACROSS, DRAWN, HANDS, SHUT
from specialist_sim.tasks import desk

# The T's bar and stem in its frame, each box's middle and half sizes along x and
# y: Diffusion Policy's T, a millimeter a unit, 120 by 30 mm and 30 by 90 mm. As
# there, the frame's origin is the middle of the bar's outer edge, x runs along
# the bar and y down the stem.
PARTS = {
  "bar": ((0.0, 0.015), (0.060, 0.015)),
  "stem": ((0.0, 0.075), (0.015, 0.045)),
}
HALF_THICK = 0.015
# A 3D-printed T: 100 g over its 189 cubic centimeters.
DENSITY = 530.0
# The height of the T's frame when the T lies on the desk.
REST = desk.TOP + HALF_THICK
# The goal's place on the desk and its yaw: Diffusion Policy's, the middle of the
# workspace at 45 degrees.
GOAL = (0.0, 0.0, np.pi / 4)
GOAL_HALF_THICK = 0.0002
# The share of the goal the T must cover, below Diffusion Policy's 95 percent.
COVERED = 0.90
# The square about the goal the T's origin starts in: Diffusion Policy's 300 units.
REGION = 0.30
# How far to its side of the goal a hand starts, and how far above the desk.
HOME_ACROSS = 0.16
HOME_OVER_DESK = 0.15
# The side of the squares that tile the goal to measure what the T covers.
TILE = 0.001
UP = np.array([0.0, 0.0, 1.0])


def _tiles() -> Float64Array:
  """The middle of every square that tiles the T, ``(k, 2)``, in its frame."""
  tiles = []
  for (x, y), (half_x, half_y) in PARTS.values():
    u = x - half_x + TILE * (np.arange(round(2 * half_x / TILE)) + 0.5)
    v = y - half_y + TILE * (np.arange(round(2 * half_y / TILE)) + 0.5)
    tiles.append(np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2))
  return np.concatenate(tiles)


def _on_goal(local: Float64Array) -> Float64Array:
  """Points in the goal's frame, ``(..., 2)``, on the desk."""
  turn = rotation.exp(GOAL[2] * UP)
  lifted = np.concatenate([local, np.zeros((*local.shape[:-1], 1))], axis=-1)
  out: Float64Array = rotation.rotate(turn, lifted)[..., :2] + GOAL[:2]
  return out


GOAL_TILES = _on_goal(_tiles())


def inside(local: Float64Array) -> BoolArray:
  """Whether each point in the T's frame, ``(..., 2)``, lies in the T."""
  out = np.zeros(local.shape[:-1], np.bool_)
  for (x, y), (half_x, half_y) in PARTS.values():
    out |= (np.abs(local[..., 0] - x) <= half_x) & (np.abs(local[..., 1] - y) <= half_y)
  return out


def coverage(poses: Float64Array) -> Float64Array:
  """The share of the goal each T covers seen from above, for T poses ``(n,
  7)``: the share of the goal's millimeter squares whose middles lie under its
  bar or stem. A T lying face down covers what it covers face up."""
  axes = rotation.rotate(poses[:, None, 3:], np.eye(3)[:2])[..., :2]
  local = (GOAL_TILES[None] - poses[:, None, :2]) @ axes.transpose(0, 2, 1)
  out: Float64Array = inside(local).mean(axis=-1)
  return out


def home(hand: str) -> Float64Array:
  """Where a hand starts, ``(8,)``: above the desk on its side of the goal, its
  fingers aimed at the goal and shut."""
  at = np.array(
    [GOAL[0], GOAL[1] + ACROSS[hand] * HOME_ACROSS, desk.TOP + HOME_OVER_DESK]
  )
  aim = rotation.pointing(np.array([*GOAL[:2], desk.TOP]) - at)
  return np.array([*at, *aim, SHUT])


@dataclass(frozen=True)
class PushT(Task):
  """Push the T across the desk onto its goal, the grippers held shut. Progress
  is the share of the goal the T covers over ``COVERED``, at most 1, while the T
  lies flat on the desk, and 0 while it does not. The task succeeds once the T
  covers ``COVERED`` of the goal, and fails once it falls off the desk."""

  opening: ClassVar[float | None] = SHUT
  focus: ClassVar[Float64Array] = np.array([*GOAL[:2], desk.TOP])

  def spec(self) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    room = spec.worldbody.add_body(name="room")
    desk.stand(room)
    turn = rotation.exp(GOAL[2] * UP)
    for name, (middle, half) in PARTS.items():
      room.add_geom(
        name=f"goal_{name}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*_on_goal(np.array(middle)), desk.TOP + GOAL_HALF_THICK],
        quat=turn,
        size=[*half, GOAL_HALF_THICK],
        rgba=[0.56, 0.93, 0.56, 1.0],
        group=DRAWN,
        contype=0,
        conaffinity=0,
      )
    block = spec.worldbody.add_body(name="block", pos=[0.0, 0.0, REST + desk.GAP])
    block.add_joint(name="block", type=mujoco.mjtJoint.mjJNT_FREE)
    for name, (middle, half) in PARTS.items():
      block.add_geom(
        name=f"block_{name}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*middle, 0.0],
        size=[*half, HALF_THICK],
        rgba=[0.47, 0.53, 0.60, 1.0],
        density=DENSITY,
        friction=list(desk.FRICTION),
        group=DRAWN,
      )
    return spec

  def draw(
    self, rng: np.random.Generator, driven: tuple[str, ...]
  ) -> tuple[Float64Array, Float64Array]:
    """Every hand at its home, and the T flat in ``REGION`` at a random yaw."""
    spot = np.array(GOAL[:2]) + rng.uniform(-REGION / 2, REGION / 2, size=2)
    yaw = rng.uniform(-np.pi, np.pi)
    hands = np.stack([home(hand) for hand in HANDS])
    return hands, np.array([[*spot, REST + desk.GAP, *rotation.exp(yaw * UP)]])

  def judge(self, objects: Objects) -> Verdict:
    pose = objects.poses[:, 0]
    upright = np.abs(rotation.rotate(pose[:, 3:], UP)[:, 2])
    flat = (upright > 0.966) & (np.abs(pose[:, 2] - REST) < 0.005)  # within 15 degrees
    progress = np.where(flat, np.minimum(coverage(pose) / COVERED, 1.0), 0.0)
    return Verdict(progress=progress, failed=desk.fallen(pose[:, 2]))
