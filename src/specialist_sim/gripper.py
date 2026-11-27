"""The described gripper: a base, two fingers on one servo, their pads, and the
lens on the base. A hand's state is the pose of its base tag, the dataset's hand
frame, and its opening, the right finger's angle negated. The fingers are
coupled, so this differs negligibly from the dataset's ``(left - right) / 2``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import specialist_description

from specialist_sim.arrays import Float64Array
from specialist_sim.camera.lens import Lens

# Every body a hand owns carries ``{hand}_gripper_`` as a prefix.
HANDS = ("left", "right")
# The side of the room along y each hand works from, for an operator at -x
# facing +x.
ACROSS = {"left": 1.0, "right": -1.0}

# The finger servo's stiffness, N m/rad, and damping, N m s/rad: the robot's.
GAINS = (116.0, 1.27)

# The geom group the lens tracer and the overview video draw.
DRAWN = 1
# The contact dimensionality the description marks a gripping pad with.
GRIPPING = 4

# The described parts a lens looks out of, and so cannot see.
HOUSING = ("x3_", "protector")


@dataclass(frozen=True)
class Hand:
  name: str
  base: int
  """The described base, which carries the lens site."""
  tag: int
  """The base tag body, whose pose is the hand's state."""
  lens_site: int
  gripper: "Gripper"
  pads: tuple[int, ...]
  """Geom ids."""
  housing: tuple[int, ...]
  """The geoms of the ``HOUSING`` its lens looks out of."""


def _described(side: int) -> mujoco.MjSpec:
  """The gripper as described. The hand at ``side``, its index in ``HANDS``, gets
  a contact bit of its own that meets the other's, since the description lets two
  grippers pass through each other."""
  described = mujoco.MjSpec.from_file(
    str(specialist_description.get_mjcf_path("specialist_actuated"))
  )
  for geom in described.geoms:
    if geom.contype == 2:
      geom.contype = 2 << side
      geom.conaffinity = 1 | (2 << (1 - side))
  return described


def attach(
  spec: mujoco.MjSpec,
  body: mujoco.MjsBody,
  hand: str,
  lens: Lens,
  finger: tuple[float, float],
) -> "Gripper":
  """Attach a hand's gripper so its base tag lands on ``body``, add the lens site
  ``{hand}_gripper_lens`` on the base where ``lens`` sits, and return its
  ``Gripper``, of ``finger``'s gains."""
  described = _described(HANDS.index(hand))
  tag = described.body("base_tag")
  pos, quat = np.zeros(3), np.zeros(4)
  mujoco.mju_negPose(pos, quat, tag.pos, tag.quat)
  spec.attach(
    described, prefix=f"{hand}_gripper_", frame=body.add_frame(pos=pos, quat=quat)
  )
  spec.body(f"{hand}_gripper_base").add_site(
    name=f"{hand}_gripper_lens", pos=list(lens.pos), quat=list(lens.quat)
  )
  return Gripper(spec, f"{hand}_gripper_", finger)


def bind(model: mujoco.MjModel, hand: str, gripper: "Gripper") -> Hand:
  prefix = f"{hand}_gripper_"
  fingers = [model.body(f"{prefix}{side}_finger").id for side in ("left", "right")]
  pads = (model.geom_condim == GRIPPING) & np.isin(model.geom_bodyid, fingers)
  housing = tuple(f"{prefix}{part}" for part in HOUSING)
  return Hand(
    name=hand,
    base=model.body(f"{prefix}base").id,
    tag=model.body(f"{prefix}base_tag").id,
    lens_site=model.site(f"{prefix}lens").id,
    gripper=gripper,
    pads=tuple(np.flatnonzero(pads).tolist()),
    housing=tuple(
      geom for geom in range(model.ngeom) if model.geom(geom).name.startswith(housing)
    ),
  )


def states(hands: Sequence[Hand], data: Any) -> Float64Array:
  """Every hand in ``data``, the MjData or Batch its grippers are bound to: its base
  tag's position and quaternion, then its opening, ``(..., hands, 8)``."""
  tag = [hand.tag for hand in hands]
  opening = np.stack([hand.gripper.openness() for hand in hands], -1)[..., None]
  return np.concatenate([data.xpos[..., tag, :], data.xquat[..., tag, :], opening], -1)


def fingers(openness: Any) -> dict[str, Any]:
  """The described finger joint angles at ``openness``, by name."""
  return {"left_finger": openness, "right_finger": -openness}


class Gripper:
  """A gripper as a black box, like specialist_sdk's: openness in, openness out, rad,
  positive opening. Adds its servo, on the right finger, to the gripper ``prefix`` names
  in ``spec``."""

  # The openness where the pads meet, and at the open stop.
  closed, open = -0.1518, 0.6981

  def __init__(
    self, spec: mujoco.MjSpec, prefix: str = "", gains: tuple[float, ...] = GAINS
  ):
    self.name = f"{prefix}right_finger"
    servo = spec.add_actuator(
      name=self.name, target=self.name, trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    servo.set_to_position(kp=gains[0], kv=gains[1])

  def bind(self, data: Any) -> None:
    """Drive and read ``data``, an MjData or a Batch of the model compiled from the
    spec; a Batch takes and gives one openness per sim."""
    self._ctrl, self._qpos = data.actuator(self.name).ctrl, data.joint(self.name).qpos

  def set_target(self, openness: Any) -> None:
    self._ctrl[..., 0] = -openness

  def openness(self) -> Any:
    return -self._qpos[..., 0]
