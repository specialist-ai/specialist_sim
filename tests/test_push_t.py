"""The Push-T room and task: how the T is laid, how much of the goal it covers,
how an episode is judged, and a shut hand pushing the T."""

from dataclasses import replace

import numpy as np

from fixtures.scene import BLIND
from specialist_sim import rotation
from specialist_sim.arrays import Float64Array
from specialist_sim.env import Env, Start, hold
from specialist_sim.gripper import OPEN, SHUT
from specialist_sim.tasks import desk, push_t
from specialist_sim.tasks.push_t import COVERED, GOAL, REGION, REST, UP, PushT

TURN = rotation.exp(GOAL[2] * UP)
ON_GOAL = np.array([*GOAL[:2], REST, *TURN])


def _moved(pose: Float64Array, along: Float64Array) -> Float64Array:
  """``pose``, ``(7,)``, moved by ``along``, ``(3,)``, in the T's frame."""
  return np.array([*(pose[:3] + rotation.rotate(pose[3:], along)), *pose[3:]])


def _tilt(pose: Float64Array) -> float:
  """Degrees from the T's z axis to up."""
  return float(np.degrees(np.arccos(rotation.rotate(pose[3:], UP)[2])))


def test_the_t_covers_the_goal_by_the_area_they_share() -> None:
  """Moved 5 mm along its bar or down its stem, the T shares 6300 - 120 * 5 of
  the goal's 6300 square millimeters."""
  face_down = rotation.multiply(TURN, rotation.exp(np.pi * np.array([0.0, 1.0, 0.0])))
  poses = np.stack(
    [
      ON_GOAL,
      _moved(ON_GOAL, np.array([0.005, 0.0, 0.0])),
      _moved(ON_GOAL, np.array([0.0, 0.005, 0.0])),
      np.array([*ON_GOAL[:3], *face_down]),
      _moved(ON_GOAL, np.array([0.2, 0.0, 0.0])),
    ]
  )
  shared = [1.0, 5700 / 6300, 5700 / 6300, 1.0, 0.0]
  assert np.array_equal(push_t.coverage(poses), shared)
  assert len(push_t.GOAL_TILES) == 6300


def test_a_t_on_its_goal_succeeds_and_a_t_off_the_desk_top_makes_no_progress() -> None:
  env = Env(PushT(), replace(BLIND, autoreset=False))
  hands = np.stack([push_t.home(hand) for hand in ("left", "right")])
  _, info = env.reset([0], start=Start(hands, ON_GOAL + [0, 0, desk.GAP, 0, 0, 0, 0]))
  assert info["progress"][0] == 1.0 and not info["success"][0]
  _, info = env.step()
  assert info["success"][0] and info["done"][0], "the goal held for the dwell"

  objects = env.objects()
  lifted = ON_GOAL + [0, 0, 0.01, 0, 0, 0, 0]
  edge = rotation.multiply(TURN, rotation.exp(np.radians(20.0) * np.array([1.0, 0, 0])))
  for pose in (lifted, np.array([*ON_GOAL[:3], *edge])):
    verdict = env.task.judge(replace(objects, poses=pose[None, None]))
    assert verdict.progress[0] == 0.0, "only a T lying flat on the desk covers the goal"
  moved = _moved(ON_GOAL, np.array([0.010, 0.0, 0.0]))
  verdict = env.task.judge(replace(objects, poses=moved[None, None]))
  assert verdict.progress[0] == 5100 / 6300 / COVERED


def test_a_fallen_t_ends_the_episode() -> None:
  env = Env(PushT(), BLIND)
  env.reset([0])
  at = env.model.joint("block").qposadr[0]
  env.sim.qpos[0, at + 2] = desk.TOP - desk.FALLEN - 0.01
  _, info = env.step()
  assert info["done"][0] and not info["success"][0]


def test_a_seed_names_one_t_flat_in_the_region_short_of_its_goal() -> None:
  env = Env(PushT(), BLIND)

  def laid(seed: int) -> Float64Array:
    env.reset([seed])
    pose: Float64Array = env.objects().poses[0, 0]
    return pose

  poses = np.stack([laid(seed) for seed in range(16)])
  assert (np.abs(poses[:, :2] - GOAL[:2]) <= REGION / 2).all()
  assert np.allclose(poses[:, 2], REST + desk.GAP)
  assert (push_t.coverage(poses) < COVERED).all()
  assert np.array_equal(poses[3], laid(3)), "a seed names one start"


def test_the_grippers_stay_shut_whatever_the_action_asks() -> None:
  env = Env(PushT(), BLIND)
  observation, _ = env.reset([0])
  wide = observation.state[:, -1].copy()
  wide[..., 7] = OPEN
  for _ in range(5):
    observation, _ = env.step(hold(wide, 5))
  assert (env.rows(0).setpoint[..., 7] == SHUT).all()
  assert np.allclose(observation.state[0, :, :, 7], SHUT, atol=0.002)


def test_a_shut_hand_pushes_the_t_flat_across_the_desk() -> None:
  """Fingers down, tips 15 mm over the desk, the right hand sweeps 10 cm across
  the T's bar. The T slides most of the way, lying flat, and stops once the
  hand backs off."""
  down = rotation.pointing(np.array([0.0, 0.0, -1.0]))
  over = desk.TOP + 0.015 + 0.0957  # the fingertips' reach below the base tag
  hands = np.stack([push_t.home("left"), [0.0, -0.04, over, *down, SHUT]])
  flat = np.array([0.0, 0.0, REST + desk.GAP, 1.0, 0.0, 0.0, 0.0])
  env = Env(PushT(), replace(BLIND, autoreset=False))
  env.reset([0], start=Start(hands, flat))
  sweep = np.repeat(hands[None], 100, axis=0)
  sweep[:, 1, 1] = np.linspace(-0.04, 0.06, 101)[1:]
  back = np.repeat(sweep[-1:], 25, axis=0)
  back[:, 1, 1] = np.linspace(0.06, -0.06, 26)[1:]
  tilts = []
  for chunk in np.split(np.concatenate([sweep, back]), 25):
    env.step(chunk[None])
    tilts.append(_tilt(env.objects().poses[0, 0]))
  pushed = env.objects().poses[0, 0]
  env.step(hold(back[-1], 5)[None])
  moved = pushed[:3] - flat[:3]
  assert 0.06 < moved[1] < 0.09 and abs(moved[0]) < 0.005
  assert max(tilts) < 1.0 and abs(pushed[2] - REST) < 1e-3
  assert np.linalg.norm(env.objects().poses[0, 0, :3] - pushed[:3]) < 1e-4, (
    "the T stops once the hand leaves it"
  )
