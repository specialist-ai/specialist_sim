"""An episode on disk."""

from pathlib import Path

import numpy as np

from specialist_sim import episode
from specialist_sim.episode import Episode, Rows


def _rows(count: int) -> Rows:
  return Rows(
    np.arange(count) / 150.0,
    np.zeros((count, 2, 8)),
    np.ones((count, 2, 8)),
    np.zeros((count, 9)),
  )


def test_the_head_round_trips_and_an_episode_without_it_has_none(
  tmp_path: Path,
) -> None:
  head = np.random.default_rng(0).normal(size=(3, 7))
  loaded = episode.load(episode.save(tmp_path, Episode("with", _rows(3), {}, head)))
  assert loaded.head is not None and np.array_equal(loaded.head, head)
  without = episode.load(episode.save(tmp_path, Episode("without", _rows(3), {})))
  assert without.head is None
